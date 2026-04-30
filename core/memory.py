"""
core/memory.py — Redis-backed conversation memory with 3-tier compression.

Tier 1: Last N turns verbatim (fast access, full detail)
Tier 2: Older turns → LLM-compressed clinical summary (token-efficient)
Tier 3: Persistent patient profile (extracted and merged per turn)
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime
from typing import Dict, List, Optional

from core.models import ChatTurn, ConversationMemory, PatientProfile
from settings import get_settings
from utils.llm_client import get_llm_client
from utils.logging import get_logger
from utils.redis_client import RedisClient, get_redis

log = get_logger(__name__)


def _chat_key(patient_id: str) -> str:
    return f"inovcares:chat:{patient_id}"

def _profile_key(patient_id: str) -> str:
    return f"inovcares:profile:{patient_id}"

def _compressed_key(patient_id: str) -> str:
    return f"inovcares:compressed:{patient_id}"


class MemoryManager:
    """
    All persistence logic for conversation history and patient profiles.
    Injected with a RedisClient; degrades gracefully when Redis is absent.
    """

    def __init__(self, redis: RedisClient) -> None:
        self._redis = redis
        self._settings = get_settings()
        self._llm = get_llm_client()

    # ── History ───────────────────────────────────────────────

    async def save_turn(self, patient_id: str, turn: ChatTurn) -> None:
        key = _chat_key(patient_id)
        ok1 = await self._redis.rpush_json(key, turn.to_dict())
        ok2 = await self._redis.expire(key, self._settings.redis_ttl_chat)
        if ok1 and ok2:
            log.debug(
                "memory.turn.saved",
                patient_id=patient_id,
                message_id=turn.message_id,
                rewrite_applied=turn.rewrite_applied,
            )
        else:
            log.warning("memory.turn.not_saved", patient_id=patient_id)

    async def get_history(
        self, patient_id: str, limit: int = 25
    ) -> List[ChatTurn]:
        """Returns turns in chronological order (oldest first)."""
        key = _chat_key(patient_id)
        raw = await self._redis.lrange_json(key, -limit, -1)
        turns = []
        for d in raw:
            try:
                turns.append(ChatTurn.from_dict(d))
            except Exception as exc:
                log.warning("memory.history.corrupt_entry", patient_id=patient_id, error=str(exc))
        return turns

    async def clear_history(self, patient_id: str) -> None:
        ok = await self._redis.delete(_chat_key(patient_id))
        ok2 = await self._redis.delete(_compressed_key(patient_id))
        if ok:
            log.info("memory.history.cleared", patient_id=patient_id)

    # ── Patient Profile ───────────────────────────────────────

    async def get_profile(self, patient_id: str) -> PatientProfile:
        raw = await self._redis.get_json(_profile_key(patient_id))
        if raw and isinstance(raw, dict):
            return PatientProfile.from_dict(raw)
        return PatientProfile()

    async def save_profile(self, patient_id: str, profile: PatientProfile) -> None:
        d = profile.to_dict()
        d["last_updated"] = datetime.utcnow().isoformat()
        await self._redis.set_json(
            _profile_key(patient_id), d,
            ex=self._settings.redis_ttl_profile,
        )
        log.debug("memory.profile.saved", patient_id=patient_id)

    async def update_profile_from_exchange(
        self, patient_id: str, question: str, answer: str
    ) -> None:
        """
        Extract persistent facts from a single Q&A exchange and merge
        them into the existing patient profile via the LLM.
        Called as a background task — failures are logged but not raised.
        """
        existing = await self.get_profile(patient_id)

        prompt = f"""Extract persistent patient facts from this exchange and merge with existing profile.

Existing profile:
{json.dumps(existing.to_dict(), indent=2)}

New exchange:
Patient: {question}
Assistant: {answer[:500]}

Extract and MERGE any of these facts if clearly mentioned:
- pregnancy_status: pregnant | postpartum | trying_to_conceive
- gestational_age: e.g. "28 weeks", "third trimester"
- postpartum_days: e.g. "day 5", "3 weeks postpartum"
- delivery_type: vaginal | c_section
- baby_age: e.g. "2 months"
- feeding_method: breastfeeding | formula | mixed
- known_conditions: list
- medications_mentioned: list
- allergies: list
- key_concerns: last 2 concerns (rolling window)

STRICT RULES:
- Only include fields with EXPLICIT evidence in this exchange
- For list fields, merge with existing and deduplicate
- Do NOT infer or guess — only extract what was stated
- If nothing new was extracted, return {{}}
- Return ONLY valid compact JSON, no markdown

Output:"""

        try:
            response = await self._llm.complete(
                messages=[
                    {"role": "system", "content": "Extract clinical facts. Output valid compact JSON only."},
                    {"role": "user", "content": prompt},
                ],
                model_chain=self._settings.classifier_models,
                timeout=self._settings.classify_timeout,
            )
            raw = response.choices[0].message.content.strip()
            raw = raw.replace("```json", "").replace("```", "").strip()
            if not raw or raw == "{}":
                return

            new_facts = json.loads(raw)
            profile_dict = existing.to_dict()

            for k, v in new_facts.items():
                if isinstance(v, list) and k in profile_dict and isinstance(profile_dict[k], list):
                    # Deduplicated merge for list fields
                    merged = list(dict.fromkeys(profile_dict[k] + v))
                    # Rolling window for key_concerns
                    if k == "key_concerns":
                        merged = merged[-2:]
                    profile_dict[k] = merged
                elif v:  # Only overwrite scalars if non-empty
                    profile_dict[k] = v

            updated = PatientProfile.from_dict(profile_dict)
            await self.save_profile(patient_id, updated)
            log.info(
                "memory.profile.updated",
                patient_id=patient_id,
                new_fields=list(new_facts.keys()),
            )
        except json.JSONDecodeError as exc:
            log.error("memory.profile.json_error", patient_id=patient_id, error=str(exc))
        except Exception as exc:
            log.error("memory.profile.update_failed", patient_id=patient_id, error=str(exc))

    # ── Compression ───────────────────────────────────────────

    async def _compress_turns(self, turns: List[ChatTurn]) -> str:
        """Compress a list of older turns into a detailed clinical summary."""
        if not turns:
            return ""

        formatted = "".join(
            f"Patient: {t.rewritten_query or t.question}\nAssistant: {t.answer[:600]}\n\n"
            for t in turns
        )

        prompt = f"""You are a clinical note writer for a maternal health AI assistant.
Compress the following patient conversation exchanges into a detailed clinical summary.

RULES:
- Retain ALL medically relevant details: symptoms, timeline, severity, location, duration,
  treatments mentioned, advice given, patient concerns, baby details, feeding issues,
  mental health signals, medications, test results, doctor recommendations
- Preserve chronological order of events
- Use clinical shorthand where natural (e.g. "28wks GA", "PP day 5", "CS delivery", "EBF")
- Format: structured paragraphs grouped by topic (not a flat list)
- Maximum length: 350 words
- Do NOT discard anything clinically significant
- If no medically relevant content, return exactly: "No clinical context."

Conversation exchanges:
{formatted}

Output ONLY the clinical summary. No preamble, no markdown."""

        try:
            response = await self._llm.complete(
                messages=[
                    {"role": "system", "content": "You are a clinical note writer. Output only the structured summary."},
                    {"role": "user", "content": prompt},
                ],
                model_chain=self._settings.classifier_models,
                timeout=self._settings.classify_timeout,
            )
            return response.choices[0].message.content.strip()
        except Exception as exc:
            log.error("memory.compress.failed", error=str(exc))
            # Lightweight fallback
            return " | ".join(
                f"Q: {t.question[:80]} A: {t.answer[:150]}"
                for t in turns[-5:]
            )

    # ── 3-Tier Memory Assembly ─────────────────────────────────

    async def get_conversation_memory(self, patient_id: str) -> ConversationMemory:
        """
        Assemble full 3-tier memory for a patient request.
        Runs profile fetch and history fetch in parallel.
        """
        settings = self._settings
        profile, all_turns = await asyncio.gather(
            self.get_profile(patient_id),
            self.get_history(patient_id, limit=settings.history_fetch_limit),
        )

        verbatim_n = settings.recent_turns_verbatim
        tier1 = all_turns[-verbatim_n:]
        older = all_turns[:-verbatim_n]

        tier2_summary = ""
        if older:
            # Try to use cached compression
            cached = await self._redis.get_json(_compressed_key(patient_id))
            if (
                cached
                and isinstance(cached, dict)
                and cached.get("oldest_ts") == (older[0].timestamp if older else "")
            ):
                tier2_summary = cached.get("summary", "")
                log.debug("memory.compression.cache_hit", patient_id=patient_id)
            else:
                tier2_summary = await self._compress_turns(older)
                if tier2_summary:
                    await self._redis.set_json(
                        _compressed_key(patient_id),
                        {
                            "summary": tier2_summary,
                            "oldest_ts": older[0].timestamp if older else "",
                        },
                        ex=settings.redis_ttl_compressed,
                    )

        return ConversationMemory(
            tier1_recent=tier1,
            tier2_summary=tier2_summary,
            tier3_profile=profile,
        )


# Singleton factory
_memory_manager: Optional[MemoryManager] = None


def get_memory_manager() -> MemoryManager:
    global _memory_manager
    if _memory_manager is None:
        _memory_manager = MemoryManager(redis=get_redis())
    return _memory_manager