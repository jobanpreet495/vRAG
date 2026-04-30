"""
agents/classifier.py — Intelligent intent classifier for meeting analysis.

Intents:
  SOCIAL       — greetings, farewells, casual chat with no analytical ask.
  OUT_OF_DOMAIN — requests entirely unrelated to meeting content analysis.
  INCOMPLETE   — query is ambiguous and a single clarifying question would
                 materially improve the answer (e.g. "which meeting?").
  COMPLETE     — all other queries; proceed to retrieval and generation.

Over-asking prevention:
  - At most ONE clarifying question per conversation within a 4-turn window.
  - Only ask when the missing detail is analytically critical.
  - If an equivalent question was already asked in the last 4 turns → COMPLETE.
"""
from __future__ import annotations

import json
from typing import List

from core.models import (
    ClassifyResult,
    ConversationMemory,
    Intent,
    RewriteResult,
)
from settings import get_settings
from utils.llm_client import get_llm_client
from utils.logging import get_logger

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────
# FAST-PATH PATTERNS
# ─────────────────────────────────────────────────────────────

_SOCIAL_EXACT: frozenset = frozenset({
    "hi", "hello", "hey", "hiya", "howdy", "yo", "what's up",
})

_SOCIAL_STARTS: tuple = ("hi ", "hey ", "hello ")


# ─────────────────────────────────────────────────────────────
# PROMPTS
# ─────────────────────────────────────────────────────────────

_SYSTEM = """\
You are a precise intent classifier for an enterprise meeting intelligence assistant.
Output ONLY valid compact JSON — no markdown, no explanation, no preamble.
"""

_TEMPLATE = """\
════════════════════════════════════════════════════════════════
CONVERSATION HISTORY — read every turn before deciding:
{history_context}

QUERY TO CLASSIFY: "{query}"
════════════════════════════════════════════════════════════════

CLASSIFICATION RULES — evaluate in strict order:

━━━ RULE 1: SOCIAL ━━━
→ Query is ONLY a greeting, farewell, thanks, or casual chat
  with NO embedded analytical or meeting-related question.
→ Response must be warm and concise (≤ 20 words).

━━━ RULE 2: OUT_OF_DOMAIN ━━━
→ Apply ONLY if the request is entirely unrelated to meeting content,
  discussion analysis, speaker contributions, decisions, or action items —
  e.g. cooking, travel, finance, sports, coding tasks, personal advice.
→ When in doubt, prefer COMPLETE.

━━━ RULE 3: INCOMPLETE — clarification needed ━━━
Read the FULL conversation history above first.

Ask a clarifying question ONLY when ALL of these are true:
  a) The query is a genuine analytical question about meeting content.
  b) A critical detail is missing that would materially change the answer
     (e.g. multiple meetings are indexed but the user didn't specify which one).
  c) That detail is NOT present anywhere in the conversation history.
  d) The assistant has NOT asked ANY clarifying question in the last 4 turns.
     Read the last 4 assistant responses carefully. If ANY of them contain
     a question, do NOT ask another one — classify as COMPLETE instead.

Ask ONE short, specific question. Never ask for something already answered.

━━━ RULE 4: COMPLETE (DEFAULT) ━━━
→ Everything else. When in doubt, choose COMPLETE over INCOMPLETE.
→ enriched_query = original query + only confirmed context from conversation
  history that is directly relevant. Never add assumptions.
→ If the query is about speakers, decisions, action items, summaries,
  timelines, sentiment, topics, or any aspect of meeting content → COMPLETE.

════════════════════════════════════════════════════════════════
RESPOND with exactly ONE JSON object:

{{"intent":"social",        "social_response":"<warm ≤20-word reply>"}}
{{"intent":"out_of_domain", "refusal_response":"<polite ≤20-word refusal>"}}
{{"intent":"incomplete",    "clarifying_question":"<single specific question>"}}
{{"intent":"complete",      "enriched_query":"<query + minimum confirmed context>"}}
════════════════════════════════════════════════════════════════
"""


# ─────────────────────────────────────────────────────────────
# INTENT CLASSIFIER
# ─────────────────────────────────────────────────────────────

class IntentClassifier:
    def __init__(self) -> None:
        self._llm      = get_llm_client()
        self._settings = get_settings()

    async def classify(
        self,
        rewrite: RewriteResult,
        memory:  ConversationMemory,
    ) -> ClassifyResult:
        query = rewrite.rewritten_query
        low   = query.strip().lower()

        # Fast-path: pure social tokens
        if low in _SOCIAL_EXACT:
            return self._social(rewrite, "Hello! I'm your meeting intelligence assistant. How can I help? 😊")
        for prefix in _SOCIAL_STARTS:
            if low.startswith(prefix):
                return self._social(rewrite, "Hi there! Ask me anything about your meeting transcripts. 😊")

        return await self._llm_classify(rewrite, memory)

    async def _llm_classify(
        self,
        rewrite: RewriteResult,
        memory:  ConversationMemory,
    ) -> ClassifyResult:
        query       = rewrite.rewritten_query
        history_ctx = memory.format_for_classifier(include_older_summary=True)

        prompt = _TEMPLATE.format(
            history_context=history_ctx or "(no prior conversation)",
            query=query,
        )

        raw_resp = ""
        try:
            response = await self._llm.complete(
                messages=[
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user",   "content": prompt},
                ],
                model_chain=self._settings.classifier_models,
                timeout=self._settings.classify_timeout,
                temperature=0,
            )
            raw_resp = response.choices[0].message.content.strip()

            if raw_resp.startswith("```"):
                raw_resp = raw_resp.split("```")[1].lstrip("json").strip()

            result     = json.loads(raw_resp)
            intent_str = result.get("intent", "complete").lower().strip()

            try:
                intent = Intent(intent_str)
            except ValueError:
                log.warning("classifier.unknown_intent", intent_str=intent_str)
                intent = Intent.COMPLETE

            enriched = (result.get("enriched_query") or query).strip()

            log.info(
                "classifier.result",
                intent=intent.value,
                enriched_preview=enriched[:80],
                router="llm",
            )

            return ClassifyResult(
                intent=intent,
                rewrite=rewrite,
                enriched_query=enriched,
                clarifying_question=result.get("clarifying_question", ""),
                refusal_response=result.get("refusal_response", ""),
                social_response=result.get("social_response", ""),
                is_urgent=False,
                router="llm",
            )

        except json.JSONDecodeError as exc:
            log.error("classifier.json_error", error=str(exc), raw=raw_resp[:200])
        except Exception as exc:
            log.error("classifier.failed", error=str(exc))

        log.warning("classifier.fallback_to_complete")
        return ClassifyResult(
            intent=Intent.COMPLETE,
            rewrite=rewrite,
            enriched_query=query,
            router="fallback:error",
        )

    @staticmethod
    def _social(rewrite: RewriteResult, response: str) -> ClassifyResult:
        return ClassifyResult(
            intent=Intent.SOCIAL,
            rewrite=rewrite,
            social_response=response,
            router="fast_path:social",
        )