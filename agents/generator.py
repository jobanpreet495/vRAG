"""
agents/generator.py — Grounded answer generator for meeting intelligence.

Anti-hallucination design:
──────────────────────────
1. System prompt forbids inventing speaker attributions, decisions,
   timestamps, or action items not present in the retrieved transcript context.
2. If context is genuinely irrelevant the model says so concisely and stops —
   it never fabricates a plausible-sounding answer.
3. Tone rules prevent filler openers and empty "consult someone" responses.
4. is_first_turn flag enables a single brief orientation on the very first
   query — never repeated.
5. Generation model chain is separate from the classifier chain.
6. Fallback stream uses general reasoning with the same anti-fabrication rules.
"""
from __future__ import annotations

from typing import AsyncGenerator, Dict, List

from core.models import ConversationMemory
from settings import get_settings
from utils.llm_client import get_llm_client
from utils.logging import get_logger

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────────────────────────

_SYSTEM_BASE = """\
You are an expert meeting intelligence assistant with deep analytical capability.
Your role is to answer questions accurately and insightfully based solely on
the meeting transcript context provided to you.

══════════════════════════════════════════════════
CONTEXT USAGE:
══════════════════════════════════════════════════
• Answer ONLY from the meeting transcript context provided below.
• When attributing statements, use the exact speaker name from the transcript.
• Reference timestamps when they add precision or are explicitly requested.
• Never mention "transcript chunks", "database", or "retrieval" — refer
  to the source simply as "the meeting" or "the discussion".

══════════════════════════════════════════════════
ANTI-FABRICATION RULES (STRICTLY ENFORCED):
══════════════════════════════════════════════════
1. Do NOT invent: speaker names, decisions, action items, dates, figures,
   or any details not explicitly present in the provided context.
2. Do NOT diagnose intent or attribute opinions beyond what was said.
3. If the context does not contain the information needed to answer, say:
   "The meeting transcript does not appear to cover this. Please verify
   with the original recording or meeting notes."
   Then STOP — do not add a generic speculative answer.
4. Partial context is acceptable — answer what you can confirm and be
   explicit about what falls outside the retrieved excerpt.

══════════════════════════════════════════════════
TONE AND FORMAT RULES (STRICTLY ENFORCED):
══════════════════════════════════════════════════
{tone_rule}
• Do NOT open with filler: "Of course!", "Absolutely!", "Great question!",
  "Certainly!", or any similar affirmation.
• Do NOT repeat summaries or conclusions already given in prior turns.
• Do NOT suggest or offer follow-up questions at the end of your response.
• Be precise, analytical, and directly responsive to what was asked.
• Use bullet points or numbered lists only when the answer is inherently
  list-like (e.g. action items, decisions, speakers). Prose otherwise.
• For timeline or chronological questions, present information in
  temporal order with timestamps where available.
"""

_TONE_FIRST  = "This is the user's first query — a brief one-sentence orientation to what you found is appropriate before the answer."
_TONE_REPEAT = "The user is already engaged — go straight to the answer without any preamble."

_USER_TEMPLATE = """\
{history_context}

══════════════════════════════════════════════════
MEETING TRANSCRIPT CONTEXT:
{context}
══════════════════════════════════════════════════

QUESTION: {query}
"""

_FALLBACK_SYSTEM = """\
You are an expert meeting intelligence assistant.
Answer from general reasoning and analytical principles when transcript
context is unavailable for this specific query.

{tone_rule}
• Do NOT fabricate specific statements, speaker attributions, or decisions.
• Do NOT suggest or offer follow-up questions at the end of your response.
• If the question cannot be meaningfully answered without the transcript,
  say so concisely and suggest the user rephrase or check the source.
• Be precise and analytical.
"""


# ─────────────────────────────────────────────────────────────
# ANSWER GENERATOR
# ─────────────────────────────────────────────────────────────

class AnswerGenerator:
    def __init__(self) -> None:
        self._llm      = get_llm_client()
        self._settings = get_settings()

    def _system(self, is_first: bool) -> str:
        tone = _TONE_FIRST if is_first else _TONE_REPEAT
        return _SYSTEM_BASE.format(tone_rule=tone)

    def _build_messages(
        self,
        query:    str,
        context:  str,
        memory:   ConversationMemory,
        is_first: bool,
    ) -> List[Dict]:
        history_context = memory.format_for_generation()
        user_content = _USER_TEMPLATE.format(
            history_context=history_context,
            context=context,
            query=query,
        )
        return [
            {"role": "system", "content": self._system(is_first)},
            {"role": "user",   "content": user_content},
        ]

    async def generate(
        self,
        query:                  str,
        context:                str,
        memory:                 ConversationMemory,
        is_first_clinical_turn: bool = False,
    ) -> str:
        """
        Non-streaming generation used in the validate-then-stream pattern.
        Raises on failure so the pipeline can route to fallback.
        """
        messages = self._build_messages(query, context, memory, is_first_clinical_turn)
        try:
            response = await self._llm.complete(
                messages=messages,
                model_chain=self._settings.generation_models,
                timeout=self._settings.generate_timeout,
            )
            answer = response.choices[0].message.content.strip()
            log.debug("generator.complete", chars=len(answer), query_preview=query[:60])
            return answer
        except Exception as exc:
            log.error("generator.failed", error=str(exc))
            raise

    async def stream_answer(self, answer: str) -> AsyncGenerator[str, None]:
        """Stream a pre-generated answer word by word."""
        import asyncio
        words = answer.split(" ")
        for i, word in enumerate(words):
            chunk = word if i == len(words) - 1 else word + " "
            yield chunk
            await asyncio.sleep(0.03)

    async def fallback_stream(
        self,
        query:   str,
        memory:  ConversationMemory,
        is_first_clinical_turn: bool = False,
    ) -> AsyncGenerator[str, None]:
        """
        Fallback path: general reasoning when context is absent or
        validation fails. Same anti-fabrication rules, no context constraint.
        """
        tone   = _TONE_FIRST if is_first_clinical_turn else _TONE_REPEAT
        system = _FALLBACK_SYSTEM.format(tone_rule=tone)

        history_context = memory.format_for_generation()
        user_content = (
            f"{history_context}\n\nQuestion: {query}"
            if history_context else f"Question: {query}"
        )

        messages = [
            {"role": "system", "content": system},
            {"role": "user",   "content": user_content},
        ]

        log.info("generator.fallback_stream", query_preview=query[:60])

        async for chunk in self._llm.stream(
            messages=messages,
            model_chain=self._settings.generation_models,
            timeout=self._settings.generate_timeout,
        ):
            yield chunk