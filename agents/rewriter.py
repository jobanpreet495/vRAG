"""
agents/rewriter.py — LLM-first query rewriter for meeting intelligence.

Resolves ambiguous or context-dependent queries into self-contained
analytical questions that can be answered without the conversation history.

Fast paths (no LLM cost):
  - Pure social tokens with no analytical content → pass through unchanged.
  - Long, obviously self-contained queries with no prior history → unchanged.

Everything else goes to the LLM which sees the full conversation thread.
Failure of any kind → original query returned unchanged.
"""
from __future__ import annotations

import json
from typing import Dict, List

from core.models import ConversationMemory, RewriteResult
from settings import get_settings
from utils.llm_client import get_llm_client
from utils.logging import get_logger

log = get_logger(__name__)


_PURE_SOCIAL: frozenset = frozenset({
    "hi", "hello", "hey", "hiya", "howdy", "yo",
    "thanks", "thank you", "thank u", "thx", "ty",
    "bye", "goodbye", "good bye", "see you", "cya",
    "good morning", "good afternoon", "good evening", "good night",
})

_SYSTEM = """\
You are an expert query interpreter for an enterprise meeting intelligence assistant.

Your job is to read a user's latest message in the context of their full
conversation history and rewrite it as a complete, self-contained analytical
question that a separate retrieval system can answer without seeing the conversation.

Output ONLY valid JSON. No markdown, no explanation.
"""

_PROMPT = """\
═══════════════════════════════════════════════════════════════════
EARLIER CONVERSATION SUMMARY (condensed notes — turns before recent window):
{earlier_summary}

FULL RECENT CONVERSATION (last {n} turns, oldest → newest):
{conversation}
═══════════════════════════════════════════════════════════════════
USER'S LATEST MESSAGE: "{raw_query}"
═══════════════════════════════════════════════════════════════════

YOUR TASK:
Decide whether the latest message needs to be rewritten to be self-contained.

WHEN TO REWRITE — rewrite if the message is any of these:

  1. A short reply to a clarifying question the assistant asked.
       e.g. assistant asked "Which topic?" → user says "the budget discussion"
       → rewrite to "What was said about the budget discussion in the meeting?"

  2. A yes/no answer that only makes sense with the prior question.
       e.g. assistant asked "Do you mean the Q3 review meeting?" → user says "yes"
       → rewrite to "Yes, I am asking about the Q3 review meeting."

  3. A vague continuation referencing prior context.
       e.g. prior topic was "project delays" → user says "who brought that up?"
       → rewrite to "Which speaker raised the topic of project delays?"

  4. A pronoun with a clear referent from the conversation.
       e.g. "what did they decide about it?" where prior context establishes
       "they" = the leadership team and "it" = the hiring freeze
       → rewrite to "What did the leadership team decide about the hiring freeze?"

  5. A follow-up question that implies the previous answer's subject.
       e.g. prior answer discussed John's objection → user says "why did he object?"
       → rewrite to "Why did John object during the meeting?"

  6. A fragment that only makes analytical sense with prior context.
       e.g. "when did that happen?" → rewrite referencing the previously
       discussed event.

WHEN NOT TO REWRITE — return unchanged if:
  - The message is a pure greeting, farewell, or thanks with no analytical ask.
  - The message is already fully self-contained and specific.
  - You cannot determine the referent with confidence (uncertain → do not guess).
  - The message is completely unrelated to the conversation history.

REWRITING RULES:
  - Use ONLY information present in the conversation history.
  - Do NOT invent speaker names, timestamps, decisions, or topics.
  - Preserve the user's exact analytical intent.
  - Keep rewrites concise and precise.

OUTPUT — return exactly one JSON object:
{{"rewritten_query": "<complete question>", "rewrite_applied": true, "reasoning": "<one sentence why>"}}
or
{{"rewritten_query": "{raw_query}", "rewrite_applied": false, "reasoning": "<one sentence why not>"}}
"""


def _format_conversation(recent_turns: List[Dict]) -> str:
    if not recent_turns:
        return "  (no prior conversation)"
    lines = []
    for i, turn in enumerate(recent_turns, start=1):
        lines.append(f"[Turn {i}]")
        lines.append(f"User     : {turn.get('question', '')}")
        lines.append(f"Assistant: {turn.get('answer', '')}")
        lines.append("")
    return "\n".join(lines).rstrip()


class QueryRewriter:
    def __init__(self) -> None:
        self._llm      = get_llm_client()
        self._settings = get_settings()

    async def rewrite(
        self,
        raw_query: str,
        memory:    ConversationMemory,
    ) -> RewriteResult:
        stripped = raw_query.strip()
        if not stripped:
            return self._unchanged(raw_query)

        recent_turns = memory.recent_for_rewrite(self._settings.rewrite_context_turns)

        # Fast path 1: pure social with no history
        if stripped.lower() in _PURE_SOCIAL and not recent_turns:
            return self._unchanged(raw_query)

        # Fast path 2: long self-contained query, no history
        if len(stripped.split()) >= 15 and not recent_turns:
            return self._unchanged(raw_query)

        return await self._llm_rewrite(raw_query, stripped, recent_turns, memory)

    async def _llm_rewrite(
        self,
        raw_query:    str,
        stripped:     str,
        recent_turns: List[Dict],
        memory:       ConversationMemory,
    ) -> RewriteResult:
        conversation    = _format_conversation(recent_turns)
        earlier_summary = memory.tier2_summary or "No earlier summary available."

        prompt = _PROMPT.format(
            earlier_summary=earlier_summary,
            n=len(recent_turns),
            conversation=conversation,
            raw_query=stripped,
        )

        raw_resp = ""
        try:
            response = await self._llm.complete(
                messages=[
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user",   "content": prompt},
                ],
                model_chain=self._settings.classifier_models,
                timeout=self._settings.rewrite_timeout,
            )
            raw_resp = response.choices[0].message.content.strip()

            if raw_resp.startswith("```"):
                raw_resp = raw_resp.split("```")[1].lstrip("json").strip()

            parsed    = json.loads(raw_resp)
            rewritten = (parsed.get("rewritten_query") or "").strip()
            applied   = bool(parsed.get("rewrite_applied", False))
            reasoning = parsed.get("reasoning", "")

            if not rewritten:
                return self._unchanged(raw_query)

            # Guard against over-expansion
            orig_wc = len(stripped.split())
            new_wc  = len(rewritten.split())
            if new_wc > max(orig_wc * 4, 60):
                log.warning("rewriter.rejected_over_expansion", orig_words=orig_wc, new_words=new_wc)
                return self._unchanged(raw_query)

            if rewritten == stripped:
                applied = False

            if applied:
                log.info("rewriter.applied", original=stripped[:80], rewritten=rewritten[:100], reasoning=reasoning)
            else:
                log.debug("rewriter.unchanged", query=stripped[:80], reasoning=reasoning)

            return RewriteResult(
                original_query=raw_query,
                rewritten_query=rewritten,
                rewrite_applied=applied and rewritten != stripped,
            )

        except json.JSONDecodeError as exc:
            log.error("rewriter.json_error", error=str(exc), raw=raw_resp[:200])
            return self._unchanged(raw_query)
        except Exception as exc:
            log.error("rewriter.failed", error=str(exc))
            return self._unchanged(raw_query)

    @staticmethod
    def _unchanged(raw_query: str) -> RewriteResult:
        return RewriteResult(
            original_query=raw_query,
            rewritten_query=raw_query,
            rewrite_applied=False,
        )