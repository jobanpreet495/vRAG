"""
agents/validator.py — Answer grounding validator for meeting intelligence.

Detects:
1. Self-contradiction: "transcript doesn't cover X" + answer about X.
2. Pure disclaimers with no substantive analytical content.
3. Fabricated speaker attributions or decisions not in retrieved context.
4. Answers that contradict facts present in the retrieved context.

Returns (is_grounded: bool, confidence: float).
Failure defaults to (False, 0.3) → triggers fallback path.

Two-stage approach:
  Stage 1: Fast heuristic checks (no LLM, <1ms).
  Stage 2: LLM grounding evaluation (only if heuristics pass).
"""
from __future__ import annotations

import re
from typing import Tuple

from settings import get_settings
from utils.llm_client import get_llm_client
from utils.logging import get_logger

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────
# HEURISTIC PATTERNS (Stage 1)
# ─────────────────────────────────────────────────────────────

_DISCLAIMER_RE = re.compile(
    r"("
    r"not available in (?:the )?(?:transcript|context|database)|"
    r"transcript does not (?:cover|contain|mention|include)|"
    r"does not specifically (?:cover|mention)|"
    r"no specific(?:ally)? (?:mentioned|covered|available)|"
    r"cannot find (?:this|that|specific) information|"
    r"information is not available"
    r")",
    re.IGNORECASE,
)

_FILLER_ONLY_RE = re.compile(
    r"^[^.!?]*(?:consult|check|refer to|review|refer back to)"
    r"[^.!?]*(?:original|recording|notes|meeting minutes)[^.!?]*[.!?]?\s*$",
    re.IGNORECASE,
)


# ─────────────────────────────────────────────────────────────
# VALIDATOR PROMPT (Stage 2)
# ─────────────────────────────────────────────────────────────

_SYSTEM = (
    "You are an answer-grounding evaluator for a meeting intelligence assistant. "
    "Output ONLY two lines: line 1 = GROUNDING: <GROUNDED|UNGROUNDED>  "
    "line 2 = CONFIDENCE: <0.00-1.00>"
)

_TEMPLATE = """\
USER QUESTION:
{query}

RETRIEVED MEETING TRANSCRIPT CONTEXT:
{context}

GENERATED ANSWER:
{answer}

─────────────────────────────────────────────
YOUR TASK:
Determine if the generated answer is genuinely derived from the
retrieved transcript context — or if it is fabricated or based on
general reasoning the model would produce regardless of context.

─────────────────────────────────────────────
THE CORE TEST — ask yourself this question first:
"If the retrieved context was completely removed, would this answer
be largely the same?"

→ If YES  → UNGROUNDED. The answer is not using the transcript.
→ If NO   → continue to the checks below.

─────────────────────────────────────────────
MARK UNGROUNDED if ANY of these are true:

1. CONTEXT REMOVAL TEST fails (see above).

2. FABRICATION — the answer attributes statements, decisions, or action
   items to specific speakers that do NOT appear in the retrieved context.
   Every speaker attribution and decision must trace to the context text.

3. CONTRADICTION — the answer states something that directly contradicts
   what is said in the retrieved context.

4. SELF-CONTRADICTION — the answer says "the transcript does not cover this"
   but then provides a detailed answer anyway.

5. TANGENTIAL CONTEXT — the retrieved context covers an unrelated meeting
   segment and the answer ignores this mismatch to answer from general knowledge.

─────────────────────────────────────────────
MARK GROUNDED only when ALL of these are true:

1. The core answer is directly supported by specific content in the context.
2. Every speaker attribution or factual claim traces to the context text.
3. The answer would be meaningfully different or incomplete without the context.

─────────────────────────────────────────────
IMPORTANT:
- Be strict. When in doubt → UNGROUNDED.
- A well-intentioned general answer is still UNGROUNDED if it does not
  derive from the retrieved context.

OUTPUT — exactly two lines, no other text:
GROUNDING: <GROUNDED or UNGROUNDED>
CONFIDENCE: <0.00 to 1.00>
"""


# ─────────────────────────────────────────────────────────────
# ANSWER VALIDATOR
# ─────────────────────────────────────────────────────────────

class AnswerValidator:
    def __init__(self) -> None:
        self._llm      = get_llm_client()
        self._settings = get_settings()

    async def validate(
        self,
        answer:  str,
        query:   str,
        context: str,
    ) -> Tuple[bool, float]:
        """
        Returns (is_grounded, confidence_score).
        is_grounded=False triggers the fallback generation path.
        """
        # Fast fail 1: entire answer is a "check the recording" dodge
        if _FILLER_ONLY_RE.match(answer.strip()):
            log.info("validator.fail.filler_only")
            return False, 0.1

        # Fast fail 2: disclaimer phrase present
        if _DISCLAIMER_RE.search(answer):
            log.info("validator.fail.disclaimer_found")
            return False, 0.15

        # Fast fail 3: context too thin to have grounded anything
        if len(context.strip()) < 50:
            log.info("validator.fail.context_too_short")
            return False, 0.2

        return await self._llm_validate(answer, query, context)

    async def _llm_validate(
        self,
        answer:  str,
        query:   str,
        context: str,
    ) -> Tuple[bool, float]:
        prompt = _TEMPLATE.format(query=query, context=context, answer=answer)

        try:
            response = await self._llm.complete(
                messages=[
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user",   "content": prompt},
                ],
                model_chain=self._settings.classifier_models,
                timeout=self._settings.validate_timeout,
            )
            raw        = response.choices[0].message.content.strip().upper()
            lines      = raw.split("\n")
            is_grounded = False
            confidence  = 0.5

            for line in lines:
                if "GROUNDING:" in line:
                    is_grounded = "GROUNDED" in line and "UNGROUNDED" not in line
                if "CONFIDENCE:" in line:
                    try:
                        val = float(line.split(":", 1)[1].strip())
                        confidence = max(0.0, min(1.0, val))
                    except (ValueError, IndexError):
                        pass

            if is_grounded and confidence < 0.55:
                log.info("validator.fail.low_confidence", confidence=confidence)
                return False, confidence

            log.info(
                "validator.result",
                grounded=is_grounded,
                confidence=confidence,
                query_preview=query[:60],
            )
            return is_grounded, confidence

        except Exception as exc:
            log.error("validator.llm_failed", error=str(exc))
            return False, 0.3