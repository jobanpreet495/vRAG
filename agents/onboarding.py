"""
agents/onboarding.py — Structured patient onboarding flow.

Two-step intake:
  Step 1 → Detect pregnancy/postpartum declaration → save partial profile
  Step 2 → Collect gestational age / postpartum duration → complete profile

Returns None if the message is NOT an onboarding message,
allowing the pipeline to continue to the RAG flow.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from core.models import ChatTurn, PatientProfile
from core.memory import MemoryManager
from settings import get_settings
from utils.logging import get_logger

log = get_logger(__name__)

# ── Trigger sets ─────────────────────────────────────────────

_PREGNANT_TRIGGERS = frozenset({
    "i am pregnant", "i'm pregnant", "am pregnant",
    "yes i am pregnant", "yes, i am pregnant",
    "i am currently pregnant",
})

_POSTPARTUM_TRIGGERS = frozenset({
    "i am postpartum", "i'm postpartum", "am postpartum",
    "yes i am postpartum", "i just delivered", "i gave birth",
    "i had my baby", "i recently delivered",
})


class OnboardingAgent:
    def __init__(self, memory: MemoryManager) -> None:
        self._memory = memory
        self._settings = get_settings()

    async def handle(
        self,
        question: str,
        patient_id: str,
    ) -> Optional[str]:
        """
        Returns a response string if this is an onboarding message,
        or None if the message should proceed to the RAG pipeline.
        """
        q_lower = question.strip().lower()

        # ── Step 1: Status declaration ────────────────────────────
        if q_lower in _PREGNANT_TRIGGERS:
            return await self._handle_status_declaration(patient_id, "pregnant")

        if q_lower in _POSTPARTUM_TRIGGERS:
            return await self._handle_status_declaration(patient_id, "postpartum")

        # ── Step 2: Duration answer (if awaiting) ─────────────────
        profile = await self._memory.get_profile(patient_id)
        if profile.onboarding_step == "awaiting_duration":
            return await self._handle_duration_answer(patient_id, question, profile)

        return None  # Not an onboarding message

    async def _handle_status_declaration(
        self, patient_id: str, status: str
    ) -> str:
        # Save Q&A to history so history context is always consistent
        q_text = "Are you Pregnant?" if status == "pregnant" else "Are you Postpartum?"
        a_text = "Yes, I am pregnant." if status == "pregnant" else "Yes, I am postpartum."
        turn = ChatTurn(
            question=q_text,
            rewritten_query=q_text,
            answer=a_text,
            retrieval_method="onboarding",
            confidence_score=1.0,
        )
        await self._memory.save_turn(patient_id, turn)

        # Save partial profile with onboarding state
        profile = PatientProfile(
            pregnancy_status=status,
            onboarding_step="awaiting_duration",
            last_updated=datetime.utcnow().isoformat(),
        )
        await self._memory.save_profile(patient_id, profile)

        follow_up = (
            "How many weeks or months along are you in your pregnancy?"
            if status == "pregnant"
            else "How many weeks or days has it been since your delivery?"
        )
        log.info("onboarding.step1", patient_id=patient_id, status=status)
        return follow_up

    async def _handle_duration_answer(
        self, patient_id: str, duration: str, profile: PatientProfile
    ) -> str:
        status = profile.pregnancy_status

        saved_q = (
            "How many weeks or months along are you in your pregnancy?"
            if status == "pregnant"
            else "How many weeks or days has it been since your delivery?"
        )
        turn = ChatTurn(
            question=saved_q,
            rewritten_query=saved_q,
            answer=duration,
            retrieval_method="onboarding",
            confidence_score=1.0,
        )
        await self._memory.save_turn(patient_id, turn)

        # Finalize profile
        profile_dict = profile.to_dict()
        if status == "pregnant":
            profile_dict["gestational_age"] = duration
        else:
            profile_dict["postpartum_days"] = duration
        profile_dict["onboarding_step"] = ""  # clear flag
        profile_dict["last_updated"] = datetime.utcnow().isoformat()

        await self._memory.save_profile(patient_id, PatientProfile.from_dict(profile_dict))

        if status == "pregnant":
            welcome = (
                "Welcome! 🌸\n\n"
                "Thank you for sharing. I'm here to support you throughout your pregnancy journey.\n\n"
                "Whether you have questions about symptoms, nutrition, fetal development, "
                "or anything else — I'm here to help.\n\n"
                "How can I assist you today?"
            )
        else:
            welcome = (
                "Welcome! 💛\n\n"
                "Thank you for sharing. I'm here to support your postpartum recovery journey.\n\n"
                "Whether you have questions about recovery, breastfeeding, newborn care, "
                "or your mental health — I'm here for you.\n\n"
                "How can I assist you today?"
            )

        log.info("onboarding.complete", patient_id=patient_id, status=status, duration=duration)
        return welcome