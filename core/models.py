"""
core/models.py — All domain dataclasses and pipeline event types.

Design principle: every stage of the pipeline communicates through
typed dataclasses — no raw dicts passed between components.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


# ─────────────────────────────────────────────────────────────
# ENUMS
# ─────────────────────────────────────────────────────────────

class Intent(str, Enum):
    SOCIAL          = "social"
    OUT_OF_DOMAIN   = "out_of_domain"
    INCOMPLETE      = "incomplete"
    COMPLETE        = "complete"
    ONBOARDING      = "onboarding"
    URGENT          = "urgent"


class RetrievalMethod(str, Enum):
    HYBRID      = "hybrid"
    SEMANTIC    = "semantic"
    BM25        = "bm25"
    FALLBACK    = "openai-fallback"
    SOCIAL      = "social"
    ONBOARDING  = "onboarding"
    OOD         = "out_of_domain"
    INCOMPLETE  = "incomplete"
    URGENT      = "urgent"


class SourceType(str, Enum):
    DATABASE            = "database"
    GENERAL_KNOWLEDGE   = "general_knowledge"


# ─────────────────────────────────────────────────────────────
# PATIENT CONTEXT
# ─────────────────────────────────────────────────────────────

@dataclass
class PatientProfile:
    """
    Persistent patient facts extracted and merged across sessions.
    Only fields with confirmed evidence are populated.
    """
    pregnancy_status: str = ""          # pregnant | postpartum | trying_to_conceive
    gestational_age: str = ""           # e.g. "28 weeks"
    postpartum_days: str = ""           # e.g. "day 5"
    delivery_type: str = ""             # vaginal | c_section
    baby_age: str = ""                  # e.g. "2 months"
    feeding_method: str = ""            # breastfeeding | formula | mixed
    known_conditions: List[str] = field(default_factory=list)
    medications_mentioned: List[str] = field(default_factory=list)
    allergies: List[str] = field(default_factory=list)
    key_concerns: List[str] = field(default_factory=list)
    onboarding_step: str = ""           # "awaiting_duration" | ""
    last_updated: str = ""

    @classmethod
    def from_dict(cls, d: Dict) -> "PatientProfile":
        return cls(
            pregnancy_status      = d.get("pregnancy_status", ""),
            gestational_age       = d.get("gestational_age", ""),
            postpartum_days       = d.get("postpartum_days", ""),
            delivery_type         = d.get("delivery_type", ""),
            baby_age              = d.get("baby_age", ""),
            feeding_method        = d.get("feeding_method", ""),
            known_conditions      = d.get("known_conditions") or [],
            medications_mentioned = d.get("medications_mentioned") or [],
            allergies             = d.get("allergies") or [],
            key_concerns          = d.get("key_concerns") or [],
            onboarding_step       = d.get("onboarding_step", ""),
            last_updated          = d.get("last_updated", ""),
        )

    def to_dict(self) -> Dict:
        return {
            "pregnancy_status":      self.pregnancy_status,
            "gestational_age":       self.gestational_age,
            "postpartum_days":       self.postpartum_days,
            "delivery_type":         self.delivery_type,
            "baby_age":              self.baby_age,
            "feeding_method":        self.feeding_method,
            "known_conditions":      self.known_conditions,
            "medications_mentioned": self.medications_mentioned,
            "allergies":             self.allergies,
            "key_concerns":          self.key_concerns,
            "onboarding_step":       self.onboarding_step,
            "last_updated":          self.last_updated,
        }

    def status_line(self) -> str:
        """One-sentence summary for injection into prompts."""
        if self.pregnancy_status == "pregnant" and self.gestational_age:
            return f"Patient is pregnant ({self.gestational_age})."
        if self.pregnancy_status == "pregnant":
            return "Patient is pregnant."
        if self.pregnancy_status == "postpartum" and self.postpartum_days:
            return f"Patient is postpartum ({self.postpartum_days} since delivery)."
        if self.pregnancy_status == "postpartum":
            return "Patient is postpartum."
        if self.pregnancy_status == "trying_to_conceive":
            return "Patient is trying to conceive."
        return ""

    def known_facts_block(self) -> str:
        """Bullet-list of known facts for prompt injection."""
        lines = []
        mapping = [
            ("pregnancy_status",      self.pregnancy_status),
            ("gestational_age",       self.gestational_age),
            ("postpartum_days",       self.postpartum_days),
            ("delivery_type",         self.delivery_type),
            ("baby_age",              self.baby_age),
            ("feeding_method",        self.feeding_method),
            ("known_conditions",      ", ".join(self.known_conditions) if self.known_conditions else ""),
            ("medications_mentioned", ", ".join(self.medications_mentioned) if self.medications_mentioned else ""),
            ("allergies",             ", ".join(self.allergies) if self.allergies else ""),
        ]
        for key, val in mapping:
            if val:
                lines.append(f"  - {key}: {val}")
        return "\n".join(lines) if lines else "  (none on file)"

    def is_empty(self) -> bool:
        return not any([
            self.pregnancy_status, self.gestational_age, self.postpartum_days,
            self.delivery_type, self.baby_age, self.feeding_method,
        ])


# ─────────────────────────────────────────────────────────────
# CONVERSATION MEMORY
# ─────────────────────────────────────────────────────────────

@dataclass
class ChatTurn:
    """Single Q&A exchange stored in Redis."""
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = field(default_factory=lambda: datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S.%fZ"))
    question: str = ""              # original raw user input — NEVER modified
    rewritten_query: str = ""       # resolved/expanded version used in pipeline
    rewrite_applied: bool = False   # True when rewrite genuinely differed
    answer: str = ""
    sources: List[Dict] = field(default_factory=list)
    retrieval_method: str = ""
    is_fallback: bool = False
    confidence_score: Optional[float] = None

    @classmethod
    def from_dict(cls, d: Dict) -> "ChatTurn":
        return cls(
            message_id       = d.get("message_id", str(uuid.uuid4())),
            timestamp        = d.get("timestamp", ""),
            question         = d.get("question", ""),
            rewritten_query  = d.get("rewritten_query", d.get("question", "")),
            rewrite_applied  = d.get("rewrite_applied", False),
            answer           = d.get("answer", ""),
            sources          = d.get("sources", []),
            retrieval_method = d.get("retrieval_method", ""),
            is_fallback      = d.get("is_fallback", False),
            confidence_score = d.get("confidence_score"),
        )

    def to_dict(self) -> Dict:
        return {
            "message_id":       self.message_id,
            "timestamp":        self.timestamp,
            "question":         self.question,
            "rewritten_query":  self.rewritten_query,
            "rewrite_applied":  self.rewrite_applied,
            "answer":           self.answer,
            "sources":          self.sources,
            "retrieval_method": self.retrieval_method,
            "is_fallback":      self.is_fallback,
            "confidence_score": self.confidence_score,
        }


@dataclass
class ConversationMemory:
    """
    3-tier memory assembled from Redis for a single request.
    Tier 1 — recent verbatim turns (last N)
    Tier 2 — compressed clinical summary (older turns)
    Tier 3 — persistent patient profile
    """
    tier1_recent: List[ChatTurn] = field(default_factory=list)
    tier2_summary: str = ""
    tier3_profile: PatientProfile = field(default_factory=PatientProfile)

    def clinical_turns(self) -> List[ChatTurn]:
        """Filter out onboarding turns for classifier context."""
        return [
            t for t in self.tier1_recent
            if t.retrieval_method not in ("onboarding",)
        ]

    def recent_for_rewrite(self, n: int = 5) -> List[Dict]:
        """Last N clinical turns formatted for the rewriter."""
        clinical = self.clinical_turns()
        result = []
        for t in clinical[-n:]:
            result.append({
                "question": t.rewritten_query or t.question,
                "answer":   t.answer,
            })
        return result

    def format_for_classifier(self, include_older_summary: bool = True) -> str:
        """Full history block formatted for the classifier prompt."""
        sections = []

        if include_older_summary and self.tier2_summary:
            sections.append(
                "EARLIER CONVERSATION SUMMARY (detailed clinical notes):\n"
                + self.tier2_summary
            )

        clinical = self.clinical_turns()
        if clinical:
            lines = []
            for i, t in enumerate(clinical, 1):
                original  = t.question
                rewritten = t.rewritten_query or t.question
                if rewritten and rewritten != original:
                    patient_part = (
                        f"  Patient (original) : {original}\n"
                        f"  Patient (resolved) : {rewritten}"
                    )
                else:
                    patient_part = f"  Patient  : {original}"
                lines.append(
                    f"[Turn {i}]\n{patient_part}\n  Assistant: {t.answer[:500]}"
                )
            sections.append(
                "RECENT CONVERSATION (oldest → newest):\n" + "\n\n".join(lines)
            )

        return "\n\n".join(sections) if sections else "(none)"

    def format_for_generation(self) -> str:
        """Context block injected into the generation prompt."""
        parts = []

        profile = self.tier3_profile
        profile_lines = []
        for fld, label in [
            ("pregnancy_status",    "Status"),
            ("gestational_age",     "Gestational age"),
            ("postpartum_days",     "Postpartum"),
            ("delivery_type",       "Delivery"),
            ("baby_age",            "Baby age"),
            ("feeding_method",      "Feeding"),
            ("known_conditions",    "Conditions"),
            ("medications_mentioned","Medications"),
            ("key_concerns",        "Prior concerns"),
        ]:
            val = getattr(profile, fld, None)
            if val:
                display = ", ".join(val) if isinstance(val, list) else val
                profile_lines.append(f"  - {label}: {display}")

        if profile_lines:
            parts.append(
                "Patient Profile (do NOT re-ask any of these):\n" + "\n".join(profile_lines)
            )

        if self.tier2_summary:
            parts.append(f"Earlier conversation (clinical summary):\n{self.tier2_summary}")

        if self.tier1_recent:
            lines = []
            for t in self.tier1_recent:
                effective = t.rewritten_query or t.question
                lines.append(f"Patient  : {effective}\nAssistant: {t.answer[:500]}")
            parts.append("Recent conversation (last turns):\n" + "\n\n".join(lines))

        if not parts:
            return ""
        return "\n\n--- Patient Context ---\n" + "\n\n".join(parts) + "\n--- End Context ---"


# ─────────────────────────────────────────────────────────────
# PIPELINE EVENTS (LlamaIndex Workflow events)
# ─────────────────────────────────────────────────────────────

@dataclass
class PipelineRequest:
    """Input to the pipeline workflow."""
    question: str
    patient_id: str
    use_hybrid: bool = True


@dataclass
class RewriteResult:
    original_query: str
    rewritten_query: str
    rewrite_applied: bool


@dataclass
class ClassifyResult:
    intent: Intent
    rewrite: RewriteResult
    enriched_query: str = ""
    clarifying_question: str = ""
    refusal_response: str = ""
    social_response: str = ""
    is_urgent: bool = False
    router: str = "llm"            # "llm" | "fallback:error"


@dataclass
class RetrievalResult:
    chunks: List[Any]              # List[Document]
    context_text: str
    sources: List[Dict]
    retrieval_method: RetrievalMethod


@dataclass
class GenerationResult:
    answer: str
    is_fallback: bool
    retrieval_method: RetrievalMethod
    sources: List[Dict]
    confidence_score: float = 0.0


# ─────────────────────────────────────────────────────────────
# STREAMING EVENTS (yielded to the FastAPI endpoint)
# ─────────────────────────────────────────────────────────────

@dataclass
class StreamMetadata:
    sources: List[Dict]
    retrieval_method: str
    is_fallback: bool


@dataclass
class StreamChunk:
    text: str



@dataclass
class StreamDone:
    full_answer: str
    confidence_score: float
    is_fallback: bool
    patient_action: str = "none"   # "none" | "book_appointment" | "book_ride"


@dataclass
class StreamError:
    error: str