# """
# api/models.py — Pydantic v2 request/response schemas for all FastAPI endpoints.
# """
# from __future__ import annotations

# from typing import List, Optional

# from pydantic import BaseModel, Field


# # ─────────────────────────────────────────────────────────────
# # REQUEST MODELS
# # ─────────────────────────────────────────────────────────────

# class QuestionRequest(BaseModel):
#     question:   str  = Field(..., min_length=1, max_length=4000)
#     patient_id: str  = Field(..., min_length=1, max_length=128)
#     stream:     bool = Field(True)
#     use_hybrid: bool = Field(True)

#     model_config = {"json_schema_extra": {
#         "example": {
#             "question":   "I have lower back pain, is that normal at 28 weeks?",
#             "patient_id": "patient-001",
#             "stream":     True,
#             "use_hybrid": True,
#         }
#     }}


# # ─────────────────────────────────────────────────────────────
# # RESPONSE MODELS
# # ─────────────────────────────────────────────────────────────

# class SourceInfo(BaseModel):
#     source: str


# class ChatbotResponse(BaseModel):
#     answer:           str
#     sources:          List[SourceInfo]
#     is_fallback:      bool          = False
#     retrieval_method: str           = "hybrid"
#     confidence_score: Optional[float] = None
#     patient_action:   str           = "none"    # "none" | "book_appointment" | "book_ride"


# # ─────────────────────────────────────────────────────────────
# # HISTORY MODELS
# # ─────────────────────────────────────────────────────────────

# class ChatMessage(BaseModel):
#     message_id:          str
#     timestamp:           str
#     role_user:           str              # original raw query
#     role_user_rewritten: str              # resolved query used by pipeline
#     rewrite_applied:     bool             # True only when genuinely different
#     role_assistant:      str
#     sources:             List[SourceInfo]
#     source_type:         str              # "database" | "general_knowledge"


# class PaginationMeta(BaseModel):
#     total_fetched: int
#     page_size:     int
#     has_more:      bool


# class HistoryData(BaseModel):
#     patient_id:  str
#     messages:    List[ChatMessage]
#     pagination:  PaginationMeta


# class HistoryEnvelope(BaseModel):
#     status:     str
#     request_id: str
#     data:       HistoryData














"""
api/models.py — Pydantic v2 request/response schemas.
"""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────
# INDEX
# ─────────────────────────────────────────────────────────────

class IndexRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    transcript: str = Field(..., min_length=1,
                            description="Raw transcript: start_time  end_time  transcription  speaker")

    model_config = {"json_schema_extra": {"example": {
        "session_id": "q3-review-2024",
        "transcript": "00:00  00:05  Welcome everyone  Alice\n00:06  00:12  Thanks Alice  Bob",
    }}}


class IndexResponse(BaseModel):
    session_id: str
    status:     str   # "indexed"
    chunks:     int   # number of windowed documents created


# ─────────────────────────────────────────────────────────────
# DELETE SESSION
# ─────────────────────────────────────────────────────────────

class DeleteSessionResponse(BaseModel):
    session_id:      str
    status:          str   # "deleted" | "not_found"
    vectors_deleted: int


# ─────────────────────────────────────────────────────────────
# CHAT
# ─────────────────────────────────────────────────────────────

class QuestionRequest(BaseModel):
    question:         str  = Field(..., min_length=1, max_length=4000)
    person_unique_id: str  = Field(..., min_length=1, max_length=128,
                                   description="User identifier for conversation memory (Redis key).")
    session_id:       str  = Field(..., min_length=1, max_length=128,
                                   description="Meeting session to query.")
    stream:           bool = Field(True)
    use_hybrid:       bool = Field(True)

    model_config = {"json_schema_extra": {"example": {
        "question":         "What decisions were made about the budget?",
        "person_unique_id": "user-42",
        "session_id":       "q3-review-2024",
        "stream":           True,
        "use_hybrid":       True,
    }}}


# ─────────────────────────────────────────────────────────────
# RESPONSE
# ─────────────────────────────────────────────────────────────

class SourceInfo(BaseModel):
    source: str


class ChatbotResponse(BaseModel):
    answer:           str
    sources:          List[SourceInfo]
    retrieval_method: str            = "hybrid"
    confidence_score: Optional[float] = None


# ─────────────────────────────────────────────────────────────
# HISTORY
# ─────────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    message_id:          str
    timestamp:           str
    role_user:           str
    role_user_rewritten: str
    rewrite_applied:     bool
    role_assistant:      str
    sources:             List[SourceInfo]
    retrieval_method:    str


class PaginationMeta(BaseModel):
    total_fetched: int
    page_size:     int
    has_more:      bool


class HistoryData(BaseModel):
    person_unique_id: str
    session_id:       str
    messages:         List[ChatMessage]
    pagination:       PaginationMeta


class HistoryEnvelope(BaseModel):
    status:     str
    request_id: str
    data:       HistoryData