"""
settings.py — Centralised, validated configuration via pydantic-settings.
All env vars live here; nothing else imports os.getenv directly.
"""
from __future__ import annotations

from functools import lru_cache
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── OpenAI ────────────────────────────────────────────────
    openai_api_key: str = Field(..., alias="OPENAI_API_KEY")

    # Model chains — comma-separated, tried left to right
    # Classification / rewrite chain  →  cheap + fast
    classifier_model_chain: str = Field(
        "gpt-4o-mini", alias="CLASSIFIER_MODEL_CHAIN"
    )
    # Generation chain  →  capable + accurate
    generation_model_chain: str = Field(
        "gpt-4o-mini", alias="GENERATION_MODEL_CHAIN"
    )
    # Embedding model
    embedding_model: str = Field(
        "text-embedding-3-small", alias="EMBEDDING_MODEL"
    )

    # ── Milvus ────────────────────────────────────────────────
    milvus_uri: str = Field("./milvus_meetings.db", alias="MILVUS_URI")
    milvus_collection: str = Field("meetings_v1", alias="MILVUS_COLLECTION")
    embedding_dim: int = Field(1536, alias="EMBEDDING_DIM")

    # ── Redis ─────────────────────────────────────────────────
    redis_host: str = Field("localhost", alias="REDIS_HOST")
    redis_port: int = Field(6379, alias="REDIS_PORT")
    redis_db: int = Field(0, alias="REDIS_DB")
    redis_password: Optional[str] = Field(None, alias="REDIS_PASSWORD")
    redis_ttl_chat: int = Field(90 * 24 * 3600, alias="REDIS_TTL_CHAT")
    redis_ttl_profile: int = Field(180 * 24 * 3600, alias="REDIS_TTL_PROFILE")
    redis_ttl_compressed: int = Field(6 * 3600, alias="REDIS_TTL_COMPRESSED")

    # ── Auth ──────────────────────────────────────────────────
    api_keys: str = Field("", alias="API_KEYS")  # comma-separated

    # ── Rate Limiting ─────────────────────────────────────────
    rate_limit_requests: int = Field(20, alias="RATE_LIMIT_REQUESTS")
    rate_limit_window: int = Field(60, alias="RATE_LIMIT_WINDOW")

    # ── RAG Tuning ────────────────────────────────────────────
    chunk_size: int = Field(1024, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(200, alias="CHUNK_OVERLAP")
    top_k_retrieval: int = Field(5, alias="TOP_K_RETRIEVAL")
    bm25_weight: float = Field(0.3, alias="BM25_WEIGHT")
    similarity_threshold: float = Field(0.35, alias="SIMILARITY_THRESHOLD")
    max_context_docs: int = Field(3, alias="MAX_CONTEXT_DOCS")

    # ── Pipeline ──────────────────────────────────────────────
    transcripts_folder: str = Field("data", alias="TRANSCRIPTS_FOLDER")
    bm25_directory: str = Field("./bm25_indexes", alias="BM25_DIRECTORY")
    log_file: str = Field("meetingbot.log", alias="LOG_FILE")
    port: int = Field(8001, alias="PORT")

    # ── Agent timeouts (seconds) ──────────────────────────────
    agent_timeout: float = Field(60.0, alias="AGENT_TIMEOUT")
    rewrite_timeout: float = Field(20.0, alias="REWRITE_TIMEOUT")
    classify_timeout: float = Field(20.0, alias="CLASSIFY_TIMEOUT")
    generate_timeout: float = Field(90.0, alias="GENERATE_TIMEOUT")
    validate_timeout: float = Field(20.0, alias="VALIDATE_TIMEOUT")

    # ── Conversation memory ───────────────────────────────────
    recent_turns_verbatim: int = Field(20, alias="RECENT_TURNS_VERBATIM")
    rewrite_context_turns: int = Field(15, alias="REWRITE_CONTEXT_TURNS")
    history_fetch_limit: int = Field(25, alias="HISTORY_FETCH_LIMIT")

    @field_validator("api_keys")
    @classmethod
    def parse_api_keys(cls, v: str) -> str:
        return v

    @property
    def valid_api_keys(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}

    @property
    def classifier_models(self) -> List[str]:
        return [m.strip() for m in self.classifier_model_chain.split(",") if m.strip()]

    @property
    def generation_models(self) -> List[str]:
        return [m.strip() for m in self.generation_model_chain.split(",") if m.strip()]

    model_config = {"env_file": ".env", "populate_by_name": True}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()