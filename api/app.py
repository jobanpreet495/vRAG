"""
api/app.py — FastAPI application for meeting intelligence chatbot.

Endpoints:
  POST /chat              — streaming or non-streaming query
  GET  /history/{uid}     — paginated conversation history
  DELETE /history/{uid}   — clear user history
  GET  /health            — public health probe
  DELETE /admin/redis/flush — flush Redis DB (admin)
"""
from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security.api_key import APIKeyHeader, APIKeyQuery

from api.models import (
    ChatbotResponse,
    ChatMessage,
    HistoryEnvelope,
    HistoryData,
    PaginationMeta,
    QuestionRequest,
    SourceInfo,
)
from core.indexer import get_hybrid_index
from core.memory import get_memory_manager
from core.models import PipelineRequest, StreamChunk, StreamDone, StreamError, StreamMetadata
from pipeline.workflow import RAGPipeline
from settings import get_settings
from utils.logging import configure_logging, get_logger
from utils.rate_limiter import get_rate_limiter
from utils.redis_client import get_redis

configure_logging()
log = get_logger(__name__)

# ─────────────────────────────────────────────────────────────
# AUTH
# ─────────────────────────────────────────────────────────────

_API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)
_API_KEY_QUERY  = APIKeyQuery(name="api_key", auto_error=False)


async def verify_api_key(
    header_key: Optional[str] = Security(_API_KEY_HEADER),
    query_key:  Optional[str] = Security(_API_KEY_QUERY),
) -> str:
    settings = get_settings()
    key = header_key or query_key
    if not key or key not in settings.valid_api_keys:
        log.warning("auth.rejected", has_key=bool(key))
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")
    return key


# ─────────────────────────────────────────────────────────────
# GLOBAL PIPELINE INSTANCE
# ─────────────────────────────────────────────────────────────

_pipeline: Optional[RAGPipeline] = None


def get_pipeline() -> RAGPipeline:
    if _pipeline is None:
        raise RuntimeError("Pipeline not initialized.")
    return _pipeline


# ─────────────────────────────────────────────────────────────
# LIFESPAN
# ─────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline

    settings = get_settings()
    log.info("startup.begin", version="1.0.0")

    if not settings.valid_api_keys:
        log.warning("startup.no_api_keys")

    redis = get_redis()
    await redis.connect()

    index = get_hybrid_index()
    log.info("startup.loading_indexes")
    await index.load_or_build(settings.transcripts_folder)
    log.info("startup.indexes_ready", ready=index.ready)

    memory_manager = get_memory_manager()
    _pipeline = RAGPipeline(index=index, memory_manager=memory_manager)
    log.info("startup.pipeline_ready")

    yield

    log.info("shutdown.begin")
    await redis.close()
    log.info("shutdown.complete")


# ─────────────────────────────────────────────────────────────
# APP
# ─────────────────────────────────────────────────────────────

app = FastAPI(
    title="Meeting Intelligence Chatbot API",
    description=(
        "Enterprise RAG pipeline for meeting transcript analysis: "
        "hybrid BM25 + semantic search, streaming SSE, multi-turn memory, "
        "grounding validation, model fallback chain."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────
# STREAMING HELPER
# ─────────────────────────────────────────────────────────────

async def _event_generator(
    pipeline: RAGPipeline, req: PipelineRequest
) -> AsyncGenerator[str, None]:
    async for event in pipeline.run(req):
        if isinstance(event, StreamMetadata):
            payload = {
                "type": "metadata",
                "content": {
                    "sources":           event.sources,
                    "retrieval_method":  event.retrieval_method,
                    "is_fallback":       event.is_fallback,
                },
            }
        elif isinstance(event, StreamChunk):
            payload = {"type": "content", "content": event.text}
        elif isinstance(event, StreamDone):
            payload = {
                "type": "done",
                "content": {
                    "full_answer":      event.full_answer,
                    "confidence_score": event.confidence_score,
                    "is_fallback":      event.is_fallback,
                },
            }
        elif isinstance(event, StreamError):
            payload = {"type": "error", "content": event.error}
        else:
            continue

        yield f"data: {json.dumps(payload)}\n\n"

    yield "data: [DONE]\n\n"


# ─────────────────────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────────────────────

@app.get("/")
async def root(api_key: str = Depends(verify_api_key)):
    return {
        "status":   "healthy",
        "version":  "1.0.0",
        "pipeline": "Meeting Intelligence RAG (hybrid retrieval + grounding validation)",
    }


@app.post("/chat")
async def chat(
    request: QuestionRequest,
    api_key: str = Depends(verify_api_key),
):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if not request.patient_id.strip():
        raise HTTPException(status_code=400, detail="User ID cannot be empty.")

    limiter = get_rate_limiter()
    if not await limiter.is_allowed(request.patient_id):
        settings = get_settings()
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded: max {settings.rate_limit_requests} requests per {settings.rate_limit_window}s.",
        )

    pipeline = get_pipeline()
    req = PipelineRequest(
        question=request.question,
        patient_id=request.patient_id,
        use_hybrid=request.use_hybrid,
    )

    log.info(
        "api.chat_request",
        user_id=request.patient_id,
        stream=request.stream,
        question_preview=request.question[:80],
    )

    try:
        if request.stream:
            return StreamingResponse(
                _event_generator(pipeline, req),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection":    "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )
        else:
            result = {
                "answer":           "",
                "sources":          [],
                "is_fallback":      False,
                "retrieval_method": "hybrid",
                "confidence_score": None,
            }
            async for event in pipeline.run(req):
                if isinstance(event, StreamMetadata):
                    result["sources"]          = event.sources
                    result["retrieval_method"] = event.retrieval_method
                    result["is_fallback"]      = event.is_fallback
                elif isinstance(event, StreamChunk):
                    result["answer"] += event.text
                elif isinstance(event, StreamDone):
                    result["confidence_score"] = event.confidence_score

            return ChatbotResponse(
                answer=result["answer"],
                sources=[SourceInfo(**s) for s in result["sources"]],
                is_fallback=result["is_fallback"],
                retrieval_method=result["retrieval_method"],
                confidence_score=result["confidence_score"],
            )
    except Exception as exc:
        log.exception("api.chat_error", user_id=request.patient_id)
        raise HTTPException(status_code=500, detail=f"Error processing query: {exc}")


@app.get("/history/{user_id}", response_model=HistoryEnvelope)
async def get_history(
    user_id: str,
    limit:   int = 20,
    api_key: str = Depends(verify_api_key),
):
    memory = get_memory_manager()
    try:
        all_turns = await memory.get_history(user_id, limit=limit + 1)
        has_more  = len(all_turns) > limit
        page      = all_turns[:limit]

        messages: List[ChatMessage] = []
        for t in page:
            internal_method = t.retrieval_method or ""
            source_type = (
                "transcript"
                if internal_method in ("hybrid", "semantic", "bm25")
                else "general_knowledge"
            )

            clean_sources = [
                SourceInfo(source=s["source"])
                for s in t.sources
                if s.get("source")
            ]

            rewritten = t.rewritten_query or t.question
            messages.append(ChatMessage(
                message_id          = t.message_id,
                timestamp           = t.timestamp,
                role_user           = t.question,
                role_user_rewritten = rewritten,
                rewrite_applied     = t.rewrite_applied or (rewritten != t.question),
                role_assistant      = t.answer,
                sources             = clean_sources,
                source_type         = source_type,
            ))

        return HistoryEnvelope(
            status="success",
            request_id=str(uuid.uuid4()),
            data=HistoryData(
                patient_id=user_id,
                messages=messages,
                pagination=PaginationMeta(
                    total_fetched=len(messages),
                    page_size=limit,
                    has_more=has_more,
                ),
            ),
        )
    except Exception as exc:
        log.exception("api.history_error", user_id=user_id)
        raise HTTPException(status_code=500, detail=str(exc))


@app.delete("/history/{user_id}")
async def clear_history(
    user_id: str,
    api_key: str = Depends(verify_api_key),
):
    memory = get_memory_manager()
    try:
        await memory.clear_history(user_id)
        return {"message": f"Chat history cleared for user: {user_id}"}
    except Exception as exc:
        log.exception("api.clear_history_error", user_id=user_id)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/health")
async def health():
    """Public health probe — no auth required."""
    redis     = get_redis()
    redis_ok  = await redis.ping()
    try:
        index       = get_hybrid_index()
        index_ready = index.ready
    except Exception:
        index_ready = False

    return {
        "status":  "healthy",
        "version": "1.0.0",
        "redis":   "connected" if redis_ok else "unavailable (degraded mode)",
        "indexes": "ready"     if index_ready else "not ready",
    }


@app.delete("/admin/redis/flush")
async def flush_redis(api_key: str = Depends(verify_api_key)):
    redis = get_redis()
    ok    = await redis.flushdb()
    if not ok:
        raise HTTPException(status_code=503, detail="Redis not available.")
    log.warning("admin.redis_flushed")
    return {"message": "Redis database cleared successfully."}