"""
pipeline/workflow.py — Event-driven RAG pipeline orchestrator for meeting intelligence.

Flow:
  ┌─────────────────────────────────────────────────────────┐
  │  INPUT: PipelineRequest                                 │
  │    ↓                                                    │
  │  Step 1: Load 3-tier ConversationMemory                 │
  │    ↓                                                    │
  │  Step 2: QueryRewriter                                  │
  │    ↓                                                    │
  │  Step 3: IntentClassifier                               │
  │    ↓                                                    │
  │  Step 4: Intent router                                  │
  │    social / out_of_domain / incomplete                  │
  │      → stream direct response + persist                 │
  │    complete                                             │
  │      → Step 5: HybridRetriever                         │
  │          if no context → fallback path                  │
  │        → Step 6: AnswerGenerator.generate (non-stream) │
  │          if generation fails → fallback path            │
  │        → Step 7: AnswerValidator                        │
  │          if ungrounded → fallback path                  │
  │        → Step 8: Stream validated answer               │
  │    ↓                                                    │
  │  Step 9: Persist turn + background session update      │
  └─────────────────────────────────────────────────────────┘

Design decisions:
  - generate() is called NON-streaming so the validator can inspect the
    full answer BEFORE sending a single word to the client. This prevents
    clients from receiving half a hallucinated or fabricated answer.
  - Fallback streaming uses the LLM stream() directly (general reasoning,
    no context claim → no validation needed).
  - All persist operations are non-blocking (save_turn awaited;
    session update fires as a background task).
  - Any unhandled exception yields StreamError instead of crashing the SSE.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import AsyncGenerator, Dict, List, Optional, Union

from agents.classifier import IntentClassifier
from agents.generator import AnswerGenerator
from agents.retriever import HybridRetriever
from agents.rewriter import QueryRewriter
from agents.validator import AnswerValidator
from core.indexer import HybridIndex
from core.memory import MemoryManager
from core.models import (
    ChatTurn,
    ClassifyResult,
    ConversationMemory,
    Intent,
    PipelineRequest,
    RetrievalMethod,
    RetrievalResult,
    RewriteResult,
    StreamChunk,
    StreamDone,
    StreamError,
    StreamMetadata,
)
from settings import get_settings
from utils.logging import get_logger

log = get_logger(__name__)

StreamEvent = Union[StreamMetadata, StreamChunk, StreamDone, StreamError]


# ─────────────────────────────────────────────────────────────
# PIPELINE CONTEXT
# ─────────────────────────────────────────────────────────────

@dataclass
class PipelineContext:
    request:  PipelineRequest
    memory:   ConversationMemory = field(default_factory=ConversationMemory)

    rewrite:   Optional[RewriteResult]   = None
    classify:  Optional[ClassifyResult]  = None
    retrieval: Optional[RetrievalResult] = None

    is_first_turn: bool = False


# ─────────────────────────────────────────────────────────────
# PIPELINE
# ─────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    Orchestrates the full RAG pipeline for a single user request.

    Usage:
        async for event in pipeline.run(request):
            # StreamMetadata | StreamChunk | StreamDone | StreamError
    """

    def __init__(
        self,
        index:          HybridIndex,
        memory_manager: MemoryManager,
    ) -> None:
        self._settings  = get_settings()
        self._memory    = memory_manager
        self._rewriter   = QueryRewriter()
        self._classifier = IntentClassifier()
        self._retriever  = HybridRetriever(index=index)
        self._generator  = AnswerGenerator()
        self._validator  = AnswerValidator()

    # ── Entry point ───────────────────────────────────────────

    async def run(
        self, request: PipelineRequest
    ) -> AsyncGenerator[StreamEvent, None]:
        ctx = PipelineContext(request=request)
        try:
            async for event in self._execute(ctx):
                yield event
        except Exception as exc:
            log.exception(
                "pipeline.unhandled_error",
                user_id=request.patient_id,
                question_preview=request.question[:80],
            )
            yield StreamError(error=str(exc))

    # ── Main execution chain ──────────────────────────────────

    async def _execute(
        self, ctx: PipelineContext
    ) -> AsyncGenerator[StreamEvent, None]:

        # ── Step 1: Load memory ─────────────────────────────────
        ctx.memory = await self._memory.get_conversation_memory(
            ctx.request.patient_id
        )
        log.debug(
            "pipeline.memory_loaded",
            user_id=ctx.request.patient_id,
            recent_turns=len(ctx.memory.tier1_recent),
            has_summary=bool(ctx.memory.tier2_summary),
        )

        # ── Step 2: Query rewriting ─────────────────────────────
        ctx.rewrite = await self._rewriter.rewrite(
            raw_query=ctx.request.question,
            memory=ctx.memory,
        )
        log.debug(
            "pipeline.rewrite_done",
            applied=ctx.rewrite.rewrite_applied,
            rewritten_preview=ctx.rewrite.rewritten_query[:80],
        )

        # ── Step 3: Intent classification ──────────────────────
        ctx.classify = await self._classifier.classify(
            rewrite=ctx.rewrite,
            memory=ctx.memory,
        )
        intent = ctx.classify.intent
        log.info(
            "pipeline.classify_done",
            user_id=ctx.request.patient_id,
            intent=intent.value,
            router=ctx.classify.router,
        )

        # ── Step 4: Route by intent ─────────────────────────────

        if intent == Intent.SOCIAL:
            text = (
                ctx.classify.social_response
                or "Hello! Ask me anything about your meeting transcripts. 😊"
            )
            async for event in self._stream_direct(text, "social", [], ctx, save=True):
                yield event
            return

        if intent == Intent.OUT_OF_DOMAIN:
            text = (
                ctx.classify.refusal_response
                or "I'm specialised in meeting transcript analysis. Please ask me about your meetings."
            )
            async for event in self._stream_direct(text, "out_of_domain", [], ctx, save=False):
                yield event
            return

        if intent == Intent.INCOMPLETE:
            text = (
                ctx.classify.clarifying_question
                or "Could you provide a bit more detail so I can give you a precise answer?"
            )
            async for event in self._stream_direct(text, "incomplete", [], ctx, save=True):
                yield event
            return

        # intent == COMPLETE → full RAG path
        async for event in self._rag_path(ctx):
            yield event

    # ── RAG path ──────────────────────────────────────────────

    async def _rag_path(
        self, ctx: PipelineContext
    ) -> AsyncGenerator[StreamEvent, None]:

        enriched_query = (
            ctx.classify.enriched_query
            or ctx.rewrite.rewritten_query
            or ctx.request.question
        )

        ctx.is_first_turn = len(ctx.memory.clinical_turns()) == 0

        # ── Step 5: Retrieval ───────────────────────────────────
        ctx.retrieval = await self._retriever.retrieve(
            query=enriched_query,
            use_hybrid=ctx.request.use_hybrid,
        )

        if not ctx.retrieval.context_text.strip():
            log.info("pipeline.no_context_retrieved", user_id=ctx.request.patient_id)
            async for event in self._fallback_path(ctx, enriched_query):
                yield event
            return

        # ── Step 6: Generate (non-streaming) ───────────────────
        try:
            answer = await self._generator.generate(
                query=enriched_query,
                context=ctx.retrieval.context_text,
                memory=ctx.memory,
                is_first_clinical_turn=ctx.is_first_turn,
            )
        except Exception as exc:
            log.error("pipeline.generation_error", error=str(exc))
            async for event in self._fallback_path(ctx, enriched_query):
                yield event
            return

        # ── Step 7: Validate grounding ──────────────────────────
        is_grounded, confidence = await self._validator.validate(
            answer=answer,
            query=enriched_query,
            context=ctx.retrieval.context_text,
        )

        if not is_grounded:
            log.info(
                "pipeline.validation_failed",
                user_id=ctx.request.patient_id,
                confidence=confidence,
            )
            async for event in self._fallback_path(ctx, enriched_query):
                yield event
            return

        # ── Step 8: Stream validated answer ─────────────────────
        log.info(
            "pipeline.streaming_validated_answer",
            user_id=ctx.request.patient_id,
            method=ctx.retrieval.retrieval_method.value,
            confidence=confidence,
            answer_chars=len(answer),
        )

        yield StreamMetadata(
            sources=ctx.retrieval.sources,
            retrieval_method=ctx.retrieval.retrieval_method.value,
            is_fallback=False,
        )

        async for chunk in self._generator.stream_answer(answer):
            yield StreamChunk(text=chunk)

        yield StreamDone(
            full_answer=answer,
            confidence_score=confidence,
            is_fallback=False,
        )

        # ── Step 9: Persist ─────────────────────────────────────
        await self._persist(
            ctx=ctx,
            answer=answer,
            sources=ctx.retrieval.sources,
            retrieval_method=ctx.retrieval.retrieval_method.value,
            is_fallback=False,
            confidence=confidence,
        )

    # ── Fallback path ─────────────────────────────────────────

    async def _fallback_path(
        self, ctx: PipelineContext, query: str
    ) -> AsyncGenerator[StreamEvent, None]:
        fallback_sources: List[Dict] = [
            {"source": "General reasoning (transcript context unavailable for this query)"}
        ]

        yield StreamMetadata(
            sources=fallback_sources,
            retrieval_method=RetrievalMethod.FALLBACK.value,
            is_fallback=True,
        )

        full_answer = ""
        try:
            async for chunk in self._generator.fallback_stream(
                query=query,
                memory=ctx.memory,
                is_first_clinical_turn=ctx.is_first_turn,
            ):
                full_answer += chunk
                yield StreamChunk(text=chunk)
        except Exception as exc:
            log.error("pipeline.fallback_stream_error", error=str(exc))
            yield StreamError(error=str(exc))
            return

        yield StreamDone(
            full_answer=full_answer,
            confidence_score=0.7,
            is_fallback=True,
        )

        await self._persist(
            ctx=ctx,
            answer=full_answer,
            sources=fallback_sources,
            retrieval_method=RetrievalMethod.FALLBACK.value,
            is_fallback=True,
            confidence=0.7,
        )

    # ── Direct streaming (social / ood / incomplete) ──────────

    async def _stream_direct(
        self,
        text:        str,
        method:      str,
        sources:     List[Dict],
        ctx:         PipelineContext,
        save:        bool,
        word_delay:  float = 0.025,
    ) -> AsyncGenerator[StreamEvent, None]:
        yield StreamMetadata(sources=sources, retrieval_method=method, is_fallback=False)

        words = text.split(" ")
        for i, word in enumerate(words):
            chunk = word if i == len(words) - 1 else word + " "
            yield StreamChunk(text=chunk)
            await asyncio.sleep(word_delay)

        yield StreamDone(full_answer=text, confidence_score=1.0, is_fallback=False)

        if save:
            await self._persist(
                ctx=ctx,
                answer=text,
                sources=sources,
                retrieval_method=method,
                is_fallback=False,
                confidence=1.0,
            )

    # ── Persistence ───────────────────────────────────────────

    async def _persist(
        self,
        ctx:              PipelineContext,
        answer:           str,
        sources:          List[Dict],
        retrieval_method: str,
        is_fallback:      bool,
        confidence:       float,
    ) -> None:
        original_query = ctx.request.question

        if ctx.rewrite is None:
            rewritten_query = original_query
            rewrite_applied = False
        else:
            rewritten_query = ctx.rewrite.rewritten_query or original_query
            rewrite_applied = ctx.rewrite.rewrite_applied

        turn = ChatTurn(
            question=original_query,
            rewritten_query=rewritten_query,
            rewrite_applied=rewrite_applied,
            answer=answer,
            sources=sources,
            retrieval_method=retrieval_method,
            is_fallback=is_fallback,
            confidence_score=confidence,
        )

        await self._memory.save_turn(ctx.request.patient_id, turn)

        # Background session update — non-blocking
        asyncio.create_task(
            self._memory.update_profile_from_exchange(
                patient_id=ctx.request.patient_id,
                question=rewritten_query,
                answer=answer,
            )
        )

        log.debug(
            "pipeline.turn_persisted",
            user_id=ctx.request.patient_id,
            message_id=turn.message_id,
            method=retrieval_method,
            is_fallback=is_fallback,
        )