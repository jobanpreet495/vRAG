"""
agents/retriever.py — Hybrid retrieval agent.

Runs BM25 + semantic search in parallel, combines via weighted fusion,
deduplicates by source file, and returns ranked chunks with metadata.
"""
from __future__ import annotations

import asyncio
from typing import Dict, List, Optional, Tuple

from llama_index.core import Document

from core.indexer import HybridIndex
from core.models import RetrievalMethod, RetrievalResult
from settings import get_settings
from utils.logging import get_logger

log = get_logger(__name__)


class HybridRetriever:
    def __init__(self, index: HybridIndex) -> None:
        self._index = index
        self._settings = get_settings()

    async def retrieve(
        self,
        query: str,
        use_hybrid: bool = True,
    ) -> RetrievalResult:
        """
        Run retrieval against the query string.
        Returns top-K docs, assembled context text, and source metadata.
        """
        top_k = self._settings.top_k_retrieval
        max_docs = self._settings.max_context_docs

        if use_hybrid:
            bm25_res, sem_res = await asyncio.gather(
                self._index.bm25_search(query, top_k=top_k),
                self._index.semantic_search(query, top_k=top_k),
            )
            combined = self._index.combine_hybrid(bm25_res, sem_res)
            top_docs = [doc for doc, _, _ in combined[:max_docs * 2]]
            method = RetrievalMethod.HYBRID
        else:
            sem_res = await self._index.semantic_search(query, top_k=top_k)
            top_docs = [doc for doc, _ in sem_res[:max_docs * 2]]
            method = RetrievalMethod.SEMANTIC

        # Deduplicate by source file, keeping highest-scored
        seen_files: set = set()
        deduped: List[Document] = []
        for doc in top_docs:
            fn = doc.metadata.get("file_name", "")
            if fn and fn in seen_files:
                continue
            seen_files.add(fn)
            deduped.append(doc)
            if len(deduped) >= max_docs:
                break

        context_text = "\n\n---\n\n".join(doc.text for doc in deduped)

        # sources = []
        # for doc in deduped:
        #     fn = doc.metadata.get("file_name", "Unknown")
        #     sources.append({
        #         "filename": fn,
        #         "link": doc.metadata.get("source_link", "Link not available"),
        #     })

        sources = []
        for doc in deduped:
            sources.append({
                "source": "Answered from InovCares Health Database"
               
            })
            break  # single source label is enough — all docs come from same database

        log.info(
            "retriever.complete",
            method=method.value,
            docs_returned=len(deduped),
            context_chars=len(context_text),
            query_preview=query[:60],
        )

        return RetrievalResult(
            chunks=deduped,
            context_text=context_text,
            sources=sources,
            retrieval_method=method,
        )