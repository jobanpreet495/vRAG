"""
core/indexer.py — Hybrid index: Milvus (semantic) + BM25 (keyword).

Meeting transcript format expected per .txt file:
    start_time  end_time  transcription  speaker

Each line is tab or multi-space separated with those four columns.
The indexer parses each line into a structured segment, then chunks
by combining N consecutive segments so context windows are meaningful.

Loading strategy:
- Both indexes are persisted to disk.
- On startup: load from disk if both exist, else build from scratch.
- Incremental indexing: new source folders appended without full rebuild.
- CPU-bound steps (file I/O, BM25 tokenising) offloaded to executor.
"""
from __future__ import annotations

import asyncio
import os
import pickle
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
from llama_index.core import (
    Document,
    Settings as LISettings,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.milvus import MilvusVectorStore
from openai import OpenAI
from rank_bm25 import BM25Okapi

from settings import get_settings
from utils.logging import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Source registry
# Each entry describes one folder of transcript .txt files.
# Adding a new meeting batch = one new dict here, no other changes.
# ---------------------------------------------------------------------------
SOURCE_REGISTRY: List[Dict] = [
    {
        "folder": None,        # root of transcripts_folder
        "_source_id": "transcripts",
    },
]

_INDEXED_SOURCES_FILE = "meetingbot_indexed_sources.pkl"

# ---------------------------------------------------------------------------
# Transcript parser
#
# Supports lines in the format:
#   start_time<sep>end_time<sep>transcription<sep>speaker
#
# <sep> can be \t or 2+ spaces.  Handles quoted fields and variable spacing.
# ---------------------------------------------------------------------------
_SEP_RE = re.compile(r"\t| {2,}")


def _parse_transcript_line(line: str) -> Optional[Dict]:
    """
    Parse one transcript line into {start, end, text, speaker}.
    Returns None if the line cannot be parsed (header, blank, malformed).
    """
    line = line.strip()
    if not line:
        return None

    parts = _SEP_RE.split(line, maxsplit=3)
    if len(parts) < 4:
        return None

    start, end, text, speaker = parts[0], parts[1], parts[2], parts[3]

    # Skip header rows
    if start.lower() in ("start_time", "start", "begin"):
        return None

    return {
        "start":   start.strip(),
        "end":     end.strip(),
        "text":    text.strip(),
        "speaker": speaker.strip(),
    }


def _segments_to_document(
    segments: List[Dict],
    source_id: str,
    file_name: str,
) -> Document:
    """
    Combine a window of transcript segments into a single Document.
    Text format: '[Speaker] (start → end): transcription text'
    Metadata carries the time range of the window.
    """
    lines = [
        f"[{s['speaker']}] ({s['start']} → {s['end']}): {s['text']}"
        for s in segments
    ]
    body = "\n".join(lines)

    return Document(
        text=body,
        metadata={
            "source_id":  source_id,
            "file_name":  file_name,
            "start_time": segments[0]["start"],
            "end_time":   segments[-1]["end"],
        },
    )


def _load_transcript_file(
    filepath: str,
    source_id: str,
    window: int = 20,
    step: int = 10,
) -> List[Document]:
    """
    Load one transcript .txt file → list of overlapping windowed Documents.

    window: number of consecutive segments per Document chunk
    step:   stride between windows (overlap = window - step)
    """
    file_name = os.path.basename(filepath)
    segments: List[Dict] = []

    with open(filepath, encoding="utf-8", errors="replace") as f:
        for line in f:
            seg = _parse_transcript_line(line)
            if seg and seg["text"]:
                segments.append(seg)

    if not segments:
        log.warning("indexer.transcript.empty", file=filepath)
        return []

    docs: List[Document] = []
    for i in range(0, len(segments), step):
        window_segs = segments[i: i + window]
        if not window_segs:
            break
        docs.append(_segments_to_document(window_segs, source_id, file_name))

    log.info(
        "indexer.transcript.parsed",
        file=file_name,
        segments=len(segments),
        docs=len(docs),
    )
    return docs


# ---------------------------------------------------------------------------
# OpenAI embedding wrapper (compatible with LlamaIndex BaseEmbedding)
# ---------------------------------------------------------------------------

class OpenAIEmbeddingWrapper(BaseEmbedding):
    def __init__(self, client: OpenAI, model: str, **kwargs):
        super().__init__(**kwargs)
        self._client = client
        self._model  = model

    def _get_text_embedding(self, text: str) -> List[float]:
        response = self._client.embeddings.create(input=text, model=self._model)
        return response.data[0].embedding

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._get_text_embedding(query)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_text_embedding(query)

    async def _aget_text_embedding(self, text: str) -> List[float]:
        return self._get_text_embedding(text)


# ---------------------------------------------------------------------------
# Hybrid Index
# ---------------------------------------------------------------------------

class HybridIndex:
    """
    Manages both the Milvus semantic index and the BM25 keyword index.
    Exposes async search methods returning (Document, score) pairs.
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._executor = ThreadPoolExecutor(max_workers=4)

        self.milvus_index: Optional[VectorStoreIndex] = None
        self.bm25_index:   Optional[BM25Okapi]        = None
        self.bm25_chunks:  List[Document]             = []
        self.documents:    List[Document]             = []

        openai_client = OpenAI(api_key=self._settings.openai_api_key)

        LISettings.embed_model = OpenAIEmbeddingWrapper(
            client=openai_client,
            model=self._settings.embedding_model,
        )
        LISettings.chunk_size    = self._settings.chunk_size
        LISettings.chunk_overlap = self._settings.chunk_overlap

    @property
    def ready(self) -> bool:
        return self.milvus_index is not None and self.bm25_index is not None

    # ── Sentinel helpers ─────────────────────────────────────

    def _sentinel_path(self) -> str:
        return os.path.join(self._settings.bm25_directory, _INDEXED_SOURCES_FILE)

    def _load_indexed_sources(self) -> set:
        try:
            with open(self._sentinel_path(), "rb") as f:
                return pickle.load(f)
        except Exception:
            return set()

    def _save_indexed_sources(self, source_ids: set) -> None:
        with open(self._sentinel_path(), "wb") as f:
            pickle.dump(source_ids, f)

    # ── Startup ───────────────────────────────────────────────

    async def load_or_build(self, transcripts_folder: str) -> None:
        loop = asyncio.get_running_loop()
        os.makedirs(self._settings.bm25_directory, exist_ok=True)

        bm25_path   = os.path.join(self._settings.bm25_directory, "meetingbot_bm25.pkl")
        chunks_path = os.path.join(self._settings.bm25_directory, "meetingbot_bm25_chunks.pkl")
        milvus_exists = os.path.exists(self._settings.milvus_uri)
        bm25_exists   = os.path.exists(bm25_path) and os.path.exists(chunks_path)

        if milvus_exists and bm25_exists:
            log.info("index.loading_existing")
            bm25_ok = await loop.run_in_executor(self._executor, self._load_bm25)
            if bm25_ok:
                vector_store = MilvusVectorStore(
                    uri=self._settings.milvus_uri,
                    dim=self._settings.embedding_dim,
                    overwrite=False,
                )
                storage_ctx = StorageContext.from_defaults(vector_store=vector_store)
                self.milvus_index = await loop.run_in_executor(
                    self._executor,
                    lambda: VectorStoreIndex.from_vector_store(
                        vector_store=vector_store,
                        storage_context=storage_ctx,
                    ),
                )
                log.info("index.loaded", bm25_chunks=len(self.bm25_chunks))
                await self._append_new_sources(loop, transcripts_folder)
                return

        log.info("index.building_fresh", folder=transcripts_folder)
        await self._build_all(loop, transcripts_folder)

    async def _append_new_sources(
        self, loop: asyncio.AbstractEventLoop, transcripts_folder: str
    ) -> None:
        already_indexed = await loop.run_in_executor(
            self._executor, self._load_indexed_sources
        )
        pending = [
            src for src in SOURCE_REGISTRY
            if src["_source_id"] not in already_indexed
        ]
        if not pending:
            log.info("index.incremental.nothing_to_append")
            return

        for src in pending:
            sid    = src["_source_id"]
            folder = (
                os.path.join(transcripts_folder, src["folder"])
                if src.get("folder")
                else transcripts_folder
            )
            log.info("index.incremental.appending", source_id=sid, folder=folder)

            new_docs = await loop.run_in_executor(
                self._executor,
                lambda f=folder, s=src: self._load_documents(f, s),
            )
            if not new_docs:
                log.warning("index.incremental.no_docs_found", source_id=sid)
                already_indexed.add(sid)
                continue

            await loop.run_in_executor(
                self._executor,
                lambda docs=new_docs: self.milvus_index.insert(docs),
            )
            await loop.run_in_executor(
                self._executor,
                lambda docs=new_docs: self._append_bm25(docs),
            )
            already_indexed.add(sid)

        await loop.run_in_executor(
            self._executor,
            lambda: self._save_indexed_sources(already_indexed),
        )

    async def _build_all(
        self, loop: asyncio.AbstractEventLoop, transcripts_folder: str
    ) -> None:
        all_docs: List[Document] = []
        for src in SOURCE_REGISTRY:
            folder = (
                os.path.join(transcripts_folder, src["folder"])
                if src.get("folder")
                else transcripts_folder
            )
            docs = await loop.run_in_executor(
                self._executor,
                lambda f=folder, s=src: self._load_documents(f, s),
            )
            log.info("index.documents_loaded", source_id=src["_source_id"], count=len(docs))
            all_docs.extend(docs)

        self.documents = all_docs

        vector_store = MilvusVectorStore(
            uri=self._settings.milvus_uri,
            dim=self._settings.embedding_dim,
            overwrite=True,
        )
        storage_ctx = StorageContext.from_defaults(vector_store=vector_store)

        log.info("index.building_semantic")
        self.milvus_index = await loop.run_in_executor(
            self._executor,
            lambda: VectorStoreIndex.from_documents(
                self.documents, storage_context=storage_ctx
            ),
        )
        log.info("index.semantic_ready")

        log.info("index.building_bm25")
        await loop.run_in_executor(
            self._executor, lambda: self._build_bm25(self.documents)
        )
        log.info("index.bm25_ready", chunks=len(self.bm25_chunks))

        self._save_indexed_sources({src["_source_id"] for src in SOURCE_REGISTRY})

    # ── Document loading ──────────────────────────────────────

    def _load_documents(self, folder: str, source: Dict) -> List[Document]:
        if not os.path.isdir(folder):
            log.warning("index.load_documents.folder_missing", folder=folder)
            return []

        source_id = source.get("_source_id", "unknown")
        all_docs: List[Document] = []

        for fname in sorted(os.listdir(folder)):
            if not fname.lower().endswith(".txt"):
                continue
            fpath = os.path.join(folder, fname)
            docs  = _load_transcript_file(fpath, source_id)
            all_docs.extend(docs)

        return all_docs

    # ── BM25 helpers ──────────────────────────────────────────

    def _build_bm25(self, documents: List[Document]) -> None:
        """Build BM25 directly from pre-chunked Documents (no re-splitting)."""
        tokenized, chunks = [], []
        for i, doc in enumerate(documents):
            text = doc.text.strip()
            if not text:
                continue
            tokenized.append(text.lower().split())
            chunks.append(
                Document(text=text, metadata={**doc.metadata, "chunk_id": i})
            )

        self.bm25_index  = BM25Okapi(tokenized)
        self.bm25_chunks = chunks
        self._persist_bm25()

    def _append_bm25(self, new_documents: List[Document]) -> None:
        existing_count = len(self.bm25_chunks)
        new_chunks: List[Document] = []

        for i, doc in enumerate(new_documents):
            text = doc.text.strip()
            if not text:
                continue
            new_chunks.append(
                Document(
                    text=text,
                    metadata={**doc.metadata, "chunk_id": existing_count + i},
                )
            )

        if not new_chunks:
            return

        self.bm25_chunks.extend(new_chunks)
        all_tokenized    = [c.text.lower().split() for c in self.bm25_chunks]
        self.bm25_index  = BM25Okapi(all_tokenized)
        self._persist_bm25()

    def _persist_bm25(self) -> None:
        bm25_path   = os.path.join(self._settings.bm25_directory, "meetingbot_bm25.pkl")
        chunks_path = os.path.join(self._settings.bm25_directory, "meetingbot_bm25_chunks.pkl")
        with open(bm25_path, "wb") as f:
            pickle.dump(self.bm25_index, f)
        with open(chunks_path, "wb") as f:
            pickle.dump(self.bm25_chunks, f)

    def _load_bm25(self) -> bool:
        bm25_path   = os.path.join(self._settings.bm25_directory, "meetingbot_bm25.pkl")
        chunks_path = os.path.join(self._settings.bm25_directory, "meetingbot_bm25_chunks.pkl")
        try:
            with open(bm25_path, "rb") as f:
                self.bm25_index = pickle.load(f)
            with open(chunks_path, "rb") as f:
                self.bm25_chunks = pickle.load(f)
            return True
        except Exception as exc:
            log.error("index.bm25.load_failed", error=str(exc))
            return False

    # ── Search ────────────────────────────────────────────────

    async def bm25_search(
        self, query: str, top_k: int = 5
    ) -> List[Tuple[Document, float]]:
        if not self.bm25_index:
            return []
        loop = asyncio.get_running_loop()

        def _compute():
            tokens  = query.lower().split()
            scores  = self.bm25_index.get_scores(tokens)
            top_idx = np.argsort(scores)[::-1][:top_k]
            return [(int(i), float(scores[i])) for i in top_idx if scores[i] > 0]

        pairs = await loop.run_in_executor(self._executor, _compute)
        return [
            (self.bm25_chunks[i], score)
            for i, score in pairs
            if i < len(self.bm25_chunks)
        ]

    async def semantic_search(
        self, query: str, top_k: int = 5
    ) -> List[Tuple[Document, float]]:
        if not self.milvus_index:
            log.warning("index.semantic.not_ready")
            return []
        loop = asyncio.get_running_loop()

        def _search():
            retriever = self.milvus_index.as_retriever(similarity_top_k=top_k)
            nodes = retriever.retrieve(query)
            out = []
            for node in nodes:
                if hasattr(node, "score") and hasattr(node, "node"):
                    doc = Document(text=node.node.text, metadata=node.node.metadata)
                    out.append((doc, float(node.score)))
            return out

        try:
            return await loop.run_in_executor(self._executor, _search)
        except Exception as exc:
            log.error("index.semantic.search_failed", error=str(exc))
            return []

    def _normalize(
        self, results: List[Tuple[Document, float]]
    ) -> List[Tuple[Document, float]]:
        if not results:
            return []
        scores = [s for _, s in results]
        lo, hi = min(scores), max(scores)
        rng = hi - lo if hi != lo else 1.0
        return [(doc, (s - lo) / rng) for doc, s in results]

    def combine_hybrid(
        self,
        bm25_results:     List[Tuple[Document, float]],
        semantic_results: List[Tuple[Document, float]],
    ) -> List[Tuple[Document, float, str]]:
        """
        Reciprocal Rank Fusion + weighted score combination.
        Returns (Document, combined_score, method_label) sorted descending.
        """
        alpha     = self._settings.bm25_weight
        norm_bm25 = self._normalize(bm25_results)
        norm_sem  = self._normalize(semantic_results)

        doc_map: Dict[str, Dict] = {}

        for doc, score in norm_bm25:
            key   = doc.metadata.get("file_name", doc.text[:40]) + str(doc.metadata.get("start_time", ""))
            entry = doc_map.setdefault(key, {"document": doc, "bm25": 0.0, "semantic": 0.0})
            entry["bm25"] = max(entry["bm25"], score)

        for doc, score in norm_sem:
            key   = doc.metadata.get("file_name", doc.text[:40]) + str(doc.metadata.get("start_time", ""))
            entry = doc_map.setdefault(key, {"document": doc, "bm25": 0.0, "semantic": 0.0})
            entry["semantic"] = max(entry["semantic"], score)

        combined = []
        for data in doc_map.values():
            b, s           = data["bm25"], data["semantic"]
            combined_score = alpha * b + (1 - alpha) * s
            method = (
                "bm25-dominant"     if b > s
                else "semantic-dominant" if s > b
                else "hybrid-balanced"
            )
            combined.append((data["document"], combined_score, method))

        combined.sort(key=lambda x: x[1], reverse=True)
        return combined


# Singleton
_hybrid_index: Optional[HybridIndex] = None


def get_hybrid_index() -> HybridIndex:
    global _hybrid_index
    if _hybrid_index is None:
        _hybrid_index = HybridIndex()
    return _hybrid_index