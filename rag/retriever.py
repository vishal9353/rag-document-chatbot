"""Stages 6-8 - the retrieval pipeline.

    query
      |-- embed -> semantic search (Chroma)  -----\
      |-- BM25 keyword search  -------------------+--> RRF fusion (hybrid)
                                                  |
        fetch stored embeddings of candidates     v
        cosine similarity to query -> threshold filter -> MMR diversity -> top-k
                                  (or cross-encoder rerank, if enabled)

The similarity threshold is applied to EVERY candidate (even ones found only by BM25)
using the query/chunk cosine similarity, so weakly related chunks never reach the LLM.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from config.settings import Settings, get_settings
from rag.embeddings import EmbeddingModel
from rag.errors import RAGError, RetrievalError
from rag.hybrid_search import BM25Index, reciprocal_rank_fusion
from rag.models import Chunk, RetrievalConfig, RetrievedChunk
from rag.reranker import CrossEncoderReranker, mmr
from rag.vector_store import VectorStore


def config_from_settings(settings: Settings) -> RetrievalConfig:
    return RetrievalConfig(
        mode=settings.retrieval_mode,
        top_k=settings.top_k,
        candidate_pool=settings.candidate_pool,
        similarity_threshold=settings.similarity_threshold,
        rrf_k=settings.rrf_k,
        use_mmr=settings.use_mmr,
        mmr_lambda=settings.mmr_lambda,
        use_cross_encoder=settings.use_cross_encoder,
    )


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: EmbeddingModel,
        settings: Optional[Settings] = None,
        cross_encoder: Optional[CrossEncoderReranker] = None,
    ):
        self.store = store
        self.embedder = embedder
        self.settings = settings or get_settings()
        self._cross_encoder = cross_encoder
        self._bm25: Optional[BM25Index] = None
        self._bm25_key: Optional[tuple] = None

    # ------------------------------------------------------------- BM25 cache
    def _bm25_index(self, doc_ids: Optional[list[str]]) -> BM25Index:
        key = (self.store.revision, self.store.count(), tuple(sorted(doc_ids)) if doc_ids else None)
        if self._bm25 is None or self._bm25_key != key:
            self._bm25 = BM25Index(self.store.get_all_chunks(doc_ids))
            self._bm25_key = key
        return self._bm25

    # --------------------------------------------------------------- retrieve
    def retrieve(
        self,
        query: str,
        config: Optional[RetrievalConfig] = None,
        doc_ids: Optional[list[str]] = None,
    ) -> list[RetrievedChunk]:
        config = config or config_from_settings(self.settings)
        query = (query or "").strip()
        if not query:
            return []
        try:
            return self._retrieve(query, config, doc_ids)
        except RAGError:
            raise
        except Exception as exc:  # defensive: never crash the UI
            raise RetrievalError(f"Retrieval failed: {exc}") from exc

    def _retrieve(
        self, query: str, config: RetrievalConfig, doc_ids: Optional[list[str]]
    ) -> list[RetrievedChunk]:
        if self.store.count() == 0:
            return []

        query_vec = self.embedder.encode([query])[0]
        pool = config.candidate_pool
        chunks: dict[str, Chunk] = {}
        semantic_rank: dict[str, int] = {}
        keyword_rank: dict[str, int] = {}
        keyword_score: dict[str, float] = {}

        if config.mode in ("semantic", "hybrid"):
            for rank, (chunk, _sim) in enumerate(self.store.query(query_vec, pool, doc_ids), 1):
                chunks[chunk.chunk_id] = chunk
                semantic_rank[chunk.chunk_id] = rank
        if config.mode in ("keyword", "hybrid"):
            for rank, (chunk, score) in enumerate(
                self._bm25_index(doc_ids).search(query, pool), 1
            ):
                chunks[chunk.chunk_id] = chunk
                keyword_rank[chunk.chunk_id] = rank
                keyword_score[chunk.chunk_id] = score

        if not chunks:
            return []

        # ---- Stage 7: order the candidates
        rrf_scores: dict[str, float] = {}
        if config.mode == "hybrid":
            fused = reciprocal_rank_fusion(
                [
                    sorted(semantic_rank, key=semantic_rank.get),  # type: ignore[arg-type]
                    sorted(keyword_rank, key=keyword_rank.get),  # type: ignore[arg-type]
                ],
                k=config.rrf_k,
            )
            order = [cid for cid, _ in fused]
            rrf_scores = dict(fused)
        elif config.mode == "semantic":
            order = sorted(semantic_rank, key=semantic_rank.get)  # type: ignore[arg-type]
        else:
            order = sorted(keyword_rank, key=keyword_rank.get)  # type: ignore[arg-type]

        # ---- Stage 6: similarity of every candidate to the query + threshold filter
        vectors = self.store.get_embeddings(order)
        q = np.asarray(query_vec, dtype=float)
        q = q / (np.linalg.norm(q) or 1.0)
        similarity: dict[str, float] = {}
        for cid in order:
            vec = np.asarray(vectors[cid], dtype=float)
            similarity[cid] = float(vec @ q / (np.linalg.norm(vec) or 1.0))
        order = [cid for cid in order if similarity[cid] >= config.similarity_threshold]
        if not order:
            return []

        # ---- Stage 8: final selection
        rerank_scores: dict[str, float] = {}
        if config.use_cross_encoder:
            if self._cross_encoder is None:
                self._cross_encoder = CrossEncoderReranker(self.settings.cross_encoder_model)
            scores = self._cross_encoder.score(query, [chunks[c].text for c in order])
            rerank_scores = dict(zip(order, scores))
            selected = sorted(order, key=lambda c: rerank_scores[c], reverse=True)[: config.top_k]
        elif config.use_mmr and len(order) > 1:
            picks = mmr(query_vec, [vectors[c] for c in order], config.top_k, config.mmr_lambda)
            selected = [order[i] for i in picks]
        else:
            selected = order[: config.top_k]

        return [
            RetrievedChunk(
                chunk=chunks[cid],
                rank=position,
                similarity=round(similarity[cid], 4),
                semantic_rank=semantic_rank.get(cid),
                keyword_rank=keyword_rank.get(cid),
                keyword_score=round(keyword_score[cid], 4) if cid in keyword_score else None,
                rrf_score=round(rrf_scores[cid], 5) if cid in rrf_scores else None,
                rerank_score=round(rerank_scores[cid], 4) if cid in rerank_scores else None,
            )
            for position, cid in enumerate(selected, start=1)
        ]
