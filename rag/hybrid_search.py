"""Stage 7 - BM25 keyword search and Reciprocal Rank Fusion.

BM25 is a classic keyword-ranking formula: a chunk scores higher when it contains the
query's words, especially rare words, and the words are not drowned in a long chunk.
It is great at exact terms (error codes, names, "SEV1") where embeddings can be vague.
Semantic search is great at paraphrases ("work from home" ~ "remote work").
Hybrid search runs both and merges the two rankings with RRF.

RRF: score(chunk) = sum over rankings of 1 / (k + rank). It only uses RANK positions,
so we never have to compare BM25 scores with cosine similarities (different scales).
"""

from __future__ import annotations

import re
from typing import Optional

from rank_bm25 import BM25Okapi

from rag.models import Chunk

_TOKEN = re.compile(r"[a-z0-9]+(?:[.'_-][a-z0-9]+)*")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was "
    "were what when where which who will with how do does did can i you we they their our".split()
)


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN.findall(text.lower())
    return [t for t in tokens if t not in _STOPWORDS]


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._tokens = [tokenize(c.text) for c in chunks]
        usable = [t for t in self._tokens if t]
        self._bm25: Optional[BM25Okapi] = BM25Okapi(self._tokens) if usable else None

    def search(self, query: str, top_n: int) -> list[tuple[Chunk, float]]:
        """Best-first (chunk, bm25 score). Chunks sharing no query word are excluded."""
        query_tokens = tokenize(query)
        if self._bm25 is None or not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        hits: list[tuple[Chunk, float]] = []
        for i in order[:top_n]:
            if scores[i] > 0:
                hits.append((self.chunks[i], float(scores[i])))
        # Tiny corpora can give every term a non-positive IDF; fall back to raw overlap.
        if not hits:
            qset = set(query_tokens)
            overlap = [(c, float(len(qset & set(t)))) for c, t in zip(self.chunks, self._tokens)]
            hits = sorted((h for h in overlap if h[1] > 0), key=lambda h: h[1], reverse=True)[:top_n]
        return hits


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Merge several best-first id lists into one fused ranking, best first."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for position, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + position)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
