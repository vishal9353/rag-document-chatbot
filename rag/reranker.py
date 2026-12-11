"""Stage 8 - MMR diversity selection and an OPTIONAL local cross-encoder reranker.

MMR (Maximal Marginal Relevance) picks results one at a time. Each pick maximises

    lambda * relevance_to_query  -  (1 - lambda) * similarity_to_already_picked

so you don't get five near-identical chunks (e.g. overlapping neighbours). lambda=1
is pure relevance; lower values add more variety.

A cross-encoder reads (query, chunk) TOGETHER and scores the pair directly. It is more
accurate than comparing two independent vectors but slower, and it needs an extra
model download, so it is OFF by default (important on a 16 GB CPU-only laptop).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from rag.errors import RetrievalError


def mmr(
    query_vec: list[float],
    candidate_vecs: list[list[float]],
    k: int,
    lambda_: float = 0.7,
) -> list[int]:
    """Return indices (into candidate_vecs) of the k selected items, in pick order."""
    if not candidate_vecs or k <= 0:
        return []
    q = np.asarray(query_vec, dtype=float)
    c = np.asarray(candidate_vecs, dtype=float)
    q = q / (np.linalg.norm(q) or 1.0)
    c = c / np.clip(np.linalg.norm(c, axis=1, keepdims=True), 1e-12, None)

    relevance = c @ q
    pairwise = c @ c.T
    remaining = list(range(len(c)))
    selected: list[int] = []
    while remaining and len(selected) < k:
        if not selected:
            best = max(remaining, key=lambda i: relevance[i])
        else:
            best = max(
                remaining,
                key=lambda i: lambda_ * relevance[i]
                - (1.0 - lambda_) * max(pairwise[i][j] for j in selected),
            )
        selected.append(best)
        remaining.remove(best)
    return selected


class CrossEncoderReranker:
    """Lazy-loaded; only created if the user enables it."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model: Optional[object] = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name, device="cpu")
            except Exception as exc:
                raise RetrievalError(
                    f"Could not load reranker model '{self.model_name}': {exc}. "
                    "Disable the reranker or download the model while online."
                ) from exc
        return self._model

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        model = self._load()
        try:
            return [float(s) for s in model.predict([(query, t) for t in texts])]  # type: ignore[attr-defined]
        except Exception as exc:
            raise RetrievalError(f"Reranking failed: {exc}") from exc
