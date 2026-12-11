"""Stage 4 - local embeddings with Sentence Transformers.

An embedding is a list of numbers (384 for all-MiniLM-L6-v2) that represents the
MEANING of a text. Texts with similar meaning get vectors that point in similar
directions, so "cosine similarity" between two vectors measures semantic closeness.
Everything runs on your CPU; no text leaves your computer.
"""

from __future__ import annotations

import os
from typing import Optional, Protocol

from config.settings import Settings, get_settings
from rag.errors import EmbeddingError


class EmbeddingModel(Protocol):
    """Anything with these two members can be used (tests use a tiny fake)."""

    name: str

    def encode(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """Lazy wrapper: the model is loaded on first use, not at import/start-up."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.name = self.settings.embedding_model_name
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        if self.settings.embedding_offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.name, device="cpu")
        except Exception as exc:
            raise EmbeddingError(
                f"Could not load embedding model '{self.name}': {exc}. "
                "Run `python -m scripts.download_models` once while online to download it."
            ) from exc
        return self._model

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        try:
            vectors = model.encode(
                texts,
                batch_size=self.settings.embedding_batch_size,
                normalize_embeddings=True,  # unit length -> cosine similarity = dot product
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as exc:
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc
        return vectors.tolist()
