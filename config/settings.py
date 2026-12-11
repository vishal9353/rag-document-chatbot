"""Central configuration for the RAG application.

Every tunable value lives here so other modules never hard-code numbers
or paths. Pydantic validates the values when the Settings object is created.
"""

import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

# This file is <project>/config/settings.py, so two parents up is the project root.
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseModel):
    # ---- Paths ----
    base_dir: Path = BASE_DIR
    storage_dir: Path = BASE_DIR / "storage"
    chroma_dir: Path = BASE_DIR / "storage" / "chroma"
    upload_dir: Path = BASE_DIR / "storage" / "uploads"
    chroma_collection_name: str = "documents"

    # ---- File validation ----
    allowed_extensions: tuple[str, ...] = (".pdf", ".docx", ".txt")
    max_file_size_mb: int = Field(default=20, gt=0)

    # ---- Chunking (measured in characters) ----
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)
    min_chunk_chars: int = Field(default=30, ge=0)

    # ---- Embeddings ----
    embedding_model_name: str = "all-MiniLM-L6-v2"
    embedding_batch_size: int = Field(default=32, ge=1)
    # True = never contact the Hugging Face hub (model must already be cached).
    embedding_offline: bool = False

    # ---- Retrieval ----
    retrieval_mode: Literal["semantic", "keyword", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)
    candidate_pool: int = Field(default=20, ge=1, le=100)  # candidates per retriever
    similarity_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1)  # Reciprocal Rank Fusion constant
    use_mmr: bool = True
    mmr_lambda: float = Field(default=0.7, ge=0.0, le=1.0)  # 1.0 = pure relevance
    use_cross_encoder: bool = False  # optional local reranker (downloads a model)
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ---- Ollama / generation ----
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    ollama_timeout_seconds: int = Field(default=180, gt=0)
    ollama_num_ctx: int = Field(default=4096, gt=0)
    ollama_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    ollama_keep_alive: str = "30m"  # keep the model in RAM between questions (Ollama default is 5m)
    max_context_chars: int = Field(default=6000, gt=0)  # cap on document text sent to LLM

    # ---- Conversation ----
    history_window: int = Field(default=6, ge=0)  # number of recent messages kept
    history_max_chars: int = Field(default=1500, ge=0)  # cap on history text sent to LLM
    rewrite_followups: bool = True  # turn follow-ups into standalone search queries

    @model_validator(mode="after")
    def _check_chunk_settings(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{1,510}[A-Za-z0-9]", self.chroma_collection_name):
            raise ValueError(
                "chroma_collection_name must be 3-512 characters of letters, digits, '.', '_' or '-'"
            )
        return self

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        """Create storage folders if they do not exist yet."""
        for folder in (self.storage_dir, self.chroma_dir, self.upload_dir):
            folder.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return one shared Settings object for the whole app."""
    return Settings()
