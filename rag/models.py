"""Data models shared by all modules (Pydantic gives us validation + clear structure)."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

NO_PAGE = -1  # ChromaDB metadata cannot hold None, so "no page" is stored as -1


class TextUnit(BaseModel):
    """A piece of extracted text plus where it came from in the original file."""

    text: str
    page: Optional[int] = None  # PDF only (1-based)
    para_start: Optional[int] = None  # DOCX paragraph numbers (1-based, non-empty only)
    para_end: Optional[int] = None
    line_start: Optional[int] = None  # TXT line numbers (1-based)
    line_end: Optional[int] = None
    heading: Optional[str] = None  # nearest DOCX heading above this paragraph


class LoadedDocument(BaseModel):
    doc_id: str  # SHA-256 of the file bytes (shortened) -> identical files share an id
    name: str
    file_type: Literal["pdf", "docx", "txt"]
    size_bytes: int
    page_count: Optional[int] = None
    units: list[TextUnit]

    @property
    def char_count(self) -> int:
        return sum(len(u.text) for u in self.units)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_name: str
    file_type: str
    chunk_index: int
    text: str
    page: Optional[int] = None
    locator: str = ""  # human text such as "page 3", "paragraphs 4-6", "lines 10-25"
    heading: Optional[str] = None
    size_bytes: Optional[int] = None
    page_count: Optional[int] = None

    @property
    def citation_label(self) -> str:
        """Built ONLY from stored metadata - never from LLM output - so it cannot be invented."""
        if self.file_type == "pdf" and self.page is not None:
            return f"{self.doc_name}, page {self.page}"
        label = f"{self.doc_name}, {self.locator}" if self.locator else self.doc_name
        if self.heading:
            label += f" (section: {self.heading})"
        return label

    def to_metadata(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "doc_name": self.doc_name,
            "file_type": self.file_type,
            "chunk_index": self.chunk_index,
            "page": self.page if self.page is not None else NO_PAGE,
            "locator": self.locator,
            "heading": self.heading or "",
            "source": self.citation_label,
            "size_bytes": self.size_bytes or 0,
            "page_count": self.page_count or 0,
        }

    @classmethod
    def from_store(cls, chunk_id: str, text: str, meta: dict[str, Any]) -> "Chunk":
        page = meta.get("page", NO_PAGE)
        return cls(
            chunk_id=chunk_id,
            doc_id=meta["doc_id"],
            doc_name=meta["doc_name"],
            file_type=meta["file_type"],
            chunk_index=int(meta.get("chunk_index", 0)),
            text=text,
            page=None if page in (None, NO_PAGE) else int(page),
            locator=meta.get("locator", ""),
            heading=meta.get("heading") or None,
            size_bytes=int(meta.get("size_bytes", 0)) or None,
            page_count=int(meta.get("page_count", 0)) or None,
        )


class DocumentInfo(BaseModel):
    doc_id: str
    name: str
    file_type: str
    chunk_count: int
    page_count: Optional[int] = None
    size_bytes: Optional[int] = None


class IngestResult(BaseModel):
    status: Literal["added", "updated", "duplicate", "failed"]
    name: str
    message: str
    doc_id: Optional[str] = None
    chunk_count: int = 0


class RetrievalConfig(BaseModel):
    """Per-query retrieval settings (the UI lets the user change these live)."""

    mode: Literal["semantic", "keyword", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)
    candidate_pool: int = Field(default=20, ge=1, le=100)
    similarity_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1)
    use_mmr: bool = True
    mmr_lambda: float = Field(default=0.7, ge=0.0, le=1.0)
    use_cross_encoder: bool = False


class RetrievedChunk(BaseModel):
    chunk: Chunk
    rank: int  # final position (1 = best)
    similarity: float  # cosine similarity between query and chunk embeddings
    semantic_rank: Optional[int] = None
    keyword_rank: Optional[int] = None
    keyword_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None


class Citation(BaseModel):
    index: int  # the [n] number used in the answer
    label: str
    doc_name: str
    page: Optional[int] = None
    locator: str = ""
    chunk_id: str


class RAGResponse(BaseModel):
    question: str
    search_query: str  # standalone query actually used for retrieval
    answer: str
    insufficient_context: bool = False
    citations: list[Citation] = []
    retrieved: list[RetrievedChunk] = []
    included_count: int = 0  # how many retrieved chunks were actually sent to the LLM
    warnings: list[str] = []
    timings: dict[str, float] = {}
