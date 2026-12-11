"""Shared test fixtures.

Tests never download a model or call Ollama:
  * FakeEmbedder  - deterministic hashed bag-of-words vectors (similar words -> similar vectors)
  * FakeLLM       - returns scripted answers and records the prompts it received
"""

from __future__ import annotations

import io
import math
import re
import zlib
from pathlib import Path

import docx
import pymupdf
import pytest

from config.settings import Settings
from rag.rag_pipeline import RAGPipeline
from rag.vector_store import VectorStore

DIM = 256
_TOKEN = re.compile(r"[a-z0-9]+")


class FakeEmbedder:
    name = "fake-hash-embedder"

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vec = [0.0] * DIM
            for token in _TOKEN.findall(text.lower()):
                vec[zlib.crc32(token.encode()) % DIM] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class FakeLLM:
    """Stands in for OllamaClient. `script` is either a string or a function(messages)->str."""

    def __init__(self, script="Answer from the documents [1]."):
        self.script = script
        self.calls: list[list[dict]] = []
        self.model = "fake"

    def chat(self, messages, on_token=None, num_ctx=None, temperature=None):
        self.calls.append(messages)
        text = self.script(messages) if callable(self.script) else self.script
        if on_token:
            for word in text.split(" "):
                on_token(word + " ")
        return text

    def health(self):
        return {"running": True, "model_installed": True, "message": "fake"}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        storage_dir=tmp_path / "storage",
        chroma_dir=tmp_path / "storage" / "chroma",
        upload_dir=tmp_path / "storage" / "uploads",
        chunk_size=300,
        chunk_overlap=50,
        min_chunk_chars=10,
        similarity_threshold=0.1,
        chroma_collection_name="test_docs",
    )


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def store(settings) -> VectorStore:
    return VectorStore(settings)


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def pipeline(settings, embedder, store, llm) -> RAGPipeline:
    return RAGPipeline(settings, embedder=embedder, store=store, llm=llm)


# ------------------------------------------------------------ sample file builders
REMOTE_TXT = (
    "Remote Work Policy\n\n"
    "Employees may work remotely up to 3 days per week with manager approval.\n\n"
    "The home office stipend is USD 500 and must be claimed within 60 days.\n\n"
    "Lost laptops must be reported to the IT security desk within 24 hours.\n"
)


@pytest.fixture
def txt_bytes() -> bytes:
    return REMOTE_TXT.encode("utf-8")


@pytest.fixture
def docx_bytes() -> bytes:
    document = docx.Document()
    document.add_heading("Leave Policy", level=1)
    document.add_paragraph("Employees receive 24 days of paid annual leave each year.")
    document.add_paragraph("Up to 5 unused days can be carried forward to March.")
    document.add_heading("Expenses", level=1)
    document.add_paragraph("Expense claims must be submitted within 30 days with receipts.")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


@pytest.fixture
def pdf_bytes() -> bytes:
    pdf = pymupdf.open()
    for title, body in [
        ("Incident Guide", "A SEV1 incident needs a first response within 15 minutes."),
        ("Follow up", "A postmortem must be written within 5 business days after resolution."),
    ]:
        page = pdf.new_page()
        page.insert_text((72, 90), title, fontsize=16)
        page.insert_textbox(pymupdf.Rect(72, 120, 520, 700), body, fontsize=11)
    data = pdf.tobytes()
    pdf.close()
    return data
