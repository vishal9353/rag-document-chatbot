"""The orchestrator that connects every module.

INGEST   bytes -> load_document -> clean+chunk -> embed -> Chroma
ASK      question -> (rewrite follow-up) -> retrieve -> build prompt -> Ollama -> citations

Citations: the model is asked to write [n] tags. We keep only tags that point at a chunk
we really sent, and we build the human-readable label (document + page/section) from the
stored metadata. A tag the model invents is removed and reported in `warnings`.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Callable, Optional

from config.settings import Settings, get_settings
from rag.conversation import ConversationMemory, QueryRewriter
from rag.document_loader import load_document, sanitize_filename
from rag.embeddings import EmbeddingModel, SentenceTransformerEmbedder
from rag.errors import RAGError
from rag.models import (
    Citation,
    DocumentInfo,
    IngestResult,
    RAGResponse,
    RetrievalConfig,
    RetrievedChunk,
)
from rag.ollama_client import OllamaClient
from rag.prompt_templates import NO_ANSWER_MESSAGE, build_answer_messages, build_context_block
from rag.retriever import Retriever, config_from_settings
from rag.text_splitter import DocumentChunker
from rag.vector_store import VectorStore

_TAG = re.compile(r"\[(\d+)\]")


def _normalise(text: str) -> str:
    return re.sub(r"[\W_]+", " ", text.lower()).strip()


_NO_ANSWER_NORMALISED = _normalise(NO_ANSWER_MESSAGE)


class RAGPipeline:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedder: Optional[EmbeddingModel] = None,
        store: Optional[VectorStore] = None,
        llm: Optional[OllamaClient] = None,
    ):
        self.settings = settings or get_settings()
        self.embedder = embedder or SentenceTransformerEmbedder(self.settings)
        self.store = store or VectorStore(self.settings)
        self.llm = llm or OllamaClient(self.settings)
        self.chunker = DocumentChunker(self.settings)
        self.retriever = Retriever(self.store, self.embedder, self.settings)
        self.rewriter = QueryRewriter(self.llm, self.settings)

    # ------------------------------------------------------------- documents
    def ingest_bytes(self, name: str, data: bytes) -> IngestResult:
        """Load -> chunk -> embed -> store. Never raises for expected problems."""
        name = sanitize_filename(name)
        try:
            doc = load_document(name, data, self.settings)

            if self.store.has_document(doc.doc_id):
                return IngestResult(
                    status="duplicate",
                    name=name,
                    doc_id=doc.doc_id,
                    message=f"'{name}' is already indexed (identical content). Skipped re-embedding.",
                )

            chunks = self.chunker.split(doc)
            embeddings = self.embedder.encode([c.text for c in chunks])

            # Same file name but different content -> treat as a new version.
            previous = [d for d in self.store.find_by_name(name) if d != doc.doc_id]
            self.store.add_chunks(chunks, embeddings)
            for old_id in previous:
                self.store.delete_document(old_id)

            return IngestResult(
                status="updated" if previous else "added",
                name=name,
                doc_id=doc.doc_id,
                chunk_count=len(chunks),
                message=(
                    f"'{name}' updated ({len(chunks)} chunks; older version removed)."
                    if previous
                    else f"'{name}' added ({len(chunks)} chunks)."
                ),
            )
        except RAGError as exc:
            return IngestResult(status="failed", name=name, message=exc.user_message)
        except Exception as exc:  # last-resort guard so one bad file never crashes the app
            return IngestResult(
                status="failed", name=name, message=f"Unexpected error while processing '{name}': {exc}"
            )

    def ingest_path(self, path: str | Path) -> IngestResult:
        path = Path(path)
        try:
            data = path.read_bytes()
        except OSError as exc:
            return IngestResult(status="failed", name=path.name, message=f"Could not read file: {exc}")
        return self.ingest_bytes(path.name, data)

    def remove_document(self, doc_id: str) -> int:
        return self.store.delete_document(doc_id)

    def list_documents(self) -> list[DocumentInfo]:
        return self.store.list_documents()

    def health(self) -> dict:
        return self.llm.health()

    # -------------------------------------------------------------- retrieval
    def retrieve(
        self,
        question: str,
        config: Optional[RetrievalConfig] = None,
        doc_ids: Optional[list[str]] = None,
    ) -> list[RetrievedChunk]:
        return self.retriever.retrieve(question, config, doc_ids)

    # -------------------------------------------------------------------- ask
    def ask(
        self,
        question: str,
        memory: Optional[ConversationMemory] = None,
        config: Optional[RetrievalConfig] = None,
        doc_ids: Optional[list[str]] = None,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> RAGResponse:
        question = (question or "").strip()
        if not question:
            raise RAGError("Please type a question.")
        config = config or config_from_settings(self.settings)
        timings: dict[str, float] = {}
        started = time.perf_counter()

        # 1. Follow-up handling
        t = time.perf_counter()
        doc_names = [d.name for d in self.list_documents()]
        search_query = self.rewriter.rewrite(question, memory, doc_names)
        timings["rewrite_s"] = round(time.perf_counter() - t, 3)

        # 2. Retrieval
        t = time.perf_counter()
        retrieved = self.retrieve(search_query, config, doc_ids)
        timings["retrieval_s"] = round(time.perf_counter() - t, 3)

        if not retrieved:
            return self._finish(
                memory, question, search_query, NO_ANSWER_MESSAGE, [], [], 0, True, [], timings, started
            )

        # 3. Generation
        context, included = build_context_block(retrieved, self.settings.max_context_chars)
        history = memory.history_for_prompt() if memory else []
        messages = build_answer_messages(
            question, context, history, self.settings.history_max_chars
        )
        t = time.perf_counter()
        raw_answer = self.llm.chat(messages, on_token=on_token)
        timings["generation_s"] = round(time.perf_counter() - t, 3)

        # 4. Citations
        answer, citations, warnings, insufficient = self._process_answer(
            raw_answer, retrieved[:included]
        )
        return self._finish(
            memory, question, search_query, answer, citations, retrieved, included,
            insufficient, warnings, timings, started,
        )

    # ---------------------------------------------------------------- helpers
    def _process_answer(
        self, raw_answer: str, used: list[RetrievedChunk]
    ) -> tuple[str, list[Citation], list[str], bool]:
        warnings: list[str] = []
        if _NO_ANSWER_NORMALISED in _normalise(raw_answer):
            return NO_ANSWER_MESSAGE, [], warnings, True

        valid = set(range(1, len(used) + 1))
        seen: list[int] = []
        invalid: set[int] = set()
        for match in _TAG.finditer(raw_answer):
            number = int(match.group(1))
            if number in valid:
                if number not in seen:
                    seen.append(number)
            else:
                invalid.add(number)

        answer = raw_answer
        if invalid:
            answer = re.sub(
                r"\s?\[(\d+)\]",
                lambda m: m.group(0) if int(m.group(1)) in valid else "",
                answer,
            )
            warnings.append(
                "The model referred to source numbers that do not exist "
                f"({', '.join(map(str, sorted(invalid)))}); those references were removed."
            )

        citations = [
            Citation(
                index=n,
                label=used[n - 1].chunk.citation_label,
                doc_name=used[n - 1].chunk.doc_name,
                page=used[n - 1].chunk.page,
                locator=used[n - 1].chunk.locator,
                chunk_id=used[n - 1].chunk.chunk_id,
            )
            for n in sorted(seen)
        ]
        if not citations:
            warnings.append(
                "The model did not cite any source for this answer. Treat it with caution "
                "and check the retrieved context below."
            )
        return answer.strip(), citations, warnings, False

    def _finish(
        self,
        memory: Optional[ConversationMemory],
        question: str,
        search_query: str,
        answer: str,
        citations: list[Citation],
        retrieved: list[RetrievedChunk],
        included: int,
        insufficient: bool,
        warnings: list[str],
        timings: dict[str, float],
        started: float,
    ) -> RAGResponse:
        timings["total_s"] = round(time.perf_counter() - started, 3)
        response = RAGResponse(
            question=question,
            search_query=search_query,
            answer=answer,
            insufficient_context=insufficient,
            citations=citations,
            retrieved=retrieved,
            included_count=included,
            warnings=warnings,
            timings=timings,
        )
        if memory is not None:
            memory.add_user(question)
            memory.add_assistant(answer, meta=response)
        return response
