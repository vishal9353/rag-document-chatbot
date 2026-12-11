"""Stage 5 - persistent vector storage with ChromaDB.

A vector database stores (vector, text, metadata) rows and can quickly answer
"which stored vectors are closest to this query vector?" using an approximate
nearest-neighbour index (HNSW). Chroma saves everything under storage/chroma so
documents survive app restarts and are never re-embedded.

Duplicate prevention: doc_id is a hash of the file bytes. If that hash is already
stored, ingestion is skipped.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Optional

import numpy as np

from config.settings import Settings, get_settings
from rag.errors import VectorStoreError
from rag.models import Chunk, DocumentInfo

_BATCH = 500


class VectorStore:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        persist_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
    ):
        self.settings = settings or get_settings()
        self.persist_dir = str(persist_dir or self.settings.chroma_dir)
        self.collection_name = collection_name or self.settings.chroma_collection_name
        self.revision = 0  # bumped on every change so caches (BM25) know to rebuild
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            self.settings.ensure_directories()
            self._client = chromadb.PersistentClient(
                path=self.persist_dir,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorStoreError(f"Could not open the vector database: {exc}") from exc

    # ------------------------------------------------------------------ writes
    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Number of chunks and embeddings do not match.")
        if not chunks:
            return
        try:
            for start in range(0, len(chunks), _BATCH):
                part = slice(start, start + _BATCH)
                self._collection.add(
                    ids=[c.chunk_id for c in chunks[part]],
                    documents=[c.text for c in chunks[part]],
                    embeddings=embeddings[part],
                    metadatas=[c.to_metadata() for c in chunks[part]],
                )
        except Exception as exc:
            # Roll back partial writes so we never keep half a document.
            try:
                self._collection.delete(where={"doc_id": chunks[0].doc_id})
            except Exception:
                pass
            raise VectorStoreError(f"Could not store document chunks: {exc}") from exc
        finally:
            self.revision += 1

    def delete_document(self, doc_id: str) -> int:
        try:
            existing = self._collection.get(where={"doc_id": doc_id}, include=[])
            count = len(existing["ids"])
            if count:
                self._collection.delete(where={"doc_id": doc_id})
        except Exception as exc:
            raise VectorStoreError(f"Could not delete the document: {exc}") from exc
        self.revision += 1
        return count

    def reset(self) -> None:
        try:
            self._client.delete_collection(self.collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name, metadata={"hnsw:space": "cosine"}
            )
        except Exception as exc:
            raise VectorStoreError(f"Could not reset the vector database: {exc}") from exc
        self.revision += 1

    # ------------------------------------------------------------------- reads
    def count(self) -> int:
        try:
            return int(self._collection.count())
        except Exception as exc:
            raise VectorStoreError(f"Could not read the vector database: {exc}") from exc

    def has_document(self, doc_id: str) -> bool:
        try:
            return bool(self._collection.get(where={"doc_id": doc_id}, limit=1, include=[])["ids"])
        except Exception as exc:
            raise VectorStoreError(f"Could not read the vector database: {exc}") from exc

    def find_by_name(self, name: str) -> list[str]:
        """doc_ids of stored documents that have this file name."""
        try:
            got = self._collection.get(where={"doc_name": name}, include=["metadatas"])
        except Exception as exc:
            raise VectorStoreError(f"Could not read the vector database: {exc}") from exc
        return sorted({m["doc_id"] for m in got["metadatas"]})

    def list_documents(self) -> list[DocumentInfo]:
        try:
            got = self._collection.get(include=["metadatas"])
        except Exception as exc:
            raise VectorStoreError(f"Could not read the vector database: {exc}") from exc
        grouped: dict[str, list[dict]] = defaultdict(list)
        for meta in got["metadatas"]:
            grouped[meta["doc_id"]].append(meta)
        docs = [
            DocumentInfo(
                doc_id=doc_id,
                name=metas[0]["doc_name"],
                file_type=metas[0]["file_type"],
                chunk_count=len(metas),
                page_count=int(metas[0].get("page_count", 0)) or None,
                size_bytes=int(metas[0].get("size_bytes", 0)) or None,
            )
            for doc_id, metas in grouped.items()
        ]
        return sorted(docs, key=lambda d: d.name.lower())

    def get_all_chunks(self, doc_ids: Optional[list[str]] = None) -> list[Chunk]:
        """Every stored chunk (used to build the BM25 keyword index)."""
        try:
            kwargs = {"include": ["documents", "metadatas"]}
            if doc_ids:
                kwargs["where"] = {"doc_id": {"$in": list(doc_ids)}}
            got = self._collection.get(**kwargs)
        except Exception as exc:
            raise VectorStoreError(f"Could not read the vector database: {exc}") from exc
        chunks = [
            Chunk.from_store(cid, text, meta)
            for cid, text, meta in zip(got["ids"], got["documents"], got["metadatas"])
        ]
        return sorted(chunks, key=lambda c: (c.doc_id, c.chunk_index))

    def get_embeddings(self, chunk_ids: list[str]) -> dict[str, list[float]]:
        if not chunk_ids:
            return {}
        try:
            got = self._collection.get(ids=list(chunk_ids), include=["embeddings"])
        except Exception as exc:
            raise VectorStoreError(f"Could not read embeddings: {exc}") from exc
        vectors = np.asarray(got["embeddings"], dtype=float)
        return {cid: vectors[i].tolist() for i, cid in enumerate(got["ids"])}

    def query(
        self, embedding: list[float], n_results: int, doc_ids: Optional[list[str]] = None
    ) -> list[tuple[Chunk, float]]:
        """Nearest chunks as (chunk, cosine similarity), best first."""
        total = self.count()
        if total == 0:
            return []
        try:
            kwargs = {
                "query_embeddings": [embedding],
                "n_results": max(1, min(n_results, total)),
                "include": ["documents", "metadatas", "distances"],
            }
            if doc_ids:
                kwargs["where"] = {"doc_id": {"$in": list(doc_ids)}}
            got = self._collection.query(**kwargs)
        except Exception as exc:
            raise VectorStoreError(f"Vector search failed: {exc}") from exc
        results: list[tuple[Chunk, float]] = []
        for cid, text, meta, dist in zip(
            got["ids"][0], got["documents"][0], got["metadatas"][0], got["distances"][0]
        ):
            similarity = max(-1.0, min(1.0, 1.0 - float(dist)))  # cosine distance -> similarity
            results.append((Chunk.from_store(cid, text, meta), similarity))
        return results
