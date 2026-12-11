"""Environment check.

Run from the project root:
    python -m scripts.verify_setup          # packages, folders, Ollama
    python -m scripts.verify_setup --deep   # also test ChromaDB + the embedding model
"""

from __future__ import annotations

import sys
import tempfile
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

from config.settings import get_settings

# (import name, pip/distribution name)
REQUIRED_PACKAGES = [
    ("streamlit", "streamlit"),
    ("chromadb", "chromadb"),
    ("sentence_transformers", "sentence-transformers"),
    ("torch", "torch"),
    ("rank_bm25", "rank-bm25"),
    ("pymupdf", "pymupdf"),
    ("docx", "python-docx"),
    ("pydantic", "pydantic"),
    ("langchain_text_splitters", "langchain-text-splitters"),
    ("requests", "requests"),
    ("numpy", "numpy"),
    ("pytest", "pytest"),
]


def check_python() -> bool:
    v = sys.version_info
    label = f"{v.major}.{v.minor}.{v.micro}"
    if (3, 10) <= (v.major, v.minor) <= (3, 14):
        note = " (3.12 is the most widely tested; 3.14 works if the --deep check passes)" if v.minor == 14 else ""
        print(f"[OK]   Python {label}{note}")
        return True
    print(f"[FAIL] Python {label} - use Python 3.10 to 3.14 (3.12 recommended)")
    return False


def check_packages() -> bool:
    all_ok = True
    for import_name, dist_name in REQUIRED_PACKAGES:
        try:
            import_module(import_name)
            print(f"[OK]   {dist_name} {version(dist_name)}")
        except PackageNotFoundError:
            print(f"[FAIL] {dist_name}: imported but version unknown")
            all_ok = False
        except Exception as exc:  # ImportError, DLL errors, etc.
            print(f"[FAIL] {dist_name}: {type(exc).__name__}: {exc}")
            all_ok = False
    return all_ok


def check_ollama() -> bool:
    from rag.ollama_client import OllamaClient

    health = OllamaClient(get_settings()).health()
    print(f"[{'OK' if health['running'] and health['model_installed'] else 'FAIL'}]   {health['message']}")
    return bool(health["running"] and health["model_installed"])


def check_storage() -> bool:
    settings = get_settings()
    try:
        settings.ensure_directories()
        print(f"[OK]   Storage folders ready at {settings.storage_dir}")
        return True
    except OSError as exc:
        print(f"[FAIL] Could not create storage folders: {exc}")
        return False


def check_deep() -> bool:
    """Real ChromaDB write/read plus a real embedding - catches Python 3.14 problems early."""
    ok = True
    try:
        from config.settings import Settings
        from rag.embeddings import SentenceTransformerEmbedder
        from rag.models import Chunk
        from rag.vector_store import VectorStore

        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(chroma_dir=tmp, storage_dir=tmp, upload_dir=tmp)
            embedder = SentenceTransformerEmbedder(settings)
            vectors = embedder.encode(["remote work policy", "incident response"])
            store = VectorStore(settings, persist_dir=tmp, collection_name="verify")
            chunks = [
                Chunk(chunk_id=f"x:{i}", doc_id="x", doc_name="t.txt", file_type="txt", chunk_index=i, text=t)
                for i, t in enumerate(["remote work policy", "incident response"])
            ]
            store.add_chunks(chunks, vectors)
            hit = store.query(embedder.encode(["working from home"])[0], 1)[0]
            print(f"[OK]   ChromaDB + embeddings work (vector size {len(vectors[0])}, "
                  f"top hit for 'working from home': '{hit[0].text}')")
            del store
    except Exception as exc:
        print(f"[FAIL] Deep check failed: {type(exc).__name__}: {exc}")
        ok = False
    return ok


def main() -> int:
    deep = "--deep" in sys.argv
    print("=== RAG Document Chatbot - environment check ===")
    results = [check_python(), check_packages(), check_storage(), check_ollama()]
    if deep:
        results.append(check_deep())
    print("================================================")
    if all(results):
        print("All checks passed.")
        return 0
    print("Some checks failed. Fix the [FAIL] items above and re-run.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
