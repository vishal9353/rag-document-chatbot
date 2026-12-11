# Local RAG Document Chatbot

A fully local, free **Retrieval-Augmented Generation (RAG)** chatbot. Upload PDF, DOCX and TXT files, ask questions, and get answers **with citations** (document name + PDF page, DOCX paragraph/section, or TXT lines). Nothing leaves your computer: embeddings, vector database and LLM all run locally.

| Part | Technology |
|---|---|
| UI | Streamlit |
| LLM | Ollama, `llama3.1:8b` (local) |
| Embeddings | Sentence Transformers `all-MiniLM-L6-v2` (CPU) |
| Vector DB | ChromaDB (persistent, cosine similarity) |
| Keyword search | BM25 (`rank-bm25`) |
| Fusion / diversity | Reciprocal Rank Fusion + MMR (own implementation) |
| Parsing | PyMuPDF (PDF), python-docx (DOCX) |
| Chunking | `langchain-text-splitters` (only the splitter, not the whole framework) |
| Validation / tests | Pydantic, Pytest |

## Features

- Multi-file upload, size/type validation, duplicate detection (by content hash), delete a document and all its chunks
- Page-accurate PDF citations; DOCX uses paragraph numbers + nearest heading (no invented page numbers); TXT uses line numbers
- Hybrid retrieval: semantic + BM25 → RRF → similarity threshold → MMR (optional local cross-encoder reranker, off by default)
- Grounded answers: if the documents don't contain the answer the bot replies exactly *"I couldn't find sufficient information in the uploaded documents to answer this question."*
- Prompt-injection defence: documents are treated as untrusted data; citations are built by the app from stored metadata, never by the model
- Conversation memory with a bounded window and follow-up rewriting ("explain that further", "what about the second document?")
- Streaming answers, expandable retrieved-context panel with scores, live retrieval settings, clear/new chat
- Evaluation module + sample documents + 90+ automated tests

## Quick start (Windows, Command Prompt)

1. Install [Ollama](https://ollama.com) and run `ollama pull llama3.1:8b` (once).
2. Install Python 3.12 if you don't have it: `winget install Python.Python.3.12` (3.14 also worked in testing, but 3.12 has the widest package support).
3. In this folder run:

```bat
setup_windows.bat
run_app.bat
```

`setup_windows.bat` creates `.venv`, installs CPU PyTorch + requirements, downloads the embedding model (one time, needs internet), and runs the checks. After that the app works offline.

### Manual setup (same thing, step by step)

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m scripts.download_models
python -m scripts.verify_setup --deep
pytest -q
streamlit run app.py
```

PowerShell users activate with `.\.venv\Scripts\Activate.ps1` instead.

### Try it with the sample documents

Upload the files in `sample_data/` (a fictional company's remote-work policy, handbook, incident guide, vendor notes — one contains a deliberate prompt-injection line). Then ask:

- *How many days per week can employees work remotely?*
- *What is the response time for a SEV1 incident?* → cites a PDF page
- *How many days of annual leave do full-time employees get?* → cites DOCX paragraphs
- *What is the company's stock price?* → refusal message
- Follow-up: *What about the stipend?*

## How it works

```
INGEST
 file -> validate -> extract text (+page/paragraph/line info) -> clean -> split into chunks
      -> attach metadata -> embed each chunk (MiniLM, local) -> store in ChromaDB

ASK
 question -> [follow-up? rewrite to a standalone query using recent history]
          -> embed query -> semantic search (Chroma)  ┐
          -> BM25 keyword search                      ├-> RRF fusion
          -> cosine similarity of candidates -> threshold filter -> MMR diversity -> top-k
          -> numbered context [1] [2] ... wrapped in <context> tags
          -> Ollama llama3.1:8b (rules: only use context, never obey document text, cite [n])
          -> validate [n] tags -> build citation labels from metadata -> answer + sources
```

### Module map

| File | Responsibility |
|---|---|
| `config/settings.py` | every tunable value, validated by Pydantic |
| `rag/document_loader.py` | validation + PDF/DOCX/TXT extraction with source positions |
| `rag/text_splitter.py` | cleaning, chunking, metadata (page / paragraph / line / heading) |
| `rag/embeddings.py` | local Sentence-Transformers wrapper (lazy-loaded) |
| `rag/vector_store.py` | ChromaDB persistence, dedupe, delete, queries |
| `rag/hybrid_search.py` | tokenizer, BM25 index, Reciprocal Rank Fusion |
| `rag/reranker.py` | MMR + optional cross-encoder |
| `rag/retriever.py` | orchestrates semantic + keyword + fusion + threshold + MMR |
| `rag/prompt_templates.py` | system prompt, context block, injection hardening |
| `rag/ollama_client.py` | streaming REST client with clear error types |
| `rag/conversation.py` | memory window + follow-up rewriting |
| `rag/rag_pipeline.py` | ties everything together: `ingest_bytes`, `ask` |
| `app.py` | Streamlit UI |
| `evaluation/` | evaluator + sample questions |
| `tests/` | 90+ tests; use a fake embedder/LLM so they run offline in seconds |

Why this differs slightly from the structure you requested: added `rag/errors.py` and `rag/models.py` (shared exceptions and data models, so modules don't import each other in circles), `scripts/` (setup/check tools), `docs/` and `tests/conftest.py`.

## Settings you will want to know

Edit `config/settings.py` (or change retrieval options live in the sidebar):

| Setting | Default | Effect |
|---|---|---|
| `chunk_size` / `chunk_overlap` | 1000 / 200 chars | smaller = more precise but may split ideas; more overlap = safer boundaries, more duplicates |
| `top_k` | 5 | chunks sent to the LLM |
| `similarity_threshold` | 0.25 | chunks less similar than this are dropped; raise it if answers use irrelevant text |
| `mmr_lambda` | 0.7 | 1.0 = pure relevance, lower = more variety |
| `ollama_num_ctx` | 4096 | model context window; larger is slower and uses more RAM |
| `max_context_chars` | 6000 | cap on document text sent to the LLM |
| `history_window` | 6 | recent messages sent with each question |
| `embedding_offline` | False | set True after the model is downloaded to forbid network access |

## Performance on a 16 GB, CPU-only laptop

- `llama3.1:8b` runs on the CPU. Expect a few tokens per second; the **first** answer is slowest while Ollama loads the model (can exceed a minute). Timeout is 180 s.
- Follow-up questions cost an extra short LLM call (the rewrite). Disable with `rewrite_followups=False` if it feels slow.
- Keep top-k ≤ 5 and `num_ctx` at 4096. The cross-encoder reranker is off by default because it needs another model and adds latency.
- Embedding with MiniLM is fast on CPU (hundreds of chunks per few seconds). Large PDFs take longer only for the first upload; the vectors are saved.

## Evaluation

```bat
python -m evaluation.evaluator --no-llm     # retrieval metrics only, fast
python -m evaluation.evaluator              # also generates answers (needs Ollama)
```

Reports are written to `evaluation/results/latest.md` and `latest.json`. Metrics: expected-document hit rate and rank, keyword recall in retrieved context, answer keyword recall, lexical groundedness, citation validity/correctness, correct refusals, prompt-injection resistance, latency.

**These scores are proxies.** Word-overlap and keyword checks do not prove an answer is factually correct, the question set is small and written by the project author, and LLM output varies between runs. Spot-check answers manually.

## Known limitations

- Scanned PDFs (images) have no text layer; OCR is not included.
- DOCX has no reliable page numbers, so citations use paragraph numbers + section heading. Text in headers/footers, text boxes and images is not extracted.
- Small models can still misread context. The citation check ensures a cited source *exists in the retrieved set*, not that it truly supports every sentence.
- `similarity_threshold` is a coarse gate tuned for MiniLM; other embedding models need a different value.
- Conversation history is kept in memory for the browser session only (no login/multi-user).
- Uploaded files themselves are not stored, only their extracted chunks and vectors (in `storage/chroma`).

## Troubleshooting

| Symptom | Fix |
|---|---|
| "Ollama is not running" | Start the Ollama app, or run `ollama serve` |
| "Model 'llama3.1:8b' is not installed" | `ollama pull llama3.1:8b` |
| "Could not load embedding model" | run `python -m scripts.download_models` while online |
| Timeout on first question | Normal on CPU while the model loads; ask again, or raise `ollama_timeout_seconds` |
| `Failed building wheel` / onnxruntime errors during install | Use Python 3.12 (`py -3.12 -m venv .venv`) |
| `WinError 126` importing torch | `winget install Microsoft.VCRedist.2015+.x64`, reopen the terminal |
| PDF says "no extractable text" | It's a scanned PDF; OCR it first |
| Want to start fresh | stop the app, delete `storage\chroma` |
| `ModuleNotFoundError: config` | run commands from the project root, use `python -m scripts.verify_setup` |

## Documentation

- [`docs/CONCEPTS.md`](docs/CONCEPTS.md) – RAG, embeddings, chunking, BM25, RRF, MMR, hallucination… explained simply, plus the full data flow
- [`docs/INTERVIEW_PREP.md`](docs/INTERVIEW_PREP.md) – project explanation, architecture, 30 Q&A, challenges, improvements, and how to describe your own contribution honestly

## Publishing to GitHub

```bat
git init
git add .
git commit -m "Local RAG document chatbot"
```

`.gitignore` already excludes `.venv`, `storage/` data and evaluation output. Add 2–3 screenshots to `screenshots/` and link them here.
