# Interview preparation

> Read this honestly. Interviewers ask follow-ups, and the strongest answer is always the true one. Run the project, read every module, change something, break something, and fix it. Then you can explain it in your own words.

## 1. Project in 60 seconds

"I built a fully local RAG chatbot for PDF, DOCX and TXT files. Documents are cleaned, split into overlapping chunks, embedded locally with Sentence Transformers (MiniLM) and stored in ChromaDB. For a question I run hybrid retrieval — semantic search plus BM25 keyword search merged with Reciprocal Rank Fusion — then apply a similarity threshold and MMR for diversity. The top chunks go to Llama 3.1 8B running in Ollama, which must answer only from that context and cite it. The app builds citations from stored metadata (PDF page, DOCX paragraph/section, TXT lines) so they can't be invented, and it refuses when nothing relevant is found. It has a Streamlit UI, conversation memory with follow-up rewriting, an evaluation script and about 90 tests that run without Ollama or model downloads."

## 2. Architecture explanation

Ingestion path: `document_loader` → `text_splitter` → `embeddings` → `vector_store`.
Query path: `conversation` (rewrite) → `retriever` (`vector_store` semantic + `hybrid_search` BM25 → RRF → threshold → `reranker` MMR) → `prompt_templates` → `ollama_client` → citation validation in `rag_pipeline`.
`rag_pipeline.RAGPipeline` is the only thing the UI talks to; `config/settings.py` holds every parameter; `models.py` holds Pydantic data models; `errors.py` holds typed errors with user-facing messages.

Design decisions worth mentioning: dependency injection (embedder, store and LLM are constructor arguments, so tests use fakes); lazy model loading for fast start-up; content-hash document ids for dedupe; metadata-driven citations; separate Chroma collection for evaluation so it never touches user data.

## 3. Thirty technical questions and answers

**RAG basics**

1. *What is RAG and why use it?* Retrieve relevant passages from your own data, put them in the prompt, and have the LLM answer from them. It gives the model private/current knowledge without retraining, keeps answers traceable to sources, and reduces hallucination.
2. *RAG vs fine-tuning?* Fine-tuning changes model behaviour/style and bakes knowledge into weights (expensive, hard to update, no citations). RAG keeps knowledge in an external index that can be updated instantly and cited. For "answer from these documents" RAG is the default choice.
3. *What is hallucination and how does this project mitigate it?* The model states things not supported by the sources. Mitigations: context-only system prompt, similarity threshold, refusal sentence when context is insufficient, citations built from metadata, showing retrieved text. It is reduced, not eliminated.
4. *Walk me through the pipeline from upload to answer.* See `docs/CONCEPTS.md`, "Complete data flow".
5. *What happens if the answer isn't in the documents?* If nothing passes the threshold the app returns the fixed refusal without calling the LLM; if weak chunks pass, the prompt tells the model to output the exact refusal sentence and the app normalises it and drops citations.

**Chunking and embeddings**

6. *Why chunk documents?* One vector per large document is a blurry average; small chunks give focused vectors, precise retrieval, and only a few chunks fit the LLM's context window.
7. *How do chunk size and overlap affect quality?* Small chunks: precise but fragmentary. Large chunks: more context but diluted vectors and more context used. Overlap protects boundary sentences but adds redundancy. I used 1000/200 characters as a starting point; the right values are found by evaluating on real questions.
8. *What is an embedding?* A fixed-length vector from a neural network where semantic similarity corresponds to geometric closeness.
9. *Why all-MiniLM-L6-v2?* Small (≈80 MB, 384 dims), fast on CPU, decent quality, free and local — suitable for a 16 GB laptop with no GPU. Bigger models (e.g. bge, e5) retrieve better but cost more time and memory. Limitation: it truncates input at about 256 word-pieces, which is another reason to keep chunks modest.
10. *Why normalise embeddings?* With unit-length vectors cosine similarity equals the dot product and distances are comparable.
11. *What is cosine similarity vs Euclidean distance?* Cosine compares direction (meaning), Euclidean compares absolute position. For normalised vectors they rank identically. I configured Chroma for cosine.

**Vector database**

12. *How does a vector database work?* It stores vectors with payload and builds an approximate nearest-neighbour index (Chroma uses HNSW, a layered graph) so queries don't scan everything. It trades a little recall for big speed.
13. *How do you avoid re-embedding the same document?* The doc id is a SHA-256 of the file bytes; before processing I check whether that id exists. Same name with new content replaces the old version.
14. *How do you delete a document?* Every chunk's metadata stores `doc_id`; I delete with a metadata filter, then bump a revision counter so the cached BM25 index rebuilds.
15. *Why ChromaDB?* Free, embedded (no server), persistent, supports metadata filters. For large multi-user systems I'd consider a server DB such as pgvector, Qdrant or Milvus.

**Hybrid search and reranking**

16. *Why hybrid search?* Semantic search handles paraphrase but can miss exact identifiers; BM25 handles exact terms but not synonyms. Combining them is more robust.
17. *What is BM25?* A probabilistic keyword ranking function using term frequency (with saturation), inverse document frequency and length normalisation.
18. *Explain RRF.* Score = Σ 1/(k+rank) across ranked lists (k=60). It uses ranks only, so no need to normalise BM25 and cosine scores, and items ranked well in both lists rise to the top.
19. *What is MMR and why use it?* It balances relevance with novelty to avoid redundant results; λ controls the trade-off. Especially useful with overlapping chunks.
20. *Reranking: what and why?* A cross-encoder scores query+chunk jointly — more accurate than bi-encoder similarity but O(candidates) model calls. I made it optional (off by default) due to CPU cost.
21. *Where is the threshold applied and why?* To every candidate's cosine similarity to the query (even BM25-only hits), after fusion, so weakly related text never enters the prompt. Its value is model-specific and must be tuned.
22. *Why top-k and a candidate pool?* The pool (20 per retriever) gives fusion/MMR room to work; top-k (5) limits context size and latency.

**Ollama and local LLMs**

23. *Why a local LLM?* Privacy, no cost, offline use. Trade-offs: slower on CPU, smaller models are less capable, and answers need stricter prompting.
24. *How does the app talk to Ollama?* HTTP `POST /api/chat` with messages and options (`num_ctx`, `temperature`), streaming JSON lines which are forwarded to the UI token by token.
25. *What does `num_ctx` do and why 4096?* It's the context window Ollama allocates. Larger windows use more RAM and slow generation; 4096 is enough for a handful of chunks plus history on 16 GB.
26. *What failure modes did you handle?* Ollama not running (connection error), model not installed (404/"not found"), timeouts (first load on CPU is slow), empty responses — each maps to a typed exception with a user-friendly message.
27. *Why low temperature?* 0.1 makes factual answers more deterministic and reduces creative drift.

**Safety, conversation, testing**

28. *What is prompt injection and how do you defend against it?* Malicious instructions hidden in retrieved text. Defences: untrusted-data framing in the system prompt, `<context>` delimiters with tag neutralisation, model never writes citation labels, and a test that proves document text containing "ignore all previous instructions" stays inside the context block. No defence is absolute.
29. *How does conversation memory handle follow-ups?* A bounded window of recent messages is resent; a cheap heuristic detects short/referential questions and the LLM rewrites them into standalone queries (with the document list for "the second document"). Old citation tags are stripped from history.
30. *How did you test and evaluate it?* Unit tests for loaders, splitter, retrieval math (RRF, MMR, BM25), the pipeline, the Ollama client (mocked HTTP) and a Streamlit AppTest smoke test, all using a fake embedder/LLM so they run offline. Separately an evaluation script measures hit rate, keyword recall, groundedness, citation validity, refusals, injection resistance and latency. These are proxy metrics and don't prove factual correctness.

## 4. Challenges and how they were solved (examples to adapt)

- **Honest PDF/DOCX citations**: DOCX has no reliable page numbers → used paragraph numbers + nearest heading; PDF chunks are split per page so page numbers are exact.
- **Python 3.14 dependency risk**: ChromaDB/onnxruntime wheel support lagged new Python versions → added `verify_setup --deep` to test a real write/read and recommended 3.12.
- **Preventing fake citations**: asked the model for `[n]` only, validated against the retrieved set, built labels from metadata.
- **Comparing BM25 and cosine scores**: used RRF (rank-based) instead of score blending.
- **Slow CPU inference**: streaming UI, small context, optional rewrite, optional reranker, generous timeout with a helpful message.
- **Testing without a GPU, model downloads or Ollama**: dependency injection with deterministic fakes.

## 5. Possible improvements

OCR for scanned PDFs; a stronger embedding model and a tuned threshold; cross-encoder reranking by default when hardware allows; query expansion; table-aware extraction; incremental re-indexing; per-user collections and authentication; answer-level evaluation with human labels or an LLM judge (with its own biases); Docker packaging; token-based (not character-based) chunking.

## 6. Describing your own contribution honestly

Fill this in truthfully; do not claim more than is true.

- **What you did yourself**: e.g. set up the environment on Windows, ran and debugged the app, uploaded real documents, tuned chunk size/threshold on your own documents, wrote or changed tests, and (add anything else that is true).
- **What you used help for**: this codebase was generated with AI assistance. A truthful framing: *"I designed the feature set and architecture requirements, used an AI assistant to generate the code, and then ran, tested, and studied every module so I can explain and modify it."*
- **Suggested way to make it genuinely yours**: change one thing per module and observe the result (e.g. chunk size 500 vs 1500; turn MMR off; switch to semantic-only and see which sample question fails; add a new file type), and note what you learned in your README.
- **Don't say**: "I built a production system" or "I invented hybrid search". **Do say**: "a local, privacy-first RAG application that demonstrates hybrid retrieval, grounded answering and evaluation."
- If asked about experience level: you are learning RAG; this project is how you learned it.
