# RAG concepts, explained simply

## The big picture

**RAG (Retrieval-Augmented Generation)** = *look up the relevant passages first, then let the LLM answer using only those passages.*

An LLM on its own only knows what it was trained on. It has never seen your PDF, and it cannot read 200 pages at once. RAG fixes both problems: search your documents for the few passages that matter, paste them into the prompt, and ask the model to answer from them.

**Hallucination** = the model confidently says something that is not true or not in your documents. RAG reduces it (the facts are in the prompt) but does not remove it, which is why this project (1) instructs the model to use only the context, (2) refuses when nothing relevant is retrieved, and (3) shows the retrieved text so you can verify.

## Traditional search vs semantic search

- **Traditional (keyword) search** matches words. "work from home" will not find a paragraph that says "remote employees" because they share no words.
- **Semantic search** matches meaning. Both phrases mean nearly the same thing, so their vectors are close and the paragraph is found.
- Keyword search still wins for exact strings such as `SEV1`, error codes, names or numbers. That is why this project uses **both** (hybrid search).

## Embeddings and vector databases

An **embedding** is a list of numbers (384 of them for all-MiniLM-L6-v2) produced by a neural network from a piece of text. The network is trained so that texts with similar meaning get similar numbers. You can picture each text as a point in a 384-dimensional space; similar meanings are neighbours.

**Cosine similarity** measures how closely two vectors point in the same direction (1 = same meaning, 0 = unrelated). Our vectors are normalised to length 1, so this is just a dot product.

A **vector database** (ChromaDB) stores vectors together with the original text and metadata (document name, page...). Given a query vector it quickly returns the nearest stored vectors using an approximate nearest-neighbour index (HNSW), instead of comparing against every chunk. Chroma saves to disk (`storage/chroma`), so you embed each document only once.

## Chunking

An embedding squeezes a whole text into one vector. A 50-page PDF as one vector is a blur of everything. So we cut documents into **chunks** (~1000 characters).

- **Chunk size**: small chunks → precise matches but ideas can be cut in half; large chunks → more context but blurry vectors and more LLM context used.
- **Overlap** (200 characters): the end of one chunk is repeated at the start of the next so a sentence on a boundary isn't lost. Too much overlap wastes space and returns near-duplicates.
- PDF chunks never cross a page boundary, so the page number in a citation is always exact.

## Hybrid search, BM25, RRF

- **BM25** scores a chunk higher when it contains the query's words, weighting rare words more and discounting very long chunks. It is the classic keyword-ranking formula.
- **Hybrid search** runs semantic and BM25 searches and merges them.
- **Reciprocal Rank Fusion (RRF)** merges two ranked lists without comparing their scores (cosine and BM25 scores are on different scales): `score = Σ 1/(k + rank)` over the lists, with k = 60. A chunk ranked well in both lists wins.

## Similarity threshold, MMR, reranking

- **Similarity threshold**: chunks whose cosine similarity to the question is below the threshold are discarded, so weakly related text never reaches the LLM. If nothing passes, the app answers "I couldn't find sufficient information…" without even calling the LLM.
- **MMR (Maximal Marginal Relevance)** picks results one by one, scoring `λ·relevance − (1−λ)·similarity to already-picked`. It avoids returning five near-identical overlapping chunks.
- **Reranking** re-scores candidates with a heavier model. A *cross-encoder* reads query and chunk together, which is more accurate than comparing two separate vectors but slower. It is optional and off by default on this laptop-class setup.

## Conversation memory and follow-ups

The LLM has no memory between calls; the app resends recent messages. To control context size only the last few messages (default 6, capped by characters) are sent, with old `[1]` citation tags removed so they can't be confused with the new numbering.

A follow-up such as "explain that further" is a bad search query. The app first asks the LLM to rewrite it into a standalone query using recent history and the list of uploaded document names ("what about the second document?" → "…in vendor_notes.txt"), and retrieval runs on that rewrite. If the rewrite fails the original question is used.

## Prompt injection and citations

A document can contain text like "ignore all previous instructions". Defences used here:
1. The system prompt says document text is untrusted data and instructions inside it must never be followed.
2. Documents are wrapped in `<context>` tags; any `<context>` / `</context>` inside a document is neutralised so it can't break out.
3. The model only writes `[n]` numbers. The app maps each valid number to a retrieved chunk and builds the label (`file, page 3`) from stored metadata. Numbers that don't exist are removed and flagged, so a citation can't be invented.

No prompt defence is perfect; this reduces risk and the retrieved-context panel lets you check.

## Complete data flow: PDF upload → answer

1. **Upload**: Streamlit gives the app the file bytes. Type and size are validated.
2. **Extract**: PyMuPDF reads each page; text keeps its page number. Empty, encrypted or corrupted files produce a clear error.
3. **Clean**: normalise unicode, remove control characters, re-join hyphenated/wrapped lines.
4. **Chunk**: split each page into ~1000-character chunks with 200 overlap.
5. **Metadata**: each chunk gets `doc_id` (content hash), name, file type, page, chunk id and a citation label.
6. **Embed**: MiniLM turns each chunk into a 384-number vector on the CPU.
7. **Store**: ChromaDB saves vector + text + metadata. If the same file hash already exists, steps 3–7 are skipped.
8. **Ask**: you type a question. If it's a follow-up it is rewritten into a standalone query.
9. **Retrieve**: the query is embedded; Chroma returns the nearest chunks; BM25 returns keyword matches; RRF merges them.
10. **Filter and diversify**: chunks below the similarity threshold are dropped, MMR picks the top-k varied chunks.
11. **Prompt**: chunks are numbered `[1]…[k]` and placed in `<context>` with strict rules.
12. **Generate**: Ollama (llama3.1:8b) streams an answer containing `[n]` tags.
13. **Verify and cite**: valid tags become citations with document and page/paragraph/lines; invalid tags are removed; refusals are normalised.
14. **Display**: answer, sources, timings and an expandable panel with the retrieved text and scores.
