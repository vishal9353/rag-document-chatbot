# 🧠 Local RAG Document Chatbot

A fully local, free **Retrieval-Augmented Generation (RAG) chatbot** that allows users to upload PDF, DOCX, and TXT documents, ask natural-language questions, and receive context-grounded answers with source citations.

The entire RAG pipeline runs locally on your computer — including document processing, embeddings, vector storage, retrieval, and LLM inference.

**Privacy-first AI:** Your documents and queries remain on your machine. No external LLM API or cloud-based vector database is required.

---

## ✨ Key Features

- **Multi-format document support:** Upload PDF, DOCX, and TXT files.
- **Source-level citations:** PDF page numbers, DOCX paragraph numbers and section headings, and TXT line numbers.
- **Hybrid search:** Combines semantic similarity search and BM25 keyword search.
- **Advanced retrieval:** Reciprocal Rank Fusion (RRF), similarity threshold filtering, and Maximal Marginal Relevance (MMR).
- **Local LLM inference:** Uses Ollama with Llama 3.1 8B.
- **Grounded responses:** Answers are generated using retrieved document context.
- **Hallucination control:** Returns a predefined refusal when sufficient information is unavailable.
- **Prompt-injection protection:** Treats uploaded document content as untrusted input.
- **Conversation memory:** Supports contextual follow-up questions with bounded chat history.
- **Streaming responses:** Displays generated answers progressively.
- **Document management:** Upload, detect duplicates, and delete documents with their associated chunks.
- **Evaluation framework:** Measures retrieval quality, citation validity, groundedness, and prompt-injection resistance.
- **Automated testing:** Includes 90+ tests using mocked embedding and LLM components.

---

## 🏗️ Technology Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Programming Language | Python 3.12 |
| LLM | Ollama – Llama 3.1 8B |
| Embedding Model | Sentence Transformers – all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 – rank-bm25 |
| Retrieval Fusion | Reciprocal Rank Fusion (RRF) |
| Result Optimization | Maximal Marginal Relevance (MMR) |
| PDF Processing | PyMuPDF |
| DOCX Processing | python-docx |
| Text Splitting | langchain-text-splitters |
| Configuration Validation | Pydantic |
| Testing | Pytest |

---

## ⚙️ System Architecture

The application follows a modular RAG architecture with two primary workflows: document ingestion and question answering.

### 1. Document Ingestion Pipeline

```text
        Upload Documents
                |
                v
       File Validation
                |
                v
       Text Extraction
       /      |       \
     PDF     DOCX      TXT
       \      |       /
                |
                v
         Text Cleaning
                |
                v
          Text Chunking
                |
                v
       Metadata Attachment
      (Page / Paragraph / Line)
                |
                v
        Local Embeddings
       (Sentence Transformers)
                |
                v
          ChromaDB
       Persistent Storage
```

### 2. Question Answering Pipeline

```text
           User Question
                 |
                 v
       Follow-up Question Rewrite
                 |
                 v
          Query Embedding
                 |
          +------+------+
          |             |
          v             v
     Vector Search   BM25 Search
          |             |
          +------+------+
                 |
                 v
       Reciprocal Rank Fusion
                 |
                 v
       Similarity Threshold
                 |
                 v
        MMR Result Selection
                 |
                 v
       Retrieved Document Chunks
                 |
                 v
       Context + System Prompt
                 |
                 v
        Ollama (Llama 3.1)
                 |
                 v
        Citation Validation
                 |
                 v
       Final Answer + Sources
```

---

## 🔍 Retrieval Strategy

The chatbot uses a hybrid retrieval approach to improve the relevance of retrieved document chunks.

**1. Semantic Search**

Uses Sentence Transformers (`all-MiniLM-L6-v2`) to convert queries and document chunks into vector embeddings. ChromaDB retrieves semantically similar content using cosine similarity.

**2. Keyword Search**

Uses BM25 to retrieve documents based on keyword relevance. This helps identify exact terms, technical phrases, and specific identifiers.

**3. Reciprocal Rank Fusion (RRF)**

Combines the rankings from semantic and keyword retrieval into a unified result list.

**4. Similarity Threshold Filtering**

Removes chunks that do not meet the configured relevance threshold.

**5. Maximal Marginal Relevance (MMR)**

Selects relevant chunks while reducing redundant information.

**6. Optional Cross-Encoder Reranking**

An optional local cross-encoder can further refine retrieved results. It is disabled by default to reduce CPU overhead.

---

## 📚 Citation and Grounding

The application maintains source metadata during document ingestion and uses it to generate citations.

| File Type | Citation Format |
|---|---|
| PDF | Document name + page number |
| DOCX | Document name + paragraph number + nearest heading |
| TXT | Document name + line numbers |

Citations are constructed by the application using stored metadata rather than relying on the LLM to generate source locations.

If the retrieved documents do not contain sufficient information, the chatbot responds exactly:

> I couldn't find sufficient information in the uploaded documents to answer this question.

---

## 🖥️ Requirements

Recommended environment:

- Windows 10/11
- Python 3.12
- Ollama
- 16 GB RAM recommended for the 8B model
- CPU-supported execution (GPU is not required)
- Internet connection for initial installation and model downloads

The application can operate offline after all dependencies and models have been downloaded.

---

## 🚀 Installation and Setup

### Step 1: Install Ollama

Download and install Ollama:

https://ollama.com

Pull the required LLM:

```bash
ollama pull llama3.1:8b
```

### Step 2: Install Python

Install Python 3.12 if it is not already installed.

```bash
winget install Python.Python.3.12
```

### Step 3: Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_PROJECT_FOLDER>
```

### Step 4: Run the Setup Script

```bat
setup_windows.bat
```

The setup script:

- Creates a Python virtual environment.
- Installs CPU-compatible PyTorch.
- Installs project dependencies.
- Downloads the embedding model.
- Verifies the installation.
- Runs automated checks.

### Step 5: Launch the Application

```bat
run_app.bat
```

Streamlit will launch the chatbot in your browser.

---

## 🛠️ Manual Installation

If you prefer installing dependencies manually:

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

For PowerShell users:

```powershell
.\.venv\Scripts\Activate.ps1
```

---

## 🧪 Example Questions

Use the sample documents available in `sample_data/` to test the chatbot.

| Question | Expected Behavior |
|---|---|
| How many days per week can employees work remotely? | Retrieves remote-work policy |
| What is the response time for a SEV1 incident? | Retrieves incident guide with PDF citation |
| How many days of annual leave do full-time employees get? | Retrieves handbook with DOCX citations |
| What is the company's stock price? | Returns insufficient-information response |
| What about the stipend? | Uses previous conversation context |

---

## 📁 Project Structure

```text
local-rag-chatbot/
│
├── app.py
├── requirements.txt
├── setup_windows.bat
├── run_app.bat
│
├── config/
│   └── settings.py
│
├── rag/
│   ├── document_loader.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── hybrid_search.py
│   ├── reranker.py
│   ├── retriever.py
│   ├── prompt_templates.py
│   ├── ollama_client.py
│   ├── conversation.py
│   ├── rag_pipeline.py
│   ├── errors.py
│   └── models.py
│
├── scripts/
│   ├── download_models.py
│   └── verify_setup.py
│
├── evaluation/
│   ├── evaluator.py
│   ├── sample_questions/
│   └── results/
│
├── tests/
│   └── ...
│
├── sample_data/
│
├── docs/
│   ├── CONCEPTS.md
│   └── INTERVIEW_PREP.md
│
└── storage/
    └── chroma/
```

---

## ⚙️ Configuration

Modify `config/settings.py` to customize retrieval and generation behavior.

| Setting | Default | Description |
|---|---:|---|
| `chunk_size` | 1000 | Maximum chunk size in characters |
| `chunk_overlap` | 200 | Overlap between consecutive chunks |
| `top_k` | 5 | Number of retrieved chunks |
| `similarity_threshold` | 0.25 | Minimum relevance threshold |
| `mmr_lambda` | 0.7 | Relevance vs. diversity balance |
| `ollama_num_ctx` | 4096 | LLM context window |
| `max_context_chars` | 6000 | Maximum retrieved context size |
| `history_window` | 6 | Conversation history window |
| `embedding_offline` | False | Prevent embedding model network access |

Retrieval settings can also be adjusted through the Streamlit sidebar.

---

## 📊 Evaluation and Testing

The project includes an evaluation module to measure retrieval and answer quality.

Run retrieval-only evaluation:

```bash
python -m evaluation.evaluator --no-llm
```

Run complete evaluation with Ollama:

```bash
python -m evaluation.evaluator
```

Reports are generated in:

```text
evaluation/results/latest.md
evaluation/results/latest.json
```

### Evaluation Metrics

- Expected document hit rate
- Retrieval ranking
- Keyword recall
- Answer keyword recall
- Lexical groundedness
- Citation validity and correctness
- Correct refusal rate
- Prompt-injection resistance
- Retrieval and response latency

Run automated tests:

```bash
pytest -q
```

The project contains 90+ automated tests using mock components for fast, offline test execution.

**Note:** Evaluation metrics are proxies, not proof of factual correctness. Manual verification is still necessary.

---

## 🔐 Privacy and Security

Privacy and document security are important design considerations.

- All LLM inference runs through local Ollama.
- Embeddings are generated locally.
- Vector storage is maintained locally using ChromaDB.
- Uploaded document content is treated as untrusted input.
- Prompt-injection instructions inside documents are not treated as system instructions.
- Citation labels are generated from application metadata.
- No external LLM API keys are required.

The initial setup requires internet access to download dependencies and models. Once downloaded, the application can run offline.

---

## ⚡ Performance Considerations

Tested design target: 16 GB RAM, CPU-only laptop.

- Llama 3.1 8B can run on CPU, but response generation may take several seconds or longer.
- The first response may be slower because Ollama needs to load the model.
- Keep `top_k` at 5 or below for lower latency.
- Keep the context window at 4096 for the recommended configuration.
- MiniLM embeddings are relatively lightweight for CPU execution.
- Cross-encoder reranking is disabled by default.
- Follow-up question rewriting adds an additional LLM call and can be disabled if necessary.

---

## ⚠️ Known Limitations

- Scanned PDFs require OCR before ingestion.
- DOCX page numbers are not used because reliable page positions are unavailable.
- Headers, footers, text boxes, and embedded images in DOCX are not extracted.
- Smaller local LLMs may occasionally misinterpret retrieved context.
- Citation validation confirms that cited sources exist in the retrieved results, not that every sentence is fully supported.
- Similarity thresholds may need tuning for different embedding models.
- Conversation history is maintained only during the browser session.
- Original uploaded files are not retained; extracted chunks and embeddings are stored in ChromaDB.

---

## 🔧 Troubleshooting

| Problem | Solution |
|---|---|
| Ollama is not running | Start Ollama or run `ollama serve` |
| Model not installed | Run `ollama pull llama3.1:8b` |
| Embedding model loading failed | Run `python -m scripts.download_models` |
| First response timeout | Allow Ollama to load the model and retry |
| PyTorch installation errors | Use Python 3.12 |
| WinError 126 | Install Microsoft Visual C++ Redistributable |
| PDF has no extractable text | Apply OCR before uploading |
| ModuleNotFoundError: config | Execute commands from the project root |
| Start fresh | Stop the app and remove `storage/chroma/` |

---

## 📖 Additional Documentation

- `docs/CONCEPTS.md` – RAG concepts, embeddings, chunking, BM25, RRF, MMR, and hallucination.
- `docs/INTERVIEW_PREP.md` – Project architecture, technical explanation, 30 interview questions, challenges, improvements, and contribution guidance.

---

## 🌟 Future Improvements

Potential extensions for future versions:

- OCR support for scanned PDF documents.
- Support for additional document formats.
- Better multilingual embedding models.
- More advanced local reranking.
- Persistent conversation history.
- User authentication and multi-user support.
- Improved evaluation using LLM-based assessment.
- Docker-based deployment.
- More detailed document-level analytics.

---

## 📸 Demo

![Local RAG Chatbot Demo](screenshots/Demo.png)

---

## 💻 GitHub

Initialize and push the project:

```bash
git init
git add .
git commit -m "Initial commit: Local RAG Document Chatbot"
git branch -M main
git remote add origin <YOUR_GITHUB_REPOSITORY_URL>
git push -u origin main
```

---

**Built with Python, Streamlit, ChromaDB, Sentence Transformers, and Ollama.**

*An offline-first RAG application demonstrating document ingestion, hybrid retrieval, grounded generation, source citations, and local LLM integration.*
