"""Streamlit user interface (Stages 11-12).

Run:  streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from config.settings import get_settings
from rag.conversation import ConversationMemory
from rag.document_loader import validate_file
from rag.errors import RAGError
from rag.models import RAGResponse, RetrievalConfig
from rag.rag_pipeline import RAGPipeline
from rag.retriever import config_from_settings

st.set_page_config(page_title="Local RAG Document Chatbot", page_icon="📚", layout="wide")

settings = get_settings()


@st.cache_resource(show_spinner="Starting up...")
def get_pipeline() -> RAGPipeline:
    """One pipeline for the whole app (loads the embedding model once, lazily)."""
    return RAGPipeline(settings)


def init_state() -> None:
    st.session_state.setdefault("memory", ConversationMemory(settings))
    st.session_state.setdefault("uploader_key", 0)
    st.session_state.setdefault("ingest_log", [])
    st.session_state.setdefault("scope_ids", [])


# --------------------------------------------------------------------- rendering
def render_response_details(response: RAGResponse) -> None:
    if response.citations:
        st.markdown("**Sources**")
        for c in response.citations:
            st.markdown(f"- **[{c.index}]** {c.label}")
    for warning in response.warnings:
        st.warning(warning)

    if response.retrieved:
        with st.expander(
            f"Retrieved context ({len(response.retrieved)} chunks, "
            f"{response.included_count} sent to the model)"
        ):
            if response.search_query != response.question:
                st.caption(f"Search query used (rewritten from your follow-up): *{response.search_query}*")
            for i, item in enumerate(response.retrieved, start=1):
                sent = "sent to model" if i <= response.included_count else "not sent (context limit)"
                st.markdown(f"**[{i}] {item.chunk.citation_label}** — {sent}")
                scores = [f"similarity {item.similarity:.2f}"]
                if item.semantic_rank:
                    scores.append(f"semantic rank {item.semantic_rank}")
                if item.keyword_rank:
                    scores.append(f"keyword rank {item.keyword_rank}")
                if item.rrf_score:
                    scores.append(f"RRF {item.rrf_score:.4f}")
                if item.rerank_score is not None:
                    scores.append(f"reranker {item.rerank_score:.2f}")
                st.caption(" · ".join(scores))
                st.text(item.chunk.text)
                st.divider()
    t = response.timings
    if t:
        st.caption(
            f"Time: total {t.get('total_s', 0)}s · retrieval {t.get('retrieval_s', 0)}s · "
            f"generation {t.get('generation_s', 0)}s"
        )


def render_history() -> None:
    for message in st.session_state.memory.messages:
        with st.chat_message(message.role):
            st.markdown(message.content)
            if message.role == "assistant" and isinstance(message.meta, RAGResponse):
                render_response_details(message.meta)


# ----------------------------------------------------------------------- sidebar
def sidebar(pipeline: RAGPipeline) -> RetrievalConfig:
    with st.sidebar:
        st.title("📚 Documents")

        health = pipeline.health()
        if health["running"] and health["model_installed"]:
            st.success(f"Ollama ready · {settings.ollama_model}", icon="✅")
        else:
            st.error(health["message"], icon="⚠️")

        files = st.file_uploader(
            "Upload PDF, DOCX or TXT",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            key=f"uploader_{st.session_state.uploader_key}",
            help=f"Max {settings.max_file_size_mb} MB per file. Files are processed on your computer only.",
        )
        if files and st.button("Process documents", type="primary", use_container_width=True):
            log: list[tuple[str, str]] = []
            progress = st.progress(0.0, text="Processing...")
            for i, uploaded in enumerate(files, start=1):
                progress.progress((i - 1) / len(files), text=f"Processing {uploaded.name} ({i}/{len(files)})")
                try:
                    validate_file(uploaded.name, uploaded.size, settings)
                except RAGError as exc:
                    log.append(("failed", exc.user_message))
                    continue
                result = pipeline.ingest_bytes(uploaded.name, uploaded.getvalue())
                log.append((result.status, result.message))
            progress.empty()
            st.session_state.ingest_log = log
            st.session_state.uploader_key += 1  # clears the uploader
            st.rerun()

        for status, message in st.session_state.ingest_log:
            {"added": st.success, "updated": st.success, "duplicate": st.info, "failed": st.error}[status](message)

        st.subheader("Indexed documents")
        try:
            docs = pipeline.list_documents()
        except RAGError as exc:
            docs = []
            st.error(exc.user_message)
        if not docs:
            st.caption("No documents yet. Upload some above.")
        for doc in docs:
            cols = st.columns([5, 1])
            detail = f"{doc.file_type.upper()} · {doc.chunk_count} chunks"
            if doc.page_count:
                detail += f" · {doc.page_count} pages"
            if doc.size_bytes:
                detail += f" · {doc.size_bytes / 1024:.0f} KB"
            cols[0].markdown(f"**{doc.name}**  \n{detail}")
            if cols[1].button("🗑", key=f"del_{doc.doc_id}", help=f"Remove {doc.name}"):
                try:
                    pipeline.remove_document(doc.doc_id)
                    st.session_state.ingest_log = []
                except RAGError as exc:
                    st.error(exc.user_message)
                st.rerun()

        if docs:
            names = {d.doc_id: d.name for d in docs}
            st.session_state.scope_ids = [i for i in st.session_state.scope_ids if i in names]
            st.multiselect(
                "Search only in (empty = all)",
                options=list(names),
                format_func=lambda i: names[i],
                key="scope_ids",
            )

        st.divider()
        st.subheader("Retrieval settings")
        defaults = config_from_settings(settings)
        mode = st.selectbox(
            "Search mode",
            ["hybrid", "semantic", "keyword"],
            index=["hybrid", "semantic", "keyword"].index(defaults.mode),
            help="hybrid = semantic + BM25 keywords merged with Reciprocal Rank Fusion",
        )
        top_k = st.slider("Top-K chunks", 1, 10, defaults.top_k)
        threshold = st.slider("Similarity threshold", 0.0, 0.9, float(defaults.similarity_threshold), 0.05,
                              help="Chunks less similar than this to the question are dropped.")
        use_mmr = st.checkbox("Diversify results (MMR)", value=defaults.use_mmr)
        mmr_lambda = st.slider("MMR relevance vs diversity", 0.0, 1.0, float(defaults.mmr_lambda), 0.05,
                               disabled=not use_mmr, help="1.0 = only relevance, lower = more variety")
        use_ce = st.checkbox("Cross-encoder reranker (slower, downloads a model)", value=defaults.use_cross_encoder)

        st.divider()
        st.subheader("Conversation")
        c1, c2 = st.columns(2)
        if c1.button("Clear chat", use_container_width=True):
            st.session_state.memory.clear()
            st.rerun()
        if c2.button("New chat", use_container_width=True):
            st.session_state.memory.new_conversation()
            st.session_state.scope_ids = []
            st.rerun()
        st.caption(f"Conversation {st.session_state.memory.conversation_id} · "
                   f"{len(st.session_state.memory)} messages · last {settings.history_window} sent to the model")

    return RetrievalConfig(
        mode=mode,  # type: ignore[arg-type]
        top_k=top_k,
        candidate_pool=defaults.candidate_pool,
        similarity_threshold=threshold,
        rrf_k=defaults.rrf_k,
        use_mmr=use_mmr,
        mmr_lambda=mmr_lambda,
        use_cross_encoder=use_ce,
    )


# -------------------------------------------------------------------------- main
def main() -> None:
    init_state()
    pipeline = get_pipeline()
    config = sidebar(pipeline)

    st.title("Local RAG Document Chatbot")
    st.caption("Ask questions about your documents. Everything runs on this computer: "
               "local embeddings, ChromaDB and Ollama.")

    render_history()

    try:
        has_docs = bool(pipeline.list_documents())
    except RAGError:
        has_docs = False
    if not has_docs:
        st.info("Upload and process at least one document in the sidebar to start chatting.")

    question = st.chat_input("Ask a question about your documents", disabled=not has_docs)
    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        placeholder = st.empty()
        buffer: list[str] = []

        def on_token(token: str) -> None:
            buffer.append(token)
            placeholder.markdown("".join(buffer) + "▌")

        try:
            with st.spinner("Searching documents and generating the answer (on a CPU the first answer can take a minute)..."):
                response = pipeline.ask(
                    question,
                    memory=st.session_state.memory,
                    config=config,
                    doc_ids=st.session_state.scope_ids or None,
                    on_token=on_token,
                )
            placeholder.markdown(response.answer)
            render_response_details(response)
        except RAGError as exc:
            placeholder.empty()
            st.error(exc.user_message)
        except Exception as exc:  # never show a raw traceback to the user
            placeholder.empty()
            st.error(f"Something unexpected went wrong: {exc}")


main()
