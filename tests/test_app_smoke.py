"""Smoke test: the Streamlit app starts, shows documents, answers and shows citations.

Uses Streamlit's built-in AppTest with the fake embedder / fake LLM, so it needs no
model download and no running Ollama.
"""

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

from config.settings import BASE_DIR  # noqa: E402
from tests.conftest import FakeEmbedder, FakeLLM  # noqa: E402

APP = str(BASE_DIR / "app.py")


@pytest.fixture
def app(monkeypatch, settings):
    import config.settings as cfg
    import rag.rag_pipeline as rp
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setattr(cfg, "get_settings", lambda: settings)
    monkeypatch.setattr(rp, "SentenceTransformerEmbedder", lambda s: FakeEmbedder())
    monkeypatch.setattr(rp, "OllamaClient", lambda s: FakeLLM("Three days per week [1]."))
    yield
    st.cache_resource.clear()


def test_app_starts_with_no_documents(app):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("Upload and process" in i.value for i in at.info)
    assert at.chat_input[0].disabled


def test_app_answers_with_citation(app, settings, txt_bytes):
    from rag.rag_pipeline import RAGPipeline

    seed = RAGPipeline(settings, embedder=FakeEmbedder(), llm=FakeLLM())
    assert seed.ingest_bytes("policy.txt", txt_bytes).status == "added"

    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert not at.chat_input[0].disabled

    at.chat_input[0].set_value("How many days per week can I work remotely?").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Three days per week [1]." in text
    assert "policy.txt" in text  # citation label shown
    assert len(at.session_state["memory"]) == 2

    # Clear chat button
    clear = next(b for b in at.sidebar.button if b.label == "Clear chat")
    clear.click().run()
    assert len(at.session_state["memory"]) == 0
