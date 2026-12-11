import json
from unittest.mock import MagicMock

import pytest
import requests

from rag.errors import (
    ModelNotInstalledError,
    OllamaNotRunningError,
    OllamaResponseError,
    OllamaTimeoutError,
)
from rag.ollama_client import OllamaClient, model_matches


def _stream(*objects):
    response = MagicMock()
    response.status_code = 200
    response.iter_lines.return_value = [json.dumps(o).encode() for o in objects]
    return response


def _client(settings, session):
    return OllamaClient(settings, session=session)


def test_model_matching():
    assert model_matches("llama3.1:8b", "llama3.1:8b")
    assert not model_matches("llama3.1:8b", "llama3.1:70b")
    assert model_matches("llama3.1", "llama3.1:8b")


def test_chat_streams_tokens_and_returns_text(settings):
    session = MagicMock()
    session.post.return_value = _stream(
        {"message": {"content": "Hel"}, "done": False},
        {"message": {"content": "lo"}, "done": False},
        {"message": {"content": ""}, "done": True},
    )
    tokens = []
    text = _client(settings, session).chat([{"role": "user", "content": "hi"}], on_token=tokens.append)
    assert text == "Hello" and tokens == ["Hel", "lo"]
    payload = session.post.call_args.kwargs["json"]
    assert payload["model"] == "llama3.1:8b" and payload["options"]["num_ctx"] == settings.ollama_num_ctx
    assert payload["keep_alive"] == settings.ollama_keep_alive


def test_connection_error_means_ollama_not_running(settings):
    session = MagicMock()
    session.post.side_effect = requests.exceptions.ConnectionError()
    with pytest.raises(OllamaNotRunningError) as info:
        _client(settings, session).chat([])
    assert "not running" in info.value.user_message


def test_404_means_model_not_installed(settings):
    session = MagicMock()
    response = MagicMock(status_code=404)
    session.post.return_value = response
    with pytest.raises(ModelNotInstalledError) as info:
        _client(settings, session).chat([])
    assert "ollama pull llama3.1:8b" in info.value.user_message


def test_error_line_in_stream_model_not_found(settings):
    session = MagicMock()
    session.post.return_value = _stream({"error": "model 'x' not found"})
    with pytest.raises(ModelNotInstalledError):
        _client(settings, session).chat([])


def test_timeout_is_reported(settings):
    session = MagicMock()
    session.post.side_effect = requests.exceptions.ReadTimeout()
    with pytest.raises(OllamaTimeoutError) as info:
        _client(settings, session).chat([])
    assert str(settings.ollama_timeout_seconds) in info.value.user_message


def test_timeout_while_streaming(settings):
    session = MagicMock()
    response = MagicMock(status_code=200)
    response.iter_lines.side_effect = requests.exceptions.ReadTimeout()
    session.post.return_value = response
    with pytest.raises(OllamaTimeoutError):
        _client(settings, session).chat([])


def test_server_error_and_empty_answer(settings):
    session = MagicMock()
    session.post.return_value = MagicMock(status_code=500, text="boom")
    with pytest.raises(OllamaResponseError):
        _client(settings, session).chat([])
    session.post.return_value = _stream({"message": {"content": ""}, "done": True})
    with pytest.raises(OllamaResponseError):
        _client(settings, session).chat([])


def test_health_variants(settings):
    session = MagicMock()
    ok = MagicMock()
    ok.json.return_value = {"models": [{"name": "llama3.1:8b"}]}
    session.get.return_value = ok
    assert _client(settings, session).health() == {
        "running": True, "model_installed": True,
        "message": "Ollama is running and 'llama3.1:8b' is installed.",
    }

    ok.json.return_value = {"models": [{"name": "mistral:7b"}]}
    health = _client(settings, session).health()
    assert health["running"] and not health["model_installed"] and "ollama pull" in health["message"]

    session.get.side_effect = requests.exceptions.ConnectionError()
    health = _client(settings, session).health()
    assert not health["running"] and "not running" in health["message"]
