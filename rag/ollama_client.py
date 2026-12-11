"""Stage 9 - talk to the local Ollama server over its REST API (http://localhost:11434).

Ollama runs the model on your machine. We call POST /api/chat with a list of messages
and read the streamed reply line by line (each line is a small JSON object holding the
next piece of text), so the UI can show words as they are produced.
"""

from __future__ import annotations

import json
from typing import Callable, Optional

import requests

from config.settings import Settings, get_settings
from rag.errors import (
    ModelNotInstalledError,
    OllamaNotRunningError,
    OllamaResponseError,
    OllamaTimeoutError,
)


def model_matches(wanted: str, installed: str) -> bool:
    """'llama3.1:8b' matches exactly; a name without a tag matches any tag."""
    if wanted == installed:
        return True
    if ":" not in wanted:
        return installed.split(":")[0] == wanted
    return False


class OllamaClient:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        session: Optional[requests.Session] = None,
    ):
        self.settings = settings or get_settings()
        self.base_url = self.settings.ollama_base_url.rstrip("/")
        self.model = self.settings.ollama_model
        self._session = session or requests.Session()

    # ----------------------------------------------------------------- status
    def list_models(self) -> list[str]:
        try:
            response = self._session.get(f"{self.base_url}/api/tags", timeout=5)
            response.raise_for_status()
        except requests.exceptions.ConnectionError as exc:
            raise OllamaNotRunningError(
                "Ollama is not running. Start the Ollama app (or run `ollama serve`) and try again."
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise OllamaTimeoutError("Ollama did not respond in time.") from exc
        except requests.exceptions.RequestException as exc:
            raise OllamaResponseError(f"Could not query Ollama: {exc}") from exc
        try:
            return [m.get("name", "") for m in response.json().get("models", [])]
        except ValueError as exc:
            raise OllamaResponseError("Ollama returned an unreadable response.") from exc

    def health(self) -> dict:
        """Never raises. {'running': bool, 'model_installed': bool, 'message': str}"""
        try:
            models = self.list_models()
        except OllamaNotRunningError as exc:
            return {"running": False, "model_installed": False, "message": exc.user_message}
        except Exception as exc:
            return {"running": False, "model_installed": False, "message": str(exc)}
        installed = any(model_matches(self.model, m) for m in models)
        message = (
            f"Ollama is running and '{self.model}' is installed."
            if installed
            else f"Ollama is running but model '{self.model}' is not installed. "
            f"Run: ollama pull {self.model}"
        )
        return {"running": True, "model_installed": installed, "message": message}

    # ------------------------------------------------------------------- chat
    def chat(
        self,
        messages: list[dict],
        on_token: Optional[Callable[[str], None]] = None,
        num_ctx: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "keep_alive": self.settings.ollama_keep_alive,
            "options": {
                "num_ctx": num_ctx or self.settings.ollama_num_ctx,
                "temperature": self.settings.ollama_temperature if temperature is None else temperature,
            },
        }
        try:
            response = self._session.post(
                f"{self.base_url}/api/chat",
                json=payload,
                stream=True,
                timeout=(5, self.settings.ollama_timeout_seconds),
            )
        except requests.exceptions.ConnectionError as exc:
            raise OllamaNotRunningError(
                "Ollama is not running. Start the Ollama app (or run `ollama serve`) and try again."
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise OllamaTimeoutError(self._timeout_message()) from exc
        except requests.exceptions.RequestException as exc:
            raise OllamaResponseError(f"Could not reach Ollama: {exc}") from exc

        try:
            if response.status_code == 404:
                raise ModelNotInstalledError(self._not_installed_message())
            if response.status_code >= 400:
                raise OllamaResponseError(
                    f"Ollama returned an error (HTTP {response.status_code}): {response.text[:200]}"
                )
            return self._read_stream(response, on_token)
        except requests.exceptions.Timeout as exc:
            raise OllamaTimeoutError(self._timeout_message()) from exc
        except requests.exceptions.ConnectionError as exc:
            raise OllamaResponseError("The connection to Ollama was interrupted.") from exc
        finally:
            response.close()

    def _read_stream(self, response, on_token: Optional[Callable[[str], None]]) -> str:
        parts: list[str] = []
        for raw in response.iter_lines():
            if not raw:
                continue
            try:
                data = json.loads(raw)
            except ValueError as exc:
                raise OllamaResponseError("Ollama sent an unreadable response.") from exc
            if "error" in data:
                message = str(data["error"])
                if "not found" in message.lower():
                    raise ModelNotInstalledError(self._not_installed_message())
                raise OllamaResponseError(f"Ollama error: {message}")
            token = data.get("message", {}).get("content", "")
            if token:
                parts.append(token)
                if on_token:
                    on_token(token)
            if data.get("done"):
                break
        text = "".join(parts).strip()
        if not text:
            raise OllamaResponseError("Ollama returned an empty answer.")
        return text

    def _not_installed_message(self) -> str:
        return f"Model '{self.model}' is not installed in Ollama. Run: ollama pull {self.model}"

    def _timeout_message(self) -> str:
        return (
            f"The model did not answer within {self.settings.ollama_timeout_seconds} seconds. "
            "On a CPU-only laptop the first answer can be slow while the model loads - "
            "try again, ask a shorter question, or lower 'Top-K'."
        )
