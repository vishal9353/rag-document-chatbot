"""Stage 10 - conversation memory and follow-up handling.

Conversation memory = the app keeps the earlier messages and sends a limited recent
window with each new question, because the LLM itself remembers nothing between calls.

Follow-ups like "explain that further" are useless as search queries, so we ask the LLM
to rewrite them into a standalone query using the recent history ("explain the remote
work approval process further"). Retrieval then runs on the rewritten query.
We only send a small window of history (not the whole chat) to save context.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from config.settings import Settings, get_settings
from rag.errors import RAGError
from rag.ollama_client import OllamaClient
from rag.prompt_templates import build_rewrite_messages, looks_like_followup


@dataclass
class Message:
    role: str  # "user" | "assistant"
    content: str
    meta: Optional[Any] = None  # RAGResponse for assistant messages (used by the UI)
    timestamp: float = field(default_factory=time.time)


class ConversationMemory:
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.messages: list[Message] = []
        self.conversation_id = uuid.uuid4().hex[:8]

    def add_user(self, content: str) -> None:
        self.messages.append(Message("user", content))

    def add_assistant(self, content: str, meta: Optional[Any] = None) -> None:
        self.messages.append(Message("assistant", content, meta))

    def recent(self, window: Optional[int] = None) -> list[Message]:
        n = self.settings.history_window if window is None else window
        return self.messages[-n:] if n > 0 else []

    def history_for_prompt(self, window: Optional[int] = None) -> list[dict]:
        return [{"role": m.role, "content": m.content} for m in self.recent(window)]

    def clear(self) -> None:
        """Clear chat history (keeps the same conversation id)."""
        self.messages.clear()

    def new_conversation(self) -> None:
        self.messages.clear()
        self.conversation_id = uuid.uuid4().hex[:8]

    def __len__(self) -> int:
        return len(self.messages)


class QueryRewriter:
    def __init__(self, llm: OllamaClient, settings: Optional[Settings] = None):
        self.llm = llm
        self.settings = settings or get_settings()

    def rewrite(
        self, question: str, memory: Optional[ConversationMemory], doc_names: Sequence[str] = ()
    ) -> str:
        """Return a standalone query. Falls back to the original question on any problem."""
        if (
            memory is None
            or not self.settings.rewrite_followups
            or len(memory) == 0
            or not looks_like_followup(question)
        ):
            return question
        try:
            messages = build_rewrite_messages(question, memory.history_for_prompt(4), doc_names)
            # Same num_ctx as the answer call: Ollama reloads the model if it changes.
            raw = self.llm.chat(messages, temperature=0.0)
        except RAGError:
            return question
        first_line = raw.strip().splitlines()[0].strip().strip('"').strip("'") if raw.strip() else ""
        if not first_line or len(first_line) > max(300, len(question) * 4):
            return question
        return first_line
