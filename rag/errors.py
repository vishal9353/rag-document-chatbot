"""Custom exceptions.

Every error carries a `user_message` that is safe and helpful to show in the UI,
so the application shows a clear message instead of crashing with a traceback.
"""


class RAGError(Exception):
    """Base class for all expected application errors."""

    def __init__(self, user_message: str):
        super().__init__(user_message)
        self.user_message = user_message


# ---- Documents ----
class DocumentLoadError(RAGError):
    pass


class UnsupportedFileTypeError(DocumentLoadError):
    pass


class FileTooLargeError(DocumentLoadError):
    pass


class EmptyDocumentError(DocumentLoadError):
    pass


class CorruptedDocumentError(DocumentLoadError):
    pass


# ---- Pipeline components ----
class EmbeddingError(RAGError):
    pass


class VectorStoreError(RAGError):
    pass


class RetrievalError(RAGError):
    pass


# ---- Ollama ----
class OllamaError(RAGError):
    pass


class OllamaNotRunningError(OllamaError):
    pass


class ModelNotInstalledError(OllamaError):
    pass


class OllamaTimeoutError(OllamaError):
    pass


class OllamaResponseError(OllamaError):
    pass
