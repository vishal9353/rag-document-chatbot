import pytest
from pydantic import ValidationError

from config.settings import Settings, get_settings


def test_default_settings_are_valid():
    s = Settings()
    assert s.embedding_model_name == "all-MiniLM-L6-v2"
    assert s.ollama_model == "llama3.1:8b"
    assert s.chunk_overlap < s.chunk_size


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValidationError):
        Settings(chunk_size=500, chunk_overlap=500)


def test_invalid_top_k_rejected():
    with pytest.raises(ValidationError):
        Settings(top_k=0)


def test_similarity_threshold_must_be_between_0_and_1():
    with pytest.raises(ValidationError):
        Settings(similarity_threshold=1.5)


def test_invalid_chroma_collection_name_rejected():
    with pytest.raises(ValidationError):
        Settings(chroma_collection_name="x")
    with pytest.raises(ValidationError):
        Settings(chroma_collection_name="bad name!")


def test_ensure_directories_creates_folders(tmp_path):
    s = Settings(
        storage_dir=tmp_path / "storage",
        chroma_dir=tmp_path / "storage" / "chroma",
        upload_dir=tmp_path / "storage" / "uploads",
    )
    s.ensure_directories()
    assert s.chroma_dir.is_dir()
    assert s.upload_dir.is_dir()


def test_get_settings_returns_same_object():
    assert get_settings() is get_settings()
