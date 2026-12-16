"""Model adapter policy and inference tests without a real model download."""

import sys
from types import SimpleNamespace

import pytest

from importtrail.ml.embeddings import MLConfig, SentenceTransformerProvider, encode_vectors


def test_cache_only_loading_and_identity(monkeypatch) -> None:
    calls = []

    class FakeModel:
        def __init__(self, model: str, **kwargs) -> None:
            calls.append((model, kwargs))

        def encode(self, texts: list[str], **kwargs):
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        SimpleNamespace(SentenceTransformer=FakeModel))
    provider = SentenceTransformerProvider(MLConfig("chosen", "commit123"))
    assert provider.identity.to_dict() == {"model": "chosen", "revision": "commit123"}
    assert provider.encode(["code"]) == [[1.0, 0.0]]
    assert calls[0][1]["local_files_only"] is True
    assert calls[0][1]["trust_remote_code"] is False
    assert calls[0][1]["revision"] == "commit123"
    provider.encode(["more code"])
    assert len(calls) == 1


def test_explicit_download_and_model_failure(monkeypatch) -> None:
    def fail(model: str, **kwargs):
        assert kwargs["local_files_only"] is False
        raise OSError("unavailable")

    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        SimpleNamespace(SentenceTransformer=fail))
    with pytest.raises(RuntimeError, match="explicit opt-in"):
        SentenceTransformerProvider(MLConfig("chosen", "commit123", allow_download=True)).encode(["code"])
    with pytest.raises(ValueError):
        MLConfig(batch_size=0)


def test_shared_vector_helper_rejects_wrong_count() -> None:
    class WrongCount:
        def encode(self, texts: list[str]) -> list[list[float]]:
            return []

    with pytest.raises(ValueError, match="wrong number"):
        encode_vectors(WrongCount(), ["code"])  # type: ignore[arg-type]
