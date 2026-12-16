"""Deterministic mocked embedding search and similarity contracts."""

from pathlib import Path

import pytest

from importtrail import analyze_repository
from importtrail.ml.models import Chunk, ModelIdentity
from importtrail.ml.search import find_similar_code, semantic_search


class FakeEmbeddings:
    @property
    def identity(self) -> ModelIdentity:
        return ModelIdentity("fake-code", "revision-1")

    def encode(self, texts: list[str]) -> list[list[float]]:
        mapping = {"query": [1.0, 0.0], "alpha": [1.0, 0.0],
                   "alpha copy": [0.9, 0.1], "beta": [0.0, 1.0]}
        return [mapping[text] for text in texts]


def _chunks() -> tuple[Chunk, ...]:
    return tuple(Chunk(name, f"{name}.ts", "function", name, 1, 1, text)
                 for name, text in (("a", "alpha"), ("b", "alpha copy"), ("c", "beta")))


def test_search_ranking_identity_and_real_graph_context(tmp_path: Path) -> None:
    (tmp_path / "a.ts").write_text("import './b';", encoding="utf-8")
    (tmp_path / "b.ts").write_text("", encoding="utf-8")
    report = semantic_search("query", _chunks(), FakeEmbeddings(),
                             analysis=analyze_repository(tmp_path))
    assert [hit.chunk.id for hit in report.hits] == ["a", "b", "c"]
    assert report.hits[0].graph_context["imports"] == ["b.ts"]
    assert report.to_dict()["revision"] == "revision-1"


def test_similarity_scores_are_candidates_and_exact_text_is_separate() -> None:
    chunks = _chunks() + (Chunk("d", "d.ts", "function", "d", 1, 1, "alpha"),)
    report = find_similar_code(chunks, FakeEmbeddings(), threshold=0.8)
    assert report.pairs[0].exact_text is True
    assert {pair.right.id for pair in report.pairs} >= {"b", "d"}
    assert "does not prove" in report.to_dict()["warning"]


def test_identical_nonzero_embeddings_meet_threshold_one() -> None:
    class IdenticalEmbeddings(FakeEmbeddings):
        def encode(self, texts: list[str]) -> list[list[float]]:
            return [[0.123456789, 0.987654321, 0.333333333] for _ in texts]

    chunks = _chunks()[:2]
    report = find_similar_code(chunks, IdenticalEmbeddings(), threshold=1.0)
    assert len(report.pairs) == 1
    assert report.pairs[0].score == 1.0
    assert report.pairs[0].exact_text is False


def test_similarity_limit_keeps_highest_scores_and_id_ties() -> None:
    class RankedEmbeddings(FakeEmbeddings):
        def encode(self, texts: list[str]) -> list[list[float]]:
            vectors = {"a": [1.0, 0.0], "b": [0.0, 1.0],
                       "c": [0.8, 0.6], "d": [1.0, 0.0], "e": [1.0, 0.0]}
            return [vectors[text] for text in texts]

    chunks = tuple(Chunk(text, f"{text}.ts", "function", text, 1, 1, text)
                   for text in "abcde")
    provider = RankedEmbeddings()
    full = find_similar_code(chunks, provider, threshold=-1.0, limit=100)
    limited = find_similar_code(chunks, provider, threshold=-1.0, limit=2)
    assert limited.pairs == full.pairs[:2]
    assert [(pair.left.id, pair.right.id) for pair in limited.pairs] == [("a", "d"), ("a", "e")]


def test_invalid_search_inputs_and_vectors() -> None:
    with pytest.raises(ValueError):
        semantic_search("", _chunks(), FakeEmbeddings())
    with pytest.raises(ValueError):
        find_similar_code(_chunks(), FakeEmbeddings(), threshold=1.1)
