"""Metric explanations and deterministic clustering with fake embeddings."""

from pathlib import Path

import pytest

from importtrail.ml.chunking import chunk_repository
from importtrail.ml.metrics import MetricThresholds, detect_code_anomalies
from importtrail.ml.models import Chunk, ModelIdentity


class FakeEmbeddings:
    @property
    def identity(self) -> ModelIdentity:
        return ModelIdentity("fake-code", "r1")

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [{"a": [1.0, 0.0], "b": [0.9, 0.1],
                 "c": [0.0, 1.0], "d": [0.1, 0.9]}[text] for text in texts]


def test_explainable_metrics(tmp_path: Path) -> None:
    (tmp_path / "main.ts").write_text(
        "function check(a: number, b: number) {\n"
        "  if (a) { if (b) return true; }\n"
        "  return false;\n}\n", encoding="utf-8")
    chunks = chunk_repository(tmp_path).chunks
    report = detect_code_anomalies(chunks, MetricThresholds(lines=2, branches=1,
                                                              nesting=1, parameters=1))
    assert {finding.metric for finding in report.anomalies} == {
        "lines", "branches", "nesting", "parameters"}
    assert report.to_dict()["experimental"] is True
    assert all(finding.value > finding.threshold for finding in report.anomalies)


def test_else_if_chain_counts_branches_without_extra_nesting(tmp_path: Path) -> None:
    (tmp_path / "chain.js").write_text(
        "function choose(x) { if (x === 1) return 1; "
        "else if (x === 2) return 2; else if (x === 3) return 3; }",
        encoding="utf-8",
    )
    report = detect_code_anomalies(
        chunk_repository(tmp_path).chunks,
        MetricThresholds(lines=80, branches=2, nesting=1, parameters=8),
    )
    assert [(item.metric, item.value) for item in report.anomalies] == [("branches", 3)]


def test_clustering_is_seeded_and_records_model() -> None:
    pytest.importorskip("sklearn")
    from importtrail.ml.clustering import cluster_code

    chunks = tuple(Chunk(letter, f"{letter}.js", "function", letter, 1, 1, letter)
                   for letter in "abcd")
    first = cluster_code(chunks, FakeEmbeddings(), clusters=2)
    assert first == cluster_code(chunks, FakeEmbeddings(), clusters=2)
    assert {frozenset(group.chunk_ids) for group in first.clusters} == {
        frozenset(("a", "b")), frozenset(("c", "d"))}
    assert first.silhouette is not None
    assert first.to_dict()["revision"] == "r1"
    with pytest.raises(ValueError):
        cluster_code(chunks, FakeEmbeddings(), clusters=5)
