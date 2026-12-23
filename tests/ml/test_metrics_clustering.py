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


def test_long_function_reports_real_length_without_slice_duplicates(tmp_path: Path) -> None:
    from importtrail.ml.dashboard import dashboard_anomalies

    body = "\n".join(f"  const v{i} = {i};" for i in range(120))
    (tmp_path / "long.ts").write_text(
        f"export function bigCalc(total: number) {{\n{body}\n  return total;\n}}\n",
        encoding="utf-8",
    )
    chunks = chunk_repository(tmp_path).chunks
    assert any("#p" in c.id for c in chunks), "Expected chunking to split long function"

    # Even if retrieval chunks are passed directly, split slices must never emit findings.
    direct = detect_code_anomalies(chunks, MetricThresholds(lines=80, branches=10, nesting=4, parameters=8))
    assert direct.anomalies == ()

    # Dashboard anomaly analysis measures the intact 123-line declaration once.
    dash = dashboard_anomalies(tmp_path)
    line_findings = [a for a in dash["anomalies"] if a["metric"] == "lines"]
    assert len(line_findings) == 1
    finding = line_findings[0]
    assert finding["name"] == "bigCalc"
    assert finding["kind"] == "function"
    assert finding["value"] == 123
    assert finding["start_line"] == 1
    assert finding["end_line"] == 123
    assert "bigCalc" in finding["reason"]
    assert finding["suggestion"]
    assert dash["summary"]["declarations_measured"] == 1


def test_nested_callback_parameters_do_not_leak_to_outer_function(tmp_path: Path) -> None:
    from importtrail.ml.metrics import analyze_repository_anomalies

    (tmp_path / "nested.ts").write_text(
        "export function outer(x: number) {\n"
        "  function inner(a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) {\n"
        "    return a + b + c + d + e + f + g + h + i;\n"
        "  }\n"
        "  return inner(x, 1, 2, 3, 4, 5, 6, 7, 8);\n"
        "}\n",
        encoding="utf-8",
    )
    report, _ = analyze_repository_anomalies(
        tmp_path,
        [Path("nested.ts")],
        MetricThresholds(lines=80, branches=10, nesting=4, parameters=8),
    )
    param_findings = [a for a in report.anomalies if a.metric == "parameters"]
    assert [(a.name, a.value) for a in param_findings] == [("inner", 9)]


def test_class_does_not_double_count_method_branches(tmp_path: Path) -> None:
    from importtrail.ml.metrics import analyze_repository_anomalies

    (tmp_path / "cls.ts").write_text(
        "export class Service {\n"
        "  run(x: number) {\n"
        "    if (x === 1) return 1;\n"
        "    if (x === 2) return 2;\n"
        "    if (x === 3) return 3;\n"
        "    return 0;\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    report, _ = analyze_repository_anomalies(
        tmp_path,
        [Path("cls.ts")],
        MetricThresholds(lines=80, branches=2, nesting=4, parameters=8),
    )
    branch_findings = [a for a in report.anomalies if a.metric == "branches"]
    assert [(a.name, a.kind, a.value) for a in branch_findings] == [("run", "method", 3)]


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
