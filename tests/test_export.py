"""Round-trip and safety tests for JSON and GraphML graph export."""

import json
import os
from pathlib import Path

import networkx as nx
import pytest

from importtrail import analyze_repository, export_graph, graph_to_dict
import importtrail.export as export_module


def _analysis(tmp_path: Path):
    (tmp_path / "a.ts").write_text(
        "import './b';\nexport * from './b';\nimport 'react';\nimport './missing';",
        encoding="utf-8",
    )
    (tmp_path / "b.ts").write_text("", encoding="utf-8")
    return analyze_repository(tmp_path)


def test_json_export_is_deterministic_and_uses_real_edges(tmp_path: Path) -> None:
    result = _analysis(tmp_path)
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"

    export_graph(result, first, "json")
    export_graph(result, second, "json")
    data = json.loads(first.read_text(encoding="utf-8"))

    assert first.read_bytes() == second.read_bytes()
    assert data == graph_to_dict(result)
    assert data["directed"] is True
    assert [(edge["source"], edge["target"]) for edge in data["edges"]] == [
        ("a.ts", "b.ts"), ("a.ts", "package:react"),
    ]
    assert len(data["edges"][0]["occurrences"]) == 2
    assert all("missing" not in edge["target"] for edge in data["edges"])


def test_graphml_round_trip_preserves_direction_and_occurrences(tmp_path: Path) -> None:
    result = _analysis(tmp_path)
    output = tmp_path / "graph.graphml"

    export_graph(result, output, "graphml")
    restored = nx.read_graphml(output)

    assert restored.is_directed()
    assert set(restored.nodes) == {"a.ts", "b.ts", "package:react"}
    assert set(restored.edges) == {("a.ts", "b.ts"), ("a.ts", "package:react")}
    assert restored.nodes["package:react"]["kind"] == "external"
    assert restored["a.ts"]["b.ts"]["occurrence_count"] == 2
    assert len(json.loads(restored["a.ts"]["b.ts"]["occurrences_json"])) == 2


def test_export_protects_existing_files_and_validates_output(tmp_path: Path) -> None:
    result = _analysis(tmp_path)
    output = tmp_path / "graph.json"
    output.write_text("original", encoding="utf-8")

    with pytest.raises(FileExistsError):
        export_graph(result, output, "json")
    assert output.read_text(encoding="utf-8") == "original"
    export_graph(result, output, "json", overwrite=True)
    assert json.loads(output.read_text(encoding="utf-8"))["directed"] is True
    with pytest.raises(ValueError, match="Unsupported"):
        export_graph(result, tmp_path / "graph.txt", "unknown")  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        export_graph(result, tmp_path / "missing" / "graph.json", "json")


@pytest.mark.parametrize("format", ["json", "graphml"])
def test_competing_export_cannot_replace_target(tmp_path: Path, monkeypatch, format: str) -> None:
    result = _analysis(tmp_path)
    output = tmp_path / f"graph.{format}"
    link = os.link

    def competing_create(source: Path, target: Path) -> None:
        target.write_text("competitor", encoding="utf-8")
        link(source, target)

    monkeypatch.setattr(export_module.os, "link", competing_create)
    with pytest.raises(FileExistsError):
        export_graph(result, output, format)  # type: ignore[arg-type]
    assert output.read_text(encoding="utf-8") == "competitor"
    assert not list(tmp_path.glob(f".{output.name}.*.tmp"))
