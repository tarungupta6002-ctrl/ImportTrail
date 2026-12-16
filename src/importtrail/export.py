"""Export actual dependency graphs without changing their relationships."""

import json
import os
from pathlib import Path
from tempfile import mkstemp
from typing import Any, Literal

import networkx as nx

from importtrail.models import AnalysisResult

GraphFormat = Literal["json", "graphml"]


def graph_to_dict(result: AnalysisResult) -> dict[str, Any]:
    """Return sorted, JSON-safe nodes and directed edges with occurrences."""
    graph = result.graph
    return {
        "directed": True,
        "nodes": [
            {"id": node, **dict(sorted(data.items()))}
            for node, data in sorted(graph.nodes(data=True))
        ],
        "edges": [
            {"source": source, "target": target, "occurrences": data["occurrences"]}
            for source, target, data in sorted(graph.edges(data=True))
        ],
    }


def _graphml_graph(result: AnalysisResult) -> nx.DiGraph:
    """Convert nested occurrence data to GraphML-compatible scalar fields."""
    graph = nx.DiGraph()
    for node, data in sorted(result.graph.nodes(data=True)):
        graph.add_node(node, kind=str(data["kind"]), package=str(data.get("package", "")))
    for source, target, data in sorted(result.graph.edges(data=True)):
        occurrences = data["occurrences"]
        graph.add_edge(
            source, target, occurrence_count=len(occurrences),
            occurrences_json=json.dumps(occurrences, sort_keys=True, separators=(",", ":")),
        )
    return graph


def export_graph(
    result: AnalysisResult, output: Path | str, format: GraphFormat, *, overwrite: bool = False
) -> Path:
    """Atomically write a JSON or GraphML graph export and return its path.

    Existing files are protected unless ``overwrite=True``. GraphML retains
    directed edges and stores repeated import occurrences as a JSON string.
    """
    if format not in ("json", "graphml"):
        raise ValueError(f"Unsupported graph format: {format}")
    target = Path(output)
    if not target.parent.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {target.parent}")
    if target.exists() and not overwrite:
        raise FileExistsError(f"Output file already exists: {target}")
    if target.is_dir():
        raise IsADirectoryError(f"Output path is a directory: {target}")

    descriptor, temporary_name = mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        if format == "json":
            temporary.write_text(json.dumps(graph_to_dict(result), indent=2) + "\n", encoding="utf-8")
        else:
            nx.write_graphml(_graphml_graph(result), temporary, encoding="utf-8")
        if overwrite:
            temporary.replace(target)
        else:
            os.link(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target
