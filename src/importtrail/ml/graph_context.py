"""Read-only file-level context from the existing dependency graph."""

from typing import Any

from importtrail.models import AnalysisResult


def file_graph_context(result: AnalysisResult, path: str) -> dict[str, Any]:
    """Return sorted relationships without adding or changing graph edges."""
    graph = result.graph
    if path not in graph or graph.nodes[path].get("kind") != "file":
        return {"imports": [], "dependents": []}
    return {
        "imports": sorted(graph.successors(path)),
        "dependents": sorted(node for node in graph.predecessors(path)
                             if graph.nodes[node].get("kind") == "file"),
    }
