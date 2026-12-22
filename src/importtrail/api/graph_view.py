"""Adapt a core NetworkX graph for the interactive UI."""

from importtrail.cycles import find_cycles
from importtrail.models import AnalysisResult

MAX_CYCLES = 100


def graph_payload(result: AnalysisResult) -> dict[str, object]:
    """Return deterministic nodes, edges, and bounded local-file cycles."""
    graph = result.graph
    nodes = [
        {
            "id": node_id,
            "label": data.get("package", node_id) if data.get("kind") == "external" else node_id,
            "kind": data["kind"],
        }
        for node_id, data in sorted(graph.nodes(data=True))
    ]
    edges = [
        {"source": source, "target": target, "occurrences": data["occurrences"]}
        for source, target, data in sorted(graph.edges(data=True))
    ]
    report = find_cycles(result, limit=MAX_CYCLES)
    return {
        "nodes": nodes,
        "edges": edges,
        "cycles": [list(cycle) for cycle in report.cycles],
        "cycles_truncated": report.truncated,
        "type_only_cycles": [list(cycle) for cycle in report.type_only_cycles],
    }
