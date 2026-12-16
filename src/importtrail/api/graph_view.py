"""Adapt a core NetworkX graph for the interactive UI."""

from itertools import islice

import networkx as nx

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
    local_nodes = [node for node, data in graph.nodes(data=True) if data["kind"] == "file"]
    local_graph = graph.subgraph(local_nodes)
    found = list(islice(nx.simple_cycles(local_graph), MAX_CYCLES + 1))
    cycles = [list(_canonical_cycle(cycle)) for cycle in found[:MAX_CYCLES]]
    cycles.sort()
    return {
        "nodes": nodes,
        "edges": edges,
        "cycles": cycles,
        "cycles_truncated": len(found) > MAX_CYCLES,
    }


def _canonical_cycle(cycle: list[str]) -> tuple[str, ...]:
    """Rotate a directed cycle to start at its smallest path."""
    start = cycle.index(min(cycle))
    return tuple(cycle[start:] + cycle[:start])
