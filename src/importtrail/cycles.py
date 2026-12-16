"""Deterministic reporting of circular local-file dependencies."""

from dataclasses import dataclass
from itertools import islice
from typing import Any

import networkx as nx

from importtrail.models import AnalysisResult


@dataclass(frozen=True, slots=True)
class CycleReport:
    """Canonical local-file cycles and whether the result was truncated."""

    cycles: tuple[tuple[str, ...], ...]
    truncated: bool

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-safe cycle data."""
        return {"cycles": [list(cycle) for cycle in self.cycles], "truncated": self.truncated}


def find_cycles(result: AnalysisResult, limit: int = 100) -> CycleReport:
    """Find at most *limit* directed cycles among scanned source files.

    Each cycle starts at its lexicographically smallest file. Source nodes and
    edges are inserted in sorted order before enumeration, giving stable output
    for identical analysis results. External package nodes are excluded.
    """
    if limit < 1:
        raise ValueError("Cycle limit must be positive")
    graph = nx.DiGraph()
    files = sorted(node for node, data in result.graph.nodes(data=True) if data.get("kind") == "file")
    graph.add_nodes_from(files)
    graph.add_edges_from(sorted((source, target) for source, target in result.graph.edges() if source in graph and target in graph))
    found = list(islice(nx.simple_cycles(graph), limit + 1))
    canonical = []
    for cycle in found[:limit]:
        start = cycle.index(min(cycle))
        canonical.append(tuple(cycle[start:] + cycle[:start]))
    return CycleReport(tuple(sorted(canonical)), len(found) > limit)
