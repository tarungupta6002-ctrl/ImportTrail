"""Deterministic reporting of circular local-file dependencies."""

from dataclasses import dataclass
from itertools import islice
from typing import Any

import networkx as nx

from importtrail.models import AnalysisResult


@dataclass(frozen=True, slots=True)
class CycleReport:
    """Canonical local-file cycles separated into runtime and type-only loops."""

    cycles: tuple[tuple[str, ...], ...]
    truncated: bool
    type_only_cycles: tuple[tuple[str, ...], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-safe cycle data (omitting empty type_only_cycles for backward compatibility)."""
        payload: dict[str, Any] = {
            "cycles": [list(cycle) for cycle in self.cycles],
            "truncated": self.truncated,
        }
        if self.type_only_cycles:
            payload["type_only_cycles"] = [list(cycle) for cycle in self.type_only_cycles]
        return payload


def _canonical_cycles(graph: nx.DiGraph, limit: int) -> tuple[tuple[tuple[str, ...], ...], bool]:
    found = list(islice(nx.simple_cycles(graph), limit + 1))
    canonical = []
    for cycle in found[:limit]:
        start = cycle.index(min(cycle))
        canonical.append(tuple(cycle[start:] + cycle[:start]))
    return tuple(sorted(canonical)), len(found) > limit


def _edge_has_runtime_occurrence(data: dict[str, Any]) -> bool:
    occurrences = data.get("occurrences")
    if not occurrences:
        return True
    return any(not occ.get("type_only", False) for occ in occurrences)


def find_cycles(
    result: AnalysisResult,
    limit: int = 100,
    *,
    include_type_only: bool = False,
) -> CycleReport:
    """Find at most *limit* directed cycles among scanned source files.

    By default, ``cycles`` contains only **runtime** circular dependencies
    (edges with at least one non-``type_only`` import/re-export/require).
    Loops that exist only because of TypeScript ``import type`` / ``export type``
    edges are reported separately under ``type_only_cycles`` so they are visible
    without producing false runtime cycle warnings.
    """
    if limit < 1:
        raise ValueError("Cycle limit must be positive")
    files = sorted(node for node, data in result.graph.nodes(data=True) if data.get("kind") == "file")
    file_set = set(files)

    full_graph = nx.DiGraph()
    full_graph.add_nodes_from(files)
    runtime_graph = nx.DiGraph()
    runtime_graph.add_nodes_from(files)

    for source, target, data in sorted(result.graph.edges(data=True)):
        if source not in file_set or target not in file_set:
            continue
        full_graph.add_edge(source, target)
        if _edge_has_runtime_occurrence(data):
            runtime_graph.add_edge(source, target)

    if include_type_only:
        all_cycles, truncated = _canonical_cycles(full_graph, limit)
        return CycleReport(all_cycles, truncated, ())

    runtime_cycles, runtime_truncated = _canonical_cycles(runtime_graph, limit)
    all_cycles, _ = _canonical_cycles(full_graph, limit)
    runtime_set = set(runtime_cycles)
    type_only_cycles = tuple(cycle for cycle in all_cycles if cycle not in runtime_set)
    return CycleReport(runtime_cycles, runtime_truncated, type_only_cycles)
