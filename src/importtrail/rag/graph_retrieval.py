"""Bounded graph context around real hybrid code-search results."""

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import networkx as nx

from importtrail.ml.embeddings import EmbeddingProvider
from importtrail.ml.models import Chunk
from importtrail.models import ImportKind, ImportRecord
from importtrail.rag.retrieval import _fresh_paths, retrieve
from importtrail.rag.storage import SQLiteIndex

TraversalDirection = Literal["dependencies", "dependents", "both"]


@dataclass(frozen=True, slots=True)
class GraphStep:
    """One traversed hop backed by a real local import occurrence."""

    from_path: str
    to_path: str
    direction: Literal["dependency", "dependent"]
    dependency_source: str
    dependency_target: str
    line: int
    specifier: str
    kind: ImportKind

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-safe graph evidence."""
        return {"from_path": self.from_path, "to_path": self.to_path,
                "direction": self.direction, "dependency_source": self.dependency_source,
                "dependency_target": self.dependency_target, "line": self.line,
                "specifier": self.specifier, "kind": self.kind}


@dataclass(frozen=True, slots=True)
class GraphRetrievalHit:
    """One deduplicated chunk with its seed and dependency chain."""

    chunk: Chunk
    rank: int
    score: float
    reason: Literal["hybrid_seed", "graph_context"]
    seed_chunk_id: str
    seed_rank: int
    hybrid_score: float
    dependency_path: tuple[str, ...]
    evidence: tuple[GraphStep, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return chunk source location, ranking, and graph evidence as JSON data."""
        return {"chunk": self.chunk.to_dict(), "rank": self.rank, "score": self.score,
                "reason": self.reason, "seed_chunk_id": self.seed_chunk_id,
                "seed_rank": self.seed_rank, "hybrid_score": self.hybrid_score,
                "dependency_path": list(self.dependency_path),
                "evidence": [step.to_dict() for step in self.evidence]}


@dataclass(frozen=True, slots=True)
class GraphRetrievalReport:
    """Hybrid seeds and bounded local graph context for one query."""

    query: str
    direction: TraversalDirection
    max_hops: int
    hits: tuple[GraphRetrievalHit, ...]
    stale_files: tuple[str, ...]
    configuration_stale: bool
    seed_count: int
    context_count: int

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-native report."""
        return {"query": self.query, "direction": self.direction,
                "max_hops": self.max_hops, "hits": [hit.to_dict() for hit in self.hits],
                "stale_files": list(self.stale_files),
                "configuration_stale": self.configuration_stale,
                "seed_count": self.seed_count, "context_count": self.context_count}


def _neighbors(graph: nx.DiGraph, path: str, direction: TraversalDirection,
               valid_paths: set[str]) -> list[tuple[str, Literal["dependency", "dependent"]]]:
    choices: set[tuple[str, Literal["dependency", "dependent"]]] = set()
    if direction in ("dependencies", "both"):
        choices.update((neighbor, "dependency") for neighbor in graph.successors(path)
                       if neighbor in valid_paths and graph.nodes[neighbor].get("kind") == "file")
    if direction in ("dependents", "both"):
        choices.update((neighbor, "dependent") for neighbor in graph.predecessors(path)
                       if neighbor in valid_paths and graph.nodes[neighbor].get("kind") == "file")
    return sorted(choices)


def _step(graph: nx.DiGraph, source: str, target: str,
          direction: Literal["dependency", "dependent"]) -> GraphStep | None:
    importer, dependency = (source, target) if direction == "dependency" else (target, source)
    occurrences = graph[importer][dependency].get("occurrences", ())
    local = [item for item in occurrences if not item.get("external")]
    if not local:
        return None
    occurrence = min(local, key=lambda item: (item["line"], item["specifier"], item["kind"]))
    return GraphStep(source, target, direction, importer, dependency,
                     occurrence["line"], occurrence["specifier"], occurrence["kind"])


def _adjacency_from_index(
    imports_by_file: dict[str, tuple[ImportRecord, ...]],
    valid_paths: set[str],
) -> tuple[
    dict[str, set[str]],
    dict[str, set[str]],
    dict[tuple[str, str], ImportRecord],
]:
    """Build bounded local dependency/dependent adjacency directly from SQLite imports."""
    deps: dict[str, set[str]] = defaultdict(set)
    rev: dict[str, set[str]] = defaultdict(set)
    best_edge: dict[tuple[str, str], ImportRecord] = {}
    for source, records in imports_by_file.items():
        if source not in valid_paths:
            continue
        for rec in records:
            if rec.resolution != "local" or not rec.target or rec.target not in valid_paths:
                continue
            target = rec.target
            deps[source].add(target)
            rev[target].add(source)
            key = (source, target)
            prev = best_edge.get(key)
            if prev is None or (rec.line, rec.specifier, rec.kind) < (prev.line, prev.specifier, prev.kind):
                best_edge[key] = rec
    return deps, rev, best_edge


def _sql_neighbors(
    path: str,
    direction: TraversalDirection,
    deps: dict[str, set[str]],
    rev: dict[str, set[str]],
    valid_paths: set[str],
) -> list[tuple[str, Literal["dependency", "dependent"]]]:
    choices: set[tuple[str, Literal["dependency", "dependent"]]] = set()
    if direction in ("dependencies", "both"):
        choices.update((neighbor, "dependency") for neighbor in deps.get(path, ()) if neighbor in valid_paths)
    if direction in ("dependents", "both"):
        choices.update((neighbor, "dependent") for neighbor in rev.get(path, ()) if neighbor in valid_paths)
    return sorted(choices)


def _sql_step(
    source: str,
    target: str,
    direction: Literal["dependency", "dependent"],
    best_edge: dict[tuple[str, str], ImportRecord],
) -> GraphStep | None:
    importer, dependency = (source, target) if direction == "dependency" else (target, source)
    rec = best_edge.get((importer, dependency))
    if rec is None:
        return None
    return GraphStep(source, target, direction, importer, dependency,
                     rec.line, rec.specifier, rec.kind)


def _candidate_key(hit: GraphRetrievalHit) -> tuple[Any, ...]:
    return (-hit.score, len(hit.evidence), hit.seed_rank, hit.dependency_path, hit.chunk.id)


def retrieve_graph(index: SQLiteIndex, query: str, provider: EmbeddingProvider | None = None, *,
                   direction: TraversalDirection = "both", max_hops: int = 2,
                   seed_limit: int = 5, context_limit: int = 20,
                   file_limit: int = 50, limit: int = 10) -> GraphRetrievalReport:
    """Expand hybrid or lexical seeds through SQLite-persisted local dependencies and dependents.

    When ``provider`` is ``None`` (hosted mode / no server ML), uses lexical seeds
    directly. ``file_limit`` bounds visited related files per seed and
    ``context_limit`` bounds returned graph chunks. Never re-analyzes the repo.
    """
    if direction not in ("dependencies", "dependents", "both"):
        raise ValueError("Unsupported graph traversal direction")
    if max_hops < 0 or seed_limit < 1 or context_limit < 0 or file_limit < 0 or limit < 1:
        raise ValueError("Graph retrieval limits are invalid")
    token = index.change_token()
    if provider is None:
        base = retrieve(index, query, mode="lexical", provider=None, limit=seed_limit, filter_stop_words=True)
    else:
        base = retrieve(index, query, mode="hybrid", provider=provider, limit=seed_limit)
    if base.configuration_stale or not base.hits:
        return GraphRetrievalReport(query, direction, max_hops, (), base.stale_files,
                                    base.configuration_stale, 0, 0)
    root = Path(index.metadata.repository_root)
    with index.snapshot():
        if index.needs_rebuild:
            return GraphRetrievalReport(query, direction, max_hops, (), (), True, 0, 0)
        files = index.list_files()
        valid_paths, stale = _fresh_paths(root, files)
        imports_by_file = index.list_all_imports()
        chunks_by_path: dict[str, list[Chunk]] = {}
        for chunk in index.list_chunks():
            if chunk.path in valid_paths:
                chunks_by_path.setdefault(chunk.path, []).append(chunk)
    if index.change_token() != token:
        raise RuntimeError("Index changed during graph retrieval; retry")
    stale.update(base.stale_files)
    deps, rev, best_edge = _adjacency_from_index(imports_by_file, valid_paths)
    seeds = [hit for hit in base.hits if hit.chunk.path in valid_paths]
    seed_ids = {hit.chunk.id for hit in seeds}
    seed_hits = [GraphRetrievalHit(hit.chunk, 0, hit.score, "hybrid_seed", hit.chunk.id,
                                   hit.rank, hit.score, (hit.chunk.path,), ()) for hit in seeds]
    context: dict[str, GraphRetrievalHit] = {}
    if max_hops and context_limit and file_limit:
        for seed in seeds:
            queue = deque([(seed.chunk.path, (seed.chunk.path,), ())])
            visited = {seed.chunk.path}
            while queue:
                current, route, steps = queue.popleft()
                if len(steps) >= max_hops:
                    continue
                for neighbor, movement in _sql_neighbors(current, direction, deps, rev, valid_paths):
                    if neighbor in visited or len(visited) - 1 >= file_limit:
                        continue
                    step = _sql_step(current, neighbor, movement, best_edge)
                    if step is None:
                        continue
                    visited.add(neighbor)
                    next_route = (*route, neighbor)
                    next_steps = (*steps, step)
                    queue.append((neighbor, next_route, next_steps))
                    for chunk in chunks_by_path.get(neighbor, ()):
                        if chunk.id in seed_ids:
                            continue
                        candidate = GraphRetrievalHit(
                            chunk, 0, seed.score / (len(next_steps) + 1),
                            "graph_context", seed.chunk.id, seed.rank, seed.score,
                            next_route, next_steps)
                        old = context.get(chunk.id)
                        if old is None or _candidate_key(candidate) < _candidate_key(old):
                            context[chunk.id] = candidate
    fresh_at_end, newly_stale = _fresh_paths(root, files)
    stale.update(newly_stale)
    fresh_seeds = [hit for hit in seed_hits
                   if all(path in fresh_at_end for path in hit.dependency_path)]
    ranked_context = sorted((hit for hit in context.values()
                             if all(path in fresh_at_end for path in hit.dependency_path)),
                            key=_candidate_key)[:context_limit]
    ranked = sorted([*fresh_seeds, *ranked_context], key=_candidate_key)[:limit]
    hits = tuple(replace(hit, rank=rank) for rank, hit in enumerate(ranked, 1))
    return GraphRetrievalReport(query, direction, max_hops, hits, tuple(sorted(stale)),
                                False, sum(hit.reason == "hybrid_seed" for hit in hits),
                                sum(hit.reason == "graph_context" for hit in hits))
