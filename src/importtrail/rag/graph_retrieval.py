"""Bounded graph context around real hybrid code-search results."""

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from functools import lru_cache
import math
from pathlib import Path
import re
from typing import Any, Literal

import networkx as nx

from importtrail.ml.embeddings import EmbeddingProvider
from importtrail.ml.models import Chunk
from importtrail.models import ImportKind, ImportRecord
from importtrail.rag.retrieval import (
    _NON_PROD_INTENT_WORDS,
    _TEST_INTENT_WORDS,
    _TYPE_INTENT_WORDS,
    _concept_groups,
    _fresh_paths,
    _has_test_intent,
    _is_non_prod_path,
    _is_test_path,
    _is_type_only_path,
    _text_token_set,
    extract_query_terms,
    retrieve,
)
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
    symbol_docs: tuple[dict[str, Any], ...] = ()
    call_edges: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return chunk source location, ranking, and graph evidence as JSON data."""
        payload: dict[str, Any] = {
            "chunk": self.chunk.to_dict(), "rank": self.rank, "score": self.score,
            "reason": self.reason, "seed_chunk_id": self.seed_chunk_id,
            "seed_rank": self.seed_rank, "hybrid_score": self.hybrid_score,
            "dependency_path": list(self.dependency_path),
            "evidence": [step.to_dict() for step in self.evidence],
        }
        if self.symbol_docs:
            payload["symbol_docs"] = list(self.symbol_docs)
        if self.call_edges:
            payload["call_edges"] = list(self.call_edges)
        return payload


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
    hints_accepted: int = 0
    hints_rejected: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-native report."""
        payload: dict[str, Any] = {
            "query": self.query, "direction": self.direction,
            "max_hops": self.max_hops, "hits": [hit.to_dict() for hit in self.hits],
            "stale_files": list(self.stale_files),
            "configuration_stale": self.configuration_stale,
            "seed_count": self.seed_count, "context_count": self.context_count,
        }
        if self.hints_accepted or self.hints_rejected:
            payload["hints_accepted"] = self.hints_accepted
            payload["hints_rejected"] = self.hints_rejected
        return payload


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


_QUERY_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])|([A-Z]+)([A-Z][a-z])")
_STOP = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "in", "is", "it", "of", "on", "or", "the", "this", "to", "what",
    "where", "which", "with", "work", "works",
})


_QUERY_TERMS_CACHE_MAX_LEN = 512


def _compute_query_terms(text: str) -> frozenset[str]:
    out: set[str] = set()
    for raw in _QUERY_TOKEN_RE.findall(text):
        low = raw.lower()
        if len(low) >= 2 and low not in _STOP:
            out.add(low)
        # Skip camelCase regex work for pure lowercase/uppercase/digit tokens.
        if not raw.islower() and not raw.isupper():
            spaced = _CAMEL_RE.sub(r"\1\3 \2\4", raw)
        else:
            spaced = raw
        if "_" in spaced or " " in spaced:
            for piece in spaced.replace("_", " ").split():
                pl = piece.lower()
                if len(pl) >= 2 and pl not in _STOP:
                    out.add(pl)
    return frozenset(out)


@lru_cache(maxsize=2_048)
def _query_terms_cached(text: str) -> frozenset[str]:
    return _compute_query_terms(text)


def _query_terms(text: str) -> set[str]:
    # Never retain long source/chunk bodies as LRU cache keys on 512 MiB hosts.
    if len(text) > _QUERY_TERMS_CACHE_MAX_LEN:
        return set(_compute_query_terms(text))
    return set(_query_terms_cached(text))


def _hub_damp(degree: int) -> float:
    # Do not penalize normal 1-3 importer modules behind isolated 1-importer leaves;
    # apply logarithmic damping once a file becomes a real multi-caller hub.
    if degree <= 3:
        return 1.0
    return 1.0 / math.log2(2.0 + (degree - 3))


_IMPORT_START_RE = re.compile(r"^\s*(?:import\s|export\s+(?:type\s+)?(?:\*|\{))")
_FROM_SPEC_RE = re.compile(r"\bfrom\s+['\"]")


def _non_import_body(text: str) -> str:
    """Exclude import and re-export statement lines so importing a symbol doesn't masquerade as implementing it."""
    lines: list[str] = []
    in_import = False
    for line in text[:2000].splitlines():
        if in_import:
            if _FROM_SPEC_RE.search(line) or ";" in line:
                in_import = False
            continue
        if _IMPORT_START_RE.match(line):
            stripped = line.lstrip()
            if stripped.startswith("import "):
                if not _FROM_SPEC_RE.search(line) and "{" in line and "}" not in line:
                    in_import = True
                continue
            if _FROM_SPEC_RE.search(line):
                continue
            if "{" in line and "}" not in line:
                # Could be a multiline re-export block; keep lines if it never closes with `from`.
                in_import = True
                continue
        lines.append(line)
    return "\n".join(lines)


def _chunk_overlap(chunk: Chunk, qterms: set[str]) -> tuple[int, int]:
    if not qterms:
        return 0, 0
    name_hits = len(_query_terms(chunk.name or "") & qterms)
    body_hits = len(_query_terms(_non_import_body(chunk.text)) & qterms)
    return name_hits, body_hits


def _candidate_key(hit: GraphRetrievalHit) -> tuple[Any, ...]:
    return (-hit.score, len(hit.evidence), hit.seed_rank, hit.dependency_path, hit.chunk.id)


def retrieve_graph(index: SQLiteIndex, query: str, provider: EmbeddingProvider | None = None, *,
                   direction: TraversalDirection = "both", max_hops: int = 2,
                   seed_limit: int = 5, context_limit: int = 20,
                   file_limit: int = 50, limit: int = 10,
                   max_chunks_per_neighbor: int = 2,
                   seed_chunk_ids: tuple[str, ...] = (),
                   filter_stop_words: bool = True,
                   require_coverage: bool = False) -> GraphRetrievalReport:
    """Expand hybrid or lexical seeds through SQLite-persisted local dependencies and dependents.

    Preserves relevant original seed results ahead of expansion context, ranks
    neighbor files by verified call/link relevance with hub damping (no alphabetical
    bias), selects top called/relevant chunks per neighbor, and enforces per-file
    diversity. Works in hosted mode when ``provider`` is ``None``.
    """
    if direction not in ("dependencies", "dependents", "both"):
        raise ValueError("Unsupported graph traversal direction")
    if (max_hops < 0 or seed_limit < 1 or context_limit < 0
            or file_limit < 0 or limit < 1 or max_chunks_per_neighbor < 1):
        raise ValueError("Graph retrieval limits are invalid")
    token = index.change_token()
    if provider is None:
        base = retrieve(
            index, query, mode="lexical", provider=None, limit=seed_limit,
            filter_stop_words=filter_stop_words, require_coverage=require_coverage,
        )
    else:
        base = retrieve(index, query, mode="hybrid", provider=provider, limit=seed_limit)
    if base.configuration_stale:
        return GraphRetrievalReport(query, direction, max_hops, (), base.stale_files,
                                    True, 0, 0)
    if not base.hits:
        # Client hints may refine verified evidence but never replace it: IDs carry no proof of
        # relevance, and sharing one query word with a chunk does not make a question answerable.
        return GraphRetrievalReport(query, direction, max_hops, (), base.stale_files,
                                    False, 0, 0, 0, len(set(seed_chunk_ids)))
    root = Path(index.metadata.repository_root)
    with index.snapshot():
        if index.needs_rebuild:
            return GraphRetrievalReport(query, direction, max_hops, (), (), True, 0, 0)
        files = index.list_files()
        valid_paths, stale = _fresh_paths(root, files)
        imports_by_file = index.list_all_imports()
        file_links = index.list_all_file_links()
        symbol_docs_rows = index.list_all_symbol_docs()
        chunk_calls_rows = index.list_all_chunk_calls()
        chunks_by_path: dict[str, list[Chunk]] = {}
        chunks_by_id: dict[str, Chunk] = {}
        for chunk in index.list_chunks():
            if chunk.path in valid_paths:
                chunks_by_path.setdefault(chunk.path, []).append(chunk)
                chunks_by_id[chunk.id] = chunk
    if index.change_token() != token:
        raise RuntimeError("Index changed during graph retrieval; retry")
    stale.update(base.stale_files)
    deps, rev, best_edge = _adjacency_from_index(imports_by_file, valid_paths)
    # Enrich file adjacency with schema v3 derived links (reexport_of, test_of, dts_doc_of).
    link_kinds: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in file_links:
        src = str(row["source_path"])
        tgt = str(row["target_path"])
        if src not in valid_paths or tgt not in valid_paths:
            continue
        deps[src].add(tgt)
        rev[tgt].add(src)
        kind = str(row["kind"])
        link_kinds[(src, tgt)].add(kind)
        link_kinds[(tgt, src)].add(kind)
        key = (src, tgt)
        if key not in best_edge:
            best_edge[key] = ImportRecord(
                src, int(row["line"]), tgt,
                "reexport" if kind == "reexport_of" else "import",
                "local", tgt, (tgt,),
            )
    file_in_deg = {path: len(importers) for path, importers in rev.items()}
    # Index verified .d.ts docs by (runtime_path, symbol_name) and call edges by chunk id.
    docs_by_sym: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in symbol_docs_rows:
        rt = str(row["runtime_path"])
        doc_src = str(row["doc_source_path"])
        if rt in valid_paths and doc_src in valid_paths:
            docs_by_sym[(rt, str(row["symbol_name"]))].append({
                "doc_source_path": doc_src,
                "doc_line": int(row["doc_line"]),
                "doc_text": str(row["doc_text"]),
            })
    calls_from: dict[str, list[dict[str, Any]]] = defaultdict(list)
    calls_to: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in chunk_calls_rows:
        caller_id = str(row["caller_chunk_id"])
        callee_id = str(row["callee_chunk_id"])
        if caller_id not in chunks_by_id or callee_id not in chunks_by_id:
            continue
        edge = {
            "caller_chunk_id": caller_id,
            "callee_chunk_id": callee_id,
            "line": int(row["line"]),
            "via_symbol": str(row["via_symbol"]),
            "resolution": str(row["resolution"]),
        }
        calls_from[caller_id].append(edge)
        calls_to[callee_id].append(edge)

    qwords = {t.lower() for t in _QUERY_TOKEN_RE.findall(query)}
    qterms = _query_terms(query) | {t.lower() for t in extract_query_terms(query) if len(t) >= 2}
    concept_groups, _concept_labels = _concept_groups(query)
    wants_test = _has_test_intent(query, qwords) or bool(qterms & _TEST_INTENT_WORDS)
    wants_type = bool(qwords & _TYPE_INTENT_WORDS) or bool(qterms & _TYPE_INTENT_WORDS)
    wants_non_prod = bool(qwords & _NON_PROD_INTENT_WORDS)
    # Per-call memoization prevents repeatedly tokenizing the same chunks/paths across BFS hops and seeds.
    overlap_cache: dict[str, tuple[int, int]] = {}
    path_hits_cache: dict[str, int] = {}
    file_overlap_cache: dict[str, float] = {}

    def _cached_overlap(ch: Chunk) -> tuple[int, int]:
        cached = overlap_cache.get(ch.id)
        if cached is None:
            cached = _chunk_overlap(ch, qterms)
            overlap_cache[ch.id] = cached
        return cached

    def _cached_path_hits(path: str) -> int:
        cached = path_hits_cache.get(path)
        if cached is None:
            cached = len(_query_terms(path.replace("/", " ").replace(".", " ")) & qterms)
            path_hits_cache[path] = cached
        return cached

    def _cached_file_overlap(path: str) -> float:
        cached = file_overlap_cache.get(path)
        if cached is None:
            best = 0.0
            for ch in chunks_by_path.get(path, ()):
                nh, bh = _cached_overlap(ch)
                val = nh * 1.0 + bh * 0.25
                if val > best:
                    best = val
            cached = min(3.0, best)
            file_overlap_cache[path] = cached
        return cached

    def _direct_called_ids(seed_chunk_id: str) -> set[str]:
        ids: set[str] = set()
        if direction in ("dependencies", "both"):
            ids.update(e["callee_chunk_id"] for e in calls_from.get(seed_chunk_id, ()))
        if direction in ("dependents", "both"):
            ids.update(e["caller_chunk_id"] for e in calls_to.get(seed_chunk_id, ()))
        return ids

    def _neighbor_rank_key(
        current: str,
        neighbor: str,
        movement: Literal["dependency", "dependent"],
        seed_direct_paths: set[str],
    ) -> tuple[Any, ...]:
        score = 0.0
        if neighbor in seed_direct_paths:
            score += 4.0
        kinds = link_kinds.get((current, neighbor), set())
        if "reexport_of" in kinds:
            score += 1.5
        if "dts_doc_of" in kinds:
            score += 1.2 if not wants_type else 1.8
        if "test_of" in kinds:
            score += 1.5 if wants_test else 0.5
        score += 1.2 * min(3, _cached_path_hits(neighbor))
        score += _cached_file_overlap(neighbor)
        score *= _hub_damp(file_in_deg.get(neighbor, 0))
        return (-round(score, 6), neighbor, movement)

    def _select_neighbor_chunks(
        neighbor: str,
        seed_direct_ids: set[str],
        seed_ids: set[str],
    ) -> list[tuple[Chunk, float]]:
        candidates: list[tuple[tuple[Any, ...], Chunk, float]] = []
        for ch in chunks_by_path.get(neighbor, ()):
            if ch.id in seed_ids:
                continue
            is_direct = ch.id in seed_direct_ids
            nh, bh = _cached_overlap(ch)
            kind_bonus = 0.8 if ch.kind in ("function", "method") else 0.4 if ch.kind == "class" else 0.0
            rel = (5.0 if is_direct else 0.0) + nh * 2.0 + min(3.0, bh * 0.5) + kind_bonus
            # Normalized multiplier keeps context chunks ranked by call/query relevance.
            mult = 1.0 + min(0.6, rel * 0.08)
            candidates.append(((-rel, ch.start_line, ch.id), ch, mult))
        candidates.sort(key=lambda item: item[0])
        return [(ch, mult) for _k, ch, mult in candidates[:max_chunks_per_neighbor]]

    def _attach_v3_meta(hit: GraphRetrievalHit) -> GraphRetrievalHit:
        sym_docs = tuple(docs_by_sym.get((hit.chunk.path, hit.chunk.name or ""), ()))
        edges: list[dict[str, Any]] = []
        if direction in ("dependencies", "both"):
            edges.extend(calls_from.get(hit.chunk.id, ()))
        if direction in ("dependents", "both"):
            edges.extend(calls_to.get(hit.chunk.id, ()))
        if not sym_docs and not edges:
            return hit
        return replace(hit, symbol_docs=sym_docs, call_edges=tuple(edges))

    seeds = [hit for hit in base.hits if hit.chunk.path in valid_paths]
    seed_ids = {hit.chunk.id for hit in seeds}
    seed_hits = [GraphRetrievalHit(hit.chunk, 0, hit.score, "hybrid_seed", hit.chunk.id,
                                   hit.rank, hit.score, (hit.chunk.path,), ()) for hit in seeds]
    # Merge validated client-supplied hint chunk IDs strictly against fresh repo chunks
    # AND require query-concept relevance so unrelated/adversarial hints cannot bypass safeguards.
    hints_accepted = 0
    hints_rejected = 0
    if seed_chunk_ids and seed_hits:
        base_top_score = seed_hits[0].score
        hint_rank = len(seed_hits) + 1
        for raw_id in dict.fromkeys(seed_chunk_ids[:20]):
            if raw_id in seed_ids:
                hints_accepted += 1
                continue
            chunk = chunks_by_id.get(raw_id)
            if chunk is None or chunk.path not in valid_paths:
                hints_rejected += 1
                continue
            if concept_groups:
                hint_toks = _text_token_set(f"{chunk.path} {chunk.name or ''} {chunk.text[:4500]}")
                matches_concept = any(bool(group & hint_toks) for group in concept_groups)
                if not matches_concept:
                    hints_rejected += 1
                    continue
            hints_accepted += 1
            score = max(0.01, base_top_score * 0.92)
            seed_hits.append(GraphRetrievalHit(
                chunk, 0, score, "hybrid_seed", chunk.id, hint_rank, score, (chunk.path,), ()
            ))
            seed_ids.add(chunk.id)
            hint_rank += 1
    context: dict[str, GraphRetrievalHit] = {}
    if max_hops and context_limit and file_limit:
        for seed in seed_hits:
            seed_direct_ids = _direct_called_ids(seed.chunk.id)
            seed_direct_paths = {chunks_by_id[cid].path for cid in seed_direct_ids if cid in chunks_by_id}
            queue = deque([(seed.chunk.path, (seed.chunk.path,), ())])
            visited = {seed.chunk.path}
            while queue:
                current, route, steps = queue.popleft()
                if len(steps) >= max_hops:
                    continue
                raw_neighbors = _sql_neighbors(current, direction, deps, rev, valid_paths)
                ordered_neighbors = sorted(
                    raw_neighbors,
                    key=lambda item: _neighbor_rank_key(current, item[0], item[1], seed_direct_paths),
                )
                for neighbor, movement in ordered_neighbors:
                    if neighbor in visited or len(visited) - 1 >= file_limit:
                        continue
                    step = _sql_step(current, neighbor, movement, best_edge)
                    if step is None:
                        continue
                    visited.add(neighbor)
                    next_route = (*route, neighbor)
                    next_steps = (*steps, step)
                    queue.append((neighbor, next_route, next_steps))
                    hop_direct = seed_direct_ids if len(next_steps) == 1 else set()
                    damp = _hub_damp(file_in_deg.get(neighbor, 0))
                    for chunk, rel_mult in _select_neighbor_chunks(neighbor, hop_direct, seed_ids):
                        ctx_score = (seed.score / (len(next_steps) + 1)) * rel_mult * (0.65 + 0.35 * damp)
                        candidate = GraphRetrievalHit(
                            chunk, 0, ctx_score,
                            "graph_context", seed.chunk.id, seed.seed_rank, seed.score,
                            next_route, next_steps)
                        old = context.get(chunk.id)
                        if old is None or _candidate_key(candidate) < _candidate_key(old):
                            context[chunk.id] = candidate
    # Track verified direct callees from seeds — INCLUDING same-file local calls —
    # strictly gated on query-concept relevance so generic utilities are never promoted.
    seed_callers_by_callee: dict[str, set[str]] = defaultdict(set)
    seed_call_counts_by_callee: dict[str, int] = defaultdict(int)
    top_seed_id_for_callees = (
        sorted(seed_hits, key=lambda h: (h.seed_rank, h.chunk.id))[0].chunk.id
        if seed_hits else None
    )
    direct_callee_hits: dict[str, GraphRetrievalHit] = {}
    if direction in ("dependencies", "both"):
        for seed in seed_hits:
            for edge in calls_from.get(seed.chunk.id, ()):
                callee_id = edge["callee_chunk_id"]
                if callee_id in seed_ids or callee_id not in chunks_by_id:
                    continue
                seed_callers_by_callee[callee_id].add(seed.chunk.id)
                seed_call_counts_by_callee[callee_id] += 1
                if callee_id not in direct_callee_hits:
                    callee_chunk = chunks_by_id[callee_id]
                    same_file = callee_chunk.path == seed.chunk.path
                    step_obj = None if same_file else _sql_step(seed.chunk.path, callee_chunk.path, "dependency", best_edge)
                    route_tuple = (callee_chunk.path,) if same_file else (seed.chunk.path, callee_chunk.path)
                    steps_tuple = () if step_obj is None else (step_obj,)
                    direct_callee_hits[callee_id] = GraphRetrievalHit(
                        callee_chunk, 0, seed.score * 0.85, "graph_context",
                        seed.chunk.id, seed.seed_rank, seed.score, route_tuple, steps_tuple,
                    )

    def _is_relevant_promoted_callee(chunk: Chunk) -> bool:
        if _is_test_path(chunk.path) and not wants_test:
            return False
        if _is_type_only_path(chunk.path) and not wants_type:
            return False
        if _is_non_prod_path(chunk.path) and not wants_non_prod:
            return False
        if not qterms:
            return False
        name_hit = bool(chunk.name and (_query_terms(chunk.name) & qterms))
        if not name_hit and chunk.name:
            # Allow stem-aligned symbol matches (e.g. "finalize" matching "finalizing"/"finaliz").
            name_toks = _text_token_set(chunk.name)
            name_hit = any(bool(g & name_toks) for g in concept_groups)
        path_hit = _cached_path_hits(chunk.path) > 0
        caller_set = seed_callers_by_callee.get(chunk.id, ())
        # Shared callee called by >= 2 distinct seeds with name or path match.
        if len(caller_set) >= 2 and (name_hit or path_hit):
            return True
        # Direct callee of the #1 seed whose own symbol name matches a query concept.
        if (
            top_seed_id_for_callees is not None
            and top_seed_id_for_callees in caller_set
            and name_hit
            and chunk.kind in ("function", "method", "class")
        ):
            return True
        return False

    shared_callee_ids = {
        cid for cid in seed_callers_by_callee
        if cid in chunks_by_id and _is_relevant_promoted_callee(chunks_by_id[cid])
    }

    fresh_at_end, newly_stale = _fresh_paths(root, files)
    stale.update(newly_stale)
    fresh_seeds = [hit for hit in seed_hits
                   if all(path in fresh_at_end for path in hit.dependency_path)]
    # Collect top verified relevant callees (cross-file from context OR same-file direct calls).
    promoted_pool: dict[str, GraphRetrievalHit] = {}
    for cid in shared_callee_ids:
        cand = context.get(cid) or direct_callee_hits.get(cid)
        if cand is not None and all(path in fresh_at_end for path in cand.dependency_path):
            promoted_pool[cid] = cand
    shared_callee_hits = sorted(
        promoted_pool.values(),
        key=lambda h: (
            -len(seed_callers_by_callee.get(h.chunk.id, ())),
            -seed_call_counts_by_callee.get(h.chunk.id, 0),
            _candidate_key(h),
        ),
    )[:2]
    # When user explicitly asks for callers/usages (`direction == "dependents"`),
    # promote verified callers of the #1 seed (from either context or other seeds)
    # ahead of the definition without losing the definition.
    promoted_caller_hits: list[GraphRetrievalHit] = []
    if direction == "dependents" and fresh_seeds:
        all_seeds_tmp = sorted(fresh_seeds, key=lambda h: (h.seed_rank, h.chunk.id))
        top_seed_id = all_seeds_tmp[0].chunk.id
        candidate_pool: dict[str, GraphRetrievalHit] = {
            h.chunk.id: h for h in all_seeds_tmp[1:]
        }
        for cid, hit in context.items():
            candidate_pool.setdefault(cid, hit)
        verified_caller_ids = {
            edge["caller_chunk_id"] for edge in calls_to.get(top_seed_id, ())
            if edge["caller_chunk_id"] in candidate_pool
        }
        if verified_caller_ids:
            promoted_caller_hits = sorted(
                (
                    candidate_pool[cid] for cid in verified_caller_ids
                    if all(path in fresh_at_end for path in candidate_pool[cid].dependency_path)
                    and (wants_test or not _is_test_path(candidate_pool[cid].chunk.path))
                    and (wants_type or not _is_type_only_path(candidate_pool[cid].chunk.path))
                ),
                key=_candidate_key,
            )[:2]
    promoted_hits = promoted_caller_hits if promoted_caller_hits else shared_callee_hits
    promoted_ids = {hit.chunk.id for hit in promoted_hits}
    # Preserve top seeds (excluding any already placed in promoted_hits);
    # reserve slots within the final limit for promoted callees/callers.
    all_seeds_sorted = [
        h for h in sorted(fresh_seeds, key=lambda h: (h.seed_rank, h.chunk.id))
        if h.chunk.id not in promoted_ids
    ]
    seed_budget = max(1, limit - len(promoted_hits)) if (promoted_hits and limit >= 3) else limit
    kept_seeds = all_seeds_sorted[:seed_budget]
    remaining_slots = max(0, limit - len(kept_seeds) - len(promoted_hits))
    # Enforce per-file diversity across final graph_context results deterministically.
    ranked_context_all = sorted((hit for hit in context.values()
                                 if hit.chunk.id not in promoted_ids
                                 and all(path in fresh_at_end for path in hit.dependency_path)),
                                key=_candidate_key)
    diverse_context: list[GraphRetrievalHit] = []
    per_file_count: dict[str, int] = defaultdict(int)
    for hit in promoted_hits:
        per_file_count[hit.chunk.path] += 1
    for hit in ranked_context_all:
        if len(diverse_context) >= min(context_limit, remaining_slots):
            break
        if per_file_count[hit.chunk.path] >= max_chunks_per_neighbor:
            continue
        diverse_context.append(hit)
        per_file_count[hit.chunk.path] += 1
    # Place promoted callers ahead of definition seed when asking for usages/callers;
    # otherwise place shared relevant callees right after the #1 seed.
    if promoted_caller_hits and kept_seeds:
        ranked = [*promoted_caller_hits, *kept_seeds, *diverse_context]
    elif shared_callee_hits and kept_seeds:
        ranked = [kept_seeds[0], *shared_callee_hits, *kept_seeds[1:], *diverse_context]
    else:
        ranked = [*kept_seeds, *promoted_hits, *diverse_context]
    hits = tuple(_attach_v3_meta(replace(hit, rank=rank)) for rank, hit in enumerate(ranked, 1))
    return GraphRetrievalReport(query, direction, max_hops, hits, tuple(sorted(stale)),
                                False, sum(hit.reason == "hybrid_seed" for hit in hits),
                                sum(hit.reason == "graph_context" for hit in hits),
                                hints_accepted, hints_rejected)
