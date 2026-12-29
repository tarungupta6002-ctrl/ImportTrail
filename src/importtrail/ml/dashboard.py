"""Bounded Studio ML operations backed by the existing incremental SQLite index."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import threading
from typing import Iterator

from importtrail.ml.clustering import cluster_code
from importtrail.ml.embeddings import EmbeddingProvider
from importtrail.ml.lexical import cluster_lexical, find_similar_lexical
from importtrail.ml.metrics import analyze_repository_anomalies
from importtrail.ml.models import Chunk, ModelIdentity
from importtrail.ml.search import find_similar_code
from importtrail.rag.indexing import IndexBudgetError, IndexReport, open_lexical_index, open_repository_index
from importtrail.rag.qa import snapshot_identity
from importtrail.rag.retrieval import _fresh_paths, retrieve
from importtrail.rag.service import (index_codebase, index_codebase_lexical, index_status,
                                     lexical_index_status)
from importtrail.scanner import scan_repository

# Defaults sized for Render 512 MiB; override via bounded env vars (never exceeding ceilings).
MAX_FILES = 600
MAX_BYTES = 12_000_000
MAX_CHUNKS = 5_000
MAX_PAIR_CHUNKS = 2_000
MAX_CLUSTER_CHUNKS = 2_000
MAX_BROWSER_CHUNKS = 2_000
_HARD_MAX_FILES = 1_000
_HARD_MAX_BYTES = 24_000_000
_HARD_MAX_CHUNKS = 8_000
_HARD_MAX_ANALYSIS_CHUNKS = 3_000
_locks: dict[str, threading.Lock] = {}
_registry_lock = threading.Lock()


def _bounded_env(name: str, default: int, ceiling: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
        if parsed > 0:
            return min(parsed, ceiling)
    except ValueError:
        pass
    return default


def _max_files() -> int:
    return _bounded_env("IMPORTTRAIL_ML_MAX_FILES", MAX_FILES, _HARD_MAX_FILES)


def _max_bytes() -> int:
    return _bounded_env("IMPORTTRAIL_ML_MAX_BYTES", MAX_BYTES, _HARD_MAX_BYTES)


def _max_chunks() -> int:
    return _bounded_env("IMPORTTRAIL_ML_MAX_CHUNKS", MAX_CHUNKS, _HARD_MAX_CHUNKS)


def _max_pair_chunks() -> int:
    return _bounded_env("IMPORTTRAIL_ML_MAX_PAIR_CHUNKS", MAX_PAIR_CHUNKS, _HARD_MAX_ANALYSIS_CHUNKS)


def _max_cluster_chunks() -> int:
    return _bounded_env("IMPORTTRAIL_ML_MAX_CLUSTER_CHUNKS", MAX_CLUSTER_CHUNKS, _HARD_MAX_ANALYSIS_CHUNKS)


class MLLimitError(ValueError):
    """A repository or operation exceeds a defined processing budget."""


class MLBusyError(RuntimeError):
    """An index update for the same repository is already running."""


def _budget(root: Path) -> None:
    """Cheap pre-flight file/byte budget check (chunk budget runs inside single parse pass)."""
    max_files = _max_files()
    max_bytes = _max_bytes()
    paths = scan_repository(root)
    if len(paths) > max_files:
        raise MLLimitError(f"ML dashboard supports at most {max_files} source files")
    total = 0
    for relative in paths:
        size = (root / relative).stat().st_size
        if size > 256_000:
            raise MLLimitError("A source file exceeds the 256 KB ML limit")
        total += size
        if total > max_bytes:
            raise MLLimitError(f"Repository source exceeds the {max_bytes // 1_000_000} MB ML limit")


def _stratify_chunks(chunks: list[Chunk], limit: int) -> tuple[list[Chunk], bool]:
    """Select chunks evenly across top-level directories/files instead of alphabetically."""
    if len(chunks) <= limit:
        return sorted(chunks, key=lambda chunk: chunk.id), False
    by_dir: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in sorted(chunks, key=lambda c: (c.path, c.start_line, c.id)):
        parts = chunk.path.split("/")
        bucket = "/".join(parts[:2]) if len(parts) > 2 else parts[0]
        by_dir[bucket].append(chunk)
    buckets = sorted(by_dir.values(), key=lambda items: items[0].path)
    chosen: list[Chunk] = []
    idx = 0
    while len(chosen) < limit:
        progressed = False
        for bucket in buckets:
            if idx < len(bucket):
                chosen.append(bucket[idx])
                progressed = True
                if len(chosen) >= limit:
                    break
        if not progressed:
            break
        idx += 1
    chosen.sort(key=lambda chunk: chunk.id)
    return chosen, True


@contextmanager
def _index_lock(root: Path, provider: EmbeddingProvider | None) -> Iterator[None]:
    prefix = "lexical:" if provider is None else ""
    key = f"{prefix}{root.resolve()}"
    with _registry_lock:
        lock = _locks.setdefault(key, threading.Lock())
    if not lock.acquire(blocking=False):
        raise MLBusyError("Indexing is already running for this repository and model")
    try:
        yield
    finally:
        lock.release()


def dashboard_status(root: Path, provider: EmbeddingProvider, *,
                     hosted: bool = False) -> dict[str, object]:
    """Report index and optional dependency readiness without loading model weights."""
    return index_status(root, provider, hosted=hosted)


def dashboard_index(root: Path, provider: EmbeddingProvider, *,
                    hosted: bool = False) -> dict[str, object]:
    """Reuse incremental indexing and reject a duplicate concurrent update."""
    report = index_codebase_once(root, provider, bounded=True)
    return {**report.to_dict(), **dashboard_status(root, provider, hosted=hosted)}


def index_codebase_once(root: Path, provider: EmbeddingProvider, *, bounded: bool = False) -> IndexReport:
    """Serialize API indexing across ML and RAG without duplicate parsing."""
    with _index_lock(root, provider):
        if bounded:
            _budget(root)
            try:
                return index_codebase(
                    root, provider,
                    max_files=_max_files(), max_bytes=_max_bytes(),
                    max_file_bytes=256_000, max_chunks=_max_chunks(),
                )
            except IndexBudgetError as error:
                raise MLLimitError(str(error)) from error
        return index_codebase(root, provider)


def lexical_dashboard_index(root: Path) -> dict[str, object]:
    """Incrementally build the separate lexical FTS5 index in a single parse pass."""
    with _index_lock(root, None):
        _budget(root)
        try:
            report = index_codebase_lexical(
                root,
                max_files=_max_files(), max_bytes=_max_bytes(),
                max_file_bytes=256_000, max_chunks=_max_chunks(),
            )
        except IndexBudgetError as error:
            raise MLLimitError(str(error)) from error
    return {**report.to_dict(), **lexical_index_status(root)}


def _graph_summary_from_index(
    index: object,
    valid: set[str],
    *,
    restrict_chunk_ids: set[str] | None = None,
    max_fanout: int = 12,
) -> dict[str, object]:
    """Build a bounded, cycle-safe JSON summary of SQLite v3 graph relationships."""
    from importtrail.rag.storage import SQLiteIndex

    assert isinstance(index, SQLiteIndex)
    callers_by_chunk: dict[str, list[str]] = defaultdict(list)
    callees_by_chunk: dict[str, list[str]] = defaultdict(list)
    chunk_in_degree: dict[str, int] = defaultdict(int)
    file_in_degree: dict[str, int] = defaultdict(int)

    for row in index.list_all_chunk_calls():
        caller = str(row["caller_chunk_id"])
        callee = str(row["callee_chunk_id"])
        chunk_in_degree[callee] += 1
        if restrict_chunk_ids is not None and caller not in restrict_chunk_ids and callee not in restrict_chunk_ids:
            continue
        if len(callees_by_chunk[caller]) < max_fanout and callee not in callees_by_chunk[caller]:
            callees_by_chunk[caller].append(callee)
        if len(callers_by_chunk[callee]) < max_fanout and caller not in callers_by_chunk[callee]:
            callers_by_chunk[callee].append(caller)

    tests_by_impl: dict[str, list[str]] = defaultdict(list)
    dts_by_impl: dict[str, list[str]] = defaultdict(list)
    barrels_by_target: dict[str, list[str]] = defaultdict(list)
    for row in index.list_all_file_links():
        src = str(row["source_path"])
        tgt = str(row["target_path"])
        if src not in valid or tgt not in valid:
            continue
        kind = str(row["kind"])
        if kind == "test_of":
            if len(tests_by_impl[tgt]) < max_fanout and src not in tests_by_impl[tgt]:
                tests_by_impl[tgt].append(src)
        elif kind == "dts_doc_of":
            if len(dts_by_impl[tgt]) < max_fanout and src not in dts_by_impl[tgt]:
                dts_by_impl[tgt].append(src)
        elif kind == "reexport_of":
            if len(barrels_by_target[tgt]) < max_fanout and src not in barrels_by_target[tgt]:
                barrels_by_target[tgt].append(src)

    for src, recs in index.list_all_imports().items():
        if src not in valid:
            continue
        seen_targets: set[str] = set()
        for rec in recs:
            if rec.resolution == "local" and rec.target and rec.target in valid and rec.target not in seen_targets:
                seen_targets.add(rec.target)
                file_in_degree[rec.target] += 1

    return {
        "callersByChunk": dict(callers_by_chunk),
        "calleesByChunk": dict(callees_by_chunk),
        "testsByImpl": dict(tests_by_impl),
        "dtsByImpl": dict(dts_by_impl),
        "barrelsByTarget": dict(barrels_by_target),
        "fileInDegree": dict(file_in_degree),
        "chunkInDegree": dict(chunk_in_degree),
    }


def lexical_dashboard_search(root: Path, query: str, limit: int = 10) -> dict[str, object]:
    """Run bounded FTS5/BM25 keyword search over the lexical index."""
    if limit < 1 or limit > 30:
        raise ValueError("Search limit must be between 1 and 30")
    if not lexical_index_status(root)["indexed"]:
        raise ValueError("Lexical index is missing or empty; index this repository first")
    max_chunks = _max_chunks()
    with open_lexical_index(root) as index:
        with index.snapshot():
            if index.count_chunks() > max_chunks:
                raise MLLimitError(f"Lexical index exceeds {max_chunks} chunks")
        report = retrieve(
            index, query, mode="lexical", provider=None, limit=limit,
            filter_stop_words=True, require_coverage=False,
        )
        payload = report.to_dict()
        hit_ids = {hit.chunk.id for hit in report.hits}
        if hit_ids:
            with index.snapshot():
                valid = {f.path for f in index.list_files()}
                payload["graph_context"] = _graph_summary_from_index(
                    index, valid, restrict_chunk_ids=hit_ids
                )
        return payload


def _require_index(root: Path, provider: EmbeddingProvider) -> None:
    if not index_status(root, provider)["indexed"]:
        raise ValueError("ML index is missing; index this repository first")


class _StoredVectors:
    """Adapt persisted vectors to the existing ML ranking and clustering APIs."""

    def __init__(self, identity: ModelIdentity, chunks: tuple[Chunk, ...],
                 vectors: tuple[tuple[float, ...], ...]) -> None:
        self.identity = identity
        ordered = sorted(zip(chunks, vectors), key=lambda item: item[0].id)
        self.texts = [chunk.text for chunk, _ in ordered]
        self.vectors = [list(vector) for _, vector in ordered]

    def encode(self, texts: list[str]) -> list[list[float]]:
        if texts != self.texts:
            raise ValueError("Stored vectors do not match the selected chunks")
        return self.vectors


def _has_significant_top_level_code(module_chunk: Chunk, decl_chunks: list[Chunk]) -> bool:
    """Return True when a file carries substantial executable code outside declarations."""
    covered: set[int] = set()
    for decl in decl_chunks:
        for ln in range(decl.start_line, decl.end_line + 1):
            covered.add(ln)
    lines = module_chunk.text.splitlines()
    non_blank = 0
    uncovered_code = 0
    for idx, raw in enumerate(lines):
        stripped = raw.strip()
        if not stripped:
            continue
        non_blank += 1
        ln = module_chunk.start_line + idx
        if ln in covered:
            continue
        if (
            stripped.startswith(("//", "/*", "*", "*/", "#!"))
            or stripped.startswith(("import ", "import{", "export type ", "export interface "))
            or (stripped.startswith("export ") and " from " in stripped)
            or stripped in ("{", "}", "});", ");", "};", "],", "];")
        ):
            continue
        uncovered_code += 1
    if uncovered_code < 10 or non_blank == 0:
        return False
    covered_non_blank = sum(
        1 for idx, raw in enumerate(lines)
        if raw.strip() and (module_chunk.start_line + idx) in covered
    )
    return (covered_non_blank / non_blank) < 0.65


def _select_eligible_chunks(all_chunks: list[Chunk]) -> list[Chunk]:
    """Keep declarations plus module chunks for module-only or top-level-heavy scripts."""
    by_path: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in all_chunks:
        by_path[chunk.path].append(chunk)
    eligible: list[Chunk] = []
    for _path, path_chunks in by_path.items():
        decls = [chunk for chunk in path_chunks if chunk.kind != "module"]
        if not decls:
            eligible.extend(path_chunks)
            continue
        eligible.extend(decls)
        for mod in path_chunks:
            if mod.kind == "module" and _has_significant_top_level_code(mod, decls):
                eligible.append(mod)
    return eligible or all_chunks


def _stored_chunks(root: Path, provider: EmbeddingProvider, limit: int
                   ) -> tuple[tuple[Chunk, ...], tuple[tuple[float, ...], ...], tuple[str, ...]]:
    """Load only fresh, correctly identified vectors from one index snapshot."""
    _require_index(root, provider)
    max_files = _max_files()
    max_bytes = _max_bytes()
    max_chunks = _max_chunks()
    with open_repository_index(root, provider) as index, index.snapshot():
        if index.needs_rebuild:
            raise ValueError("ML index configuration is stale; refresh it first")
        files = index.list_files()
        if len(files) > max_files or sum(file.size_bytes for file in files) > max_bytes:
            raise MLLimitError("ML index exceeds the repository processing budget")
        valid, stale = _fresh_paths(root, files)
        all_chunks = [chunk for chunk in index.list_chunks() if chunk.path in valid]
        if len(all_chunks) > max_chunks:
            raise MLLimitError(f"ML index exceeds {max_chunks} chunks")
        eligible = _select_eligible_chunks(all_chunks)
        selected, _truncated = _stratify_chunks(eligible, limit)
        vectors_map = index.get_embeddings_for_ids(
            [chunk.id for chunk in selected],
            provider.identity.model,
            provider.identity.revision,
        )
        pairs: list[tuple[Chunk, tuple[float, ...]]] = []
        for chunk in selected:
            vector = vectors_map.get(chunk.id)
            if vector is None:
                raise ValueError("ML index has missing or outdated embeddings; refresh it first")
            pairs.append((chunk, vector))
    return tuple(chunk for chunk, _ in pairs), tuple(vector for _, vector in pairs), tuple(sorted(stale))


def dashboard_search(root: Path, query: str, provider: EmbeddingProvider,
                     limit: int = 10) -> dict[str, object]:
    """Encode only the query and rank fresh stored code vectors."""
    if limit < 1 or limit > 30:
        raise ValueError("Search limit must be between 1 and 30")
    _require_index(root, provider)
    max_chunks = _max_chunks()
    with open_repository_index(root, provider) as index:
        with index.snapshot():
            if index.count_chunks() > max_chunks:
                raise MLLimitError(f"ML index exceeds {max_chunks} chunks")
        report = retrieve(index, query, mode="semantic", provider=provider, limit=limit)
        if report.configuration_stale:
            raise ValueError("ML index configuration is stale; refresh it first")
        if report.missing_embeddings:
            raise ValueError("ML index has missing embeddings; refresh it first")
        hits = []
        with index.snapshot():
            valid, _ = _fresh_paths(root, index.list_files())
            all_imports = index.list_all_imports()
            dependents: dict[str, set[str]] = {}
            for src_path, occurrences in all_imports.items():
                if src_path not in valid:
                    continue
                for occurrence in occurrences:
                    if occurrence.resolution == "local" and occurrence.target in valid:
                        dependents.setdefault(occurrence.target, set()).add(src_path)
            for hit in report.hits:
                occurrences = all_imports.get(hit.chunk.path, ())
                imports = sorted({
                    occurrence.target for occurrence in occurrences
                    if occurrence.target and occurrence.resolution in ("local", "external")
                    and (occurrence.resolution == "external" or occurrence.target in valid)
                })
                hits.append({"chunk": hit.chunk.to_dict(), "score": hit.semantic_score,
                             "graph_context": {"imports": imports,
                                               "dependents": sorted(dependents.get(hit.chunk.path, ()))}})
    return {"query": query, "model": provider.identity.model, "revision": provider.identity.revision,
            "hits": hits, "stale_files": list(report.stale_files)}


def dashboard_similar(root: Path, provider: EmbeddingProvider, threshold: float = 0.8,
                      limit: int = 30) -> dict[str, object]:
    """Rank candidate pairs from stored embeddings without re-encoding code."""
    if limit < 1 or limit > 50:
        raise ValueError("Pair limit must be between 1 and 50")
    chunks, vectors, stale = _stored_chunks(root, provider, _max_pair_chunks())
    report = find_similar_code(chunks, _StoredVectors(provider.identity, chunks, vectors),
                               threshold=threshold, limit=limit)
    return {**report.to_dict(), "stale_files": list(stale)}


def dashboard_clusters(root: Path, provider: EmbeddingProvider, count: int = 3
                       ) -> dict[str, object]:
    """Cluster fresh stored vectors and return real member source spans."""
    if count < 2 or count > 20:
        raise ValueError("Cluster count must be between 2 and 20")
    chunks, vectors, stale = _stored_chunks(root, provider, _max_cluster_chunks())
    report = cluster_code(chunks, _StoredVectors(provider.identity, chunks, vectors),
                          clusters=count)
    return {**report.to_dict(), "chunks": {chunk.id: chunk.to_dict() for chunk in chunks},
            "stale_files": list(stale)}


def _lexical_chunks_for_ml(
    root: Path,
    limit: int,
) -> tuple[tuple[Chunk, ...], tuple[str, ...], int, bool]:
    """Load fresh, directory-stratified bounded chunks from the lexical FTS5 index."""
    status = lexical_index_status(root)
    if not status["indexed"]:
        raise ValueError("Keyword index is missing or empty; index this repository first")
    max_files = _max_files()
    max_bytes = _max_bytes()
    max_chunks = _max_chunks()
    with open_lexical_index(root) as index, index.snapshot():
        files = index.list_files()
        if len(files) > max_files or sum(file.size_bytes for file in files) > max_bytes:
            raise MLLimitError("Keyword index exceeds the repository processing budget")
        valid, stale = _fresh_paths(root, files)
        all_chunks = [chunk for chunk in index.list_chunks() if chunk.path in valid]
        if len(all_chunks) > max_chunks:
            raise MLLimitError(f"Keyword index exceeds {max_chunks} chunks")
        # Prefer declaration chunks over overlapping whole-file module chunks,
        # while retaining module chunks for module-only files and top-level scripts (e.g. CLI).
        eligible = _select_eligible_chunks(all_chunks)
        selected, truncated = _stratify_chunks(eligible, limit)
    return tuple(selected), tuple(sorted(stale)), len(eligible), truncated


def lexical_dashboard_similar(root: Path, threshold: float = 0.25, limit: int = 30) -> dict[str, object]:
    """Find non-overlapping lexically similar code pairs without heavy ML deps."""
    chunks, stale, total_available, truncated = _lexical_chunks_for_ml(root, _max_pair_chunks())
    return {
        **find_similar_lexical(
            chunks,
            threshold=threshold,
            limit=limit,
            total_chunks=total_available,
            truncated=truncated,
        ),
        "stale_files": list(stale),
    }


def lexical_dashboard_clusters(root: Path, count: int = 3) -> dict[str, object]:
    """Cluster indexed code chunks using sparse TF-IDF spherical K-means++."""
    chunks, stale, total_available, truncated = _lexical_chunks_for_ml(root, _max_cluster_chunks())
    return {
        **cluster_lexical(
            chunks,
            count=count,
            total_chunks=total_available,
            truncated=truncated,
        ),
        "stale_files": list(stale),
    }


_IDENT_RE = re.compile(r"\b[A-Za-z_$][A-Za-z0-9_$]*\b")
_MAX_EMBED_DOC_CHARS = 220
_MAX_EMBED_SYMBOLS = 8


def _load_chunk_embed_meta(
    root: Path,
    chunks: list[Chunk],
    valid: set[str],
) -> dict[str, dict[str, object]]:
    """Load bounded schema v3 metadata (verified .d.ts docs, imports, calls) per chunk."""
    if not chunks:
        return {}
    meta: dict[str, dict[str, object]] = {}
    with open_lexical_index(root) as index, index.snapshot():
        docs_by_sym: dict[tuple[str, str], str] = {}
        for row in index.list_all_symbol_docs():
            rt = str(row["runtime_path"])
            doc_src = str(row["doc_source_path"])
            if rt in valid and doc_src in valid:
                key = (rt, str(row["symbol_name"]))
                if key not in docs_by_sym:
                    docs_by_sym[key] = str(row["doc_text"])[:_MAX_EMBED_DOC_CHARS]
        imports_by_file: dict[str, list[str]] = defaultdict(list)
        seen_imp: dict[str, set[str]] = defaultdict(set)
        for fp, syms in index.list_all_imported_symbols().items():
            if fp not in valid:
                continue
            for sym in syms:
                if sym["type_only"] or not sym["target"]:
                    continue
                tgt = str(sym["target"])
                if tgt not in valid:
                    continue
                local_name = str(sym["local_name"])
                if local_name and local_name not in seen_imp[fp]:
                    seen_imp[fp].add(local_name)
                    imports_by_file[fp].append(local_name)
        calls_by_chunk: dict[str, list[str]] = defaultdict(list)
        seen_calls: dict[str, set[str]] = defaultdict(set)
        for row in index.list_all_chunk_calls():
            caller_id = str(row["caller_chunk_id"])
            via = str(row["via_symbol"])
            if via and via not in seen_calls[caller_id]:
                seen_calls[caller_id].add(via)
                if len(calls_by_chunk[caller_id]) < _MAX_EMBED_SYMBOLS:
                    calls_by_chunk[caller_id].append(via)

    for chunk in chunks:
        entry: dict[str, object] = {}
        if chunk.name:
            doc = docs_by_sym.get((chunk.path, chunk.name))
            if doc:
                entry["doc"] = doc
        file_imps = imports_by_file.get(chunk.path)
        if file_imps:
            tokens = set(_IDENT_RE.findall(chunk.text))
            matched = [name for name in file_imps if name in tokens][:_MAX_EMBED_SYMBOLS]
            if matched:
                entry["imports"] = matched
        calls = calls_by_chunk.get(chunk.id)
        if calls:
            entry["calls"] = calls
        if entry:
            meta[chunk.id] = entry
    return meta


def lexical_dashboard_chunks(
    root: Path,
    limit: int = MAX_BROWSER_CHUNKS,
    *,
    offset: int = 0,
    include_graph_summary: bool = True,
) -> dict[str, object]:
    """Return bounded paginated fresh code chunks for browser-local embedding.

    Preserves the 3.0 MB per-page payload budget while allowing clients to walk
    every eligible chunk deterministically across pages (with snapshot_id revision
    checks so concurrent re-indexing cannot mix chunk revisions).
    """
    if offset < 0:
        raise ValueError("Chunk offset must be non-negative")
    capped = max(1, min(limit, MAX_BROWSER_CHUNKS))
    max_total_chars = 3_000_000
    status = lexical_index_status(root)
    if not status["indexed"]:
        raise ValueError("Keyword index is missing or empty; index this repository first")
    max_files = _max_files()
    max_bytes = _max_bytes()
    max_chunks = _max_chunks()
    with open_lexical_index(root) as index, index.snapshot():
        files = index.list_files()
        if len(files) > max_files or sum(file.size_bytes for file in files) > max_bytes:
            raise MLLimitError("Keyword index exceeds the repository processing budget")
        valid, stale_set = _fresh_paths(root, files)
        all_chunks = [chunk for chunk in index.list_chunks() if chunk.path in valid]
        if len(all_chunks) > max_chunks:
            raise MLLimitError(f"Keyword index exceeds {max_chunks} chunks")
        index_snapshot_id = snapshot_identity(files, index.count_chunks())
        eligible = _select_eligible_chunks(all_chunks)
        total_available = len(eligible)
        total_dirs = len({c.path.split("/")[0] for c in eligible})
        rev_payload = json.dumps(
            {
                "files": [(f.path, f.content_hash) for f in sorted(files, key=lambda item: item.path)],
                "chunk_count": total_available,
            },
            separators=(",", ":"),
        )
        snapshot_id = sha256(rev_payload.encode("utf-8")).hexdigest()[:16]
        valid_paths = {c.path for c in eligible}
        graph_summary = _graph_summary_from_index(index, valid_paths) if include_graph_summary else None

    # Deterministic directory-stratified round-robin order ensures every page is
    # balanced across directories and pagination never repeats or skips a chunk.
    by_dir: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in sorted(eligible, key=lambda c: (c.path, c.start_line, c.id)):
        parts = chunk.path.split("/")
        bucket = "/".join(parts[:2]) if len(parts) > 2 else parts[0]
        by_dir[bucket].append(chunk)
    buckets = sorted(by_dir.values(), key=lambda items: items[0].path)
    ordered: list[Chunk] = []
    idx = 0
    while True:
        progressed = False
        for bucket in buckets:
            if idx < len(bucket):
                ordered.append(bucket[idx])
                progressed = True
        if not progressed:
            break
        idx += 1

    page_candidates = ordered[offset:]
    embed_meta_map = _load_chunk_embed_meta(root, page_candidates[:capped], valid_paths)
    selected_chunks: list[tuple[Chunk, str, dict[str, object] | None]] = []
    used = 0
    for chunk in page_candidates:
        if len(selected_chunks) >= capped:
            break
        text = chunk.text[:4000]
        em = embed_meta_map.get(chunk.id)
        em_size = len(str(em)) if em else 0
        # Always include at least one chunk per non-empty page to guarantee progress.
        if used + len(text) + em_size > max_total_chars and selected_chunks:
            break
        used += len(text) + em_size
        selected_chunks.append((chunk, text, em))

    selected_chunks.sort(key=lambda item: item[0].id)
    selected: list[dict[str, object]] = []
    for chunk, text, em in selected_chunks:
        item = {**chunk.to_dict(), "text": text}
        if em:
            item["embed_meta"] = em
        selected.append(item)
    next_offset_val = offset + len(selected)
    has_more = next_offset_val < total_available
    covered_dirs = len({str(c["path"]).split("/")[0] for c in selected})
    response: dict[str, object] = {
        "chunks": selected,
        "stale_files": sorted(stale_set),
        "truncated": has_more,
        "has_more": has_more,
        "offset": offset,
        "next_offset": next_offset_val if has_more else None,
        "snapshot_id": snapshot_id,
        "index_snapshot_id": index_snapshot_id,
        "total_available": total_available,
        "selected_count": len(selected),
        "coverage_ratio": round(len(selected) / max(1, total_available), 4),
        "directories_covered": covered_dirs,
        "directories_total": total_dirs,
    }
    if graph_summary is not None:
        response["graph_summary"] = graph_summary
    return response


def dashboard_anomalies(root: Path) -> dict[str, object]:
    """Measure intact AST declarations in a single scan/parse pass (no retrieval slices)."""
    max_files = _max_files()
    max_bytes = _max_bytes()
    max_chunks = _max_chunks()
    paths = scan_repository(root)
    if len(paths) > max_files:
        raise MLLimitError(f"ML dashboard supports at most {max_files} source files")
    total = 0
    for relative in paths:
        size = (root / relative).stat().st_size
        if size > 256_000:
            raise MLLimitError("A source file exceeds the 256 KB ML limit")
        total += size
        if total > max_bytes:
            raise MLLimitError(f"Repository source exceeds the {max_bytes // 1_000_000} MB ML limit")
    try:
        report, chunks = analyze_repository_anomalies(root, paths, max_chunks=max_chunks)
    except ValueError as error:
        raise MLLimitError(str(error)) from error
    return {
        **report.to_dict(),
        "chunks": {cid: chunk.to_dict() for cid, chunk in chunks.items()},
    }
