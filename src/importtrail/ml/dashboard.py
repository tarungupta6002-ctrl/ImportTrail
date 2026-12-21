"""Bounded Studio ML operations backed by the existing incremental SQLite index."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import threading
from typing import Iterator

from importtrail.ml.chunking import chunk_repository
from importtrail.ml.clustering import cluster_code
from importtrail.ml.embeddings import EmbeddingProvider
from importtrail.ml.lexical import cluster_lexical, find_similar_lexical
from importtrail.ml.metrics import detect_code_anomalies
from importtrail.ml.models import Chunk, ModelIdentity
from importtrail.ml.search import find_similar_code
from importtrail.rag.indexing import IndexReport, open_lexical_index, open_repository_index
from importtrail.rag.retrieval import _fresh_paths, retrieve
from importtrail.rag.service import (index_codebase, index_codebase_lexical, index_status,
                                     lexical_index_status, search_codebase_lexical)
from importtrail.scanner import scan_repository

MAX_FILES = 300
MAX_BYTES = 8_000_000
MAX_CHUNKS = 1200
MAX_PAIR_CHUNKS = 300
MAX_CLUSTER_CHUNKS = 300
_locks: dict[str, threading.Lock] = {}
_registry_lock = threading.Lock()


class MLLimitError(ValueError):
    """A repository or operation exceeds a defined processing budget."""


class MLBusyError(RuntimeError):
    """An index update for the same repository is already running."""


def _budget(root: Path) -> None:
    """Bound work before parsing or model inference."""
    paths = scan_repository(root)
    if len(paths) > MAX_FILES:
        raise MLLimitError(f"ML dashboard supports at most {MAX_FILES} source files")
    total = 0
    for relative in paths:
        size = (root / relative).stat().st_size
        if size > 256_000:
            raise MLLimitError("A source file exceeds the 256 KB ML limit")
        total += size
        if total > MAX_BYTES:
            raise MLLimitError("Repository source exceeds the 8 MB ML limit")
    if len(chunk_repository(root).chunks) > MAX_CHUNKS:
        raise MLLimitError(f"ML dashboard supports at most {MAX_CHUNKS} chunks")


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
    """Serialize API indexing across ML and RAG without changing SDK behavior."""
    with _index_lock(root, provider):
        if bounded:
            _budget(root)
        return index_codebase(root, provider)


def lexical_dashboard_index(root: Path) -> dict[str, object]:
    """Incrementally build the separate lexical FTS5 index under the API budget."""
    with _index_lock(root, None):
        _budget(root)
        report = index_codebase_lexical(root)
    return {**report.to_dict(), **lexical_index_status(root)}


def lexical_dashboard_search(root: Path, query: str, limit: int = 10) -> dict[str, object]:
    """Run bounded FTS5/BM25 keyword search over the lexical index."""
    if limit < 1 or limit > 30:
        raise ValueError("Search limit must be between 1 and 30")
    if not lexical_index_status(root)["indexed"]:
        raise ValueError("Lexical index is missing or empty; index this repository first")
    with open_lexical_index(root) as index, index.snapshot():
        if len(index.list_chunks()) > MAX_CHUNKS:
            raise MLLimitError(f"Lexical index exceeds {MAX_CHUNKS} chunks")
    return search_codebase_lexical(root, query, limit=limit).to_dict()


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


def _stored_chunks(root: Path, provider: EmbeddingProvider, limit: int
                   ) -> tuple[tuple[Chunk, ...], tuple[tuple[float, ...], ...], tuple[str, ...]]:
    """Load only fresh, correctly identified vectors from one index snapshot."""
    _require_index(root, provider)
    with open_repository_index(root, provider) as index, index.snapshot():
        if index.needs_rebuild:
            raise ValueError("ML index configuration is stale; refresh it first")
        files = index.list_files()
        if len(files) > MAX_FILES or sum(file.size_bytes for file in files) > MAX_BYTES:
            raise MLLimitError("ML index exceeds the repository processing budget")
        valid, stale = _fresh_paths(root, files)
        all_chunks = [chunk for chunk in index.list_chunks() if chunk.path in valid]
        if len(all_chunks) > MAX_CHUNKS:
            raise MLLimitError(f"ML index exceeds {MAX_CHUNKS} chunks")
        selected = [chunk for chunk in all_chunks if chunk.kind != "module"] or all_chunks
        if len(selected) > limit:
            raise MLLimitError(f"Operation supports at most {limit} chunks")
        pairs: list[tuple[Chunk, tuple[float, ...]]] = []
        for chunk in selected:
            embedding = index.get_embedding(chunk.id)
            if embedding is None or (embedding.model, embedding.revision) != (
                    provider.identity.model, provider.identity.revision):
                raise ValueError("ML index has missing or outdated embeddings; refresh it first")
            pairs.append((chunk, embedding.vector))
    return tuple(chunk for chunk, _ in pairs), tuple(vector for _, vector in pairs), tuple(sorted(stale))


def dashboard_search(root: Path, query: str, provider: EmbeddingProvider,
                     limit: int = 10) -> dict[str, object]:
    """Encode only the query and rank fresh stored code vectors."""
    if limit < 1 or limit > 30:
        raise ValueError("Search limit must be between 1 and 30")
    _require_index(root, provider)
    with open_repository_index(root, provider) as index:
        with index.snapshot():
            if len(index.list_chunks()) > MAX_CHUNKS:
                raise MLLimitError(f"ML index exceeds {MAX_CHUNKS} chunks")
        report = retrieve(index, query, mode="semantic", provider=provider, limit=limit)
        if report.configuration_stale:
            raise ValueError("ML index configuration is stale; refresh it first")
        if report.missing_embeddings:
            raise ValueError("ML index has missing embeddings; refresh it first")
        hits = []
        with index.snapshot():
            valid, _ = _fresh_paths(root, index.list_files())
            dependents: dict[str, set[str]] = {}
            for file in index.list_files():
                if file.path not in valid:
                    continue
                item = index.get_file(file.path)
                if item is None:
                    continue
                for occurrence in item.imports:
                    if occurrence.resolution == "local" and occurrence.target in valid:
                        dependents.setdefault(occurrence.target, set()).add(file.path)
            for hit in report.hits:
                item = index.get_file(hit.chunk.path)
                imports = sorted({occurrence.target for occurrence in item.imports
                                  if occurrence.target and occurrence.resolution in ("local", "external")
                                  and (occurrence.resolution == "external" or occurrence.target in valid)}) if item else []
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
    chunks, vectors, stale = _stored_chunks(root, provider, MAX_PAIR_CHUNKS)
    report = find_similar_code(chunks, _StoredVectors(provider.identity, chunks, vectors),
                               threshold=threshold, limit=limit)
    return {**report.to_dict(), "stale_files": list(stale)}


def dashboard_clusters(root: Path, provider: EmbeddingProvider, count: int = 3
                       ) -> dict[str, object]:
    """Cluster fresh stored vectors and return real member source spans."""
    if count < 2 or count > 20:
        raise ValueError("Cluster count must be between 2 and 20")
    chunks, vectors, stale = _stored_chunks(root, provider, MAX_CLUSTER_CHUNKS)
    report = cluster_code(chunks, _StoredVectors(provider.identity, chunks, vectors),
                          clusters=count)
    return {**report.to_dict(), "chunks": {chunk.id: chunk.to_dict() for chunk in chunks},
            "stale_files": list(stale)}


def _lexical_chunks_for_ml(root: Path, limit: int) -> tuple[tuple[Chunk, ...], tuple[str, ...]]:
    """Load fresh, bounded chunks from the separate lexical FTS5 index."""
    status = lexical_index_status(root)
    if not status["indexed"]:
        raise ValueError("Keyword index is missing or empty; index this repository first")
    with open_lexical_index(root) as index, index.snapshot():
        files = index.list_files()
        if len(files) > MAX_FILES or sum(file.size_bytes for file in files) > MAX_BYTES:
            raise MLLimitError("Keyword index exceeds the repository processing budget")
        valid, stale = _fresh_paths(root, files)
        all_chunks = [chunk for chunk in index.list_chunks() if chunk.path in valid]
        if len(all_chunks) > MAX_CHUNKS:
            raise MLLimitError(f"Keyword index exceeds {MAX_CHUNKS} chunks")
        # Prefer declaration chunks over overlapping whole-file module chunks,
        # while retaining module chunks for files that only contain module-level code.
        declaration_files = {chunk.path for chunk in all_chunks if chunk.kind != "module"}
        selected = [
            chunk for chunk in all_chunks
            if chunk.kind != "module" or chunk.path not in declaration_files
        ] or all_chunks
        if len(selected) > limit:
            raise MLLimitError(f"Operation supports at most {limit} chunks")
    return tuple(sorted(selected, key=lambda chunk: chunk.id)), tuple(sorted(stale))


def lexical_dashboard_similar(root: Path, threshold: float = 0.25, limit: int = 30) -> dict[str, object]:
    """Find non-overlapping lexically similar code pairs without heavy ML deps."""
    chunks, stale = _lexical_chunks_for_ml(root, MAX_PAIR_CHUNKS)
    return {**find_similar_lexical(chunks, threshold=threshold, limit=limit), "stale_files": list(stale)}


def lexical_dashboard_clusters(root: Path, count: int = 3) -> dict[str, object]:
    """Cluster indexed code chunks using sparse TF-IDF spherical K-means."""
    chunks, stale = _lexical_chunks_for_ml(root, MAX_CLUSTER_CHUNKS)
    return {**cluster_lexical(chunks, count=count), "stale_files": list(stale)}


def lexical_dashboard_chunks(root: Path, limit: int = MAX_PAIR_CHUNKS) -> dict[str, object]:
    """Return bounded fresh code chunks for browser-local embedding computation."""
    capped = max(1, min(limit, MAX_PAIR_CHUNKS))
    chunks, stale = _lexical_chunks_for_ml(root, MAX_CHUNKS)
    # Enforce both chunk count and total character payload bounds for mobile browsers.
    max_total_chars = 400_000
    selected: list[dict[str, object]] = []
    used = 0
    for chunk in chunks:
        if len(selected) >= capped:
            break
        text = chunk.text[:4000]
        if used + len(text) > max_total_chars and selected:
            break
        used += len(text)
        selected.append({**chunk.to_dict(), "text": text})
    truncated = len(selected) < len(chunks)
    return {
        "chunks": selected,
        "stale_files": list(stale),
        "truncated": truncated,
        "total_available": len(chunks),
    }


def dashboard_anomalies(root: Path) -> dict[str, object]:
    """Measure current source syntax without requiring a model or index."""
    _budget(root)
    chunks = chunk_repository(root).chunks
    if len(chunks) > MAX_CHUNKS:
        raise MLLimitError(f"ML analysis exceeds {MAX_CHUNKS} chunks")
    report = detect_code_anomalies(chunks)
    by_id = {chunk.id: chunk for chunk in chunks}
    return {**report.to_dict(), "chunks": {item.chunk_id: by_id[item.chunk_id].to_dict()
                                           for item in report.anomalies}}
