"""Incremental, local repository indexing over the existing scanner and AST engine."""

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import threading
from time import perf_counter
from typing import Any

from importtrail.ml.chunking import _chunk_bytes
from importtrail.ml.embeddings import EmbeddingProvider, encode_vectors
from importtrail.ml.models import Chunk
from importtrail.models import ImportRecord
from importtrail.parser import extract_source
from importtrail.rag.models import EmbeddingRecord, FileMetadata, IndexedFile, IndexMetadata
from importtrail.rag.storage import LEXICAL_MODEL, LEXICAL_REVISION, SQLiteIndex
from importtrail.resolver import resolve_asset_import, resolve_import
from importtrail.scanner import scan_repository

CHUNKING_VERSION = "ast-chunks-3"
_INDEX_BATCH_SIZE = 32


@dataclass(frozen=True, slots=True)
class IndexReport:
    """Deterministic counts plus elapsed wall time for one indexing pass."""

    added: int
    modified: int
    deleted: int
    unchanged: int
    chunks_embedded: int
    embeddings_reused: int
    imports_reresolved: int
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-native report fields."""
        return asdict(self)


def _parser_version() -> str:
    return ";".join(f"{name}={version(name)}" for name in
                    ("tree-sitter", "tree-sitter-javascript", "tree-sitter-typescript"))


def _metadata(root: Path, exclude: tuple[str, ...], provider: EmbeddingProvider) -> IndexMetadata:
    return IndexMetadata(str(root), exclude, _parser_version(), CHUNKING_VERSION,
                         provider.identity.model, provider.identity.revision)


def _lexical_metadata(root: Path, exclude: tuple[str, ...]) -> IndexMetadata:
    return IndexMetadata(str(root), exclude, _parser_version(), CHUNKING_VERSION,
                         LEXICAL_MODEL, LEXICAL_REVISION)


def open_repository_index(root: Path | str, provider: EmbeddingProvider, *,
                          exclude: Iterable[str] = (),
                          database_path: Path | str | None = None) -> SQLiteIndex:
    """Open the local index with the current parser, chunker, and model identity."""
    repository = Path(root).resolve(strict=True)
    if not repository.is_dir():
        raise ValueError("Repository root must be a directory")
    exclusions = tuple(sorted(set(exclude)))
    return SQLiteIndex(_metadata(repository, exclusions, provider), database_path)


def open_lexical_index(root: Path | str, *,
                       exclude: Iterable[str] = (),
                       database_path: Path | str | None = None) -> SQLiteIndex:
    """Open the separate lexical-only FTS5 index without any embedding model."""
    repository = Path(root).resolve(strict=True)
    if not repository.is_dir():
        raise ValueError("Repository root must be a directory")
    exclusions = tuple(sorted(set(exclude)))
    return SQLiteIndex(_lexical_metadata(repository, exclusions), database_path)


def _resolve(repository: Path, record: ImportRecord, available: frozenset[str]) -> ImportRecord:
    status, target, candidates = resolve_import(record.source, record.specifier, available)
    if status == "unresolved":
        asset = resolve_asset_import(repository, record.source, record.specifier)
        if asset is not None:
            status, target = "asset", asset
    return ImportRecord(record.source, record.line, record.specifier, record.kind,
                        status, target, candidates)


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Indexing was cancelled")


def _index_repository(root: Path | str, provider: EmbeddingProvider | None, *,
                      exclude: Iterable[str] = (),
                      database_path: Path | str | None = None,
                      on_progress: Callable[[int, int], None] | None = None,
                      cancel_event: threading.Event | None = None) -> IndexReport:
    started = perf_counter()
    repository = Path(root).resolve(strict=True)
    if not repository.is_dir():
        raise ValueError("Repository root must be a directory")
    exclusions = tuple(sorted(set(exclude)))
    identity = (_metadata(repository, exclusions, provider)
                if provider is not None else _lexical_metadata(repository, exclusions))
    with SQLiteIndex(identity, database_path) as index, index.transaction():
        # BEGIN IMMEDIATE serializes this scan, plan, and commit with other
        # writers to the same repository index.
        _check_cancelled(cancel_event)
        paths = scan_repository(repository, exclusions)
        available = frozenset(path.as_posix() for path in paths)
        previous = {} if index.needs_rebuild else {item.path: item for item in index.list_files()}
        current: dict[str, FileMetadata] = {}
        for path in paths:
            _check_cancelled(cancel_event)
            absolute = repository / path
            contents = absolute.read_bytes()
            stat = absolute.stat()
            relative = path.as_posix()
            current[relative] = FileMetadata(relative, sha256(contents).hexdigest(),
                                             len(contents), stat.st_mtime_ns)
        old_paths = set(previous)
        new_paths = set(current)
        added_paths = sorted(new_paths - old_paths)
        deleted_paths = sorted(old_paths - new_paths)
        modified_paths = sorted(path for path in new_paths & old_paths
                                if current[path].content_hash != previous[path].content_hash)
        unchanged_paths = sorted(new_paths & old_paths - set(modified_paths))
        changed_paths = added_paths + modified_paths
        inventory_changed = bool(added_paths or deleted_paths or index.needs_rebuild)

        cached: dict[str, IndexedFile | None] = {path: index.get_file(path) for path in unchanged_paths}
        cached_imports = {path: item.imports for path, item in cached.items()
                          if item is not None and (inventory_changed or any(
                              record.resolution in ("asset", "unresolved")
                              for record in item.imports))}

        # Stage deletes/reset inside the transaction; any failure or cancellation rolls back atomically.
        index.reset_for_configuration()
        for relative in deleted_paths + modified_paths:
            index.delete_file(relative)

        total_changed = len(changed_paths)
        chunks_embedded = 0
        reresolved = 0
        for batch_start in range(0, total_changed, _INDEX_BATCH_SIZE):
            _check_cancelled(cancel_event)
            batch = changed_paths[batch_start: batch_start + _INDEX_BATCH_SIZE]
            batch_parsed: list[tuple[str, list[Chunk], tuple[ImportRecord, ...]]] = []
            for relative in batch:
                file_path = repository / Path(relative)
                source = file_path.read_bytes()
                if sha256(source).hexdigest() != current[relative].content_hash:
                    raise RuntimeError(f"Source changed during indexing: {relative}")
                raw_imports, _exports, _diagnostics = extract_source(relative, source)
                file_chunks, _chunk_diags = _chunk_bytes(relative, source)
                imports = tuple(ImportRecord(relative, item.line, item.specifier, item.kind,
                                             "unresolved") for item in raw_imports)
                batch_parsed.append((relative, file_chunks, imports))

            batch_embeddings: list[EmbeddingRecord] = []
            if provider is not None:
                batch_chunks = [chunk for _rel, fchunks, _imp in batch_parsed for chunk in fchunks]
                if batch_chunks:
                    vectors = encode_vectors(provider, [chunk.text for chunk in batch_chunks])
                    batch_embeddings = [
                        EmbeddingRecord(chunk.id, tuple(float(value) for value in vector),
                                        identity.embedding_model, identity.embedding_revision)
                        for chunk, vector in zip(batch_chunks, vectors, strict=True)
                    ]

            for relative, file_chunks, raw_imports in batch_parsed:
                index.put_file(current[relative])
                for chunk in file_chunks:
                    index.put_chunk(chunk)
                resolved = tuple(_resolve(repository, item, available) for item in raw_imports)
                index.put_imports(relative, resolved)
                reresolved += len(resolved)
            for embedding in batch_embeddings:
                index.put_embedding(embedding)
                chunks_embedded += 1

            if on_progress is not None:
                on_progress(min(total_changed, batch_start + len(batch)), total_changed)

        for relative, records in cached_imports.items():
            if inventory_changed:
                resolved = tuple(_resolve(repository, item, available) for item in records)
                reresolved += len(resolved)
            else:
                resolved = tuple(_resolve(repository, item, available)
                                 if item.resolution in ("asset", "unresolved") else item
                                 for item in records)
                reresolved += sum(item.resolution in ("asset", "unresolved")
                                  for item in records)
            if resolved != records:
                index.put_imports(relative, resolved)
        for relative, file in current.items():
            if sha256((repository / relative).read_bytes()).hexdigest() != file.content_hash:
                raise RuntimeError(f"Source changed during indexing: {relative}")
        if frozenset(path.as_posix() for path in scan_repository(repository, exclusions)) != available:
            raise RuntimeError("Repository source inventory changed during indexing")
        reused = (
            sum(index.get_embedding(chunk.id) is not None
                for item in cached.values() if item is not None for chunk in item.chunks)
            if provider is not None else 0
        )
    return IndexReport(len(added_paths), len(modified_paths), len(deleted_paths),
                       len(unchanged_paths), chunks_embedded, reused, reresolved,
                       perf_counter() - started)


def index_repository(root: Path | str, provider: EmbeddingProvider, *,
                     exclude: Iterable[str] = (), database_path: Path | str | None = None,
                     on_progress: Callable[[int, int], None] | None = None,
                     cancel_event: threading.Event | None = None) -> IndexReport:
    """Update a local index, encoding only chunks in added or changed files.

    The provider is supplied by the caller; this function never downloads a
    model or sends source to a service. Files are scanned and hashed every run.
    Only changed files are parsed in bounded batches. Source inventory changes
    re-resolve cached imports; asset and unresolved imports are rechecked on
    every pass. All database changes commit together after parsing and
    inference succeed.
    """
    return _index_repository(root, provider, exclude=exclude, database_path=database_path,
                             on_progress=on_progress, cancel_event=cancel_event)


def index_repository_lexical(root: Path | str, *,
                             exclude: Iterable[str] = (),
                             database_path: Path | str | None = None,
                             on_progress: Callable[[int, int], None] | None = None,
                             cancel_event: threading.Event | None = None) -> IndexReport:
    """Incrementally index AST chunks for FTS5/BM25 search without any ML model."""
    return _index_repository(root, None, exclude=exclude, database_path=database_path,
                             on_progress=on_progress, cancel_event=cancel_event)
