"""Incremental, local repository indexing over the existing scanner and AST engine."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

from importtrail.ml.chunking import _chunk_scanned
from importtrail.ml.embeddings import EmbeddingProvider, encode_vectors
from importtrail.ml.models import Chunk
from importtrail.models import ImportRecord
from importtrail.parser import extract_source
from importtrail.rag.models import EmbeddingRecord, FileMetadata, IndexMetadata
from importtrail.rag.storage import SQLiteIndex
from importtrail.resolver import resolve_asset_import, resolve_import
from importtrail.scanner import scan_repository

CHUNKING_VERSION = "ast-chunks-1"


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


def _metadata(root: Path, exclude: tuple[str, ...], provider: EmbeddingProvider) -> IndexMetadata:
    parser_version = ";".join(f"{name}={version(name)}" for name in
                              ("tree-sitter", "tree-sitter-javascript", "tree-sitter-typescript"))
    return IndexMetadata(str(root), exclude, parser_version, CHUNKING_VERSION,
                         provider.identity.model, provider.identity.revision)


def _resolve(repository: Path, record: ImportRecord, available: frozenset[str]) -> ImportRecord:
    status, target, candidates = resolve_import(record.source, record.specifier, available)
    if status == "unresolved":
        asset = resolve_asset_import(repository, record.source, record.specifier)
        if asset is not None:
            status, target = "asset", asset
    return ImportRecord(record.source, record.line, record.specifier, record.kind,
                        status, target, candidates)


def index_repository(root: Path | str, provider: EmbeddingProvider, *,
                     exclude: Iterable[str] = (), database_path: Path | str | None = None) -> IndexReport:
    """Update a local index, encoding only chunks in added or changed files.

    The provider is supplied by the caller; this function never downloads a
    model or sends source to a service. Files are scanned and hashed every run.
    Only changed files are parsed; inventory changes re-resolve cached imports.
    All database changes commit together after parsing and inference succeed.
    """
    started = perf_counter()
    repository = Path(root).resolve(strict=True)
    if not repository.is_dir():
        raise ValueError("Repository root must be a directory")
    exclusions = tuple(sorted(set(exclude)))
    paths = scan_repository(repository, exclusions)
    available = frozenset(path.as_posix() for path in paths)
    identity = _metadata(repository, exclusions, provider)
    with SQLiteIndex(identity, database_path) as index:
        previous = {} if index.needs_rebuild else {item.path: item for item in index.list_files()}
        current: dict[str, FileMetadata] = {}
        for path in paths:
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

        parsed: dict[str, tuple[tuple[Chunk, ...], tuple[ImportRecord, ...]]] = {}
        for relative in changed_paths:
            file_path = Path(relative)
            source = (repository / file_path).read_bytes()
            raw_imports, _exports, _diagnostics = extract_source(relative, source)
            chunk_report = _chunk_scanned(repository, [file_path])
            if sha256((repository / file_path).read_bytes()).hexdigest() != current[relative].content_hash:
                raise RuntimeError(f"Source changed during indexing: {relative}")
            imports = tuple(ImportRecord(relative, item.line, item.specifier, item.kind,
                                         "unresolved") for item in raw_imports)
            parsed[relative] = (chunk_report.chunks, imports)

        chunks = [chunk for relative in changed_paths for chunk in parsed[relative][0]]
        vectors = encode_vectors(provider, [chunk.text for chunk in chunks]) if chunks else []
        embeddings = [EmbeddingRecord(chunk.id, tuple(float(value) for value in vector),
                                      identity.embedding_model, identity.embedding_revision)
                      for chunk, vector in zip(chunks, vectors, strict=True)]
        # Read-only lookups precede the write transaction; a failed provider
        # leaves the existing index intact.
        cached = {path: index.get_file(path) for path in unchanged_paths}
        cached_imports = {path: item.imports for path, item in cached.items()
                          if inventory_changed and item is not None}
        reresolved = 0
        with index.transaction():
            index.reset_for_configuration()
            for relative in deleted_paths + modified_paths:
                index.delete_file(relative)
            for relative in changed_paths:
                index.put_file(current[relative])
                file_chunks, raw_imports = parsed[relative]
                for chunk in file_chunks:
                    index.put_chunk(chunk)
                resolved = tuple(_resolve(repository, item, available) for item in raw_imports)
                index.put_imports(relative, resolved)
                reresolved += len(resolved)
            for embedding in embeddings:
                index.put_embedding(embedding)
            if inventory_changed:
                for relative in unchanged_paths:
                    resolved = tuple(_resolve(repository, item, available)
                                     for item in cached_imports[relative])
                    index.put_imports(relative, resolved)
                    reresolved += len(resolved)
        reused = sum(index.get_embedding(chunk.id) is not None
                     for item in cached.values() if item is not None for chunk in item.chunks)
    return IndexReport(len(added_paths), len(modified_paths), len(deleted_paths),
                       len(unchanged_paths), len(embeddings), reused, reresolved,
                       perf_counter() - started)
