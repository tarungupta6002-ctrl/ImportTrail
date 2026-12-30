"""Incremental, local repository indexing over the existing scanner and AST engine."""

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import threading
from time import perf_counter
from typing import Any

from importtrail.ml.chunking import _chunk_bytes
from importtrail.ml.embeddings import EmbeddingProvider, encode_vectors
from importtrail.ml.models import Chunk
from importtrail.models import ExportRecord, ImportRecord, ImportedSymbol
from importtrail.parser import extract_source, extract_source_with_symbols, parse_source_tree

_DEFAULT_EXTRACT_SOURCE = extract_source
_DEFAULT_CHUNK_BYTES = _chunk_bytes
from importtrail.rag.graph_index import (
    FileGraphFacts,
    extract_file_graph_facts,
    materialize_graph_index,
)
from importtrail.rag.models import EmbeddingRecord, FileMetadata, IndexedFile, IndexMetadata
from importtrail.rag.storage import LEXICAL_MODEL, LEXICAL_REVISION, SQLiteIndex
from importtrail.resolver import RESOLVER_VERSION, resolve_asset_import, resolve_import
from importtrail.scanner import scan_repository
from importtrail.tsconfig import AliasConfig, load_alias_configs

CHUNKING_VERSION = "ast-chunks-5"
_INDEX_BATCH_SIZE = 32


class IndexBudgetError(ValueError):
    """Raised inside indexing when file, byte, or chunk budgets are exceeded."""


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


def _alias_config_hash(aliases: tuple[AliasConfig, ...]) -> str:
    payload = [
        {
            "directory": cfg.directory,
            "base_url": cfg.base_url,
            "rules": [
                {
                    "pattern": rule.pattern,
                    "prefix": rule.prefix,
                    "suffix": rule.suffix,
                    "wildcard": rule.wildcard,
                    "targets": list(rule.targets),
                }
                for rule in cfg.rules
            ],
        }
        for cfg in aliases
    ]
    # Stored imports are resolver output, so a resolver change makes an index stale too.
    payload = {"resolver": RESOLVER_VERSION, "aliases": payload}
    return sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _metadata(root: Path, exclude: tuple[str, ...], provider: EmbeddingProvider,
              alias_hash: str | None = None) -> IndexMetadata:
    resolved_hash = _alias_config_hash(load_alias_configs(root)) if alias_hash is None else alias_hash
    return IndexMetadata(str(root), exclude, _parser_version(), CHUNKING_VERSION,
                         provider.identity.model, provider.identity.revision,
                         alias_config_hash=resolved_hash)


def _lexical_metadata(root: Path, exclude: tuple[str, ...],
                      alias_hash: str | None = None) -> IndexMetadata:
    resolved_hash = _alias_config_hash(load_alias_configs(root)) if alias_hash is None else alias_hash
    return IndexMetadata(str(root), exclude, _parser_version(), CHUNKING_VERSION,
                         LEXICAL_MODEL, LEXICAL_REVISION,
                         alias_config_hash=resolved_hash)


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


def _resolve(
    repository: Path,
    record: ImportRecord,
    available: frozenset[str],
    aliases: tuple[AliasConfig, ...] = (),
) -> ImportRecord:
    asset = resolve_asset_import(repository, record.source, record.specifier, aliases)
    if asset is None:
        status, target, candidates = resolve_import(record.source, record.specifier, available, aliases)
    else:
        status, target, candidates = "asset", asset, ()
    return ImportRecord(
        record.source, record.line, record.specifier, record.kind,
        status, target, candidates,
        type_only=record.type_only,
        dynamic=record.dynamic,
    )


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Indexing was cancelled")


def _index_repository(root: Path | str, provider: EmbeddingProvider | None, *,
                      exclude: Iterable[str] = (),
                      database_path: Path | str | None = None,
                      on_progress: Callable[[int, int], None] | None = None,
                      cancel_event: threading.Event | None = None,
                      max_files: int | None = None,
                      max_bytes: int | None = None,
                      max_file_bytes: int | None = None,
                      max_chunks: int | None = None) -> IndexReport:
    started = perf_counter()
    repository = Path(root).resolve(strict=True)
    if not repository.is_dir():
        raise ValueError("Repository root must be a directory")
    exclusions = tuple(sorted(set(exclude)))
    aliases = load_alias_configs(repository)
    alias_hash = _alias_config_hash(aliases)
    identity = (_metadata(repository, exclusions, provider, alias_hash)
                if provider is not None else _lexical_metadata(repository, exclusions, alias_hash))
    with SQLiteIndex(identity, database_path) as index, index.transaction():
        # BEGIN IMMEDIATE serializes this scan, plan, and commit with other
        # writers to the same repository index.
        _check_cancelled(cancel_event)
        paths = scan_repository(repository, exclusions)
        if max_files is not None and len(paths) > max_files:
            raise IndexBudgetError(f"ML dashboard supports at most {max_files} source files")
        available = frozenset(path.as_posix() for path in paths)
        previous = {} if index.needs_rebuild else {item.path: item for item in index.list_files()}
        current: dict[str, FileMetadata] = {}
        total_bytes = 0
        # Retain file bytes only when small enough? Keep bounded cache for changed files only.
        raw_changed_bytes: dict[str, bytes] = {}
        for path in paths:
            _check_cancelled(cancel_event)
            absolute = repository / path
            stat = absolute.stat()
            if max_file_bytes is not None and stat.st_size > max_file_bytes:
                raise IndexBudgetError(f"A source file exceeds the {max_file_bytes // 1000} KB ML limit")
            total_bytes += stat.st_size
            if max_bytes is not None and total_bytes > max_bytes:
                raise IndexBudgetError(f"Repository source exceeds the {max_bytes // 1_000_000} MB ML limit")
            relative = path.as_posix()
            prev = previous.get(relative)
            contents = absolute.read_bytes()
            digest = sha256(contents).hexdigest()
            current[relative] = FileMetadata(relative, digest, len(contents), stat.st_mtime_ns)
            if prev is None or prev.content_hash != digest:
                raw_changed_bytes[relative] = contents
        old_paths = set(previous)
        new_paths = set(current)
        added_paths = sorted(new_paths - old_paths)
        deleted_paths = sorted(old_paths - new_paths)
        modified_paths = sorted(path for path in new_paths & old_paths
                                if current[path].content_hash != previous[path].content_hash)
        unchanged_paths = sorted(new_paths & old_paths - set(modified_paths))
        changed_paths = added_paths + modified_paths
        inventory_changed = bool(added_paths or deleted_paths or index.needs_rebuild)

        # Bulk-load imports in one SQL query instead of N+1 get_file() calls on unchanged files.
        unchanged_set = set(unchanged_paths)
        all_imports = index.list_all_imports() if unchanged_set else {}
        cached_imports = {
            path: records
            for path in unchanged_paths
            if (records := all_imports.get(path)) is not None
            and (inventory_changed or any(record.resolution in ("asset", "unresolved") for record in records))
        }

        # Stage deletes/reset inside the transaction; any failure or cancellation rolls back atomically.
        index.reset_for_configuration()
        for relative in deleted_paths + modified_paths:
            index.delete_file(relative)

        running_chunks = index.count_chunks() if max_chunks is not None else 0
        if max_chunks is not None and running_chunks > max_chunks:
            raise IndexBudgetError(f"ML dashboard supports at most {max_chunks} chunks")

        total_changed = len(changed_paths)
        chunks_embedded = 0
        reresolved = 0
        extracted_file_facts: dict[str, FileGraphFacts] = {}
        for batch_start in range(0, total_changed, _INDEX_BATCH_SIZE):
            _check_cancelled(cancel_event)
            batch = changed_paths[batch_start: batch_start + _INDEX_BATCH_SIZE]
            batch_parsed: list[tuple[
                str,
                list[Chunk],
                tuple[ImportRecord, ...],
                tuple[ExportRecord, ...],
                tuple[ImportedSymbol, ...],
            ]] = []
            for relative in batch:
                source = raw_changed_bytes.pop(relative, None)
                if source is None:
                    file_path = repository / Path(relative)
                    source = file_path.read_bytes()
                if sha256(source).hexdigest() != current[relative].content_hash:
                    raise RuntimeError(f"Source changed during indexing: {relative}")
                if extract_source is _DEFAULT_EXTRACT_SOURCE:
                    parsed_tree = parse_source_tree(relative, source)
                    raw_imports, exports, raw_symbols, _diagnostics = extract_source_with_symbols(
                        relative, source, tree=parsed_tree
                    )
                    if _chunk_bytes is _DEFAULT_CHUNK_BYTES:
                        file_chunks, _chunk_diags = _chunk_bytes(relative, source, tree=parsed_tree)
                    else:
                        file_chunks, _chunk_diags = _chunk_bytes(relative, source)
                    extracted_file_facts[relative] = extract_file_graph_facts(
                        relative, source, parsed_tree, file_chunks
                    )
                else:
                    raw_imports, exports, _diagnostics = extract_source(relative, source)
                    raw_symbols = ()
                    file_chunks, _chunk_diags = _chunk_bytes(relative, source)
                if max_chunks is not None:
                    running_chunks += len(file_chunks)
                    if running_chunks > max_chunks:
                        raise IndexBudgetError(f"ML dashboard supports at most {max_chunks} chunks")
                imports = tuple(
                    ImportRecord(
                        relative, item.line, item.specifier, item.kind, "unresolved",
                        type_only=item.type_only, dynamic=item.dynamic,
                    )
                    for item in raw_imports
                )
                batch_parsed.append((relative, file_chunks, imports, exports, raw_symbols))

            batch_embeddings: list[EmbeddingRecord] = []
            if provider is not None:
                batch_chunks = [chunk for _rel, fchunks, _imp, _exp, _sym in batch_parsed for chunk in fchunks]
                if batch_chunks:
                    vectors = encode_vectors(provider, [chunk.text for chunk in batch_chunks])
                    batch_embeddings = [
                        EmbeddingRecord(chunk.id, tuple(float(value) for value in vector),
                                        identity.embedding_model, identity.embedding_revision)
                        for chunk, vector in zip(batch_chunks, vectors, strict=True)
                    ]

            batch_files = [current[rel] for rel, _fc, _ri, _exp, _rs in batch_parsed]
            batch_all_chunks = [chunk for _rel, fchunks, _ri, _exp, _rs in batch_parsed for chunk in fchunks]
            index.put_files_bulk(batch_files)
            index.put_chunks_bulk(batch_all_chunks, assume_new=True)
            for relative, _file_chunks, raw_imports, exports, raw_symbols in batch_parsed:
                resolved = tuple(_resolve(repository, item, available, aliases) for item in raw_imports)
                index.put_imports(relative, resolved, skip_delete=True)
                target_by_key = {(rec.line, rec.specifier): rec.target for rec in resolved}
                resolved_symbols = tuple(
                    (sym, target_by_key.get((sym.line, sym.specifier)))
                    for sym in raw_symbols
                )
                index.put_imported_symbols(relative, resolved_symbols, skip_delete=True)
                index.put_exports(relative, exports, skip_delete=True)
                reresolved += len(resolved)
            for embedding in batch_embeddings:
                index.put_embedding(embedding)
                chunks_embedded += 1

            if on_progress is not None:
                on_progress(min(total_changed, batch_start + len(batch)), total_changed)

        for relative, records in cached_imports.items():
            if inventory_changed:
                resolved = tuple(_resolve(repository, item, available, aliases) for item in records)
                reresolved += len(resolved)
            else:
                resolved = tuple(_resolve(repository, item, available, aliases)
                                 if item.resolution in ("asset", "unresolved") else item
                                 for item in records)
                reresolved += sum(item.resolution in ("asset", "unresolved")
                                  for item in records)
            if resolved != records:
                index.put_imports(relative, resolved)
                target_by_key = {(rec.line, rec.specifier): rec.target for rec in resolved}
                existing_syms = index.get_imported_symbols(relative)
                if existing_syms:
                    updated_syms = tuple(
                        (
                            ImportedSymbol(
                                relative, int(sym["line"]), str(sym["specifier"]),
                                str(sym["imported_name"]), str(sym["local_name"]),
                                bool(sym["type_only"]),
                            ),
                            target_by_key.get((int(sym["line"]), str(sym["specifier"]))),
                        )
                        for sym in existing_syms
                    )
                    index.put_imported_symbols(relative, updated_syms)
        # Re-verify changed files via sha256 and unchanged files via stat (falling back to sha256 on change).
        changed_set = set(changed_paths)
        for relative, file in current.items():
            abs_path = repository / relative
            if relative in changed_set:
                if sha256(abs_path.read_bytes()).hexdigest() != file.content_hash:
                    raise RuntimeError(f"Source changed during indexing: {relative}")
            else:
                st = abs_path.stat()
                if st.st_size != file.size_bytes or st.st_mtime_ns != file.modified_ns:
                    if sha256(abs_path.read_bytes()).hexdigest() != file.content_hash:
                        raise RuntimeError(f"Source changed during indexing: {relative}")
        if frozenset(path.as_posix() for path in scan_repository(repository, exclusions)) != available:
            raise RuntimeError("Repository source inventory changed during indexing")
        # Rebuild derived schema v3 graph tables whenever any file changed, moved, was deleted,
        # or on configuration rebuild — reusing already-parsed AST facts and updating only
        # affected files incrementally when inventory is unchanged.
        if inventory_changed or changed_paths or deleted_paths:
            materialize_graph_index(
                index,
                repository,
                changed_paths=changed_paths,
                deleted_paths=deleted_paths,
                inventory_changed=inventory_changed,
                file_facts=extracted_file_facts,
            )
        reused = 0
        if provider is not None and unchanged_paths:
            total_emb = index.count_embeddings(identity.embedding_model, identity.embedding_revision)
            reused = max(0, total_emb - chunks_embedded)
    return IndexReport(len(added_paths), len(modified_paths), len(deleted_paths),
                       len(unchanged_paths), chunks_embedded, reused, reresolved,
                       perf_counter() - started)


def index_repository(root: Path | str, provider: EmbeddingProvider, *,
                     exclude: Iterable[str] = (), database_path: Path | str | None = None,
                     on_progress: Callable[[int, int], None] | None = None,
                     cancel_event: threading.Event | None = None,
                     max_files: int | None = None, max_bytes: int | None = None,
                     max_file_bytes: int | None = None, max_chunks: int | None = None) -> IndexReport:
    """Update a local index, encoding only chunks in added or changed files.

    The provider is supplied by the caller; this function never downloads a
    model or sends source to a service. Files are scanned and hashed every run.
    Only changed files are parsed in bounded batches. Source inventory changes
    re-resolve cached imports; asset and unresolved imports are rechecked on
    every pass. All database changes commit together after parsing and
    inference succeed.
    """
    return _index_repository(root, provider, exclude=exclude, database_path=database_path,
                             on_progress=on_progress, cancel_event=cancel_event,
                             max_files=max_files, max_bytes=max_bytes,
                             max_file_bytes=max_file_bytes, max_chunks=max_chunks)


def index_repository_lexical(root: Path | str, *,
                             exclude: Iterable[str] = (),
                             database_path: Path | str | None = None,
                             on_progress: Callable[[int, int], None] | None = None,
                             cancel_event: threading.Event | None = None,
                             max_files: int | None = None, max_bytes: int | None = None,
                             max_file_bytes: int | None = None, max_chunks: int | None = None) -> IndexReport:
    """Incrementally index AST chunks for FTS5/BM25 search without any ML model."""
    return _index_repository(root, None, exclude=exclude, database_path=database_path,
                             on_progress=on_progress, cancel_event=cancel_event,
                             max_files=max_files, max_bytes=max_bytes,
                             max_file_bytes=max_file_bytes, max_chunks=max_chunks)
