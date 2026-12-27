"""Transactional, repository-bound SQLite storage for future RAG retrieval."""

from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import struct
import time

from importtrail.ml.models import Chunk
from importtrail.models import ExportRecord, ImportRecord, ImportedSymbol
from importtrail.rag.models import EmbeddingRecord, FileMetadata, IndexedFile, IndexMetadata

SCHEMA_VERSION = 3
LEXICAL_MODEL = "lexical-fts5"
LEXICAL_REVISION = "bm25-4"
_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_SPLIT_RE = re.compile(r"([a-z0-9])([A-Z])|([A-Z]+)([A-Z][a-z])")


def expand_fts_tokens(text: str, *, max_chars: int = 8000) -> str:
    """Keep original identifiers alongside split camelCase/PascalCase/snake_case tokens."""
    sample = text[:max_chars]
    parts: list[str] = []
    for raw in _FTS_TOKEN_RE.findall(sample):
        low = raw.lower()
        parts.append(low)
        if "_" in raw or any(ch.isupper() for ch in raw[1:]):
            spaced = _CAMEL_SPLIT_RE.sub(
                lambda m: f"{m.group(1) or m.group(3)} {m.group(2) or m.group(4)}",
                raw,
            )
            for piece in spaced.replace("_", " ").split():
                piece_low = piece.lower()
                if piece_low and piece_low != low:
                    parts.append(piece_low)
    return " ".join(parts)


def _split_only_fts_tokens(text: str, *, max_chars: int = 8000) -> str:
    """Return deduplicated split sub-words from compound identifiers for FTS recall only."""
    sample = text[:max_chars]
    seen: set[str] = set()
    parts: list[str] = []
    for raw in _FTS_TOKEN_RE.findall(sample):
        if "_" not in raw and not any(ch.isupper() for ch in raw[1:]):
            continue
        low = raw.lower()
        spaced = _CAMEL_SPLIT_RE.sub(
            lambda m: f"{m.group(1) or m.group(3)} {m.group(2) or m.group(4)}",
            raw,
        )
        for piece in spaced.replace("_", " ").split():
            piece_low = piece.lower()
            if piece_low and piece_low != low and piece_low not in seen:
                seen.add(piece_low)
                parts.append(piece_low)
    return " ".join(parts)


def _fts_columns_for_chunk(chunk: Chunk) -> tuple[str, str, str, str]:
    path_text = chunk.path.replace("/", " ").replace(".", " ").replace("-", " ")
    path_tokens = expand_fts_tokens(path_text, max_chars=512)
    symbol_tokens = expand_fts_tokens(chunk.name or "", max_chars=256)
    # Keep raw body text separate from split sub-words so compound identifiers
    # (e.g. useStore, getState, setState) stay searchable without inflating BM25 TF.
    body_tokens = chunk.text[:8000]
    body_split_tokens = _split_only_fts_tokens(chunk.text, max_chars=8000)
    return path_tokens, symbol_tokens, body_tokens, body_split_tokens


def _cache_root() -> Path:
    cache = os.environ.get("LOCALAPPDATA") if os.name == "nt" else os.environ.get("XDG_CACHE_HOME")
    return (Path(cache) if cache else Path.home() / ".cache") / "ImportTrail"


def _index_digest(repository_root: str, exclusions: tuple[str, ...]) -> str:
    scope = {"repository_root": repository_root, "exclusions": exclusions}
    return sha256(json.dumps(scope, sort_keys=True).encode("utf-8")).hexdigest()


def default_index_path(metadata: IndexMetadata) -> Path:
    """Choose a local cache database isolated by repository, exclusions, and mode."""
    digest = _index_digest(metadata.repository_root, metadata.exclusions)
    is_lexical = (
        metadata.embedding_model == LEXICAL_MODEL
        and metadata.embedding_revision == LEXICAL_REVISION
    )
    folder = "lexical-indexes" if is_lexical else "indexes"
    return _cache_root() / folder / digest / "index.sqlite3"


def remove_index_dirs_for_root(source_root: Path, *, allowed_parent: Path) -> None:
    """Remove lexical and embedding index dirs strictly bound to an evicted snapshot root."""
    resolved_parent = allowed_parent.resolve()
    resolved_source = source_root.resolve()
    if not resolved_source.is_relative_to(resolved_parent):
        return
    digest = _index_digest(str(resolved_source), ())
    root = _cache_root()
    for folder in ("lexical-indexes", "indexes"):
        target = root / folder / digest
        if target.is_dir() and target.resolve().is_relative_to((root / folder).resolve()):
            try:
                shutil.rmtree(target)
            except OSError:
                pass


def cleanup_orphaned_snapshot_indexes(snapshots_base: Path, active_folders: set[Path]) -> None:
    """Sweep orphaned index dirs whose metadata proves they belong to missing snapshots."""
    resolved_base = snapshots_base.resolve()
    resolved_active = {folder.resolve() for folder in active_folders}
    root = _cache_root()
    for folder in ("lexical-indexes", "indexes"):
        container = root / folder
        if not container.is_dir():
            continue
        resolved_container = container.resolve()
        for entry in container.iterdir():
            if not entry.is_dir():
                continue
            db_path = entry / "index.sqlite3"
            if not db_path.is_file():
                continue
            try:
                conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=1.0)
                try:
                    row = conn.execute(
                        "SELECT value FROM metadata WHERE key = 'identity'"
                    ).fetchone()
                finally:
                    conn.close()
                if row is None:
                    continue
                payload = json.loads(row[0])
                repo_root_raw = payload.get("repository_root")
                if not isinstance(repo_root_raw, str) or not repo_root_raw:
                    continue
                repo_root = Path(repo_root_raw).resolve()
            except (sqlite3.Error, ValueError, OSError, TypeError):
                continue
            # Fail closed: never touch local repository indexes or non-snapshot paths.
            if not repo_root.is_relative_to(resolved_base):
                continue
            snapshot_folder = (repo_root.parent if repo_root.name == "source" else repo_root).resolve()
            if snapshot_folder in resolved_active or repo_root.is_dir():
                continue
            if entry.resolve().is_relative_to(resolved_container):
                try:
                    shutil.rmtree(entry)
                except OSError:
                    pass


class SQLiteIndex:
    """Persist records for exactly one repository and producer configuration.

    Writes must occur inside :meth:`transaction`. Each instance owns one SQLite
    connection; create a separate instance per thread or request. This layer
    does not scan files or compute embeddings.
    """

    def __init__(self, metadata: IndexMetadata, path: Path | str | None = None) -> None:
        if metadata.schema_version != SCHEMA_VERSION:
            raise ValueError("Unsupported requested schema version")
        root = Path(metadata.repository_root).resolve(strict=True)
        if not root.is_dir():
            raise ValueError("Repository root must be a directory")
        self.metadata = IndexMetadata(str(root), tuple(sorted(set(metadata.exclusions))),
                                      metadata.parser_version, metadata.chunking_version,
                                      metadata.embedding_model, metadata.embedding_revision,
                                      SCHEMA_VERSION, metadata.alias_config_hash)
        self.path = Path(path) if path is not None else default_index_path(self.metadata)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.path, isolation_level=None, timeout=5.0)
        self._connection.row_factory = sqlite3.Row
        self.needs_rebuild = False
        self.schema_outdated = False
        self._verified_paths: set[str] | None = None
        self._db_schema_version = SCHEMA_VERSION
        self._fts_col_count = 5
        try:
            self._connection.execute("PRAGMA foreign_keys = ON")
            self._connection.execute("PRAGMA busy_timeout = 5000")
            self._enable_wal()
            self._initialize()
        except BaseException:
            self._connection.close()
            raise

    def __enter__(self) -> "SQLiteIndex":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Close this instance's SQLite connection."""
        self._connection.close()

    @contextmanager
    def snapshot(self) -> Iterator["SQLiteIndex"]:
        """Read one consistent database snapshot without taking a write lock."""
        if self._connection.in_transaction:
            raise RuntimeError("Nested index transactions are unsupported")
        prior_rebuild = self.needs_rebuild
        self._connection.execute("BEGIN")
        self._verified_paths = set()
        try:
            self.refresh_configuration()
            yield self
        finally:
            self._verified_paths = None
            self._connection.rollback()
            self.needs_rebuild = prior_rebuild

    @contextmanager
    def transaction(self) -> Iterator["SQLiteIndex"]:
        """Commit every write together, or roll all writes back on failure."""
        if self._connection.in_transaction:
            raise RuntimeError("Nested index transactions are unsupported")
        prior_rebuild = self.needs_rebuild
        self._connection.execute("BEGIN IMMEDIATE")
        self._verified_paths = set()
        try:
            self.refresh_configuration()
            yield self
        except BaseException:
            self._verified_paths = None
            self._connection.rollback()
            self.needs_rebuild = prior_rebuild
            raise
        else:
            self._verified_paths = None
            self._connection.commit()

    def _enable_wal(self) -> None:
        """Switch to WAL mode, retrying brief SQLite busy errors during concurrent open."""
        deadline = time.monotonic() + 5.0
        delay = 0.01
        while True:
            try:
                mode = str(self._connection.execute("PRAGMA journal_mode").fetchone()[0]).lower()
                if mode == "wal":
                    return
                self._connection.execute("PRAGMA journal_mode = WAL")
                return
            except sqlite3.OperationalError as error:
                message = str(error).lower()
                if ("locked" not in message and "busy" not in message) or time.monotonic() >= deadline:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 0.1)

    def _create_v3_tables(self) -> None:
        statements = (
            "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
            """CREATE TABLE files (
                path TEXT PRIMARY KEY, content_hash TEXT NOT NULL,
                size_bytes INTEGER NOT NULL, modified_ns INTEGER NOT NULL
            )""",
            """CREATE TABLE chunks (
                rowid_pk INTEGER PRIMARY KEY AUTOINCREMENT,
                id TEXT NOT NULL UNIQUE,
                file_path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
                kind TEXT NOT NULL, name TEXT, start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL, text TEXT NOT NULL
            )""",
            "CREATE INDEX idx_chunks_file_path ON chunks(file_path)",
            """CREATE TABLE embeddings (
                chunk_id TEXT PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
                model TEXT NOT NULL, revision TEXT NOT NULL,
                dimensions INTEGER NOT NULL, vector BLOB NOT NULL
            )""",
            """CREATE TABLE imports (
                file_path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
                ordinal INTEGER NOT NULL, line INTEGER NOT NULL, specifier TEXT NOT NULL,
                kind TEXT NOT NULL, resolution TEXT NOT NULL, target TEXT,
                candidates_json TEXT NOT NULL,
                type_only INTEGER NOT NULL DEFAULT 0,
                dynamic INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (file_path, ordinal)
            )""",
            """CREATE TABLE imported_symbols (
                file_path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
                ordinal INTEGER NOT NULL, line INTEGER NOT NULL, specifier TEXT NOT NULL,
                imported_name TEXT NOT NULL, local_name TEXT NOT NULL,
                type_only INTEGER NOT NULL DEFAULT 0, target TEXT,
                PRIMARY KEY (file_path, ordinal)
            )""",
            "CREATE INDEX idx_imported_symbols_target ON imported_symbols(target)",
            "CREATE INDEX idx_imported_symbols_name ON imported_symbols(imported_name)",
            """CREATE TABLE exports (
                file_path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
                ordinal INTEGER NOT NULL, line INTEGER NOT NULL, kind TEXT NOT NULL,
                name TEXT NOT NULL, specifier TEXT,
                type_only INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (file_path, ordinal)
            )""",
            "CREATE INDEX idx_exports_name ON exports(name)",
            """CREATE TABLE file_links (
                source_path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
                target_path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
                kind TEXT NOT NULL CHECK (kind IN ('dts_doc_of', 'test_of', 'reexport_of')),
                depth INTEGER NOT NULL DEFAULT 1 CHECK (depth >= 1),
                line INTEGER NOT NULL DEFAULT 1 CHECK (line >= 1),
                PRIMARY KEY (source_path, target_path, kind)
            )""",
            "CREATE INDEX idx_file_links_target ON file_links(target_path, kind)",
            """CREATE TABLE symbol_docs (
                runtime_path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
                symbol_name TEXT NOT NULL,
                doc_source_path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
                doc_line INTEGER NOT NULL CHECK (doc_line >= 1),
                doc_text TEXT NOT NULL,
                PRIMARY KEY (runtime_path, symbol_name, doc_source_path, doc_line)
            )""",
            "CREATE INDEX idx_symbol_docs_source ON symbol_docs(doc_source_path)",
            """CREATE TABLE chunk_calls (
                caller_chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
                callee_chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
                line INTEGER NOT NULL CHECK (line >= 1),
                via_symbol TEXT NOT NULL DEFAULT '',
                resolution TEXT NOT NULL CHECK (resolution IN ('local', 'imported', 'barrel')),
                PRIMARY KEY (caller_chunk_id, callee_chunk_id, line, via_symbol)
            )""",
            "CREATE INDEX idx_chunk_calls_callee ON chunk_calls(callee_chunk_id)",
            """CREATE VIRTUAL TABLE chunks_fts USING fts5(
                chunk_id UNINDEXED,
                path_tokens,
                symbol_tokens,
                body_tokens,
                body_split_tokens
            )""",
        )
        for statement in statements:
            self._connection.execute(statement)

    def _upgrade_to_v3(self) -> None:
        """Atomically rebuild derived schema v1/v2 tables into schema v3 inside a transaction."""
        for trigger in ("chunks_insert", "chunks_delete", "chunks_update"):
            self._connection.execute(f"DROP TRIGGER IF EXISTS {trigger}")
        for table in (
            "chunks_fts",
            "chunk_calls",
            "symbol_docs",
            "file_links",
            "imported_symbols",
            "exports",
            "imports",
            "embeddings",
            "chunks",
            "files",
        ):
            self._connection.execute(f"DROP TABLE IF EXISTS {table}")
        self._create_v3_tables()
        self._connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        self._db_schema_version = SCHEMA_VERSION
        self._fts_col_count = 5
        self.schema_outdated = False

    def _initialize(self) -> None:
        version = int(self._connection.execute("PRAGMA user_version").fetchone()[0])
        if version == 0:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                # Re-check under the SQLite write lock so concurrent initial
                # openers serialize cleanly across threads and processes.
                version = int(self._connection.execute("PRAGMA user_version").fetchone()[0])
                if version == 0:
                    # A nonempty, unversioned database is never silently claimed.
                    objects = self._connection.execute(
                        "SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchall()
                    if objects:
                        raise ValueError("Unversioned database is not an ImportTrail index")
                    self._create_v3_tables()
                    self._connection.execute("INSERT INTO metadata VALUES (?, ?)",
                                             ("identity", json.dumps(self.metadata.to_dict(), sort_keys=True)))
                    self._connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                    version = SCHEMA_VERSION
                self._connection.commit()
            except BaseException:
                if self._connection.in_transaction:
                    self._connection.rollback()
                raise
        if version not in (1, 2, SCHEMA_VERSION):
            raise ValueError(f"Unsupported index schema version: {version}")
        row = self._connection.execute("SELECT value FROM metadata WHERE key = 'identity'").fetchone()
        if row is None:
            raise ValueError("Index identity is missing")
        previous = json.loads(row[0])
        current = self.metadata.to_dict()
        if any(previous.get(key) != current[key] for key in ("repository_root", "exclusions")):
            raise ValueError("Index belongs to another repository or exclusion configuration")
        self._db_schema_version = version
        self._fts_col_count = len(self._connection.execute("PRAGMA table_info(chunks_fts)").fetchall()) if version >= 2 else 2
        if version < SCHEMA_VERSION:
            # Leave v1/v2 untouched on read-only opens; rebuild atomically in reset_for_configuration().
            self.schema_outdated = True
            self.needs_rebuild = True
        elif previous != current or self._fts_col_count < 5:
            self.needs_rebuild = True

    def _require_transaction(self) -> None:
        if not self._connection.in_transaction:
            raise RuntimeError("Index writes require a transaction")
        if self.needs_rebuild:
            raise RuntimeError("Reset index configuration before writing")

    def reset_for_configuration(self) -> None:
        """Invalidate derived data on producer change and atomically migrate v1/v2 to v3."""
        if not self._connection.in_transaction:
            raise RuntimeError("Index reset requires a transaction")
        if self._db_schema_version < SCHEMA_VERSION:
            self._upgrade_to_v3()
            self._connection.execute("UPDATE metadata SET value = ? WHERE key = 'identity'",
                                     (json.dumps(self.metadata.to_dict(), sort_keys=True),))
            self.needs_rebuild = False
            return
        if self.needs_rebuild:
            if self._fts_col_count < 5:
                self._connection.execute("DROP TABLE IF EXISTS chunks_fts")
                self._connection.execute(
                    """CREATE VIRTUAL TABLE chunks_fts USING fts5(
                        chunk_id UNINDEXED,
                        path_tokens,
                        symbol_tokens,
                        body_tokens,
                        body_split_tokens
                    )"""
                )
                self._fts_col_count = 5
            else:
                self._connection.execute("DELETE FROM chunks_fts")
            self._connection.execute("DELETE FROM files")
            self._connection.execute("UPDATE metadata SET value = ? WHERE key = 'identity'",
                                     (json.dumps(self.metadata.to_dict(), sort_keys=True),))
            self.needs_rebuild = False

    def refresh_configuration(self) -> None:
        """Refresh producer identity and schema version inside a consistent transaction."""
        if not self._connection.in_transaction:
            raise RuntimeError("Index identity refresh requires a transaction")
        version = int(self._connection.execute("PRAGMA user_version").fetchone()[0])
        if version not in (1, 2, SCHEMA_VERSION):
            raise ValueError(f"Unsupported index schema version: {version}")
        row = self._connection.execute("SELECT value FROM metadata WHERE key = 'identity'").fetchone()
        if row is None:
            raise ValueError("Index identity is missing")
        previous = json.loads(row[0])
        current = self.metadata.to_dict()
        if any(previous.get(key) != current[key] for key in ("repository_root", "exclusions")):
            raise ValueError("Index belongs to another repository or exclusion configuration")
        self._db_schema_version = version
        self._fts_col_count = len(self._connection.execute("PRAGMA table_info(chunks_fts)").fetchall()) if version >= 2 else 2
        self.schema_outdated = version < SCHEMA_VERSION
        self.needs_rebuild = self.schema_outdated or previous != current or self._fts_col_count < 5

    def _check_key(self, relative: str) -> None:
        """Validate a root-relative database key without following the filesystem."""
        path = Path(relative)
        if not relative or path.is_absolute() or "\\" in relative or any(p in ("", ".", "..") for p in relative.split("/")):
            raise ValueError("Index paths must be root-relative POSIX paths")

    def _check_path(self, relative: str) -> None:
        cache = self._verified_paths
        if cache is not None and relative in cache:
            return
        self._check_key(relative)
        path = Path(relative)
        root = Path(self.metadata.repository_root)
        try:
            (root / path).resolve(strict=False).relative_to(root)
        except (ValueError, RuntimeError) as error:
            raise ValueError("Index path escapes repository") from error
        if cache is not None:
            cache.add(relative)

    def put_file(self, file: FileMetadata) -> None:
        """Insert or update one root-relative file record."""
        self._require_transaction()
        self._check_path(file.path)
        if file.size_bytes < 0 or file.modified_ns < 0:
            raise ValueError("File size and modification time must be nonnegative")
        self._connection.execute("""INSERT INTO files VALUES (?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET content_hash=excluded.content_hash,
            size_bytes=excluded.size_bytes, modified_ns=excluded.modified_ns""",
            (file.path, file.content_hash, file.size_bytes, file.modified_ns))

    def put_files_bulk(self, files: list[FileMetadata]) -> None:
        """Insert or update a batch of root-relative file records in one executemany call."""
        self._require_transaction()
        if not files:
            return
        for file in files:
            self._check_path(file.path)
            if file.size_bytes < 0 or file.modified_ns < 0:
                raise ValueError("File size and modification time must be nonnegative")
        self._connection.executemany(
            """INSERT INTO files VALUES (?, ?, ?, ?)
               ON CONFLICT(path) DO UPDATE SET content_hash=excluded.content_hash,
               size_bytes=excluded.size_bytes, modified_ns=excluded.modified_ns""",
            [(f.path, f.content_hash, f.size_bytes, f.modified_ns) for f in files],
        )

    def put_chunks_bulk(self, chunks: list[Chunk], *, assume_new: bool = False) -> None:
        """Insert or update chunks and rowid-synced FTS5 entries in batched SQL operations."""
        self._require_transaction()
        if not chunks:
            return
        checked_paths: set[str] = set()
        for chunk in chunks:
            if chunk.path not in checked_paths:
                self._check_path(chunk.path)
                checked_paths.add(chunk.path)
            if chunk.start_line < 1 or chunk.end_line < chunk.start_line:
                raise ValueError("Invalid chunk line range")
        if not assume_new:
            ids = [chunk.id for chunk in chunks]
            existing_rowids: list[tuple[int]] = []
            for start in range(0, len(ids), 500):
                batch_ids = ids[start: start + 500]
                placeholders = ",".join("?" for _ in batch_ids)
                existing_rowids.extend(
                    (int(row[0]),)
                    for row in self._connection.execute(
                        f"SELECT rowid_pk FROM chunks WHERE id IN ({placeholders})", batch_ids
                    )
                )
            if existing_rowids:
                self._connection.executemany("DELETE FROM chunks_fts WHERE rowid = ?", existing_rowids)
        self._connection.executemany(
            """INSERT INTO chunks(id, file_path, kind, name, start_line, end_line, text)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET file_path=excluded.file_path, kind=excluded.kind,
               name=excluded.name, start_line=excluded.start_line, end_line=excluded.end_line,
               text=excluded.text""",
            [(c.id, c.path, c.kind, c.name, c.start_line, c.end_line, c.text) for c in chunks],
        )
        rowid_by_id: dict[str, int] = {}
        ids = [chunk.id for chunk in chunks]
        for start in range(0, len(ids), 500):
            batch_ids = ids[start: start + 500]
            placeholders = ",".join("?" for _ in batch_ids)
            for row in self._connection.execute(
                f"SELECT id, rowid_pk FROM chunks WHERE id IN ({placeholders})", batch_ids
            ):
                rowid_by_id[str(row[0])] = int(row[1])
        path_tokens_cache: dict[str, str] = {}
        fts_rows: list[tuple[int, str, str, str, str, str]] = []
        for chunk in chunks:
            pt = path_tokens_cache.get(chunk.path)
            if pt is None:
                path_text = chunk.path.replace("/", " ").replace(".", " ").replace("-", " ")
                pt = expand_fts_tokens(path_text, max_chars=512)
                path_tokens_cache[chunk.path] = pt
            symbol_tokens = expand_fts_tokens(chunk.name or "", max_chars=256)
            body_tokens = chunk.text[:8000]
            body_split_tokens = _split_only_fts_tokens(chunk.text, max_chars=8000)
            fts_rows.append((rowid_by_id[chunk.id], chunk.id, pt, symbol_tokens, body_tokens, body_split_tokens))
        self._connection.executemany(
            "INSERT INTO chunks_fts(rowid, chunk_id, path_tokens, symbol_tokens, body_tokens, body_split_tokens) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            fts_rows,
        )

    def put_chunk(self, chunk: Chunk) -> None:
        """Insert or update a source chunk and its rowid-synced FTS5 row in O(log N)."""
        self._require_transaction()
        self._check_path(chunk.path)
        if chunk.start_line < 1 or chunk.end_line < chunk.start_line:
            raise ValueError("Invalid chunk line range")
        existing = self._connection.execute(
            "SELECT rowid_pk FROM chunks WHERE id = ?", (chunk.id,)
        ).fetchone()
        row = self._connection.execute(
            """INSERT INTO chunks(id, file_path, kind, name, start_line, end_line, text)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET file_path=excluded.file_path, kind=excluded.kind,
               name=excluded.name, start_line=excluded.start_line, end_line=excluded.end_line,
               text=excluded.text
               RETURNING rowid_pk""",
            (chunk.id, chunk.path, chunk.kind, chunk.name,
             chunk.start_line, chunk.end_line, chunk.text),
        ).fetchone()
        rowid_pk = int(row[0])
        if existing is not None:
            self._connection.execute("DELETE FROM chunks_fts WHERE rowid = ?", (rowid_pk,))
        path_tokens, symbol_tokens, body_tokens, body_split_tokens = _fts_columns_for_chunk(chunk)
        self._connection.execute(
            "INSERT INTO chunks_fts(rowid, chunk_id, path_tokens, symbol_tokens, body_tokens, body_split_tokens) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (rowid_pk, chunk.id, path_tokens, symbol_tokens, body_tokens, body_split_tokens),
        )

    def put_embedding(self, embedding: EmbeddingRecord) -> None:
        """Persist a finite float64 vector tied to the configured model."""
        self._require_transaction()
        if (embedding.model, embedding.revision) != (self.metadata.embedding_model, self.metadata.embedding_revision):
            raise ValueError("Embedding model does not match index identity")
        if not embedding.vector or not all(math.isfinite(value) for value in embedding.vector):
            raise ValueError("Embedding vector must contain finite values")
        vector = struct.pack(f"<{len(embedding.vector)}d", *embedding.vector)
        self._connection.execute("""INSERT INTO embeddings VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(chunk_id) DO UPDATE SET model=excluded.model, revision=excluded.revision,
            dimensions=excluded.dimensions, vector=excluded.vector""",
            (embedding.chunk_id, embedding.model, embedding.revision, len(embedding.vector), vector))

    def put_imports(self, path: str, records: tuple[ImportRecord, ...], *, skip_delete: bool = False) -> None:
        """Replace all import occurrences for one file, retaining metadata and order."""
        self._require_transaction()
        self._check_path(path)
        if any(record.source != path or record.line < 1 for record in records):
            raise ValueError("Import source or line is invalid")
        if not skip_delete:
            self._connection.execute("DELETE FROM imports WHERE file_path = ?", (path,))
        if not records:
            return
        self._connection.executemany(
            "INSERT INTO imports VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(path, ordinal, record.line, record.specifier, record.kind,
              record.resolution, record.target, json.dumps(record.candidates),
              int(record.type_only), int(record.dynamic))
             for ordinal, record in enumerate(records)],
        )

    def put_imported_symbols(
        self,
        path: str,
        records: tuple[tuple[ImportedSymbol, str | None], ...],
        *,
        skip_delete: bool = False,
    ) -> None:
        """Replace imported symbol bindings and their resolved targets for one file."""
        self._require_transaction()
        self._check_path(path)
        if not skip_delete:
            self._connection.execute("DELETE FROM imported_symbols WHERE file_path = ?", (path,))
        if not records:
            return
        self._connection.executemany(
            "INSERT INTO imported_symbols VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(path, ordinal, sym.line, sym.specifier, sym.imported_name,
              sym.local_name, int(sym.type_only), target)
             for ordinal, (sym, target) in enumerate(records)],
        )

    def put_exports(self, path: str, records: tuple[ExportRecord, ...], *, skip_delete: bool = False) -> None:
        """Replace exported symbol declarations for one file."""
        self._require_transaction()
        self._check_path(path)
        if not skip_delete:
            self._connection.execute("DELETE FROM exports WHERE file_path = ?", (path,))
        if not records:
            return
        rows: list[tuple[object, ...]] = []
        ordinal = 0
        for rec in records:
            names = rec.names or ("",)
            for name in names:
                rows.append((path, ordinal, rec.line, rec.kind, name, rec.specifier, int(rec.type_only)))
                ordinal += 1
        self._connection.executemany("INSERT INTO exports VALUES (?, ?, ?, ?, ?, ?, ?)", rows)

    def get_imported_symbols(self, path: str) -> tuple[dict[str, object], ...]:
        """Return persisted imported symbol bindings for one file."""
        self._check_path(path)
        return tuple(
            {
                "file_path": row["file_path"], "line": row["line"],
                "specifier": row["specifier"], "imported_name": row["imported_name"],
                "local_name": row["local_name"], "type_only": bool(row["type_only"]),
                "target": row["target"],
            }
            for row in self._connection.execute(
                "SELECT * FROM imported_symbols WHERE file_path = ? ORDER BY ordinal", (path,)
            )
        )

    def get_exports(self, path: str) -> tuple[ExportRecord, ...]:
        """Return persisted export records for one file."""
        self._check_path(path)
        return tuple(
            ExportRecord(
                row["file_path"], row["line"], row["kind"],
                (row["name"],) if row["name"] else (),
                row["specifier"], bool(row["type_only"]),
            )
            for row in self._connection.execute(
                "SELECT * FROM exports WHERE file_path = ? ORDER BY ordinal", (path,)
            )
        )

    def find_symbol_exports(self, name: str) -> tuple[dict[str, object], ...]:
        """Look up files exporting a symbol name using the indexed exports table."""
        return tuple(
            {
                "file_path": row["file_path"], "line": row["line"],
                "kind": row["kind"], "name": row["name"],
                "specifier": row["specifier"], "type_only": bool(row["type_only"]),
            }
            for row in self._connection.execute(
                "SELECT * FROM exports WHERE name = ? ORDER BY file_path, line", (name,)
            )
        )

    def find_symbol_importers(self, target: str, name: str | None = None) -> tuple[dict[str, object], ...]:
        """Look up files importing ``target`` (optionally filtered to one symbol name)."""
        if name is None:
            cursor = self._connection.execute(
                "SELECT * FROM imported_symbols WHERE target = ? ORDER BY file_path, line", (target,)
            )
        else:
            cursor = self._connection.execute(
                "SELECT * FROM imported_symbols WHERE target = ? AND imported_name = ? "
                "ORDER BY file_path, line",
                (target, name),
            )
        return tuple(
            {
                "file_path": row["file_path"], "line": row["line"],
                "specifier": row["specifier"], "imported_name": row["imported_name"],
                "local_name": row["local_name"], "type_only": bool(row["type_only"]),
                "target": row["target"],
            }
            for row in cursor
        )

    def get_file(self, path: str) -> IndexedFile | None:
        """Load one file with its persisted chunks and import occurrences."""
        self._check_path(path)
        row = self._connection.execute("SELECT * FROM files WHERE path = ?", (path,)).fetchone()
        if row is None:
            return None
        file = FileMetadata(row["path"], row["content_hash"], row["size_bytes"], row["modified_ns"])
        chunks = tuple(Chunk(row["id"], row["file_path"], row["kind"], row["name"],
                             row["start_line"], row["end_line"], row["text"])
                       for row in self._connection.execute(
                           "SELECT * FROM chunks WHERE file_path = ? ORDER BY start_line, id", (path,)))
        if self._db_schema_version >= 2:
            imports = tuple(ImportRecord(row["file_path"], row["line"], row["specifier"],
                                         row["kind"], row["resolution"], row["target"],
                                         tuple(json.loads(row["candidates_json"])),
                                         bool(row["type_only"]), bool(row["dynamic"]))
                            for row in self._connection.execute(
                                "SELECT * FROM imports WHERE file_path = ? ORDER BY ordinal", (path,)))
        else:
            imports = tuple(ImportRecord(row["file_path"], row["line"], row["specifier"],
                                         row["kind"], row["resolution"], row["target"],
                                         tuple(json.loads(row["candidates_json"])))
                            for row in self._connection.execute(
                                "SELECT * FROM imports WHERE file_path = ? ORDER BY ordinal", (path,)))
        return IndexedFile(file, chunks, imports)

    def get_embedding(self, chunk_id: str) -> EmbeddingRecord | None:
        """Load a vector without invoking an embedding model."""
        row = self._connection.execute("SELECT * FROM embeddings WHERE chunk_id = ?", (chunk_id,)).fetchone()
        if row is None:
            return None
        vector = struct.unpack(f"<{row['dimensions']}d", row["vector"])
        return EmbeddingRecord(row["chunk_id"], vector, row["model"], row["revision"])

    def put_file_links(self, source_path: str, records: tuple[tuple[str, str, int, int], ...]) -> None:
        """Replace outgoing graph file links ``(target_path, kind, depth, line)`` for one source file."""
        self._require_transaction()
        self._check_path(source_path)
        self._connection.execute("DELETE FROM file_links WHERE source_path = ?", (source_path,))
        if not records:
            return
        for target_path, kind, depth, line in records:
            self._check_path(target_path)
            if kind not in ("dts_doc_of", "test_of", "reexport_of"):
                raise ValueError(f"Unsupported file link kind: {kind}")
            if depth < 1 or line < 1:
                raise ValueError("File link depth and line must be >= 1")
        self._connection.executemany(
            "INSERT OR REPLACE INTO file_links(source_path, target_path, kind, depth, line) "
            "VALUES (?, ?, ?, ?, ?)",
            [(source_path, target, kind, depth, line) for target, kind, depth, line in records],
        )

    def get_file_links(self, path: str, *, direction: str = "outgoing", kind: str | None = None) -> tuple[dict[str, object], ...]:
        """Query persisted ``file_links`` by source (outgoing) or target (incoming)."""
        self._check_path(path)
        col = "source_path" if direction == "outgoing" else "target_path" if direction == "incoming" else None
        if col is None:
            raise ValueError("direction must be 'outgoing' or 'incoming'")
        if kind is None:
            cursor = self._connection.execute(
                f"SELECT * FROM file_links WHERE {col} = ? ORDER BY source_path, target_path, kind", (path,)
            )
        else:
            cursor = self._connection.execute(
                f"SELECT * FROM file_links WHERE {col} = ? AND kind = ? ORDER BY source_path, target_path",
                (path, kind),
            )
        return tuple(dict(row) for row in cursor)

    def put_symbol_docs(self, runtime_path: str, records: tuple[tuple[str, str, int, str], ...]) -> None:
        """Replace sibling declaration docs ``(symbol_name, doc_source_path, doc_line, doc_text)``."""
        self._require_transaction()
        self._check_path(runtime_path)
        self._connection.execute("DELETE FROM symbol_docs WHERE runtime_path = ?", (runtime_path,))
        if not records:
            return
        for _sym, doc_source_path, doc_line, _doc_text in records:
            self._check_path(doc_source_path)
            if doc_line < 1:
                raise ValueError("Symbol doc line must be >= 1")
        self._connection.executemany(
            "INSERT OR REPLACE INTO symbol_docs(runtime_path, symbol_name, doc_source_path, doc_line, doc_text) "
            "VALUES (?, ?, ?, ?, ?)",
            [(runtime_path, sym, src, line, text) for sym, src, line, text in records],
        )

    def get_symbol_docs(self, runtime_path: str, symbol_name: str | None = None) -> tuple[dict[str, object], ...]:
        """Look up persisted symbol documentation for one runtime file."""
        self._check_path(runtime_path)
        if symbol_name is None:
            cursor = self._connection.execute(
                "SELECT * FROM symbol_docs WHERE runtime_path = ? ORDER BY symbol_name, doc_source_path, doc_line",
                (runtime_path,),
            )
        else:
            cursor = self._connection.execute(
                "SELECT * FROM symbol_docs WHERE runtime_path = ? AND symbol_name = ? "
                "ORDER BY doc_source_path, doc_line",
                (runtime_path, symbol_name),
            )
        return tuple(dict(row) for row in cursor)

    def put_chunk_calls(self, caller_chunk_id: str, records: tuple[tuple[str, int, str, str], ...]) -> None:
        """Replace outgoing call edges ``(callee_chunk_id, line, via_symbol, resolution)``."""
        self._require_transaction()
        self._connection.execute("DELETE FROM chunk_calls WHERE caller_chunk_id = ?", (caller_chunk_id,))
        if not records:
            return
        for _callee, line, _via, resolution in records:
            if line < 1:
                raise ValueError("Call edge line must be >= 1")
            if resolution not in ("local", "imported", "barrel"):
                raise ValueError(f"Unsupported call resolution: {resolution}")
        self._connection.executemany(
            "INSERT OR REPLACE INTO chunk_calls(caller_chunk_id, callee_chunk_id, line, via_symbol, resolution) "
            "VALUES (?, ?, ?, ?, ?)",
            [(caller_chunk_id, callee, line, via, res) for callee, line, via, res in records],
        )

    def get_chunk_calls(self, chunk_id: str, *, direction: str = "outgoing") -> tuple[dict[str, object], ...]:
        """Query persisted ``chunk_calls`` by caller (outgoing) or callee (incoming)."""
        col = "caller_chunk_id" if direction == "outgoing" else "callee_chunk_id" if direction == "incoming" else None
        if col is None:
            raise ValueError("direction must be 'outgoing' or 'incoming'")
        cursor = self._connection.execute(
            f"SELECT * FROM chunk_calls WHERE {col} = ? ORDER BY line, caller_chunk_id, callee_chunk_id",
            (chunk_id,),
        )
        return tuple(dict(row) for row in cursor)

    def delete_file(self, path: str) -> None:
        """Delete a file and cascade chunks, FTS entries (by rowid), vectors, imports, symbols, and graph links."""
        self._require_transaction()
        self._check_key(path)
        if self._db_schema_version >= 3:
            rowids = self._connection.execute(
                "SELECT rowid_pk FROM chunks WHERE file_path = ?", (path,)
            ).fetchall()
            if rowids:
                self._connection.executemany(
                    "DELETE FROM chunks_fts WHERE rowid = ?", [(int(r[0]),) for r in rowids]
                )
        elif self._db_schema_version == 2:
            self._connection.execute(
                "DELETE FROM chunks_fts WHERE chunk_id IN (SELECT id FROM chunks WHERE file_path = ?)",
                (path,),
            )
        self._connection.execute("DELETE FROM files WHERE path = ?", (path,))

    def count_files(self) -> int:
        """Return the number of indexed files without loading rows into Python."""
        return int(self._connection.execute("SELECT COUNT(*) FROM files").fetchone()[0])

    def count_chunks(self) -> int:
        """Return the number of indexed chunks without loading chunk text."""
        return int(self._connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def count_embeddings(self, model: str, revision: str) -> int:
        """Count persisted embeddings for one model identity without loading blobs."""
        return int(self._connection.execute(
            "SELECT COUNT(*) FROM embeddings WHERE model = ? AND revision = ?",
            (model, revision),
        ).fetchone()[0])

    def list_files(self) -> tuple[FileMetadata, ...]:
        """Return stored file metadata in stable path order."""
        return tuple(FileMetadata(row["path"], row["content_hash"], row["size_bytes"],
                                  row["modified_ns"])
                     for row in self._connection.execute("SELECT * FROM files ORDER BY path"))

    def list_chunks(self) -> tuple[Chunk, ...]:
        """Return stored chunks in stable ID order."""
        return tuple(Chunk(row["id"], row["file_path"], row["kind"], row["name"],
                           row["start_line"], row["end_line"], row["text"])
                     for row in self._connection.execute("SELECT * FROM chunks ORDER BY id"))

    def list_all_imports(self) -> dict[str, tuple[ImportRecord, ...]]:
        """Load all stored import records grouped by file path in one query."""
        grouped: dict[str, list[ImportRecord]] = {}
        if self._db_schema_version >= 2:
            cursor = self._connection.execute(
                "SELECT file_path, line, specifier, kind, resolution, target, candidates_json, "
                "type_only, dynamic FROM imports ORDER BY file_path, ordinal"
            )
            for row in cursor:
                grouped.setdefault(row["file_path"], []).append(
                    ImportRecord(
                        row["file_path"], row["line"], row["specifier"], row["kind"],
                        row["resolution"], row["target"], tuple(json.loads(row["candidates_json"])),
                        bool(row["type_only"]), bool(row["dynamic"]),
                    )
                )
        else:
            cursor = self._connection.execute(
                "SELECT file_path, line, specifier, kind, resolution, target, candidates_json "
                "FROM imports ORDER BY file_path, ordinal"
            )
            for row in cursor:
                grouped.setdefault(row["file_path"], []).append(
                    ImportRecord(
                        row["file_path"], row["line"], row["specifier"], row["kind"],
                        row["resolution"], row["target"], tuple(json.loads(row["candidates_json"])),
                    )
                )
        return {path: tuple(items) for path, items in grouped.items()}

    def list_all_imported_symbols(self) -> dict[str, tuple[dict[str, object], ...]]:
        """Load all persisted imported symbol bindings grouped by file path."""
        if self._db_schema_version < 2:
            return {}
        grouped: dict[str, list[dict[str, object]]] = {}
        for row in self._connection.execute(
            "SELECT * FROM imported_symbols ORDER BY file_path, ordinal"
        ):
            grouped.setdefault(row["file_path"], []).append({
                "file_path": row["file_path"], "line": row["line"],
                "specifier": row["specifier"], "imported_name": row["imported_name"],
                "local_name": row["local_name"], "type_only": bool(row["type_only"]),
                "target": row["target"],
            })
        return {path: tuple(items) for path, items in grouped.items()}

    def list_all_exports(self) -> dict[str, tuple[ExportRecord, ...]]:
        """Load all persisted export records grouped by file path."""
        if self._db_schema_version < 2:
            return {}
        grouped: dict[str, list[ExportRecord]] = {}
        for row in self._connection.execute(
            "SELECT * FROM exports ORDER BY file_path, ordinal"
        ):
            grouped.setdefault(row["file_path"], []).append(
                ExportRecord(
                    row["file_path"], row["line"], row["kind"],
                    (row["name"],) if row["name"] else (),
                    row["specifier"], bool(row["type_only"]),
                )
            )
        return {path: tuple(items) for path, items in grouped.items()}

    def list_all_file_links(self) -> tuple[dict[str, object], ...]:
        """Load all schema v3 file links deterministically."""
        if self._db_schema_version < 3:
            return ()
        return tuple(dict(row) for row in self._connection.execute(
            "SELECT * FROM file_links ORDER BY source_path, target_path, kind"
        ))

    def list_all_symbol_docs(self) -> tuple[dict[str, object], ...]:
        """Load all schema v3 symbol docs deterministically."""
        if self._db_schema_version < 3:
            return ()
        return tuple(dict(row) for row in self._connection.execute(
            "SELECT * FROM symbol_docs ORDER BY runtime_path, symbol_name, doc_source_path, doc_line"
        ))

    def list_all_chunk_calls(self) -> tuple[dict[str, object], ...]:
        """Load all schema v3 function-level call edges deterministically."""
        if self._db_schema_version < 3:
            return ()
        return tuple(dict(row) for row in self._connection.execute(
            "SELECT * FROM chunk_calls ORDER BY caller_chunk_id, line, callee_chunk_id"
        ))

    def replace_graph_edges(
        self,
        file_links: list[tuple[str, str, str, int, int]],
        symbol_docs: list[tuple[str, str, str, int, str]],
        chunk_calls: list[tuple[str, str, int, str, str]],
    ) -> None:
        """Atomically replace all schema v3 derived graph tables inside a transaction."""
        self._require_transaction()
        if self._db_schema_version < 3:
            return
        self._connection.execute("DELETE FROM chunk_calls")
        self._connection.execute("DELETE FROM symbol_docs")
        self._connection.execute("DELETE FROM file_links")
        if file_links:
            self._connection.executemany(
                "INSERT OR REPLACE INTO file_links(source_path, target_path, kind, depth, line) "
                "VALUES (?, ?, ?, ?, ?)",
                file_links,
            )
        if symbol_docs:
            self._connection.executemany(
                "INSERT OR REPLACE INTO symbol_docs(runtime_path, symbol_name, doc_source_path, doc_line, doc_text) "
                "VALUES (?, ?, ?, ?, ?)",
                symbol_docs,
            )
        if chunk_calls:
            self._connection.executemany(
                "INSERT OR REPLACE INTO chunk_calls(caller_chunk_id, callee_chunk_id, line, via_symbol, resolution) "
                "VALUES (?, ?, ?, ?, ?)",
                chunk_calls,
            )

    def replace_graph_edges_for_files(
        self,
        affected_paths: set[str],
        file_links: list[tuple[str, str, str, int, int]],
        symbol_docs: list[tuple[str, str, str, int, str]],
        chunk_calls: list[tuple[str, str, int, str, str]],
    ) -> None:
        """Incrementally replace schema v3 graph rows owned by ``affected_paths``."""
        self._require_transaction()
        if self._db_schema_version < 3 or not affected_paths:
            return
        ordered = sorted(affected_paths)
        batch_size = 400
        for start in range(0, len(ordered), batch_size):
            batch = ordered[start: start + batch_size]
            placeholders = ",".join("?" for _ in batch)
            self._connection.execute(
                f"DELETE FROM chunk_calls WHERE caller_chunk_id IN "
                f"(SELECT id FROM chunks WHERE file_path IN ({placeholders}))",
                batch,
            )
            self._connection.execute(
                f"DELETE FROM file_links WHERE source_path IN ({placeholders})",
                batch,
            )
            self._connection.execute(
                f"DELETE FROM symbol_docs WHERE runtime_path IN ({placeholders}) "
                f"OR doc_source_path IN ({placeholders})",
                (*batch, *batch),
            )
        if file_links:
            self._connection.executemany(
                "INSERT OR REPLACE INTO file_links(source_path, target_path, kind, depth, line) "
                "VALUES (?, ?, ?, ?, ?)",
                file_links,
            )
        if symbol_docs:
            self._connection.executemany(
                "INSERT OR REPLACE INTO symbol_docs(runtime_path, symbol_name, doc_source_path, doc_line, doc_text) "
                "VALUES (?, ?, ?, ?, ?)",
                symbol_docs,
            )
        if chunk_calls:
            self._connection.executemany(
                "INSERT OR REPLACE INTO chunk_calls(caller_chunk_id, callee_chunk_id, line, via_symbol, resolution) "
                "VALUES (?, ?, ?, ?, ?)",
                chunk_calls,
            )

    def get_embeddings_map(self, model: str, revision: str) -> dict[str, tuple[float, ...]]:
        """Load all matching vectors for ``(model, revision)`` in one query (no N+1)."""
        vectors: dict[str, tuple[float, ...]] = {}
        for row in self._connection.execute(
            "SELECT chunk_id, dimensions, vector FROM embeddings WHERE model = ? AND revision = ?",
            (model, revision),
        ):
            vectors[row["chunk_id"]] = struct.unpack(f"<{row['dimensions']}d", row["vector"])
        return vectors

    def get_embeddings_for_ids(
        self, chunk_ids: list[str] | tuple[str, ...], model: str, revision: str
    ) -> dict[str, tuple[float, ...]]:
        """Load matching vectors for a subset of chunk IDs using batched IN queries."""
        if not chunk_ids:
            return {}
        vectors: dict[str, tuple[float, ...]] = {}
        batch_size = 500
        for start in range(0, len(chunk_ids), batch_size):
            batch = chunk_ids[start: start + batch_size]
            placeholders = ",".join("?" for _ in batch)
            for row in self._connection.execute(
                f"SELECT chunk_id, dimensions, vector FROM embeddings "
                f"WHERE model = ? AND revision = ? AND chunk_id IN ({placeholders})",
                (model, revision, *batch),
            ):
                vectors[row["chunk_id"]] = struct.unpack(f"<{row['dimensions']}d", row["vector"])
        return vectors

    def lexical_matches(
        self,
        match_query: str,
        *,
        column_weights: tuple[float, ...] | None = None,
    ) -> tuple[tuple[str, float], ...]:
        """Return weighted FTS5 BM25 scores (default: path=4.0, symbol=6.0, body=1.0, body_split=0.5).

        Pass ``column_weights=(0.0, 0.0, 0.0, 1.0, 0.0)`` when an outer reranker
        already scores path and symbol matches to avoid double-counting.
        """
        if self._db_schema_version >= 2:
            if getattr(self, "_fts_col_count", 5) >= 5:
                default_weights: tuple[float, ...] = (0.0, 4.0, 6.0, 1.0, 0.5)
            else:
                default_weights = (0.0, 4.0, 6.0, 1.0)
            weights = default_weights if column_weights is None else column_weights
            if len(weights) != len(default_weights) or not all(
                isinstance(w, (int, float)) and math.isfinite(w) and w >= 0.0 for w in weights
            ):
                raise ValueError(f"column_weights must be {len(default_weights)} finite non-negative numbers")
            w_sql = ", ".join(f"{float(w):.4f}" for w in weights)
            return tuple((row["chunk_id"], -float(row["score"])) for row in
                         self._connection.execute(
                             f"""SELECT chunk_id, bm25(chunks_fts, {w_sql}) AS score
                                 FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY score, chunk_id""",
                             (match_query,),
                         ))
        return tuple((row["chunk_id"], -float(row["score"])) for row in
                     self._connection.execute("""SELECT chunk_id, bm25(chunks_fts) AS score
                         FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY score, chunk_id""",
                         (match_query,)))

    def lexical_matches_with_body_scores(self, match_query: str) -> tuple[tuple[str, float, float], ...]:
        """Return ``(chunk_id, body_bm25, recall_bm25)`` in one FTS5 query.

        ``recall_bm25`` weights path/symbol/body/split tokens for candidate recall
        while ``body_bm25`` scores raw body tokens only so outer rerankers never
        double-count path or symbol matches or inflate compound-identifier TF.
        """
        if self._db_schema_version >= 2:
            if getattr(self, "_fts_col_count", 5) >= 5:
                body_w = "0.0, 0.0, 0.0, 1.0, 0.0"
                recall_w = "0.0, 4.0, 6.0, 1.0, 0.5"
            else:
                body_w = "0.0, 0.0, 0.0, 1.0"
                recall_w = "0.0, 4.0, 6.0, 1.0"
            return tuple(
                (row["chunk_id"], -float(row["body_score"]), -float(row["recall_score"]))
                for row in self._connection.execute(
                    f"""SELECT chunk_id,
                               bm25(chunks_fts, {body_w}) AS body_score,
                               bm25(chunks_fts, {recall_w}) AS recall_score
                        FROM chunks_fts WHERE chunks_fts MATCH ?
                        ORDER BY recall_score, chunk_id""",
                    (match_query,),
                )
            )
        return tuple(
            (chunk_id, score, score)
            for chunk_id, score in self.lexical_matches(match_query)
        )

    def change_token(self) -> tuple[int, int]:
        """Identify commits from other connections and writes on this connection."""
        return (int(self._connection.execute("PRAGMA data_version").fetchone()[0]),
                self._connection.total_changes)
