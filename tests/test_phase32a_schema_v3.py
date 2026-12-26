"""Milestone 3.2a tests: rowid-synced FTS5, single-pass AST, bulk warm reads, and schema v3."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import threading

import pytest

from importtrail.ml.chunking import _chunk_bytes
from importtrail.ml.models import Chunk, ModelIdentity
from importtrail.parser import extract_source_with_symbols, parse_source_tree
from importtrail.rag.indexing import (CHUNKING_VERSION, _lexical_metadata,
                                      index_repository, index_repository_lexical,
                                      open_lexical_index)
from importtrail.rag.models import FileMetadata
from importtrail.rag.retrieval import retrieve
from importtrail.rag.service import lexical_index_status
from importtrail.rag.storage import (LEXICAL_MODEL, LEXICAL_REVISION,
                                     SCHEMA_VERSION, SQLiteIndex,
                                     default_index_path)


def _fts_integrity(db_path: Path) -> tuple[int, int, int]:
    """Return ``(chunks_count, fts_count, orphan_or_mismatched_count)``."""
    with sqlite3.connect(db_path) as conn:
        chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        fts = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
        mismatched = conn.execute(
            """SELECT COUNT(*) FROM chunks_fts f
               LEFT JOIN chunks c ON c.rowid_pk = f.rowid
               WHERE c.id IS NULL OR c.id != f.chunk_id"""
        ).fetchone()[0]
    return chunks, fts, mismatched


def _create_legacy_v2_db(root: Path, db_path: Path) -> None:
    """Create a realistic schema v2 database matching Phase 3.1 layout."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE files (
                path TEXT PRIMARY KEY, content_hash TEXT NOT NULL,
                size_bytes INTEGER NOT NULL, modified_ns INTEGER NOT NULL
            );
            CREATE TABLE chunks (
                id TEXT PRIMARY KEY, file_path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
                kind TEXT NOT NULL, name TEXT, start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL, text TEXT NOT NULL
            );
            CREATE TABLE embeddings (
                chunk_id TEXT PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
                model TEXT NOT NULL, revision TEXT NOT NULL,
                dimensions INTEGER NOT NULL, vector BLOB NOT NULL
            );
            CREATE TABLE imports (
                file_path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
                ordinal INTEGER NOT NULL, line INTEGER NOT NULL, specifier TEXT NOT NULL,
                kind TEXT NOT NULL, resolution TEXT NOT NULL, target TEXT,
                candidates_json TEXT NOT NULL, type_only INTEGER NOT NULL DEFAULT 0,
                dynamic INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (file_path, ordinal)
            );
            CREATE TABLE imported_symbols (
                file_path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
                ordinal INTEGER NOT NULL, line INTEGER NOT NULL, specifier TEXT NOT NULL,
                imported_name TEXT NOT NULL, local_name TEXT NOT NULL,
                type_only INTEGER NOT NULL DEFAULT 0, target TEXT,
                PRIMARY KEY (file_path, ordinal)
            );
            CREATE TABLE exports (
                file_path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
                ordinal INTEGER NOT NULL, line INTEGER NOT NULL, kind TEXT NOT NULL,
                name TEXT NOT NULL, specifier TEXT, type_only INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (file_path, ordinal)
            );
            CREATE VIRTUAL TABLE chunks_fts USING fts5(
                chunk_id UNINDEXED, path_tokens, symbol_tokens, body_tokens, body_split_tokens
            );
            PRAGMA user_version = 2;
            """
        )
        identity = {
            "repository_root": str(root.resolve()),
            "exclusions": [],
            "parser_version": "legacy",
            "chunking_version": CHUNKING_VERSION,
            "embedding_model": LEXICAL_MODEL,
            "embedding_revision": LEXICAL_REVISION,
            "schema_version": 2,
            "alias_config_hash": "",
        }
        conn.execute("INSERT INTO metadata VALUES (?, ?)", ("identity", json.dumps(identity, sort_keys=True)))
        conn.execute("INSERT INTO files VALUES (?, ?, ?, ?)", ("old.ts", "b" * 64, 30, 1))
        conn.execute(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("old.ts:0-30:module", "old.ts", "module", None, 1, 1, "export const v2Legacy = 1;"),
        )
        conn.execute(
            "INSERT INTO chunks_fts VALUES (?, ?, ?, ?, ?)",
            ("old.ts:0-30:module", "old ts", "", "export const v2Legacy = 1;", "legacy"),
        )
        conn.commit()
    finally:
        conn.close()


def test_rowid_fts_sync_across_insert_update_delete_rename_and_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.ts").write_text("export function alphaToken() { return 1; }\n", encoding="utf-8")
    (root / "b.ts").write_text("export function betaToken() { return 2; }\n", encoding="utf-8")
    db_path = default_index_path(_lexical_metadata(root.resolve(), ()))

    index_repository_lexical(root)
    assert _fts_integrity(db_path) == (4, 4, 0)

    # Modify a.ts and update chunk directly in place (exercises UPDATE rowid_pk path).
    with open_lexical_index(root) as idx:
        a_chunk = next(c for c in idx.list_chunks() if c.name == "alphaToken")
        with idx.transaction():
            idx.put_chunk(Chunk(a_chunk.id, a_chunk.path, a_chunk.kind, a_chunk.name,
                                a_chunk.start_line, a_chunk.end_line,
                                "export function alphaToken() { return 999; /* updatedMarker */ }\n"))
    assert _fts_integrity(db_path) == (4, 4, 0)
    with open_lexical_index(root) as idx:
        assert a_chunk.id in dict(idx.lexical_matches('"updatedMarker"'))
        assert a_chunk.id not in dict(idx.lexical_matches('"return" AND "1"'))

    # Rename b.ts -> c.ts and remove old references cleanly.
    (root / "b.ts").rename(root / "c.ts")
    (root / "c.ts").write_text("export function gammaToken() { return 3; }\n", encoding="utf-8")
    rep = index_repository_lexical(root)
    assert (rep.added, rep.deleted, rep.unchanged) == (1, 1, 1)
    assert _fts_integrity(db_path) == (4, 4, 0)
    with open_lexical_index(root) as idx:
        assert not idx.lexical_matches('"betaToken"')
        assert idx.lexical_matches('"gammaToken"')


def test_single_pass_tree_sitter_matches_unshared_parse_identically() -> None:
    source = (
        "import { helper } from './helper';\n"
        "/** Check inclusive bounds. */\n"
        "export function checkRange(x: number) { return helper(x); }\n"
        "/** Prototype method doc. */\n"
        "Foo.prototype.isBetween = function (a: number, b: number) { return a < b; };\n"
        "export const arrowFn = (v: string) => v.trim();\n"
    ).encode("utf-8")
    tree = parse_source_tree("src/sample.ts", source)
    assert extract_source_with_symbols("src/sample.ts", source, tree=tree) == extract_source_with_symbols("src/sample.ts", source)
    assert _chunk_bytes("src/sample.ts", source, tree=tree) == _chunk_bytes("src/sample.ts", source)


def test_warm_index_avoids_n_plus_1_and_keeps_sha256_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    root.mkdir()
    for i in range(5):
        (root / f"mod{i}.ts").write_text(f"export function fn{i}() {{ return {i}; }}\n", encoding="utf-8")
    index_repository_lexical(root)

    # Ensure warm re-index never calls SQLiteIndex.get_file() N times.
    calls = 0
    orig_get = SQLiteIndex.get_file

    def counted_get(self, path: str):
        nonlocal calls
        calls += 1
        return orig_get(self, path)

    monkeypatch.setattr(SQLiteIndex, "get_file", counted_get)
    warm = index_repository_lexical(root)
    assert warm.unchanged == 5 and calls == 0

    # Same file size AND preserved mtime_ns must still be detected by SHA-256 verification.
    target = root / "mod0.ts"
    stat_before = target.stat()
    orig_bytes = target.read_bytes()
    replaced = orig_bytes.replace(b"return 0", b"return 9")
    assert len(replaced) == len(orig_bytes)
    target.write_bytes(replaced)
    os.utime(target, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns))

    inc = index_repository_lexical(root)
    assert inc.modified == 1 and inc.unchanged == 4


def test_schema_v3_graph_tables_enforce_source_and_target_cascades(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    root.mkdir()
    (root / "impl.js").write_text("export function compute() { return 1; }\n", encoding="utf-8")
    (root / "impl.d.ts").write_text("/** Computes value. */ export function compute(): number;\n", encoding="utf-8")
    (root / "impl.test.js").write_text("import { compute } from './impl'; compute();\n", encoding="utf-8")
    index_repository_lexical(root)

    with open_lexical_index(root) as idx:
        impl_chunk = next(c for c in idx.list_chunks() if c.path == "impl.js" and c.name == "compute")
        test_chunk = next(c for c in idx.list_chunks() if c.path == "impl.test.js" and c.kind == "module")
        with idx.transaction():
            idx.put_file_links("impl.d.ts", (("impl.js", "dts_doc_of", 1, 1),))
            idx.put_file_links("impl.test.js", (("impl.js", "test_of", 1, 1),))
            idx.put_symbol_docs("impl.js", (("compute", "impl.d.ts", 1, "Computes value."),))
            idx.put_chunk_calls(test_chunk.id, ((impl_chunk.id, 1, "compute", "imported"),))

        assert len(idx.get_file_links("impl.js", direction="incoming")) == 2
        assert len(idx.get_symbol_docs("impl.js", "compute")) == 1
        assert len(idx.get_chunk_calls(impl_chunk.id, direction="incoming")) == 1

        # Deleting TARGET file impl.js must cascade out links, symbol_docs, and chunk_calls.
        with idx.transaction():
            idx.delete_file("impl.js")
        assert idx.get_file_links("impl.d.ts", direction="outgoing") == ()
        assert idx.get_file_links("impl.test.js", direction="outgoing") == ()
        assert idx.get_symbol_docs("impl.js") == ()
        assert idx.get_chunk_calls(test_chunk.id, direction="outgoing") == ()

    # Re-populate and delete SOURCE file impl.d.ts -> symbol_docs & file_links vanish.
    index_repository_lexical(root)
    with open_lexical_index(root) as idx:
        with idx.transaction():
            idx.put_file_links("impl.d.ts", (("impl.js", "dts_doc_of", 1, 1),))
            idx.put_symbol_docs("impl.js", (("compute", "impl.d.ts", 1, "Computes value."),))
            idx.delete_file("impl.d.ts")
        assert idx.get_symbol_docs("impl.js") == ()
        assert idx.get_file_links("impl.js", direction="incoming", kind="dts_doc_of") == ()
        assert idx.get_file_links("impl.d.ts", direction="outgoing") == ()


def test_v2_to_v3_readonly_status_rollback_concurrent_reader_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    root.mkdir()
    (root / "app.ts").write_text("export function modernV3() { return 42; }\n", encoding="utf-8")

    db_path = default_index_path(_lexical_metadata(root.resolve(), ()))
    _create_legacy_v2_db(root, db_path)

    # Read-only status must NOT mutate legacy v2 DB.
    status = lexical_index_status(root)
    assert status["indexed"] is False
    assert status["state"] == "stale"
    assert status["schema_outdated"] is True
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
        assert conn.execute("SELECT path FROM files").fetchone()[0] == "old.ts"

    # Interrupted/failing rebuild must roll back atomically and preserve v2 DB intact.
    class FailingProvider:
        identity = ModelIdentity("stub", "r1")

        def encode(self, _texts: list[str]) -> list[list[float]]:
            raise RuntimeError("interrupted")

    fail_db = tmp_path / "fail_v2.sqlite3"
    _create_legacy_v2_db(root, fail_db)
    with pytest.raises(RuntimeError, match="interrupted"):
        index_repository(root, FailingProvider(), database_path=fail_db)
    with sqlite3.connect(fail_db) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
        assert conn.execute("SELECT path FROM files").fetchone()[0] == "old.ts"

    # Foreign repo must fail closed on v2 DB.
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="another repository"):
        index_repository_lexical(other, database_path=fail_db)

    # Successful upgrade migrates cleanly to v3 with intact FTS synchronization.
    index_repository_lexical(root)
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION == 3
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"file_links", "symbol_docs", "chunk_calls", "chunks_fts"}.issubset(tables)
    assert _fts_integrity(db_path)[2] == 0

    # Concurrent reader sees consistent snapshot while writer re-indexes.
    errors: list[BaseException] = []
    def reader() -> None:
        try:
            for _ in range(10):
                with open_lexical_index(root) as idx:
                    res = retrieve(idx, "modernV3", mode="lexical", limit=5, filter_stop_words=True)
                    assert all(h.chunk.path == "app.ts" for h in res.hits)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t = threading.Thread(target=reader)
    t.start()
    index_repository_lexical(root)
    t.join(timeout=10)
    assert not errors
