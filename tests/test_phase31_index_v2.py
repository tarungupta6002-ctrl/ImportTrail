"""Phase 3.1 tests: SQLite schema v2, v1->v2 migration, aliases, symbols, FTS5 weights, and persistent quotas."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import pytest

from importtrail.analysis import analyze_repository
from importtrail.ml.models import Chunk, ModelIdentity
from importtrail.rag.hosted_chat import ChatQuotaError, HostedChatGuard, chat_limits
from importtrail.rag.indexing import (index_repository, index_repository_lexical,
                                      open_lexical_index)
from importtrail.rag.service import lexical_index_status
from importtrail.rag.storage import LEXICAL_MODEL, LEXICAL_REVISION, SCHEMA_VERSION, SQLiteIndex


def _create_legacy_v1_db(root: Path, db_path: Path) -> None:
    """Build a genuine schema v1 SQLite database matching pre-Phase-3.1 layout."""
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
                candidates_json TEXT NOT NULL, PRIMARY KEY (file_path, ordinal)
            );
            CREATE VIRTUAL TABLE chunks_fts USING fts5(chunk_id UNINDEXED, text);
            CREATE TRIGGER chunks_insert AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid, chunk_id, text) VALUES (new.rowid, new.id, new.text);
            END;
            CREATE TRIGGER chunks_delete AFTER DELETE ON chunks BEGIN
                DELETE FROM chunks_fts WHERE rowid = old.rowid;
            END;
            CREATE TRIGGER chunks_update AFTER UPDATE ON chunks BEGIN
                DELETE FROM chunks_fts WHERE rowid = old.rowid;
                INSERT INTO chunks_fts(rowid, chunk_id, text) VALUES (new.rowid, new.id, new.text);
            END;
            PRAGMA user_version = 1;
            """
        )
        identity = {
            "repository_root": str(root.resolve()),
            "exclusions": [],
            "parser_version": "legacy",
            "chunking_version": "ast-chunks-3",
            "embedding_model": LEXICAL_MODEL,
            "embedding_revision": LEXICAL_REVISION,
            "schema_version": 1,
        }
        conn.execute("INSERT INTO metadata VALUES (?, ?)", ("identity", json.dumps(identity, sort_keys=True)))
        conn.execute("INSERT INTO files VALUES (?, ?, ?, ?)", ("old.ts", "a" * 64, 24, 1))
        conn.execute(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("old.ts:0-24:module", "old.ts", "module", None, 1, 1, "export const legacy = 1;"),
        )
        conn.commit()
    finally:
        conn.close()


def test_v1_readonly_status_and_safe_transactional_migration_to_v2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    root.mkdir()
    (root / "src.ts").write_text("export function modernFunc() { return 42; }\n", encoding="utf-8")

    # Seed the exact default lexical index path with a legacy v1 DB.
    from importtrail.rag.indexing import _lexical_metadata
    from importtrail.rag.storage import default_index_path
    db_path = default_index_path(_lexical_metadata(root.resolve(), ()))
    _create_legacy_v1_db(root, db_path)

    # Read-only status MUST NOT mutate v1 DB!
    status = lexical_index_status(root)
    assert status["indexed"] is False
    assert status["state"] == "stale"
    assert status["configuration_stale"] is True
    assert status["schema_outdated"] is True
    assert status["file_count"] == 1
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
        assert conn.execute("SELECT path FROM files").fetchone()[0] == "old.ts"

    # Failed rebuild MUST roll back DDL and preserve legacy v1 DB untouched!
    class FailingProvider:
        identity = ModelIdentity("stub", "r1")

        def encode(self, _texts: list[str]) -> list[list[float]]:
            raise RuntimeError("boom")

    fail_db = tmp_path / "fail_v1.sqlite3"
    _create_legacy_v1_db(root, fail_db)
    with pytest.raises(RuntimeError, match="boom"):
        index_repository(root, FailingProvider(), database_path=fail_db)
    with sqlite3.connect(fail_db) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
        assert conn.execute("SELECT path FROM files").fetchone()[0] == "old.ts"

    # Successful lexical rebuild migrates cleanly to schema v2.
    report = index_repository_lexical(root)
    assert report.added == 1
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION == 3
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"imports", "imported_symbols", "exports", "file_links", "symbol_docs", "chunk_calls", "chunks_fts"}.issubset(tables)
    after = lexical_index_status(root)
    assert after["indexed"] is True and after["state"] == "ready"
    assert "schema_outdated" not in after

    # Foreign repo must still fail closed on v1 DB.
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="another repository"):
        index_repository_lexical(other, database_path=fail_db)


def test_tsconfig_aliases_type_only_dynamic_and_symbols_match_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    (root / "src" / "lib").mkdir(parents=True)
    (root / "src" / "assets").mkdir(parents=True)
    (root / "tsconfig.json").write_text(
        json.dumps({"compilerOptions": {"baseUrl": ".", "paths": {"@/*": ["src/*"]}}}),
        encoding="utf-8",
    )
    (root / "src" / "assets" / "logo.svg").write_text("<svg/>", encoding="utf-8")
    (root / "src" / "lib" / "cart.ts").write_text(
        "export interface CartItem { id: string; }\n"
        "export function calculateCartTotal(items: CartItem[]) { return items.length; }\n"
        "export default function cartEntry() { return 0; }\n",
        encoding="utf-8",
    )
    (root / "src" / "lib" / "lazy.ts").write_text("export const lazyVal = 1;\n", encoding="utf-8")
    (root / "src" / "app.ts").write_text(
        'import cartEntry, { calculateCartTotal as totalFn, type CartItem } from "@/lib/cart";\n'
        'import type { CartItem as OnlyType } from "@/lib/cart";\n'
        'import "@/assets/logo.svg";\n'
        'export const loadLazy = () => import("@/lib/lazy");\n'
        "export { calculateCartTotal } from '@/lib/cart';\n"
        "export const useCart = (x: CartItem | OnlyType) => totalFn([x]) + cartEntry();\n",
        encoding="utf-8",
    )

    index_repository_lexical(root)
    analysis = analyze_repository(root)
    analyzed_map = {
        (rec.source, rec.line, rec.specifier): (rec.resolution, rec.target, rec.type_only, rec.dynamic)
        for f in analysis.files for rec in f.imports
    }

    with open_lexical_index(root) as index:
        stored = index.get_file("src/app.ts")
        assert stored is not None
        stored_map = {
            (rec.source, rec.line, rec.specifier): (rec.resolution, rec.target, rec.type_only, rec.dynamic)
            for rec in stored.imports
        }
        assert stored_map == analyzed_map
        assert stored_map[("src/app.ts", 1, "@/lib/cart")] == ("local", "src/lib/cart.ts", False, False)
        assert stored_map[("src/app.ts", 2, "@/lib/cart")] == ("local", "src/lib/cart.ts", True, False)
        assert stored_map[("src/app.ts", 3, "@/assets/logo.svg")] == ("asset", "src/assets/logo.svg", False, False)
        assert stored_map[("src/app.ts", 4, "@/lib/lazy")] == ("local", "src/lib/lazy.ts", False, True)

        all_imports = index.list_all_imports()
        assert all_imports["src/app.ts"] == stored.imports

        # Verify persisted symbol relationships.
        exports = index.find_symbol_exports("calculateCartTotal")
        assert any(e["file_path"] == "src/lib/cart.ts" and e["kind"] == "declaration" for e in exports)
        assert any(e["file_path"] == "src/app.ts" and e["kind"] == "reexport" for e in exports)
        importers = index.find_symbol_importers("src/lib/cart.ts", "calculateCartTotal")
        assert any(i["file_path"] == "src/app.ts" and i["local_name"] == "totalFn" and not i["type_only"] for i in importers)
        type_importers = index.find_symbol_importers("src/lib/cart.ts", "CartItem")
        assert len(type_importers) >= 2 and all(i["type_only"] for i in type_importers)

    # Editing tsconfig.json must mark index stale and trigger alias re-resolution!
    (root / "tsconfig.json").write_text(
        json.dumps({"compilerOptions": {"baseUrl": ".", "paths": {"~/*": ["src/*"]}}}),
        encoding="utf-8",
    )
    assert lexical_index_status(root)["configuration_stale"] is True
    index_repository_lexical(root)
    with open_lexical_index(root) as index:
        rec = index.get_file("src/app.ts").imports[0]
        assert rec.resolution == "unresolved" and rec.target is None


def test_split_camelcase_snakecase_fts_and_weighted_path_symbol_ranking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "misc.ts").write_text(
        "export function helperOne() {\n"
        "  const calculateTrustedCheckoutAmount = 42;\n"
        "  const user_webhook_secret = 'x';\n"
        "  return calculateTrustedCheckoutAmount + user_webhook_secret.length;\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src" / "checkout_summary.ts").write_text(
        "export function checkoutAmount() {\n  return 1;\n}\n",
        encoding="utf-8",
    )
    index_repository_lexical(root)
    with open_lexical_index(root) as index:
        # Body-only camelCase & snake_case tokens must match directly in FTS5!
        camel_hits = dict(index.lexical_matches('"trusted" AND "checkout" AND "amount"'))
        assert any(cid.startswith("src/misc.ts") for cid in camel_hits)
        snake_hits = dict(index.lexical_matches('"webhook" AND "secret"'))
        assert any(cid.startswith("src/misc.ts") for cid in snake_hits)
        # Weighted path (4.0) + symbol (6.0) must outrank body-only match (1.0)!
        ranked = [cid for cid, _score in index.lexical_matches('"checkout" AND "amount"')]
        assert ranked[0].startswith("src/checkout_summary.ts")


def test_persistent_quota_survives_restart_and_falls_back_when_unwritable(tmp_path: Path) -> None:
    db_path = tmp_path / "quotas" / "chat_quota.sqlite3"
    limits = chat_limits(hosted=True)
    strict = type(limits)(
        session_daily=2, ip_daily=3, global_daily=3,
        max_concurrent=2, timeout_seconds=5.0,
        max_question_chars=1000, max_context_chars=8000,
        max_history_turns=6, max_output_chars=4000, max_output_tokens=1024,
    )
    g1 = HostedChatGuard(db_path=db_path)
    g1.check_and_consume(session_key="s1", ip_key="1.2.3.4", limits=strict)
    assert g1.is_persistent is True

    # Simulate process restart with a fresh guard pointing at the same SQLite DB.
    g2 = HostedChatGuard(db_path=db_path)
    g2.check_and_consume(session_key="s1", ip_key="1.2.3.4", limits=strict)
    assert g2.is_persistent is True
    with pytest.raises(ChatQuotaError, match="session"):
        g2.check_and_consume(session_key="s1", ip_key="1.2.3.4", limits=strict)
    # Different session on same IP gets remaining 1 IP request, then hits IP limit.
    g2.check_and_consume(session_key="s2", ip_key="1.2.3.4", limits=strict)
    with pytest.raises(ChatQuotaError, match="global|budget"):
        g2.check_and_consume(session_key="s3", ip_key="5.6.7.8", limits=strict)
    g2.reset()

    # Unwritable path (regular file used as parent directory) must fall back cleanly to memory.
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file", encoding="utf-8")
    g_mem = HostedChatGuard(db_path=blocker / "chat_quota.sqlite3")
    g_mem.check_and_consume(session_key="s1", ip_key="1.2.3.4", limits=strict)
    assert g_mem.is_persistent is False
    g_mem.check_and_consume(session_key="s1", ip_key="1.2.3.4", limits=strict)
    with pytest.raises(ChatQuotaError, match="session"):
        g_mem.check_and_consume(session_key="s1", ip_key="1.2.3.4", limits=strict)


def test_body_only_bm25_and_split_recall_column_and_silent_e_stemming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from importtrail.rag.retrieval import _stem_token

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    # Short wrapper with compound identifiers containing "store"/"state" must NOT inflate raw body BM25.
    (root / "src" / "wrapper.ts").write_text(
        "export function useStoreWrapper(api: ReadonlyStoreApi, s: StateSlice) {\n"
        "  return api.getState() + s;\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src" / "core.ts").write_text(
        "export function notify(store: unknown, state: unknown) {\n"
        "  return [store, state];\n"
        "}\n",
        encoding="utf-8",
    )
    index_repository_lexical(root)
    with open_lexical_index(root) as index:
        # Sub-words remain searchable via body_split_tokens.
        rows = {
            cid: (body_s, recall_s)
            for cid, body_s, recall_s in index.lexical_matches_with_body_scores('"store" OR "state"')
        }
        core_id = next(cid for cid in rows if cid.startswith("src/core.ts"))
        wrap_id = next(cid for cid in rows if cid.startswith("src/wrapper.ts"))
        # Raw body BM25 scores literal store/state hits in core.ts above compound-only wrapper.ts.
        assert rows[core_id][0] > rows[wrap_id][0] == 0.0
        # Recall BM25 still retrieves wrapper.ts via body_split_tokens.
        assert rows[wrap_id][1] > 0.0

    # 5-letter silent-e verbs must stem consistently with their -ed/-ing forms.
    for base, inflected in (("cache", "cached"), ("parse", "parsed"), ("store", "stored"), ("merge", "merged")):
        assert _stem_token(base) == _stem_token(inflected)


def test_role_damping_for_type_only_files_and_verb_test_intent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from importtrail.rag.retrieval import _file_role_multiplier, _has_test_intent, retrieve

    assert _has_test_intent("How does the matcher function test whether a path matches?", {"how", "does", "the", "matcher", "function", "test", "whether", "a", "path", "matches"}) is False
    assert _has_test_intent("Where is the authCheck test?", {"where", "is", "the", "authcheck", "test"}) is True
    assert _has_test_intent("How are listeners cleaned up in tests?", {"how", "are", "listeners", "cleaned", "up", "in", "tests"}) is True
    assert _file_role_multiplier("lib/types.ts", {"merge", "configs"}) < 1.0
    assert _file_role_multiplier("lib/types.ts", {"merge", "types"}) == 1.30
    assert _file_role_multiplier("src/types.ts", {"merge", "types"}) == 1.30
    assert _file_role_multiplier("deep-map/path.d.ts", {"path", "update"}) < 1.0
    assert _file_role_multiplier("test/braces.js", {"brace", "parse"}, wants_test=False) < 1.0

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    (root / "lib").mkdir(parents=True)
    # Create a large function split across multiple slices to verify post-dedup sequential lexical_rank.
    body = "\n".join(f"  const step{i} = mergeConfigItem(a, b, {i});" for i in range(120))
    (root / "lib" / "big.ts").write_text(f"export function mergeConfigs(a: any, b: any) {{\n{body}\n  return a;\n}}\n", encoding="utf-8")
    (root / "lib" / "types.ts").write_text("export interface MergeConfigs { a: string; b: string; }\n", encoding="utf-8")
    (root / "lib" / "small.ts").write_text("export function mergeHelper(a: any, b: any) { return mergeConfigs(a, b); }\n", encoding="utf-8")
    index_repository_lexical(root)
    with open_lexical_index(root) as idx:
        rep = retrieve(idx, "How are configs merged?", mode="lexical", limit=10, filter_stop_words=True)
        assert [h.lexical_rank for h in rep.hits] == list(range(1, len(rep.hits) + 1))
        assert rep.hits[0].chunk.path == "lib/big.ts"


def test_chunking_member_assignments_jsdoc_stop_words_and_version_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from importtrail.ml.chunking import chunk_repository
    from importtrail.rag.indexing import CHUNKING_VERSION, _lexical_metadata
    from importtrail.rag.retrieval import extract_query_terms
    from importtrail.rag.storage import default_index_path

    assert CHUNKING_VERSION == "ast-chunks-5"

    # Context-aware stop words: keep "between" (meaningful identifier token), drop "if"/"so"/"up".
    terms = {t.lower() for t in extract_query_terms("Determine if a date falls between bounds so callers clean up")}
    assert "between" in terms
    assert {"if", "so", "up"}.isdisjoint(terms)

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    root.mkdir()
    (root / "plugin.js").write_text(
        "export default (o, c, d) => {\n"
        "  /** Check whether a date falls between two bounds. */\n"
        "  c.prototype.isBetween = function (a, b) {\n"
        "    return this.isAfter(d(a)) && this.isBefore(d(b));\n"
        "  };\n"
        "};\n"
        "/** Convert input using arrow assignment. */\n"
        "exports.normalizeValue = (input) => {\n"
        "  return String(input).trim();\n"
        "};\n",
        encoding="utf-8",
    )

    report = chunk_repository(root)
    by_name = {(c.kind, c.name): c for c in report.chunks if c.name is not None}
    assert ("method", "isBetween") in by_name
    assert ("function", "normalizeValue") in by_name

    # Exact source line citations: line 1 of chunk.text matches start_line.
    is_between = by_name[("method", "isBetween")]
    assert is_between.start_line == 2
    assert is_between.text.splitlines()[0].startswith("/** Check whether")
    norm = by_name[("function", "normalizeValue")]
    assert norm.start_line == 7
    assert norm.text.splitlines()[0].startswith("/** Convert input")

    # No duplicate chunk IDs.
    ids = [c.id for c in report.chunks]
    assert len(ids) == len(set(ids))

    # Retrieval finds isBetween #1 using "between".
    index_repository_lexical(root)
    with open_lexical_index(root) as idx:
        res = retrieve_helper(idx, "How does the plugin check if a date falls between bounds?")
        assert res.hits and res.hits[0].chunk.name == "isBetween"

    # Simulated older ast-chunks-3 DB must be flagged stale and rebuild cleanly to ast-chunks-4.
    db_path = default_index_path(_lexical_metadata(root.resolve(), ()))
    with sqlite3.connect(db_path) as conn:
        ident = json.loads(conn.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()[0])
        ident["chunking_version"] = "ast-chunks-3"
        conn.execute("UPDATE metadata SET value = ? WHERE key='identity'", (json.dumps(ident, sort_keys=True),))
        conn.commit()
    stale = lexical_index_status(root)
    assert stale["state"] == "stale" and stale["configuration_stale"] is True
    index_repository_lexical(root)
    fresh = lexical_index_status(root)
    assert fresh["indexed"] is True and fresh["state"] == "ready" and fresh["configuration_stale"] is False


def retrieve_helper(idx: SQLiteIndex, query: str):
    from importtrail.rag.retrieval import retrieve
    return retrieve(idx, query, mode="lexical", limit=5, filter_stop_words=True)



