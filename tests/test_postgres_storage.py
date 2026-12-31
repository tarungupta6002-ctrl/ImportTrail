"""Tests for optional PostgreSQL persistence (unit + real Postgres integration)."""

from __future__ import annotations

import concurrent.futures
import json
import os
from pathlib import Path
import time

import pytest

from importtrail.rag import postgres, wiki
from importtrail.rag.hosted_chat import ChatQuotaError, HostedChatGuard, chat_limits


def _sample_wiki_body() -> dict:
    return {
        "summary": "Handles authentication [E1].",
        "sections": [{"heading": "Flow", "body": "Checks tokens [E1]."}],
        "removed": 0,
        "citations": [
            {
                "id": "E1",
                "path": "src/auth.js",
                "symbol_name": "verifyToken",
                "start_line": 2,
                "end_line": 4,
                "excerpt_ranges": [[2, 4]],
                "code": "export function verifyToken(token) {\n  return Boolean(token);\n}",
            }
        ],
        "files": {"src/auth.js": "abc123"},
    }


def test_strip_citation_code_removes_raw_source() -> None:
    original = _sample_wiki_body()
    stripped = postgres.strip_citation_code(original)
    assert "code" not in stripped["citations"][0]
    assert stripped["citations"][0]["path"] == "src/auth.js"
    assert stripped["citations"][0]["excerpt_ranges"] == [[2, 4]]
    # Original dict is not mutated.
    assert "code" in original["citations"][0]


def test_rehydrate_citations_restores_code_from_local_snapshot_and_blocks_traversal(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "auth.js").write_text(
        "// header\nexport function verifyToken(token) {\n  if (!token) return false;\n  return true;\n}\n",
        encoding="utf-8",
    )
    outside = tmp_path.parent / "secret_outside.txt"
    outside.write_text("TOP_SECRET_DO_NOT_READ", encoding="utf-8")

    plan = wiki.Plan(
        key=wiki.RepositoryKey("local:test", "snap1"),
        pages=(wiki.Page("overview", "Overview", "Start here", ("src/auth.js",)),),
        chunks=(),
        hashes={"src/auth.js": "h1"},
        imports=(),
        root=tmp_path,
    )
    body = postgres.strip_citation_code(_sample_wiki_body())
    body["citations"].append(
        {
            "id": "E2",
            "path": "../secret_outside.txt",
            "start_line": 1,
            "end_line": 1,
            "excerpt_ranges": [[1, 1]],
        }
    )
    hydrated = wiki._rehydrate_citations(body, plan)
    assert "export function verifyToken(token)" in hydrated["citations"][0]["code"]
    assert "return false;" in hydrated["citations"][0]["code"]
    assert hydrated["citations"][1]["code"] == ""


def test_fail_closed_when_postgres_configured_but_unavailable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    secret_url = "postgresql://user:super_secret_pw@127.0.0.1:1/nonexistent?connect_timeout=1"
    monkeypatch.setenv("IMPORTTRAIL_DATABASE_URL", secret_url)
    monkeypatch.setenv("IMPORTTRAIL_DB_TIMEOUT_SECONDS", "1")
    sqlite_fallback = tmp_path / "must_not_exist.sqlite3"
    guard = HostedChatGuard(db_path=sqlite_fallback, persist=True)
    limits = chat_limits(hosted=True)

    try:
        with pytest.raises(ChatQuotaError) as exc_info:
            guard.check_and_consume(session_key="sess-1", ip_key="203.0.113.10", limits=limits)
        assert exc_info.value.status_code == 503
        # Must never leak credentials or fall back to SQLite.
        assert "super_secret_pw" not in str(exc_info.value)
        assert "super_secret_pw" not in str(exc_info.value.__cause__ or "")
        assert not sqlite_fallback.exists()

        with pytest.raises(wiki.WikiError) as wiki_exc:
            wiki.consume_budget("203.0.113.10", 100)
        assert wiki_exc.value.status_code == 503
        assert "super_secret_pw" not in str(wiki_exc.value)
    finally:
        postgres.close_pool()


def test_default_sqlite_unchanged_without_database_url(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("IMPORTTRAIL_DATABASE_URL", raising=False)
    assert not postgres.is_postgres_configured()
    db_path = tmp_path / "chat_quota.sqlite3"
    guard = HostedChatGuard(db_path=db_path, persist=True)
    limits = chat_limits(hosted=True)
    guard.check_and_consume(session_key="local-s", ip_key="127.0.0.1", limits=limits)
    assert db_path.is_file()
    assert guard.is_persistent


# --- Real PostgreSQL integration tests (run when IMPORTTRAIL_TEST_DATABASE_URL is set) ----------


def _pg_url() -> str | None:
    return os.environ.get("IMPORTTRAIL_TEST_DATABASE_URL", "").strip() or None


@pytest.mark.skipif(not _pg_url(), reason="IMPORTTRAIL_TEST_DATABASE_URL not set")
def test_postgres_migrations_atomic_quotas_restart_persistence_and_privacy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    url = _pg_url()
    assert url is not None
    monkeypatch.setenv("IMPORTTRAIL_DATABASE_URL", url)
    monkeypatch.setenv("IMPORTTRAIL_WIKI_RPM", "12")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_MAX_RPM", "12")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DAILY_REQUESTS", "10")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_VISITOR_DAILY_REQUESTS", "3")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DAILY_TOKENS", "50000")
    postgres.close_pool()

    try:
        # 1. Idempotent migrations (safe even when run twice / concurrently)
        with postgres.connection() as conn:
            postgres.apply_migrations(conn)
            with conn.cursor() as cur:
                for tbl in ("chat_daily_quotas", "wiki_pages", "wiki_public_repos", "wiki_usage", "wiki_calls"):
                    cur.execute(f"DELETE FROM {tbl}")
            conn.commit()

        # 2. Atomic concurrent AI Chat quota enforcement (12 threads racing for global limit = 5)
        from importtrail.rag.hosted_chat import ChatLimits
        strict_limits = ChatLimits(
            session_daily=50,
            ip_daily=50,
            global_daily=5,
            max_concurrent=16,
            timeout_seconds=10.0,
            max_question_chars=500,
            max_context_chars=4000,
            max_history_turns=2,
            max_output_chars=2000,
            max_output_tokens=512,
        )
        sqlite_path = tmp_path / "never_created.sqlite3"
        guard = HostedChatGuard(db_path=sqlite_path, persist=True)

        def try_consume(i: int) -> bool:
            try:
                guard.check_and_consume(session_key=f"s-{i}", ip_key=f"198.51.100.{i}", limits=strict_limits)
                return True
            except ChatQuotaError:
                return False

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            outcomes = list(pool.map(try_consume, range(12)))
        assert sum(outcomes) == 5
        assert not sqlite_path.exists()

        # Verify raw IP and session keys are NOT stored in PostgreSQL
        with postgres.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT key_hash FROM chat_daily_quotas")
                hashes = [str(r[0]) for r in cur.fetchall()]
        assert not any("198.51.100." in h or h.startswith("s-") for h in hashes)

        # 3. Atomic concurrent Wiki budget enforcement (8 threads racing for visitor limit = 3)
        def try_wiki(i: int) -> bool:
            try:
                wiki.consume_budget("203.0.113.77", 100, pace=False)
                return True
            except wiki.WikiError:
                return False

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            wiki_outcomes = list(pool.map(try_wiki, range(8)))
        assert sum(wiki_outcomes) == 3

        # 4. Store Wiki page -> verify raw source "code" is NOT in PostgreSQL
        repo_key = wiki.RepositoryKey("gh:acme/demo", "deadbeef", "acme", "demo")
        wiki._store(repo_key, "overview", "digest-1", "gemini-3.1-flash-lite", _sample_wiki_body())
        with postgres.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT body FROM wiki_pages WHERE repo = %s", (repo_key.repo,))
                raw_stored = str(cur.fetchone()[0])
        assert "export function verifyToken" not in raw_stored
        assert '"code"' not in raw_stored

        # Record public verification timestamp
        postgres.set_public_repo_checked(repo_key.repo, time.time())

        # 5. Simulate restart: close pool, create fresh guard, verify quotas & Wiki page persist
        postgres.close_pool()
        fresh_guard = HostedChatGuard(db_path=sqlite_path, persist=True)
        with pytest.raises(ChatQuotaError) as exhausted:
            fresh_guard.check_and_consume(session_key="after-restart", ip_key="198.51.100.99", limits=strict_limits)
        assert exhausted.value.status_code == 429

        cached = wiki._cached(repo_key, "overview", "digest-1")
        assert cached is not None
        assert cached["summary"] == "Handles authentication [E1]."
        assert "code" not in cached["citations"][0]

        # Rehydrate locally from temporary snapshot
        src_dir = tmp_path / "src"
        src_dir.mkdir(exist_ok=True)
        (src_dir / "auth.js").write_text(
            "// top\nexport function verifyToken(token) {\n  if (!token) return false;\n  return true;\n}\n",
            encoding="utf-8",
        )
        plan = wiki.Plan(repo_key, (), (), {"src/auth.js": "abc123"}, (), tmp_path)
        hydrated = wiki._rehydrate_citations(cached, plan)
        assert "export function verifyToken(token)" in hydrated["citations"][0]["code"]

        # 6. Public-repo purge deletes cached pages and public-check timestamp
        wiki.purge(repo_key.repo)
        assert wiki._cached(repo_key, "overview", "digest-1") is None
        assert postgres.get_public_repo_checked(repo_key.repo) is None

        # 7. Cleanup stale rows removes expired days & old RPM calls
        with postgres.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO chat_daily_quotas (day, scope, key_hash, count, updated_at) "
                    "VALUES ('2020-01-01', 'ip', 'old', 1, 0)"
                )
                cur.execute("INSERT INTO wiki_calls (at) VALUES (1.0)")
            conn.commit()
        removed = postgres.cleanup_stale_rows()
        assert removed["chat_daily_quotas"] >= 1
        assert removed["wiki_calls"] >= 1
    finally:
        postgres.close_pool()
