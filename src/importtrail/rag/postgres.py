"""Optional PostgreSQL persistence (Supabase Free compatible) via ``psycopg``.

Activated only when ``IMPORTTRAIL_DATABASE_URL`` is set. Local development, CLI,
and SDK keep SQLite as the default with zero PostgreSQL dependency.

Strict privacy & safety invariants:
- Persists ONLY generated Wiki pages (citation ``code`` stripped before write),
  public-repo verification timestamps, Wiki budgets/RPM timestamps, and hashed
  AI Chat daily quota counters.
- Never stores raw repository source, API keys, raw prompts, or chat history.
- If ``IMPORTTRAIL_DATABASE_URL`` is set and PostgreSQL is unavailable (or
  ``psycopg`` is missing), callers receive :class:`PostgresUnavailableError`
  and must **fail closed** — never fall back to SQLite or reset quotas.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

_MIGRATIONS_DIR = Path(__file__).with_name("migrations")
_CHAT_LOCK_KEY = 4_815_162_342  # advisory lock ID for atomic chat quota updates
_WIKI_LOCK_KEY = 4_815_162_343  # advisory lock ID for atomic wiki budget/RPM updates
_MIGRATE_LOCK_KEY = 4_815_162_344
_USAGE_RETENTION_DAYS = 30
_DEFAULT_WIKI_RETENTION_DAYS = 90
_POOL_LOCK = threading.Lock()
_POOL: Any | None = None
_POOL_URL: str | None = None
_MIGRATED_URL: str | None = None


class PostgresUnavailableError(RuntimeError):
    """Raised when PostgreSQL is configured but cannot be used (fail closed)."""


def database_url() -> str | None:
    """Return the configured server-only PostgreSQL URL, or ``None``."""
    raw = os.environ.get("IMPORTTRAIL_DATABASE_URL", "").strip()
    return raw or None


def is_postgres_configured() -> bool:
    """Return ``True`` when ``IMPORTTRAIL_DATABASE_URL`` is set."""
    return database_url() is not None


def _hash_key(value: str) -> str:
    """Hash IP addresses and session tokens so raw identifiers are never persisted."""
    return sha256(value.encode("utf-8", errors="replace")).hexdigest()


def _safe_error_message(prefix: str, exc: BaseException) -> str:
    """Build an error message that never leaks connection strings or passwords."""
    return f"{prefix} ({type(exc).__name__})."


def strip_citation_code(body: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a Wiki page body with raw citation ``code`` removed."""
    cleaned = dict(body)
    citations = cleaned.get("citations")
    if isinstance(citations, list):
        safe_citations: list[Any] = []
        for item in citations:
            if isinstance(item, dict):
                safe_citations.append({k: v for k, v in item.items() if k != "code"})
            else:
                safe_citations.append(item)
        cleaned["citations"] = safe_citations
    return cleaned


def _pool_env_int(name: str, default: int, *, minimum: int = 1, maximum: int = 16) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return min(max(value, minimum), maximum)


def _wiki_retention_seconds() -> float:
    days = _pool_env_int("IMPORTTRAIL_WIKI_RETENTION_DAYS", _DEFAULT_WIKI_RETENTION_DAYS, minimum=1, maximum=3650)
    return float(days * 86_400)


def _load_migrations() -> list[tuple[int, str]]:
    if not _MIGRATIONS_DIR.is_dir():
        return []
    found: list[tuple[int, str]] = []
    for path in sorted(_MIGRATIONS_DIR.glob("*.sql")):
        prefix = path.name.split("_", 1)[0]
        if prefix.isdigit():
            found.append((int(prefix), path.read_text(encoding="utf-8")))
    return found


def apply_migrations(conn: Any) -> list[int]:
    """Idempotently apply bundled SQL migrations inside a single locked transaction."""
    applied: list[int] = []
    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(%s)", (_MIGRATE_LOCK_KEY,))
            cur.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                "version INTEGER PRIMARY KEY, "
                "applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW())"
            )
            cur.execute("SELECT version FROM schema_migrations")
            existing = {int(row[0]) for row in cur.fetchall()}
            for version, sql in _load_migrations():
                if version in existing:
                    continue
                cur.execute(sql)
                cur.execute(
                    "INSERT INTO schema_migrations (version) VALUES (%s) ON CONFLICT (version) DO NOTHING",
                    (version,),
                )
                applied.append(version)
    return applied


def _get_pool() -> Any:
    global _POOL, _POOL_URL, _MIGRATED_URL
    url = database_url()
    if not url:
        raise PostgresUnavailableError("PostgreSQL URL is not configured.")
    with _POOL_LOCK:
        if _POOL is not None and _POOL_URL == url:
            return _POOL
        # URL changed (e.g. between tests): cleanly close the previous pool.
        if _POOL is not None:
            try:
                _POOL.close()
            except Exception:
                pass
            _POOL = None
            _POOL_URL = None
            _MIGRATED_URL = None
        try:
            import psycopg  # noqa: F401
            from psycopg_pool import ConnectionPool
        except ImportError as exc:
            raise PostgresUnavailableError(
                "PostgreSQL storage is configured but psycopg is not installed."
            ) from exc

        min_size = _pool_env_int("IMPORTTRAIL_DB_POOL_MIN", 1, minimum=0, maximum=4)
        max_size = max(min_size, _pool_env_int("IMPORTTRAIL_DB_POOL_MAX", 4, minimum=1, maximum=10))
        timeout = float(_pool_env_int("IMPORTTRAIL_DB_TIMEOUT_SECONDS", 5, minimum=1, maximum=30))
        try:
            pool = ConnectionPool(
                conninfo=url,
                min_size=min_size,
                max_size=max_size,
                timeout=timeout,
                max_idle=120.0,
                # Disabled prepared statements for Supabase PgBouncer transaction pooler (port 6543).
                kwargs={"prepare_threshold": None, "connect_timeout": int(timeout)},
                open=True,
            )
            with pool.connection(timeout=timeout) as conn:
                if _MIGRATED_URL != url:
                    apply_migrations(conn)
                    _MIGRATED_URL = url
        except PostgresUnavailableError:
            raise
        except Exception as exc:
            raise PostgresUnavailableError(
                _safe_error_message("Persistent PostgreSQL storage is unavailable", exc)
            ) from None
        _POOL = pool
        _POOL_URL = url
        return pool


def close_pool() -> None:
    """Close the shared connection pool if open."""
    global _POOL, _POOL_URL, _MIGRATED_URL
    with _POOL_LOCK:
        pool = _POOL
        _POOL = None
        _POOL_URL = None
        _MIGRATED_URL = None
    if pool is not None:
        try:
            pool.close()
        except Exception:
            pass


@contextmanager
def connection() -> Iterator[Any]:
    """Borrow a pooled connection; map driver/network errors to :class:`PostgresUnavailableError`."""
    pool = _get_pool()
    timeout = float(_pool_env_int("IMPORTTRAIL_DB_TIMEOUT_SECONDS", 5, minimum=1, maximum=30))
    try:
        with pool.connection(timeout=timeout) as conn:
            yield conn
    except PostgresUnavailableError:
        raise
    except Exception as exc:
        raise PostgresUnavailableError(
            _safe_error_message("Persistent PostgreSQL storage is unavailable", exc)
        ) from None


# --- AI chat daily quotas ----------------------------------------------------------------------


def consume_chat_quota(
    *,
    today: str,
    session_key: str,
    ip_key: str,
    global_daily: int,
    ip_daily: int,
    session_daily: int,
    max_keys: int,
) -> str | None:
    """Atomically verify and increment chat daily quotas.

    Returns ``None`` on success, or the scope name (``"global"``, ``"ip"``, ``"session"``)
    whose limit was reached. Raises :class:`PostgresUnavailableError` on DB failure.
    """
    ip_hash = _hash_key(f"ip:{ip_key}")
    session_hash = _hash_key(f"session:{session_key}")
    now = time.time()
    try:
        with connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute("SELECT pg_advisory_xact_lock(%s)", (_CHAT_LOCK_KEY,))
                    cur.execute("DELETE FROM chat_daily_quotas WHERE day < %s", (today,))

                    def _count(scope: str, key_hash: str) -> int:
                        cur.execute(
                            "SELECT count FROM chat_daily_quotas WHERE day = %s AND scope = %s AND key_hash = %s",
                            (today, scope, key_hash),
                        )
                        row = cur.fetchone()
                        return int(row[0]) if row is not None else 0

                    if global_daily > 0 and _count("global", "*") >= global_daily:
                        return "global"
                    if ip_daily > 0 and _count("ip", ip_hash) >= ip_daily:
                        return "ip"
                    if session_daily > 0 and _count("session", session_hash) >= session_daily:
                        return "session"

                    def _inc(scope: str, key_hash: str) -> None:
                        cur.execute(
                            """INSERT INTO chat_daily_quotas (day, scope, key_hash, count, updated_at)
                               VALUES (%s, %s, %s, 1, %s)
                               ON CONFLICT (day, scope, key_hash)
                               DO UPDATE SET count = chat_daily_quotas.count + 1,
                                             updated_at = EXCLUDED.updated_at""",
                            (today, scope, key_hash, now),
                        )
                        if scope != "global":
                            cur.execute(
                                """DELETE FROM chat_daily_quotas
                                   WHERE day = %s AND scope = %s AND key_hash NOT IN (
                                       SELECT key_hash FROM chat_daily_quotas
                                       WHERE day = %s AND scope = %s
                                       ORDER BY updated_at DESC LIMIT %s
                                   )""",
                                (today, scope, today, scope, max_keys),
                            )

                    if global_daily > 0:
                        _inc("global", "*")
                    if ip_daily > 0:
                        _inc("ip", ip_hash)
                    if session_daily > 0:
                        _inc("session", session_hash)
        return None
    except PostgresUnavailableError:
        raise
    except Exception as exc:
        raise PostgresUnavailableError(
            _safe_error_message("Persistent PostgreSQL quota update failed", exc)
        ) from None


# --- Wiki budget and rate limits ---------------------------------------------------------------


def consume_wiki_budget(
    *,
    day: str,
    now: float,
    visitor: str,
    tokens: int,
    gap: float,
    ceiling: int,
    limits: dict[str, tuple[int, int]],
    pace: bool = True,
) -> tuple[str, int | None] | None:
    """Atomically reserve one Wiki generation slot.

    Returns ``None`` on success, or ``(reason, retry_after_seconds)`` when limited,
    where ``reason`` is ``"pace"``, ``"rpm"``, or ``"daily"``.
    Raises :class:`PostgresUnavailableError` on DB failure.
    """
    hashed_limits: dict[str, tuple[int, int]] = {}
    for scope, pair in limits.items():
        if scope.startswith("visitor:"):
            hashed_limits["visitor:" + _hash_key(scope)] = pair
        else:
            hashed_limits[scope] = pair
    cutoff_day = (datetime.now(timezone.utc) - timedelta(days=_USAGE_RETENTION_DAYS)).strftime("%Y-%m-%d")
    try:
        with connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute("SELECT pg_advisory_xact_lock(%s)", (_WIKI_LOCK_KEY,))
                    cur.execute("DELETE FROM wiki_usage WHERE day < %s", (cutoff_day,))
                    cur.execute("SELECT MAX(last_at) FROM wiki_usage WHERE scope = 'all'")
                    last_row = cur.fetchone()
                    last = float(last_row[0]) if last_row and last_row[0] is not None else None
                    if pace and last is not None and now - last < gap:
                        return "pace", max(1, math.ceil(gap - (now - last)))
                    cur.execute("DELETE FROM wiki_calls WHERE at <= %s", (now - 60.0,))
                    cur.execute("SELECT COUNT(*), MIN(at) FROM wiki_calls")
                    recent_row = cur.fetchone()
                    recent = int(recent_row[0]) if recent_row else 0
                    oldest = float(recent_row[1]) if recent_row and recent_row[1] is not None else now
                    if recent >= ceiling:
                        return "rpm", max(1, math.ceil(oldest + 60.0 - now))
                    for scope, (req_limit, tok_limit) in hashed_limits.items():
                        cur.execute(
                            "SELECT requests, tokens FROM wiki_usage WHERE day = %s AND scope = %s",
                            (day, scope),
                        )
                        row = cur.fetchone()
                        if row and (int(row[0]) >= req_limit or int(row[1]) + tokens > tok_limit):
                            return "daily", None
                    for scope in hashed_limits:
                        cur.execute(
                            """INSERT INTO wiki_usage (day, scope, requests, tokens, last_at)
                               VALUES (%s, %s, 1, %s, %s)
                               ON CONFLICT (day, scope)
                               DO UPDATE SET requests = wiki_usage.requests + 1,
                                             tokens = wiki_usage.tokens + EXCLUDED.tokens,
                                             last_at = EXCLUDED.last_at""",
                            (day, scope, tokens, now),
                        )
                    cur.execute("INSERT INTO wiki_calls (at) VALUES (%s)", (now,))
        return None
    except PostgresUnavailableError:
        raise
    except Exception as exc:
        raise PostgresUnavailableError(
            _safe_error_message("Persistent PostgreSQL Wiki budget update failed", exc)
        ) from None


# --- Wiki page cache & public repo checks ------------------------------------------------------


def store_wiki_page(
    *,
    repo: str,
    commit_sha: str,
    page_id: str,
    digest: str,
    model: str,
    resolver: str,
    body: dict[str, Any],
    max_cache_chars: int,
) -> None:
    """Persist a generated Wiki page with raw citation ``code`` stripped."""
    sanitized = strip_citation_code(body)
    payload = json.dumps(sanitized, ensure_ascii=False)
    now = time.time()
    cutoff = now - _wiki_retention_seconds()
    try:
        with connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """INSERT INTO wiki_pages (repo, commit_sha, page_id, digest, model, resolver, body, created_at)
                           VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                           ON CONFLICT (repo, commit_sha, page_id)
                           DO UPDATE SET digest = EXCLUDED.digest,
                                         model = EXCLUDED.model,
                                         resolver = EXCLUDED.resolver,
                                         body = EXCLUDED.body,
                                         created_at = EXCLUDED.created_at""",
                        (repo, commit_sha, page_id, digest, model, resolver, payload, now),
                    )
                    cur.execute("DELETE FROM wiki_pages WHERE created_at < %s", (cutoff,))
                    cur.execute("SELECT COALESCE(SUM(LENGTH(body)), 0) FROM wiki_pages")
                    total = int(cur.fetchone()[0])
                    if total > max_cache_chars:
                        cur.execute(
                            "SELECT repo, commit_sha, page_id, LENGTH(body) FROM wiki_pages ORDER BY created_at ASC"
                        )
                        for old_repo, old_commit, old_page, size in cur.fetchall():
                            if total <= max_cache_chars:
                                break
                            cur.execute(
                                "DELETE FROM wiki_pages WHERE repo = %s AND commit_sha = %s AND page_id = %s",
                                (old_repo, old_commit, old_page),
                            )
                            total -= int(size)
    except PostgresUnavailableError:
        raise
    except Exception as exc:
        raise PostgresUnavailableError(
            _safe_error_message("Persistent PostgreSQL Wiki page write failed", exc)
        ) from None


def get_wiki_page(*, repo: str, commit_sha: str, digest: str) -> tuple[dict[str, Any], str, str, str] | None:
    """Fetch a cached Wiki page matching ``repo`` and ``digest``."""
    try:
        with connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """SELECT body, model, commit_sha, resolver FROM wiki_pages
                       WHERE repo = %s AND digest = %s
                       ORDER BY (commit_sha = %s) DESC, created_at DESC
                       LIMIT 1""",
                    (repo, digest, commit_sha),
                )
                row = cur.fetchone()
        if row is None:
            return None
        return json.loads(row[0]), str(row[1]), str(row[2]), str(row[3])
    except PostgresUnavailableError:
        raise
    except Exception as exc:
        raise PostgresUnavailableError(
            _safe_error_message("Persistent PostgreSQL Wiki page read failed", exc)
        ) from None


def list_wiki_pages(*, repo: str, commit_sha: str | None = None, descending: bool = True) -> list[tuple[str, dict[str, Any], str]]:
    """Return ``(page_id, body, resolver)`` entries for a repository."""
    order = "DESC" if descending else "ASC"
    try:
        with connection() as conn:
            with conn.cursor() as cur:
                if commit_sha is not None:
                    cur.execute(
                        f"SELECT page_id, body, resolver FROM wiki_pages WHERE repo = %s AND commit_sha = %s ORDER BY created_at {order}",
                        (repo, commit_sha),
                    )
                else:
                    cur.execute(
                        f"SELECT page_id, body, resolver FROM wiki_pages WHERE repo = %s ORDER BY created_at {order}",
                        (repo,),
                    )
                rows = cur.fetchall()
        return [(str(r[0]), json.loads(r[1]), str(r[2])) for r in rows]
    except PostgresUnavailableError:
        raise
    except Exception as exc:
        raise PostgresUnavailableError(
            _safe_error_message("Persistent PostgreSQL Wiki lookup failed", exc)
        ) from None


def purge_wiki_repo(repo: str) -> None:
    """Delete all cached Wiki pages and public-check state for ``repo``."""
    try:
        with connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM wiki_pages WHERE repo = %s", (repo,))
                    cur.execute("DELETE FROM wiki_public_repos WHERE repo = %s", (repo,))
    except PostgresUnavailableError:
        raise
    except Exception as exc:
        raise PostgresUnavailableError(
            _safe_error_message("Persistent PostgreSQL Wiki purge failed", exc)
        ) from None


def get_public_repo_checked(repo: str) -> float | None:
    """Return the last verified-public timestamp for ``repo``, or ``None``."""
    try:
        with connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT checked_at FROM wiki_public_repos WHERE repo = %s", (repo,))
                row = cur.fetchone()
        return float(row[0]) if row is not None else None
    except PostgresUnavailableError:
        raise
    except Exception as exc:
        raise PostgresUnavailableError(
            _safe_error_message("Persistent PostgreSQL visibility check failed", exc)
        ) from None


def set_public_repo_checked(repo: str, checked_at: float) -> None:
    """Record a verified-public timestamp for ``repo``."""
    try:
        with connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """INSERT INTO wiki_public_repos (repo, checked_at)
                           VALUES (%s, %s)
                           ON CONFLICT (repo) DO UPDATE SET checked_at = EXCLUDED.checked_at""",
                        (repo, checked_at),
                    )
    except PostgresUnavailableError:
        raise
    except Exception as exc:
        raise PostgresUnavailableError(
            _safe_error_message("Persistent PostgreSQL visibility update failed", exc)
        ) from None


def cleanup_stale_rows(*, today: str | None = None, now: float | None = None) -> dict[str, int]:
    """Prune expired quotas, rolling RPM calls, old usage history, and stale Wiki pages."""
    current_time = time.time() if now is None else now
    current_day = today or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    usage_cutoff = (datetime.now(timezone.utc) - timedelta(days=_USAGE_RETENTION_DAYS)).strftime("%Y-%m-%d")
    wiki_cutoff = current_time - _wiki_retention_seconds()
    public_cutoff = current_time - 7 * 86_400
    try:
        with connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM chat_daily_quotas WHERE day < %s", (current_day,))
                    q_del = cur.rowcount
                    cur.execute("DELETE FROM wiki_calls WHERE at <= %s", (current_time - 60.0,))
                    c_del = cur.rowcount
                    cur.execute("DELETE FROM wiki_usage WHERE day < %s", (usage_cutoff,))
                    u_del = cur.rowcount
                    cur.execute("DELETE FROM wiki_pages WHERE created_at < %s", (wiki_cutoff,))
                    p_del = cur.rowcount
                    cur.execute("DELETE FROM wiki_public_repos WHERE checked_at < %s", (public_cutoff,))
                    r_del = cur.rowcount
        return {
            "chat_daily_quotas": int(q_del),
            "wiki_calls": int(c_del),
            "wiki_usage": int(u_del),
            "wiki_pages": int(p_del),
            "wiki_public_repos": int(r_del),
        }
    except PostgresUnavailableError:
        raise
    except Exception as exc:
        raise PostgresUnavailableError(
            _safe_error_message("Persistent PostgreSQL cleanup failed", exc)
        ) from None
