"""Hosted AI chat allowlists, quotas, concurrency caps, and safe config exposure."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import ipaddress
import json
import os
from pathlib import Path
import sqlite3
import threading
import time

from importtrail.rag.config import experimental_retrieval_enabled
from importtrail.rag.experimental import MAX_CONTEXT_CHARS
from importtrail.rag.config import KEY_VARIABLES, load_local_env
from importtrail.rag.postgres import (
    PostgresUnavailableError,
    consume_chat_quota as _pg_consume_chat_quota,
    is_postgres_configured,
)
from importtrail.rag.storage import _cache_root

REMOTE_PROVIDERS = ("gemini", "groq", "openai", "openrouter")
_DEFAULT_MAX_TRACKED_KEYS = 4096


class ChatQuotaError(RuntimeError):
    """Raised when a per-session, per-IP, global, or concurrency chat cap is hit."""

    def __init__(self, message: str, status_code: int = 429) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class ChatLimits:
    """Server-enforced hosted AI chat budgets and timeouts."""

    session_daily: int
    ip_daily: int
    global_daily: int
    max_concurrent: int
    timeout_seconds: float
    max_question_chars: int
    max_context_chars: int
    max_history_turns: int
    max_output_chars: int
    max_output_tokens: int

    def to_dict(self) -> dict[str, int | float]:
        return {
            "session_daily": self.session_daily,
            "ip_daily": self.ip_daily,
            "global_daily": self.global_daily,
            "max_concurrent": self.max_concurrent,
            "timeout_seconds": self.timeout_seconds,
            "max_question_chars": self.max_question_chars,
            "max_context_chars": self.max_context_chars,
            "max_history_turns": self.max_history_turns,
            "max_output_chars": self.max_output_chars,
            "max_output_tokens": self.max_output_tokens,
        }


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
        return parsed if parsed >= minimum else default
    except ValueError:
        return default


def _env_float(name: str, default: float, *, minimum: float = 1.0, maximum: float = 120.0) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        parsed = float(raw)
        return min(max(parsed, minimum), maximum)
    except ValueError:
        return default


def chat_limits(*, hosted: bool) -> ChatLimits:
    """Return conservative budgets in hosted mode and generous defaults locally."""
    if hosted:
        max_output_chars = _env_int("IMPORTTRAIL_CHAT_MAX_OUTPUT_CHARS", 4000)
        return ChatLimits(
            session_daily=_env_int("IMPORTTRAIL_CHAT_SESSION_DAILY_LIMIT", 10),
            ip_daily=_env_int("IMPORTTRAIL_CHAT_IP_DAILY_LIMIT", 20),
            global_daily=_env_int("IMPORTTRAIL_CHAT_GLOBAL_DAILY_LIMIT", 200),
            max_concurrent=_env_int("IMPORTTRAIL_CHAT_MAX_CONCURRENT", 4),
            timeout_seconds=_env_float("IMPORTTRAIL_CHAT_TIMEOUT_SECONDS", 45.0),
            max_question_chars=_env_int("IMPORTTRAIL_CHAT_MAX_QUESTION_CHARS", 1000),
            max_context_chars=_env_int("IMPORTTRAIL_CHAT_MAX_CONTEXT_CHARS",
                                       MAX_CONTEXT_CHARS if experimental_retrieval_enabled() else 8000),
            max_history_turns=_env_int("IMPORTTRAIL_CHAT_MAX_HISTORY_TURNS", 6, minimum=0),
            max_output_chars=max_output_chars,
            max_output_tokens=_env_int("IMPORTTRAIL_CHAT_MAX_OUTPUT_TOKENS", 1024),
        )
    return ChatLimits(
        session_daily=0,
        ip_daily=0,
        global_daily=0,
        max_concurrent=16,
        timeout_seconds=_env_float("IMPORTTRAIL_CHAT_TIMEOUT_SECONDS", 60.0),
        max_question_chars=4096,
        max_context_chars=MAX_CONTEXT_CHARS if experimental_retrieval_enabled() else 12_000,
        max_history_turns=20,
        max_output_chars=16_000,
        max_output_tokens=_env_int("IMPORTTRAIL_CHAT_MAX_OUTPUT_TOKENS", 2048),
    )


def client_ip_key(client_host: str | None, forwarded_for: str | None) -> str:
    """Resolve a quota IP key safely; trust X-Forwarded-For only when explicitly opted in."""
    if os.environ.get("IMPORTTRAIL_TRUST_PROXY_HEADERS", "").strip().lower() in ("1", "true", "yes"):
        if forwarded_for:
            # Behind a single reverse proxy (e.g. Render), the rightmost hop is appended by the proxy.
            candidate = forwarded_for.split(",")[-1].strip()
            try:
                return str(ipaddress.ip_address(candidate))
            except ValueError:
                pass
    return client_host or "unknown"


def _parse_provider_allowlist() -> tuple[str, ...] | None:
    raw = os.environ.get("IMPORTTRAIL_CHAT_PROVIDERS", "").strip()
    if not raw:
        return None
    allowed = tuple(dict.fromkeys(
        item.strip().lower() for item in raw.split(",")
        if item.strip().lower() in REMOTE_PROVIDERS
    ))
    return allowed


def parse_model_allowlist() -> dict[str, tuple[str, ...]]:
    """Parse server-configured model allowlists without exposing secrets.

    Supports either:
    - ``IMPORTTRAIL_CHAT_MODELS='{"gemini":["gemini-2.0-flash"]}'``
    - ``IMPORTTRAIL_CHAT_MODELS='gemini:gemini-2.0-flash,groq:llama-3.3-70b-versatile'``
    - Per-provider fallback: ``IMPORTTRAIL_GEMINI_MODEL``, ``IMPORTTRAIL_GROQ_MODEL``,
      ``IMPORTTRAIL_OPENAI_MODEL``, ``IMPORTTRAIL_OPENROUTER_MODEL``.
    """
    result: dict[str, list[str]] = {name: [] for name in REMOTE_PROVIDERS}
    raw = os.environ.get("IMPORTTRAIL_CHAT_MODELS", "").strip()
    if raw:
        if raw.startswith("{"):
            try:
                parsed = json.loads(raw)
            except ValueError:
                parsed = {}
            if isinstance(parsed, dict):
                for provider, models in parsed.items():
                    key = str(provider).strip().lower()
                    if key not in result or not isinstance(models, list):
                        continue
                    for model in models:
                        if isinstance(model, str):
                            clean = model.strip()
                            if clean and clean not in result[key]:
                                result[key].append(clean)
        else:
            for item in raw.split(","):
                if ":" not in item:
                    continue
                provider, model = item.split(":", 1)
                key = provider.strip().lower()
                clean = model.strip()
                if key in result and clean and clean not in result[key]:
                    result[key].append(clean)
    for provider in REMOTE_PROVIDERS:
        fallback = os.environ.get(f"IMPORTTRAIL_{provider.upper()}_MODEL", "").strip()
        if fallback and fallback not in result[provider]:
            result[provider].append(fallback)
    return {key: tuple(values) for key, values in result.items()}


def hosted_chat_enabled() -> bool:
    raw = os.environ.get("IMPORTTRAIL_CHAT_ENABLED", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    return True


def public_chat_config(*, hosted: bool, ollama_ready: bool = False) -> dict[str, object]:
    """Return safe, secret-free AI chat provider/model allowlists and budgets."""
    load_local_env()
    limits = chat_limits(hosted=hosted)
    allow_providers = _parse_provider_allowlist()
    allow_models = parse_model_allowlist()
    enabled_flag = hosted_chat_enabled()

    providers: list[dict[str, object]] = []
    if not hosted:
        providers.append({
            "id": "ollama",
            "state": "available" if ollama_ready else "unavailable",
            "models": [],
            "remote": False,
            "requires_allowlist": False,
        })
    else:
        providers.append({
            "id": "ollama",
            "state": "local_only",
            "models": [],
            "remote": False,
            "requires_allowlist": False,
        })

    any_usable = (not hosted and ollama_ready)
    for name in REMOTE_PROVIDERS:
        has_key = bool(os.environ.get(KEY_VARIABLES[name]))
        models = list(allow_models.get(name, ()))
        allowed = allow_providers is None or name in allow_providers
        if hosted:
            if not enabled_flag or not allowed:
                state = "unavailable"
            elif not has_key:
                state = "not_configured"
            elif not models:
                state = "not_configured"
            else:
                state = "configured"
                any_usable = True
        else:
            state = "configured" if has_key else "not_configured"
            if has_key:
                any_usable = True
        providers.append({
            "id": name,
            "state": state,
            "models": models,
            "remote": True,
            "requires_allowlist": hosted,
        })

    return {
        "hosted": hosted,
        "enabled": bool(enabled_flag and any_usable) if hosted else True,
        "providers": providers,
        "limits": limits.to_dict(),
    }


def validate_hosted_chat_choice(provider: str, model: str) -> None:
    """Enforce server-side provider and model allowlists in hosted mode."""
    if provider == "ollama":
        raise ChatQuotaError("Ollama requires a local ImportTrail installation.", status_code=409)
    if not hosted_chat_enabled():
        raise ChatQuotaError("Hosted AI chat is disabled on this server.", status_code=403)
    allow_providers = _parse_provider_allowlist()
    if allow_providers is not None and provider not in allow_providers:
        raise ChatQuotaError(f"Provider '{provider}' is not enabled on this hosted server.", status_code=403)
    if provider not in KEY_VARIABLES or not os.environ.get(KEY_VARIABLES[provider]):
        raise ChatQuotaError(f"Provider '{provider}' is not configured on this hosted server.", status_code=409)
    allow_models = parse_model_allowlist().get(provider, ())
    if not allow_models:
        raise ChatQuotaError(
            f"No allowlisted model is configured for '{provider}' on this hosted server.",
            status_code=403,
        )
    if model not in allow_models:
        raise ChatQuotaError(
            f"Model '{model}' is not in the server allowlist for '{provider}'.",
            status_code=403,
        )


class HostedChatGuard:
    """Bounded daily quota and concurrency guard with optional SQLite persistence.

    When ``persist=True`` or ``db_path`` is supplied, daily counters survive
    process restarts on writable disks (note: on Render free tier, container
    rebuilds still reset ephemeral disk). If storage is read-only or unavailable,
    enforcement degrades gracefully to bounded in-memory tracking.
    """

    def __init__(
        self,
        max_keys: int = _DEFAULT_MAX_TRACKED_KEYS,
        *,
        db_path: Path | str | None = None,
        persist: bool = False,
    ) -> None:
        self._lock = threading.Lock()
        self._day = ""
        self._session_counts: OrderedDict[str, int] = OrderedDict()
        self._ip_counts: OrderedDict[str, int] = OrderedDict()
        self._global_count = 0
        self._in_flight = 0
        self._max_keys = max_keys
        self._explicit_db_path = Path(db_path) if db_path is not None else None
        self._persist = persist or db_path is not None
        self._last_persistent = False

    @property
    def is_persistent(self) -> bool:
        return self._last_persistent

    def _resolved_db_path(self) -> Path | None:
        if self._explicit_db_path is not None:
            return self._explicit_db_path
        if not self._persist:
            return None
        configured = os.environ.get("IMPORTTRAIL_CHAT_QUOTA_DB", "").strip()
        if configured:
            return Path(configured)
        if os.environ.get("IMPORTTRAIL_HOSTED") == "1":
            return _cache_root() / "quotas" / "chat_quota.sqlite3"
        return None

    def _open_db(self, path: Path) -> sqlite3.Connection:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, isolation_level=None, timeout=5.0)
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute(
            """CREATE TABLE IF NOT EXISTS daily_quotas (
                day TEXT NOT NULL,
                scope TEXT NOT NULL,
                key TEXT NOT NULL,
                count INTEGER NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (day, scope, key)
            )"""
        )
        return conn

    def _consume_sqlite(
        self, path: Path, *, today: str, session_key: str, ip_key: str, limits: ChatLimits
    ) -> None:
        conn = self._open_db(path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute("DELETE FROM daily_quotas WHERE day <> ?", (today,))

                def _count(scope: str, key: str) -> int:
                    row = conn.execute(
                        "SELECT count FROM daily_quotas WHERE day = ? AND scope = ? AND key = ?",
                        (today, scope, key),
                    ).fetchone()
                    return int(row[0]) if row is not None else 0

                if limits.global_daily > 0 and _count("global", "*") >= limits.global_daily:
                    raise ChatQuotaError("Daily hosted AI chat budget reached; keyword search remains available.")
                if limits.ip_daily > 0 and _count("ip", ip_key) >= limits.ip_daily:
                    raise ChatQuotaError("Daily AI chat limit reached for this network; keyword search remains available.")
                if limits.session_daily > 0 and _count("session", session_key) >= limits.session_daily:
                    raise ChatQuotaError("Daily AI chat limit reached for this session; keyword search remains available.")

                now = time.time()

                def _inc(scope: str, key: str) -> None:
                    conn.execute(
                        """INSERT INTO daily_quotas (day, scope, key, count, updated_at)
                           VALUES (?, ?, ?, 1, ?)
                           ON CONFLICT(day, scope, key)
                           DO UPDATE SET count = count + 1, updated_at = excluded.updated_at""",
                        (today, scope, key, now),
                    )
                    if scope != "global":
                        conn.execute(
                            """DELETE FROM daily_quotas WHERE day = ? AND scope = ? AND key NOT IN (
                                SELECT key FROM daily_quotas WHERE day = ? AND scope = ?
                                ORDER BY updated_at DESC LIMIT ?
                            )""",
                            (today, scope, today, scope, self._max_keys),
                        )

                if limits.global_daily > 0:
                    _inc("global", "*")
                if limits.ip_daily > 0:
                    _inc("ip", ip_key)
                if limits.session_daily > 0:
                    _inc("session", session_key)
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

    def reset(self) -> None:
        with self._lock:
            self._day = ""
            self._session_counts.clear()
            self._ip_counts.clear()
            self._global_count = 0
            self._in_flight = 0
            db_path = self._resolved_db_path()
            if db_path is not None and db_path.is_file():
                try:
                    conn = self._open_db(db_path)
                    try:
                        conn.execute("DELETE FROM daily_quotas")
                    finally:
                        conn.close()
                except (OSError, sqlite3.Error):
                    pass

    def _roll_day(self) -> str:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self._day != today:
            self._day = today
            self._session_counts.clear()
            self._ip_counts.clear()
            self._global_count = 0
        return today

    def _bump(self, store: OrderedDict[str, int], key: str) -> None:
        if key in store:
            store.move_to_end(key)
            store[key] += 1
        else:
            while len(store) >= self._max_keys:
                store.popitem(last=False)
            store[key] = 1

    def check_and_consume(self, *, session_key: str, ip_key: str, limits: ChatLimits) -> None:
        """Atomically verify and increment session, IP, and global daily budgets."""
        with self._lock:
            today = self._roll_day()
            if is_postgres_configured():
                try:
                    limited = _pg_consume_chat_quota(
                        today=today,
                        session_key=session_key,
                        ip_key=ip_key,
                        global_daily=limits.global_daily,
                        ip_daily=limits.ip_daily,
                        session_daily=limits.session_daily,
                        max_keys=self._max_keys,
                    )
                except PostgresUnavailableError as error:
                    # Fail closed: never fall back to SQLite or reset quotas when PostgreSQL is configured.
                    self._last_persistent = False
                    raise ChatQuotaError(
                        "Persistent storage is temporarily unavailable; AI generation is paused.",
                        status_code=503,
                    ) from error
                self._last_persistent = True
                if limited == "global":
                    raise ChatQuotaError("Daily hosted AI chat budget reached; keyword search remains available.")
                if limited == "ip":
                    raise ChatQuotaError("Daily AI chat limit reached for this network; keyword search remains available.")
                if limited == "session":
                    raise ChatQuotaError("Daily AI chat limit reached for this session; keyword search remains available.")
                return
            db_path = self._resolved_db_path()
            if db_path is not None:
                try:
                    self._consume_sqlite(
                        db_path, today=today, session_key=session_key, ip_key=ip_key, limits=limits
                    )
                    self._last_persistent = True
                    return
                except ChatQuotaError:
                    self._last_persistent = True
                    raise
                except (OSError, sqlite3.Error):
                    # Read-only or unavailable storage: fall back safely to in-memory caps.
                    self._last_persistent = False
            if limits.global_daily > 0 and self._global_count >= limits.global_daily:
                raise ChatQuotaError("Daily hosted AI chat budget reached; keyword search remains available.")
            if limits.ip_daily > 0 and self._ip_counts.get(ip_key, 0) >= limits.ip_daily:
                raise ChatQuotaError("Daily AI chat limit reached for this network; keyword search remains available.")
            if limits.session_daily > 0 and self._session_counts.get(session_key, 0) >= limits.session_daily:
                raise ChatQuotaError("Daily AI chat limit reached for this session; keyword search remains available.")
            if limits.global_daily > 0:
                self._global_count += 1
            if limits.ip_daily > 0:
                self._bump(self._ip_counts, ip_key)
            if limits.session_daily > 0:
                self._bump(self._session_counts, session_key)

    @contextmanager
    def concurrency_slot(self, max_concurrent: int) -> Iterator[None]:
        with self._lock:
            if max_concurrent > 0 and self._in_flight >= max_concurrent:
                raise ChatQuotaError("AI chat is busy handling other requests; retry shortly.")
            self._in_flight += 1
        try:
            yield
        finally:
            with self._lock:
                self._in_flight = max(0, self._in_flight - 1)
