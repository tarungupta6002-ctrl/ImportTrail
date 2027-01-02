"""Incremental manifest-, section-, and diagram-level cache for Detailed Wiki (Phase DW-2).

Privacy, safety, and compatibility invariants:
- Quick Wiki tables (``pages``, ``wiki_pages``, ``plans``, ``usage``, ``calls``) are untouched.
- Uses PostgreSQL when ``IMPORTTRAIL_DATABASE_URL`` is set (failing closed on DB outage) and
  SQLite by default for local development, CLI, and SDK.
- Raw citation source ``code`` is stripped BEFORE persistence in BOTH PostgreSQL and SQLite,
  and rehydrated strictly from the active local repository snapshot with traversal protection.
- Cache keys bind to exact evidence digest, verified dependency edges hash, model, prompt
  version, generation settings hash, and ``RESOLVER_VERSION`` — enabling safe cross-commit
  cache reuse ONLY when nothing relevant changed.
- Enforces retention TTL, max item bytes, per-repo byte cap, and global byte cap via LRU
  eviction, plus atomic repository purging when a repo becomes private / unavailable.
"""

from __future__ import annotations

import base64
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
import gzip
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Any

from importtrail.rag import postgres as _pg
from importtrail.rag.storage import _cache_root
from importtrail.rag.wiki_discover import CrossLayerEdge
from importtrail.resolver import RESOLVER_VERSION

DISCOVERY_VERSION = "dw2.1"
STRUCTURE_CACHE_VERSION = "dw6.1"
PROMPT_VERSION = "dw2.1"

_DEFAULT_RETENTION_DAYS = 90
_DEFAULT_MAX_TOTAL_BYTES = 50_000_000
_DEFAULT_MAX_REPO_BYTES = 10_000_000
_DEFAULT_MAX_ITEM_BYTES = 512_000
_DEFAULT_MAX_STRUCTURE_BYTES = 2_000_000
_DEFAULT_MAX_RAW_STRUCTURE_BYTES = 20_000_000


class WikiV2CacheError(RuntimeError):
    """Safe, user-facing Detailed Wiki v2 cache error."""

    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message)
        self.status_code = status_code


def _env_int(name: str, default: int, *, minimum: int = 1, maximum: int = 500_000_000) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return min(max(value, minimum), maximum)


def _limits() -> tuple[float, int, int, int]:
    """Return ``(retention_seconds, max_item_bytes, max_repo_bytes, max_total_bytes)``."""
    retention_days = _env_int("IMPORTTRAIL_WIKI_RETENTION_DAYS", _DEFAULT_RETENTION_DAYS, minimum=1, maximum=3650)
    max_item = _env_int("IMPORTTRAIL_WIKI_V2_MAX_ITEM_BYTES", _DEFAULT_MAX_ITEM_BYTES, minimum=1024, maximum=10_000_000)
    max_repo = _env_int("IMPORTTRAIL_WIKI_V2_MAX_REPO_BYTES", _DEFAULT_MAX_REPO_BYTES, minimum=max_item, maximum=500_000_000)
    max_total = _env_int("IMPORTTRAIL_WIKI_V2_MAX_BYTES", _DEFAULT_MAX_TOTAL_BYTES, minimum=max_repo, maximum=500_000_000)
    return float(retention_days * 86_400), max_item, max_repo, max_total


# --- Deterministic cache key builders ----------------------------------------------------------


def generation_settings_hash(settings: Mapping[str, Any] | None) -> str:
    """Canonical SHA-256 prefix over generation parameters (temperature, tokens, style, etc.)."""
    canonical = json.dumps(dict(settings or {}), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256(canonical.encode("utf-8")).hexdigest()[:24]


def dependency_hash(edges: Iterable[CrossLayerEdge]) -> str:
    """Order-independent SHA-256 prefix over verified cross-layer edges."""
    tuples = sorted((e.kind, e.source, e.target, e.detail) for e in edges)
    canonical = json.dumps(tuples, separators=(",", ":"), ensure_ascii=True)
    return sha256(canonical.encode("utf-8")).hexdigest()[:24]


def manifest_fingerprint(
    file_hashes: Mapping[str, str],
    *,
    discovery_version: str = DISCOVERY_VERSION,
    resolver: str = RESOLVER_VERSION,
) -> str:
    """Compute a deterministic fingerprint proving repository file content & resolver match."""
    canonical = json.dumps(
        {
            "discovery_version": discovery_version,
            "resolver": resolver,
            "files": sorted((k, v) for k, v in file_hashes.items()),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return sha256(canonical.encode("utf-8")).hexdigest()[:32]


def section_cache_key(
    *,
    section_kind: str,
    payload_digest: str,
    dep_hash: str,
    model: str,
    prompt_version: str = PROMPT_VERSION,
    settings: Mapping[str, Any] | None = None,
    resolver: str = RESOLVER_VERSION,
) -> str:
    """Cache key for one Detailed Wiki section — changes if ANY relevant input changes."""
    canonical = json.dumps(
        {
            "kind": section_kind,
            "payload_digest": payload_digest,
            "dep_hash": dep_hash,
            "model": model,
            "prompt_version": prompt_version,
            "settings_hash": generation_settings_hash(settings),
            "resolver": resolver,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return sha256(canonical.encode("utf-8")).hexdigest()[:32]


def diagram_cache_key(
    *,
    diagram_type: str,
    evidence_digest: str,
    dep_hash: str,
    model: str,
    prompt_version: str = PROMPT_VERSION,
    settings: Mapping[str, Any] | None = None,
    resolver: str = RESOLVER_VERSION,
) -> str:
    """Cache key for one validated Detailed Wiki diagram."""
    canonical = json.dumps(
        {
            "diagram_type": diagram_type,
            "evidence_digest": evidence_digest,
            "dep_hash": dep_hash,
            "model": model,
            "prompt_version": prompt_version,
            "settings_hash": generation_settings_hash(settings),
            "resolver": resolver,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return sha256(canonical.encode("utf-8")).hexdigest()[:32]


# --- Citation rehydration (local snapshot only, traversal-protected) ---------------------------


def rehydrate_citations(
    body: Mapping[str, Any],
    root: Path,
    *,
    file_cache: dict[str, list[str] | None] | None = None,
) -> dict[str, Any]:
    """Restore citation ``code`` snippets from the active local repository snapshot."""
    hydrated = dict(body)
    citations = hydrated.get("citations")
    if not isinstance(citations, list):
        return hydrated
    root_resolved = root.resolve()
    out: list[Any] = []
    for item in citations:
        if not isinstance(item, Mapping):
            out.append(item)
            continue
        entry = dict(item)
        if "code" in entry and entry["code"]:
            out.append(entry)
            continue
        rel_path = str(entry.get("path") or "").replace("\\", "/")
        ranges = entry.get("excerpt_ranges")
        snippet = ""
        if rel_path and isinstance(ranges, list) and ranges:
            lines: list[str] | None = None
            if file_cache is not None and rel_path in file_cache:
                lines = file_cache[rel_path]
            else:
                try:
                    target = (root / rel_path).resolve()
                    if target.is_relative_to(root_resolved) and target.is_file():
                        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                except (OSError, ValueError, TypeError):
                    lines = None
                if file_cache is not None:
                    file_cache[rel_path] = lines
            if lines is not None:
                try:
                    chunks: list[str] = []
                    for span in ranges:
                        if isinstance(span, (list, tuple)) and len(span) == 2:
                            start = max(1, int(span[0]))
                            end = min(len(lines), int(span[1]))
                            if start <= end:
                                chunks.append("\n".join(lines[start - 1 : end]))
                    snippet = "\n...\n".join(chunks)
                except (ValueError, TypeError):
                    snippet = ""
        entry["code"] = snippet
        out.append(entry)
    hydrated["citations"] = out
    return hydrated


# --- SQLite storage backend (additive tables inside wiki.sqlite3) ------------------------------


def _sqlite_path() -> Path:
    configured = os.environ.get("IMPORTTRAIL_WIKI_DIR", "").strip()
    return (Path(configured) if configured else _cache_root() / "wiki") / "wiki.sqlite3"


@contextmanager
def _sqlite_db() -> Iterator[sqlite3.Connection]:
    path = _sqlite_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=5.0, isolation_level=None)
    try:
        conn.executescript(
            "CREATE TABLE IF NOT EXISTS wiki_v2_manifests ("
            "repo TEXT NOT NULL, commit_sha TEXT NOT NULL, discovery_version TEXT NOT NULL, "
            "resolver TEXT NOT NULL, fingerprint TEXT NOT NULL, body TEXT NOT NULL, "
            "byte_size INTEGER NOT NULL, created_at REAL NOT NULL, last_accessed_at REAL NOT NULL, "
            "PRIMARY KEY (repo, commit_sha, discovery_version));"
            "CREATE INDEX IF NOT EXISTS idx_wv2_m_reuse ON wiki_v2_manifests (repo, fingerprint, created_at DESC);"
            "CREATE TABLE IF NOT EXISTS wiki_v2_sections ("
            "repo TEXT NOT NULL, commit_sha TEXT NOT NULL, feature_id TEXT NOT NULL, "
            "section_id TEXT NOT NULL, cache_key TEXT NOT NULL, model TEXT NOT NULL, "
            "resolver TEXT NOT NULL, prompt_version TEXT NOT NULL, body TEXT NOT NULL, "
            "byte_size INTEGER NOT NULL, created_at REAL NOT NULL, last_accessed_at REAL NOT NULL, "
            "PRIMARY KEY (repo, commit_sha, section_id));"
            "CREATE INDEX IF NOT EXISTS idx_wv2_s_reuse ON wiki_v2_sections (repo, cache_key, created_at DESC);"
            "CREATE TABLE IF NOT EXISTS wiki_v2_diagrams ("
            "repo TEXT NOT NULL, commit_sha TEXT NOT NULL, section_id TEXT NOT NULL, "
            "diagram_type TEXT NOT NULL, cache_key TEXT NOT NULL, model TEXT NOT NULL, "
            "resolver TEXT NOT NULL, prompt_version TEXT NOT NULL, spec_json TEXT NOT NULL, "
            "byte_size INTEGER NOT NULL, created_at REAL NOT NULL, last_accessed_at REAL NOT NULL, "
            "PRIMARY KEY (repo, commit_sha, section_id, diagram_type));"
            "CREATE INDEX IF NOT EXISTS idx_wv2_d_reuse ON wiki_v2_diagrams (repo, cache_key, created_at DESC);"
        )
        yield conn
    finally:
        conn.close()


def _enforce_sqlite_limits(
    db: sqlite3.Connection,
    *,
    repo: str,
    cutoff: float,
    max_repo_bytes: int,
    max_total_bytes: int,
) -> None:
    for table in ("wiki_v2_manifests", "wiki_v2_sections", "wiki_v2_diagrams"):
        db.execute(f"DELETE FROM {table} WHERE last_accessed_at < ?", (cutoff,))

    def _evict(where_sql: str, params: tuple[Any, ...], limit_bytes: int) -> None:
        total = int(
            db.execute(
                f"SELECT COALESCE((SELECT SUM(byte_size) FROM wiki_v2_manifests {where_sql}), 0)"
                f" + COALESCE((SELECT SUM(byte_size) FROM wiki_v2_sections {where_sql}), 0)"
                f" + COALESCE((SELECT SUM(byte_size) FROM wiki_v2_diagrams {where_sql}), 0)",
                params * 3,
            ).fetchone()[0]
        )
        if total <= limit_bytes:
            return
        rows = db.execute(
            f"SELECT 'm', repo, commit_sha, discovery_version, '', byte_size, last_accessed_at "
            f"FROM wiki_v2_manifests {where_sql} "
            f"UNION ALL "
            f"SELECT 's', repo, commit_sha, section_id, '', byte_size, last_accessed_at "
            f"FROM wiki_v2_sections {where_sql} "
            f"UNION ALL "
            f"SELECT 'd', repo, commit_sha, section_id, diagram_type, byte_size, last_accessed_at "
            f"FROM wiki_v2_diagrams {where_sql} "
            f"ORDER BY last_accessed_at ASC",
            params * 3,
        ).fetchall()
        for tbl, k1, k2, k3, k4, size, _ts in rows:
            if total <= limit_bytes:
                break
            if tbl == "m":
                db.execute(
                    "DELETE FROM wiki_v2_manifests WHERE repo=? AND commit_sha=? AND discovery_version=?",
                    (k1, k2, k3),
                )
            elif tbl == "s":
                db.execute(
                    "DELETE FROM wiki_v2_sections WHERE repo=? AND commit_sha=? AND section_id=?",
                    (k1, k2, k3),
                )
            else:
                db.execute(
                    "DELETE FROM wiki_v2_diagrams WHERE repo=? AND commit_sha=? AND section_id=? AND diagram_type=?",
                    (k1, k2, k3, k4),
                )
            total -= int(size)

    _evict("WHERE repo=?", (repo,), max_repo_bytes)
    _evict("", (), max_total_bytes)


# --- Public unified API (PostgreSQL or SQLite) -------------------------------------------------


def store_manifest(
    *,
    repo: str,
    commit_sha: str,
    fingerprint: str,
    body: dict[str, Any],
    discovery_version: str = DISCOVERY_VERSION,
    resolver: str = RESOLVER_VERSION,
) -> None:
    retention_s, max_item, max_repo, max_total = _limits()
    if _pg.is_postgres_configured():
        try:
            _pg.store_wiki_v2_manifest(
                repo=repo,
                commit_sha=commit_sha,
                discovery_version=discovery_version,
                resolver=resolver,
                fingerprint=fingerprint,
                body=body,
                max_item_bytes=max_item,
                max_repo_bytes=max_repo,
                max_total_bytes=max_total,
                retention_seconds=retention_s,
            )
            return
        except ValueError as error:
            raise WikiV2CacheError(str(error), 413) from error
        except _pg.PostgresUnavailableError as error:
            raise WikiV2CacheError("Persistent storage is temporarily unavailable.", 503) from error
    payload = json.dumps(body, ensure_ascii=False)
    size = len(payload.encode("utf-8"))
    if size > max_item:
        raise WikiV2CacheError(f"Manifest exceeds max item size ({size} > {max_item} bytes).", 413)
    now = time.time()
    with _sqlite_db() as db:
        db.execute("BEGIN IMMEDIATE")
        try:
            db.execute(
                "INSERT OR REPLACE INTO wiki_v2_manifests VALUES (?,?,?,?,?,?,?,?,?)",
                (repo, commit_sha, discovery_version, resolver, fingerprint, payload, size, now, now),
            )
            _enforce_sqlite_limits(db, repo=repo, cutoff=now - retention_s, max_repo_bytes=max_repo, max_total_bytes=max_total)
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise


def get_manifest(
    *,
    repo: str,
    commit_sha: str,
    fingerprint: str,
    discovery_version: str = DISCOVERY_VERSION,
    resolver: str = RESOLVER_VERSION,
) -> dict[str, Any] | None:
    """Fetch a cached manifest (reusing across commits when fingerprint & resolver match)."""
    if _pg.is_postgres_configured():
        try:
            found = _pg.get_wiki_v2_manifest(
                repo=repo,
                commit_sha=commit_sha,
                discovery_version=discovery_version,
                fingerprint=fingerprint,
                resolver=resolver,
            )
        except _pg.PostgresUnavailableError as error:
            raise WikiV2CacheError("Persistent storage is temporarily unavailable.", 503) from error
        if found is None:
            return None
        body, matched_commit = found
        if matched_commit != commit_sha:
            store_manifest(
                repo=repo,
                commit_sha=commit_sha,
                fingerprint=fingerprint,
                body=body,
                discovery_version=discovery_version,
                resolver=resolver,
            )
        return body
    with _sqlite_db() as db:
        row = db.execute(
            "SELECT body, commit_sha FROM wiki_v2_manifests "
            "WHERE repo=? AND discovery_version=? AND fingerprint=? AND resolver=? "
            "ORDER BY commit_sha=? DESC, created_at DESC LIMIT 1",
            (repo, discovery_version, fingerprint, resolver, commit_sha),
        ).fetchone()
        if row is None:
            return None
        db.execute(
            "UPDATE wiki_v2_manifests SET last_accessed_at=? WHERE repo=? AND commit_sha=? AND discovery_version=?",
            (time.time(), repo, row[1], discovery_version),
        )
    body = json.loads(row[0])
    if row[1] != commit_sha:
        store_manifest(
            repo=repo,
            commit_sha=commit_sha,
            fingerprint=fingerprint,
            body=body,
            discovery_version=discovery_version,
            resolver=resolver,
        )
    return body


def store_section(
    *,
    repo: str,
    commit_sha: str,
    feature_id: str,
    section_id: str,
    cache_key: str,
    model: str,
    body: dict[str, Any],
    prompt_version: str = PROMPT_VERSION,
    resolver: str = RESOLVER_VERSION,
) -> None:
    retention_s, max_item, max_repo, max_total = _limits()
    if _pg.is_postgres_configured():
        try:
            _pg.store_wiki_v2_section(
                repo=repo,
                commit_sha=commit_sha,
                feature_id=feature_id,
                section_id=section_id,
                cache_key=cache_key,
                model=model,
                resolver=resolver,
                prompt_version=prompt_version,
                body=body,
                max_item_bytes=max_item,
                max_repo_bytes=max_repo,
                max_total_bytes=max_total,
                retention_seconds=retention_s,
            )
            return
        except ValueError as error:
            raise WikiV2CacheError(str(error), 413) from error
        except _pg.PostgresUnavailableError as error:
            raise WikiV2CacheError("Persistent storage is temporarily unavailable.", 503) from error
    sanitized = _pg.strip_citation_code(body)
    payload = json.dumps(sanitized, ensure_ascii=False)
    size = len(payload.encode("utf-8"))
    if size > max_item:
        raise WikiV2CacheError(f"Section exceeds max item size ({size} > {max_item} bytes).", 413)
    now = time.time()
    with _sqlite_db() as db:
        db.execute("BEGIN IMMEDIATE")
        try:
            db.execute(
                "INSERT OR REPLACE INTO wiki_v2_sections VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (repo, commit_sha, feature_id, section_id, cache_key, model, resolver, prompt_version, payload, size, now, now),
            )
            _enforce_sqlite_limits(db, repo=repo, cutoff=now - retention_s, max_repo_bytes=max_repo, max_total_bytes=max_total)
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise


def get_section(
    *,
    repo: str,
    commit_sha: str,
    feature_id: str,
    section_id: str,
    cache_key: str,
    prompt_version: str = PROMPT_VERSION,
) -> dict[str, Any] | None:
    """Fetch a cached section (reusing across commits when ``cache_key`` matches exactly)."""
    if _pg.is_postgres_configured():
        try:
            found = _pg.get_wiki_v2_section(
                repo=repo,
                commit_sha=commit_sha,
                section_id=section_id,
                cache_key=cache_key,
            )
        except _pg.PostgresUnavailableError as error:
            raise WikiV2CacheError("Persistent storage is temporarily unavailable.", 503) from error
        if found is None:
            return None
        body, model, resolver, matched_commit = found
        if matched_commit != commit_sha:
            store_section(
                repo=repo,
                commit_sha=commit_sha,
                feature_id=feature_id,
                section_id=section_id,
                cache_key=cache_key,
                model=model,
                body=body,
                prompt_version=prompt_version,
                resolver=resolver,
            )
        return body
    with _sqlite_db() as db:
        row = db.execute(
            "SELECT body, model, resolver, commit_sha, section_id FROM wiki_v2_sections "
            "WHERE repo=? AND cache_key=? ORDER BY commit_sha=? DESC, created_at DESC LIMIT 1",
            (repo, cache_key, commit_sha),
        ).fetchone()
        if row is None:
            return None
        db.execute(
            "UPDATE wiki_v2_sections SET last_accessed_at=? WHERE repo=? AND commit_sha=? AND section_id=?",
            (time.time(), repo, row[3], row[4]),
        )
    body = json.loads(row[0])
    if row[3] != commit_sha:
        store_section(
            repo=repo,
            commit_sha=commit_sha,
            feature_id=feature_id,
            section_id=section_id,
            cache_key=cache_key,
            model=str(row[1]),
            body=body,
            prompt_version=prompt_version,
            resolver=str(row[2]),
        )
    return body


def store_diagram(
    *,
    repo: str,
    commit_sha: str,
    section_id: str,
    diagram_type: str,
    cache_key: str,
    model: str,
    spec: dict[str, Any],
    prompt_version: str = PROMPT_VERSION,
    resolver: str = RESOLVER_VERSION,
) -> None:
    retention_s, max_item, max_repo, max_total = _limits()
    if _pg.is_postgres_configured():
        try:
            _pg.store_wiki_v2_diagram(
                repo=repo,
                commit_sha=commit_sha,
                section_id=section_id,
                diagram_type=diagram_type,
                cache_key=cache_key,
                model=model,
                resolver=resolver,
                prompt_version=prompt_version,
                spec=spec,
                max_item_bytes=max_item,
                max_repo_bytes=max_repo,
                max_total_bytes=max_total,
                retention_seconds=retention_s,
            )
            return
        except ValueError as error:
            raise WikiV2CacheError(str(error), 413) from error
        except _pg.PostgresUnavailableError as error:
            raise WikiV2CacheError("Persistent storage is temporarily unavailable.", 503) from error
    sanitized = _pg.strip_citation_code(spec)
    payload = json.dumps(sanitized, ensure_ascii=False)
    size = len(payload.encode("utf-8"))
    if size > max_item:
        raise WikiV2CacheError(f"Diagram exceeds max item size ({size} > {max_item} bytes).", 413)
    now = time.time()
    with _sqlite_db() as db:
        db.execute("BEGIN IMMEDIATE")
        try:
            db.execute(
                "INSERT OR REPLACE INTO wiki_v2_diagrams VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (repo, commit_sha, section_id, diagram_type, cache_key, model, resolver, prompt_version, payload, size, now, now),
            )
            _enforce_sqlite_limits(db, repo=repo, cutoff=now - retention_s, max_repo_bytes=max_repo, max_total_bytes=max_total)
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise


def get_diagram(
    *,
    repo: str,
    commit_sha: str,
    section_id: str,
    diagram_type: str,
    cache_key: str,
    prompt_version: str = PROMPT_VERSION,
) -> dict[str, Any] | None:
    """Fetch a cached diagram IR (reusing across commits when ``cache_key`` matches)."""
    if _pg.is_postgres_configured():
        try:
            found = _pg.get_wiki_v2_diagram(
                repo=repo,
                commit_sha=commit_sha,
                section_id=section_id,
                diagram_type=diagram_type,
                cache_key=cache_key,
            )
        except _pg.PostgresUnavailableError as error:
            raise WikiV2CacheError("Persistent storage is temporarily unavailable.", 503) from error
        if found is None:
            return None
        spec, model, resolver, matched_commit = found
        if matched_commit != commit_sha:
            store_diagram(
                repo=repo,
                commit_sha=commit_sha,
                section_id=section_id,
                diagram_type=diagram_type,
                cache_key=cache_key,
                model=model,
                spec=spec,
                prompt_version=prompt_version,
                resolver=resolver,
            )
        return spec
    with _sqlite_db() as db:
        row = db.execute(
            "SELECT spec_json, model, resolver, commit_sha, section_id FROM wiki_v2_diagrams "
            "WHERE repo=? AND diagram_type=? AND cache_key=? ORDER BY commit_sha=? DESC, created_at DESC LIMIT 1",
            (repo, diagram_type, cache_key, commit_sha),
        ).fetchone()
        if row is None:
            return None
        db.execute(
            "UPDATE wiki_v2_diagrams SET last_accessed_at=? WHERE repo=? AND commit_sha=? AND section_id=? AND diagram_type=?",
            (time.time(), repo, row[3], row[4], diagram_type),
        )
    spec = json.loads(row[0])
    if row[3] != commit_sha:
        store_diagram(
            repo=repo,
            commit_sha=commit_sha,
            section_id=section_id,
            diagram_type=diagram_type,
            cache_key=cache_key,
            model=str(row[1]),
            spec=spec,
            prompt_version=prompt_version,
            resolver=str(row[2]),
        )
    return spec


ALL_DIAGRAM_TYPES: tuple[str, ...] = (
    "dependency",
    "architecture",
    "er",
    "flowchart",
    "sequence",
    "decision",
    "dataflow",
    "state",
)


def list_section_diagrams(
    *,
    repo: str,
    commit_sha: str,
    section_id: str,
    evidence_digest: str,
    dep_hash: str,
    model: str,
    settings: Mapping[str, Any] | None = None,
    prompt_version: str = PROMPT_VERSION,
    resolver: str = RESOLVER_VERSION,
) -> list[dict[str, Any]]:
    """Return all cached diagrams for ``section_id`` whose cache key matches current inputs.

    Works identically against both PostgreSQL (fail-closed 503) and SQLite, reusing valid
    cross-commit entries while ignoring stale diagrams whose evidence/deps/model/settings changed.
    """
    expected_keys = {
        dt: diagram_cache_key(
            diagram_type=dt,
            evidence_digest=evidence_digest,
            dep_hash=dep_hash,
            model=model,
            prompt_version=prompt_version,
            settings=settings,
            resolver=resolver,
        )
        for dt in ALL_DIAGRAM_TYPES
    }
    if _pg.is_postgres_configured():
        try:
            rows = _pg.get_wiki_v2_section_diagrams(
                repo=repo,
                commit_sha=commit_sha,
                section_id=section_id,
                expected_keys=expected_keys,
            )
        except _pg.PostgresUnavailableError as error:
            raise WikiV2CacheError("Persistent storage is temporarily unavailable.", 503) from error
        return [spec for spec, _model, _resolver, _matched_commit in rows]

    now = time.time()
    matched: list[dict[str, Any]] = []
    seen_types: set[str] = set()
    touch_keys: list[tuple[str, str, str, str]] = []
    with _sqlite_db() as db:
        rows = db.execute(
            "SELECT diagram_type, cache_key, spec_json, commit_sha FROM wiki_v2_diagrams "
            "WHERE repo=? AND section_id=? ORDER BY commit_sha=? DESC, created_at DESC",
            (repo, section_id, commit_sha),
        ).fetchall()
        for dtype, ckey, spec_json, row_commit in rows:
            dt = str(dtype)
            if dt in seen_types:
                continue
            if expected_keys.get(dt) != str(ckey):
                continue
            seen_types.add(dt)
            touch_keys.append((repo, str(row_commit), section_id, dt))
            try:
                parsed = json.loads(spec_json)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                matched.append(parsed)
        for key_tuple in touch_keys:
            db.execute(
                "UPDATE wiki_v2_diagrams SET last_accessed_at=? "
                "WHERE repo=? AND commit_sha=? AND section_id=? AND diagram_type=?",
                (now, *key_tuple),
            )
    return matched


def _encode_structure(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Strip ALL raw citation code and gzip-compress deterministic Wiki structure JSON."""
    sanitized = _pg.strip_citation_code(payload)
    raw = json.dumps(sanitized, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    compressed = gzip.compress(raw, compresslevel=5)
    return {
        "encoding": "gzip+b64",
        "v": STRUCTURE_CACHE_VERSION,
        "raw_bytes": len(raw),
        "data": base64.b64encode(compressed).decode("ascii"),
    }


def _decode_structure(envelope: Mapping[str, Any]) -> dict[str, Any] | None:
    if envelope.get("encoding") != "gzip+b64" or envelope.get("v") != STRUCTURE_CACHE_VERSION:
        return None
    b64 = envelope.get("data")
    if not isinstance(b64, str) or not b64:
        return None
    max_raw = _env_int(
        "IMPORTTRAIL_WIKI_V2_MAX_RAW_STRUCTURE_BYTES",
        _DEFAULT_MAX_RAW_STRUCTURE_BYTES,
        minimum=1024,
        maximum=50_000_000,
    )
    declared_raw = envelope.get("raw_bytes")
    if declared_raw is not None:
        try:
            if int(declared_raw) < 0 or int(declared_raw) > max_raw:
                return None
        except (ValueError, TypeError):
            return None
    try:
        compressed = base64.b64decode(b64.encode("ascii"), validate=True)
        with gzip.GzipFile(fileobj=io.BytesIO(compressed), mode="rb") as gz:
            raw = gz.read(max_raw + 1)
        if len(raw) > max_raw:
            return None
        decoded = json.loads(raw.decode("utf-8"))
    except (ValueError, OSError, EOFError):
        return None
    return decoded if isinstance(decoded, dict) else None


def _invalidate_hints_safely(repo: str, commit_sha: str | None = None) -> None:
    """Drop in-process Wiki hint LRU/negative-cache entries after cache writes or purges."""
    import sys

    mod = sys.modules.get("importtrail.rag.wiki_v2_hints")
    if mod is not None and hasattr(mod, "invalidate_hint_cache"):
        mod.invalidate_hint_cache(repo, commit_sha)


def store_structure(
    *,
    repo: str,
    commit_sha: str,
    fingerprint: str,
    payload: Mapping[str, Any],
    discovery_version: str = STRUCTURE_CACHE_VERSION,
    resolver: str = RESOLVER_VERSION,
) -> int:
    """Persist full deterministic Wiki structure (raw source stripped, gzip-compressed).

    Returns stored UTF-8 envelope byte size (0 if safely skipped when exceeding item cap).
    """
    retention_s, _max_item, max_repo, max_total = _limits()
    max_struct = _env_int(
        "IMPORTTRAIL_WIKI_V2_MAX_STRUCTURE_BYTES",
        _DEFAULT_MAX_STRUCTURE_BYTES,
        minimum=1024,
        maximum=20_000_000,
    )
    envelope = _encode_structure(payload)
    encoded_bytes = len(json.dumps(envelope, ensure_ascii=False).encode("utf-8"))
    if encoded_bytes > max_struct:
        return 0
    eff_repo_cap = max(max_repo, max_struct * 2)
    eff_total_cap = max(max_total, eff_repo_cap)
    if _pg.is_postgres_configured():
        try:
            _pg.store_wiki_v2_manifest(
                repo=repo,
                commit_sha=commit_sha,
                discovery_version=discovery_version,
                resolver=resolver,
                fingerprint=fingerprint,
                body=envelope,
                max_item_bytes=max_struct,
                max_repo_bytes=eff_repo_cap,
                max_total_bytes=eff_total_cap,
                retention_seconds=retention_s,
            )
            _invalidate_hints_safely(repo, commit_sha)
            return encoded_bytes
        except ValueError:
            return 0
        except _pg.PostgresUnavailableError as error:
            raise WikiV2CacheError("Persistent storage is temporarily unavailable.", 503) from error
    raw_json = json.dumps(envelope, ensure_ascii=False)
    size = len(raw_json.encode("utf-8"))
    now = time.time()
    with _sqlite_db() as db:
        db.execute("BEGIN IMMEDIATE")
        try:
            db.execute(
                "INSERT OR REPLACE INTO wiki_v2_manifests VALUES (?,?,?,?,?,?,?,?,?)",
                (repo, commit_sha, discovery_version, resolver, fingerprint, raw_json, size, now, now),
            )
            _enforce_sqlite_limits(db, repo=repo, cutoff=now - retention_s, max_repo_bytes=eff_repo_cap, max_total_bytes=eff_total_cap)
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise
    _invalidate_hints_safely(repo, commit_sha)
    return size


def get_structure(
    *,
    repo: str,
    commit_sha: str,
    fingerprint: str,
    discovery_version: str = STRUCTURE_CACHE_VERSION,
    resolver: str = RESOLVER_VERSION,
) -> tuple[dict[str, Any], str] | None:
    """Fetch cached deterministic structure matching ``(repo, fingerprint, resolver)``."""
    if _pg.is_postgres_configured():
        try:
            found = _pg.get_wiki_v2_manifest(
                repo=repo,
                commit_sha=commit_sha,
                discovery_version=discovery_version,
                fingerprint=fingerprint,
                resolver=resolver,
            )
        except _pg.PostgresUnavailableError as error:
            raise WikiV2CacheError("Persistent storage is temporarily unavailable.", 503) from error
        if found is None:
            return None
        envelope, matched_commit = found
        decoded = _decode_structure(envelope)
        if decoded is None:
            return None
        return decoded, matched_commit
    with _sqlite_db() as db:
        row = db.execute(
            "SELECT body, commit_sha FROM wiki_v2_manifests "
            "WHERE repo=? AND discovery_version=? AND fingerprint=? AND resolver=? "
            "ORDER BY commit_sha=? DESC, created_at DESC LIMIT 1",
            (repo, discovery_version, fingerprint, resolver, commit_sha),
        ).fetchone()
        if row is None:
            return None
        db.execute(
            "UPDATE wiki_v2_manifests SET last_accessed_at=? WHERE repo=? AND commit_sha=? AND discovery_version=?",
            (time.time(), repo, row[1], discovery_version),
        )
    try:
        envelope = json.loads(row[0])
    except ValueError:
        return None
    if not isinstance(envelope, Mapping):
        return None
    decoded = _decode_structure(envelope)
    if decoded is None:
        return None
    return decoded, str(row[1])


def has_any_sections(*, repo: str, model: str) -> bool:
    """Return True if ANY cached AI section exists for ``(repo, model)`` (1 indexed lookup)."""
    if _pg.is_postgres_configured():
        try:
            return _pg.has_wiki_v2_sections(repo=repo, model=model)
        except _pg.PostgresUnavailableError as error:
            raise WikiV2CacheError("Persistent storage is temporarily unavailable.", 503) from error
    with _sqlite_db() as db:
        row = db.execute(
            "SELECT 1 FROM wiki_v2_sections WHERE repo=? AND model=? LIMIT 1",
            (repo, model),
        ).fetchone()
    return row is not None


def list_sections_for_commit(
    *,
    repo: str,
    commit_sha: str,
    model: str,
) -> dict[str, tuple[dict[str, Any], str, str]]:
    """Batch-fetch ALL cached AI sections for ``(repo, commit_sha, model)`` in ONE query."""
    if _pg.is_postgres_configured():
        try:
            return _pg.list_wiki_v2_sections_for_commit(repo=repo, commit_sha=commit_sha, model=model)
        except _pg.PostgresUnavailableError as error:
            raise WikiV2CacheError("Persistent storage is temporarily unavailable.", 503) from error
    with _sqlite_db() as db:
        rows = db.execute(
            "SELECT section_id, body, cache_key, resolver FROM wiki_v2_sections "
            "WHERE repo=? AND commit_sha=? AND model=?",
            (repo, commit_sha, model),
        ).fetchall()
    out: dict[str, tuple[dict[str, Any], str, str]] = {}
    for sid, body_json, ck, res in rows:
        try:
            parsed = json.loads(body_json)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            out[str(sid)] = (parsed, str(ck), str(res))
    return out


def list_diagrams_for_commit(
    *,
    repo: str,
    commit_sha: str,
    model: str,
) -> dict[str, list[tuple[str, str, dict[str, Any], str]]]:
    """Batch-fetch ALL cached AI diagrams for ``(repo, commit_sha, model)`` in ONE query."""
    if _pg.is_postgres_configured():
        try:
            return _pg.list_wiki_v2_diagrams_for_commit(repo=repo, commit_sha=commit_sha, model=model)
        except _pg.PostgresUnavailableError as error:
            raise WikiV2CacheError("Persistent storage is temporarily unavailable.", 503) from error
    with _sqlite_db() as db:
        rows = db.execute(
            "SELECT section_id, diagram_type, cache_key, spec_json, resolver FROM wiki_v2_diagrams "
            "WHERE repo=? AND commit_sha=? AND model=?",
            (repo, commit_sha, model),
        ).fetchall()
    out: dict[str, list[tuple[str, str, dict[str, Any], str]]] = {}
    for sid, dtype, ck, spec_json, res in rows:
        try:
            parsed = json.loads(spec_json)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            out.setdefault(str(sid), []).append((str(dtype), str(ck), parsed, str(res)))
    return out


def purge_repo(repo: str) -> dict[str, int]:
    """Delete all Detailed Wiki v2 cached entries for ``repo`` (private-repo purge)."""
    _invalidate_hints_safely(repo, None)
    if _pg.is_postgres_configured():
        try:
            return _pg.purge_wiki_v2_repo(repo)
        except _pg.PostgresUnavailableError as error:
            raise WikiV2CacheError("Persistent storage is temporarily unavailable.", 503) from error
    with _sqlite_db() as db:
        db.execute("BEGIN IMMEDIATE")
        try:
            m_del = db.execute("DELETE FROM wiki_v2_manifests WHERE repo=?", (repo,)).rowcount
            s_del = db.execute("DELETE FROM wiki_v2_sections WHERE repo=?", (repo,)).rowcount
            d_del = db.execute("DELETE FROM wiki_v2_diagrams WHERE repo=?", (repo,)).rowcount
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise
    return {"manifests": int(m_del), "sections": int(s_del), "diagrams": int(d_del)}


def cleanup_expired(*, now: float | None = None) -> dict[str, int]:
    """Prune expired Detailed Wiki v2 entries across all repositories."""
    retention_s, _max_item, _max_repo, _max_total = _limits()
    cutoff = (time.time() if now is None else now) - retention_s
    if _pg.is_postgres_configured():
        counts = _pg.cleanup_stale_rows(now=now)
        return {
            "manifests": counts["wiki_v2_manifests"],
            "sections": counts["wiki_v2_sections"],
            "diagrams": counts["wiki_v2_diagrams"],
        }
    with _sqlite_db() as db:
        db.execute("BEGIN IMMEDIATE")
        try:
            m_del = db.execute("DELETE FROM wiki_v2_manifests WHERE last_accessed_at < ?", (cutoff,)).rowcount
            s_del = db.execute("DELETE FROM wiki_v2_sections WHERE last_accessed_at < ?", (cutoff,)).rowcount
            d_del = db.execute("DELETE FROM wiki_v2_diagrams WHERE last_accessed_at < ?", (cutoff,)).rowcount
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise
    return {"manifests": int(m_del), "sections": int(s_del), "diagrams": int(d_del)}


def storage_stats(*, repo: str | None = None) -> dict[str, int]:
    """Return row counts and total UTF-8 byte usage for monitoring and tests."""
    if _pg.is_postgres_configured():
        try:
            return _pg.wiki_v2_storage_stats(repo=repo)
        except _pg.PostgresUnavailableError as error:
            raise WikiV2CacheError("Persistent storage is temporarily unavailable.", 503) from error
    where = "WHERE repo=?" if repo is not None else ""
    params = (repo,) if repo is not None else ()
    with _sqlite_db() as db:
        mc, mb = db.execute(f"SELECT COUNT(*), COALESCE(SUM(byte_size), 0) FROM wiki_v2_manifests {where}", params).fetchone()
        sc, sb = db.execute(f"SELECT COUNT(*), COALESCE(SUM(byte_size), 0) FROM wiki_v2_sections {where}", params).fetchone()
        dc, db_ = db.execute(f"SELECT COUNT(*), COALESCE(SUM(byte_size), 0) FROM wiki_v2_diagrams {where}", params).fetchone()
    return {
        "manifests": int(mc),
        "sections": int(sc),
        "diagrams": int(dc),
        "total_bytes": int(mb) + int(sb) + int(db_),
    }
