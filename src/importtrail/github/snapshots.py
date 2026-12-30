"""Fetch public GitHub blobs into isolated, immutable local snapshots.

Only GitHub API URLs built here are requested. No repository command, script,
archive extractor, redirect, or repository-supplied URL is used.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from email.message import Message
from email.utils import formatdate
import errno
from hashlib import sha1, sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from importtrail.rag.config import experimental_retrieval_enabled
from importtrail.rag.project_docs import (MAX_DOCUMENT_BYTES, MAX_HOSTED_DOCUMENTS, MAX_TOTAL_BYTES,
                                           document_order, is_document_path)
from importtrail.rag.storage import cleanup_orphaned_snapshot_indexes, remove_index_dirs_for_root
from importtrail.resolver import ASSET_EXTENSIONS
from importtrail.scanner import DEFAULT_EXCLUDED_DIRS, SOURCE_EXTENSIONS
from importtrail.tsconfig import is_config_filename

_OWNER = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?")
_REPO = re.compile(r"[A-Za-z0-9_.-]{1,100}")
_SHA = re.compile(r"[0-9a-fA-F]{40}")
_WINDOWS_FORBIDDEN = set('<>:"\\|?*')
_DEVICE = re.compile(r"(?i)^(?:con|prn|aux|nul|conin\$|conout\$|clock\$|com[1-9¹²³]|lpt[1-9¹²³])(?:\.|$)")
_MAX_TREE_BYTES = 8_000_000
_MAX_FILE_BYTES = 256_000
_MAX_TOTAL_BYTES = 12_000_000
_MAX_FILES = 600
_HARD_MAX_FILES = 1000
_HARD_MAX_TOTAL_BYTES = 24_000_000
_MAX_CONFIG_FILES = 64
_MAX_ASSET_FILES = 2000
_MAX_ENTRIES = 10000
_MAX_CACHE_BYTES = 256_000_000
_MAX_BLOB_WORKERS = 8
_DEFAULT_TIMEOUT_SECONDS = 90
_HARD_MAX_TIMEOUT_SECONDS = 180
_TRANSIENT_HTTP = frozenset({502, 503, 504})
_RETRY_BACKOFFS = (0.25, 0.6)
_TTL_SECONDS = 7 * 24 * 3600


def _bounded_int_env(name: str, default: int, ceiling: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
        if parsed > 0:
            return min(parsed, ceiling)
    except ValueError:
        pass
    return default


def _max_files_budget() -> int:
    # Respect monkeypatched module-level _MAX_FILES in tests when env is unset.
    return _bounded_int_env("IMPORTTRAIL_GITHUB_MAX_FILES", _MAX_FILES, _HARD_MAX_FILES)


def _max_total_bytes_budget() -> int:
    return _bounded_int_env("IMPORTTRAIL_GITHUB_MAX_BYTES", _MAX_TOTAL_BYTES, _HARD_MAX_TOTAL_BYTES)


def _import_timeout_seconds() -> int:
    return _bounded_int_env("IMPORTTRAIL_GITHUB_TIMEOUT_SECONDS", _DEFAULT_TIMEOUT_SECONDS, _HARD_MAX_TIMEOUT_SECONDS)


class GitHubError(ValueError):
    """A safe, user-facing GitHub import failure."""

    def __init__(self, message: str, status: int = 422, *, retry_at: int | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.headers = {"Retry-After": formatdate(retry_at, usegmt=True)} if retry_at else {}


def _retry_time(headers: Message, now: float) -> int | None:
    """Use GitHub's primary reset and secondary delay, never arbitrary header text."""
    reset = headers.get("X-RateLimit-Reset", "")
    delay = headers.get("Retry-After", "")
    times = []
    if headers.get("X-RateLimit-Remaining") == "0" and re.fullmatch(r"[0-9]{1,10}", reset):
        times.append(int(reset))
    if re.fullmatch(r"[0-9]{1,5}", delay) and int(delay) > 0:
        times.append(int(now) + 1 + int(delay))
    return max((t for t in times if now < t <= now + 86400), default=None)


def parse_url(value: str) -> tuple[str, str]:
    """Accept only a canonical public github.com owner/repository URL."""
    try:
        url = urlsplit(value.strip())
        port = url.port
    except ValueError:
        raise GitHubError("Invalid GitHub URL") from None
    if (url.scheme != "https" or url.netloc.lower() != "github.com"
            or url.username or url.password or port or url.query or url.fragment):
        raise GitHubError("Use a public https://github.com/owner/repository URL")
    parts = url.path.strip("/").split("/")
    if len(parts) != 2 or not _OWNER.fullmatch(parts[0]) or not _REPO.fullmatch(parts[1]):
        raise GitHubError("GitHub URL must identify one owner and repository")
    repo = parts[1][:-4] if parts[1].endswith(".git") else parts[1]
    if repo in (".", "..") or not _REPO.fullmatch(repo):
        raise GitHubError("Invalid GitHub repository name")
    return parts[0], repo


def safe_path(value: str) -> PurePosixPath:
    """Reject traversal, Windows aliases, and case-insensitive collisions later."""
    if not value or value.startswith("/") or "\\" in value or "\x00" in value:
        raise GitHubError("Unsafe repository path")
    parts = value.split("/")
    if any(not part or part in (".", "..") or part.endswith((".", " "))
           or any(char in _WINDOWS_FORBIDDEN or ord(char) < 32 for char in part)
           or _DEVICE.match(part) for part in parts):
        raise GitHubError("Unsafe repository filename")
    return PurePosixPath(value)


def source_url(owner: str, repo: str, sha: str, path: str, line: int | None = None) -> str:
    """Build a GitHub source link pinned to the analyzed commit."""
    if not _SHA.fullmatch(sha):
        raise GitHubError("Invalid commit SHA")
    safe_path(path)
    suffix = f"#L{line}" if line is not None and line > 0 else ""
    return f"https://github.com/{owner}/{repo}/blob/{sha}/{quote(path, safe='/')}{suffix}"


class GitHubClient:
    """Read bounded JSON responses from the fixed public GitHub REST API."""

    def __init__(self) -> None:
        # API traffic must not inherit user proxy or redirect settings.
        from urllib.request import HTTPRedirectHandler

        class RejectRedirect(HTTPRedirectHandler):
            def redirect_request(self, *_args, **_kwargs):  # type: ignore[no-untyped-def]
                return None

        self._opener = build_opener(ProxyHandler({}), RejectRedirect())
        # Never inherit a developer's gh CLI or CI credentials.
        self._token = os.environ.get("IMPORTTRAIL_GITHUB_TOKEN", "").strip()
        self._retry_at = 0
        self._quota_lock = threading.Lock()

    def get(self, path: str, limit: int = _MAX_TREE_BYTES) -> dict[str, object]:
        if not path.startswith("/repos/") or any(c in path for c in "\r\n\\"):
            raise GitHubError("Invalid GitHub API path")
        with self._quota_lock:
            if self._retry_at > time.time():
                raise GitHubError("GitHub API rate limit reached.", 429, retry_at=self._retry_at)
        request = Request("https://api.github.com" + path, headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "ImportTrail-public-snapshot",
            "X-GitHub-Api-Version": "2022-11-28",
        })
        if self._token:
            if not re.fullmatch(r"[A-Za-z0-9._~-]{1,512}", self._token):
                raise GitHubError("Invalid server GitHub credential configuration.", 503)
            request.add_unredirected_header("Authorization", f"Bearer {self._token}")
        data = b""
        for attempt in range(len(_RETRY_BACKOFFS) + 1):
            try:
                with self._opener.open(request, timeout=15) as response:
                    if response.geturl() != request.full_url:
                        raise GitHubError("GitHub API redirect rejected")
                    data = response.read(limit + 1)
                    if len(data) > limit:
                        raise GitHubError("GitHub response exceeds the download limit", 413)
                break
            except HTTPError as error:
                error.close()
                if error.code == 429 or (error.code == 403 and (
                        error.headers.get("X-RateLimit-Remaining") == "0" or "Retry-After" in error.headers)):
                    retry_at = _retry_time(error.headers, time.time())
                    if retry_at:
                        with self._quota_lock:
                            self._retry_at = max(self._retry_at, retry_at)
                        raise GitHubError("GitHub API rate limit reached.", 429, retry_at=retry_at) from None
                    raise GitHubError("GitHub API rate limit reached. Try again later.", 429) from None
                if error.code in _TRANSIENT_HTTP and attempt < len(_RETRY_BACKOFFS):
                    time.sleep(_RETRY_BACKOFFS[attempt])
                    continue
                if error.code == 401:
                    raise GitHubError("GitHub rejected the server credential. Contact the operator.", 503) from None
                if error.code == 403:
                    raise GitHubError("GitHub denied access to this repository.", 403) from None
                if error.code == 404:
                    raise GitHubError("Public GitHub repository or revision not found", 404) from None
                raise GitHubError(f"GitHub API returned HTTP {error.code}", 502) from None
            except (TimeoutError, URLError, OSError) as error:
                transient = isinstance(error, (TimeoutError, ConnectionError)) or (
                    isinstance(error, URLError)
                    and isinstance(error.reason, (TimeoutError, ConnectionError))
                )
                if transient and attempt < len(_RETRY_BACKOFFS):
                    time.sleep(_RETRY_BACKOFFS[attempt])
                    continue
                raise GitHubError("GitHub API is unavailable; retry later", 502) from None
        try:
            value = json.loads(data)
        except (ValueError, UnicodeError):
            raise GitHubError("GitHub returned invalid JSON", 502) from None
        if not isinstance(value, dict):
            raise GitHubError("GitHub returned an invalid response", 502)
        return value


@dataclass(frozen=True, slots=True)
class Snapshot:
    """A session-owned, commit-pinned cache entry."""

    token: str
    owner: str
    repo: str
    commit: str
    requested_ref: str
    root: Path
    created_at: float
    file_count: int
    skipped_files: tuple[dict[str, object], ...] = ()
    partial: bool = False

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "repository_id": self.token, "owner": self.owner, "repo": self.repo,
            "commit": self.commit, "requested_ref": self.requested_ref,
            "file_count": self.file_count, "source_url":
            f"https://github.com/{self.owner}/{self.repo}/tree/{self.commit}",
        }
        if self.partial or self.skipped_files:
            payload["skipped_files"] = list(self.skipped_files)
            payload["partial"] = True
        return payload


class SnapshotStore:
    """Own isolated snapshot directories and expire old entries."""

    def __init__(self, base: Path | None = None, client: GitHubClient | None = None) -> None:
        cache = os.environ.get("LOCALAPPDATA") if os.name == "nt" else os.environ.get("XDG_CACHE_HOME")
        self.base = base or (Path(cache) if cache else Path.home() / ".cache") / "ImportTrail" / "github"
        self.client = client or GitHubClient()
        self._lock = threading.Lock()
        self._active: dict[Path, int] = {}
        # Cache only verified public bytes. Each session still gets its own files and ID.
        self._blobs: OrderedDict[tuple[str, str, str], bytes] = OrderedDict()
        self._blob_bytes = 0
        self.base.mkdir(parents=True, exist_ok=True)

    def _read_blob(self, owner: str, repo: str, digest: str, size: int) -> bytes:
        """Called only after fresh public metadata, commit and tree checks."""
        key = (owner.lower(), repo.lower(), digest)
        with self._lock:
            cached = self._blobs.get(key)
            if cached is not None:
                if len(cached) != size:
                    raise GitHubError("GitHub blob integrity check failed", 502)
                self._blobs.move_to_end(key)
                return cached

        blob = self.client.get(f"/repos/{owner}/{repo}/git/blobs/{digest}",
                               2 * _MAX_FILE_BYTES + 4096)
        if blob.get("encoding") != "base64" or blob.get("sha") != digest:
            raise GitHubError("GitHub blob identity mismatch", 502)
        try:
            content = base64.b64decode(blob["content"], validate=False)
        except (ValueError, TypeError, KeyError):
            raise GitHubError("GitHub blob content is invalid", 502) from None
        actual = sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
        if len(content) != size or actual != digest:
            raise GitHubError("GitHub blob integrity check failed", 502)
        with self._lock:
            if key not in self._blobs:
                self._blobs[key] = content
                self._blob_bytes += len(content)
                while len(self._blobs) > 512 or self._blob_bytes > _MAX_TOTAL_BYTES:
                    self._blob_bytes -= len(self._blobs.popitem(last=False)[1])
        return content

    @contextmanager
    def hold(self, path: Path) -> Iterator[None]:
        """Prevent cleanup from evicting a snapshot directory while it is being read."""
        folder = (path.parent if path.name == "source" else path).resolve()
        with self._lock:
            self._active[folder] = self._active.get(folder, 0) + 1
        try:
            yield
        finally:
            with self._lock:
                remaining = self._active.get(folder, 1) - 1
                if remaining <= 0:
                    self._active.pop(folder, None)
                else:
                    self._active[folder] = remaining

    def _is_active(self, folder: Path) -> bool:
        with self._lock:
            return folder.resolve() in self._active

    def cleanup(self) -> None:
        """Remove expired snapshots and enforce a bounded on-disk cache."""
        now = time.time()
        entries: list[tuple[float, int, Path]] = []
        for folder in self.base.iterdir():
            if not folder.is_dir():
                continue
            if folder.name.startswith(".incoming-"):
                try:
                    if now - folder.stat().st_mtime > 3600:
                        shutil.rmtree(folder)
                except OSError:
                    pass
                continue
            if self._is_active(folder):
                continue
            manifest = folder / "manifest.json"
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                age = float(data["created_at"])
                size = sum(file.stat().st_size for file in folder.rglob("*") if file.is_file())
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if now - age > _TTL_SECONDS:
                with self._lock:
                    if folder.resolve() in self._active:
                        continue
                    try:
                        source_root = folder / "source"
                        shutil.rmtree(folder)
                        remove_index_dirs_for_root(source_root, allowed_parent=self.base)
                    except OSError:
                        pass
            else:
                entries.append((age, size, folder))
        total = sum(size for _, size, _ in entries)
        for _, size, folder in sorted(entries):
            if total <= _MAX_CACHE_BYTES:
                break
            with self._lock:
                if folder.resolve() in self._active:
                    continue
                try:
                    source_root = folder / "source"
                    shutil.rmtree(folder)
                    remove_index_dirs_for_root(source_root, allowed_parent=self.base)
                    total -= size
                except OSError:
                    pass
        with self._lock:
            active_copy = set(self._active)
        cleanup_orphaned_snapshot_indexes(self.base, active_copy)

    def _find_unlocked(self, token: str, session: str) -> Snapshot:
        """Resolve an opaque token only for the importing browser session."""
        if not re.fullmatch(r"gh:[0-9a-f]{48}", token):
            raise GitHubError("Unknown repository snapshot", 404)
        for folder in self.base.iterdir():
            manifest = folder / "manifest.json"
            if not manifest.is_file():
                continue
            try:
                value = json.loads(manifest.read_text(encoding="utf-8"))
                if (secrets.compare_digest(value["token"], token)
                        and secrets.compare_digest(value["session"], session)
                        and time.time() - value["created_at"] <= _TTL_SECONDS
                        and (folder / "source").is_dir()):
                    raw_skipped = value.get("skipped_files") or []
                    skipped = tuple(item for item in raw_skipped if isinstance(item, dict))
                    return Snapshot(token, value["owner"], value["repo"], value["commit"],
                                    value["requested_ref"], folder / "source",
                                    value["created_at"], value["file_count"],
                                    skipped_files=skipped,
                                    partial=bool(value.get("partial", bool(skipped))))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        raise GitHubError("Unknown or expired repository snapshot", 404)

    def find(self, token: str, session: str) -> Snapshot:
        """Resolve an opaque token only for the importing browser session."""
        with self._lock:
            return self._find_unlocked(token, session)

    @contextmanager
    def hold_snapshot(self, token: str, session: str) -> Iterator[Snapshot]:
        """Atomically resolve a snapshot token and pin it against cleanup."""
        with self._lock:
            snapshot = self._find_unlocked(token, session)
            folder = snapshot.root.parent.resolve()
            self._active[folder] = self._active.get(folder, 0) + 1
        try:
            yield snapshot
        finally:
            with self._lock:
                remaining = self._active.get(folder, 1) - 1
                if remaining <= 0:
                    self._active.pop(folder, None)
                else:
                    self._active[folder] = remaining

    def import_repository(self, url: str, ref: str | None, session: str,
                          refresh: bool = False) -> Snapshot:
        """Resolve a public ref and atomically publish verified source blobs."""
        max_files = _max_files_budget()
        max_total_bytes = _max_total_bytes_budget()
        deadline = time.monotonic() + _import_timeout_seconds()
        owner, repo = parse_url(url)
        if not re.fullmatch(r"[0-9a-f]{64}", session):
            raise GitHubError("Invalid import session", 403)
        self.cleanup()
        repository = self.client.get(f"/repos/{owner}/{repo}", 100_000)
        if repository.get("private") is not False or repository.get("visibility") != "public":
            raise GitHubError("Only public GitHub repositories are supported", 403)
        requested = ref or repository.get("default_branch")
        if not isinstance(requested, str) or not requested or len(requested) > 200 or any(
            c in requested for c in "\r\n?&#\\") or requested.startswith(("/", "-")):
            raise GitHubError("Invalid branch or commit")
        if requested in (".", ".."):
            raise GitHubError("Invalid branch or commit")
        encoded = quote(requested, safe="")
        commit_data = self.client.get(f"/repos/{owner}/{repo}/commits/{encoded}", 500_000)
        commit = commit_data.get("sha")
        if not isinstance(commit, str) or not _SHA.fullmatch(commit):
            raise GitHubError("GitHub returned an invalid commit", 502)
        commit_body = commit_data.get("commit")
        tree_body = commit_body.get("tree") if isinstance(commit_body, dict) else None
        tree_sha = tree_body.get("sha") if isinstance(tree_body, dict) else None
        if not isinstance(tree_sha, str) or not _SHA.fullmatch(tree_sha):
            raise GitHubError("GitHub returned an invalid commit tree", 502)
        with_documents = experimental_retrieval_enabled()
        # A snapshot fetched without documents must not be reused once they are wanted.
        variant = "\0documents" if with_documents else ""
        identity = sha256(
            f"{session}\0{owner.lower()}\0{repo.lower()}\0{commit}\0{requested}{variant}".encode()).hexdigest()
        destination = self.base / identity
        if destination.exists():
            manifest = destination / "manifest.json"
            with self._lock:
                if manifest.is_file():
                    value = json.loads(manifest.read_text(encoding="utf-8"))
                    return self._find_unlocked(value["token"], session)
        tree = self.client.get(f"/repos/{owner}/{repo}/git/trees/{tree_sha}?recursive=1")
        if tree.get("truncated") is not False:
            raise GitHubError("Repository tree is incomplete or too large", 413)
        entries = tree.get("tree")
        if not isinstance(entries, list) or len(entries) > _MAX_ENTRIES:
            raise GitHubError("Repository has too many entries", 413)
        selected: list[tuple[str, str, int]] = []
        configs: list[tuple[str, str, int]] = []
        documents: list[tuple[str, str, int]] = []
        skipped_files: list[dict[str, object]] = []
        assets: list[str] = []
        seen: set[str] = set()
        seen_components: dict[str, str] = {}
        total = 0
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                raise GitHubError("Invalid GitHub tree entry", 502)
            path = entry["path"]
            safe_path(path)
            prefix = ""
            for component in path.split("/"):
                prefix = f"{prefix}/{component}" if prefix else component
                old = seen_components.setdefault(prefix.casefold(), prefix)
                if old != prefix:
                    raise GitHubError("Repository has case-insensitive path collisions", 422)
            folded = path.casefold()
            if folded in seen:
                raise GitHubError("Repository has case-insensitive path collisions", 422)
            seen.add(folded)
            if entry.get("type") != "blob" or entry.get("mode") not in ("100644", "100755"):
                continue
            parts = path.split("/")
            if any(part in DEFAULT_EXCLUDED_DIRS for part in parts[:-1]):
                continue
            filename = parts[-1]
            suffix = PurePosixPath(path).suffix.lower()
            is_source = suffix in SOURCE_EXTENSIONS
            is_config = is_config_filename(filename)
            is_document = (with_documents and not is_source and not is_config and is_document_path(path))
            if not is_source and not is_config and not is_document and suffix not in ASSET_EXTENSIONS:
                continue
            size, blob_sha = entry.get("size"), entry.get("sha")
            if not isinstance(size, int) or size < 0:
                raise GitHubError("Invalid GitHub file size metadata", 502)
            if not isinstance(blob_sha, str) or not _SHA.fullmatch(blob_sha):
                raise GitHubError("Invalid GitHub blob identity", 502)
            if is_source:
                if size > _MAX_FILE_BYTES:
                    skipped_files.append({
                        "path": path,
                        "reason": "exceeds_file_size_limit",
                        "size_bytes": size,
                    })
                    continue
                total += size
                if total > max_total_bytes or len(selected) >= max_files:
                    raise GitHubError("Repository exceeds the import budget", 413)
                selected.append((path, blob_sha.lower(), size))
            elif is_config:
                if size <= _MAX_FILE_BYTES and len(configs) < _MAX_CONFIG_FILES:
                    configs.append((path, blob_sha.lower(), size))
            elif is_document and size <= MAX_DOCUMENT_BYTES:
                documents.append((path, blob_sha.lower(), size))
            elif suffix in ASSET_EXTENSIONS:
                if len(assets) >= _MAX_ASSET_FILES:
                    raise GitHubError("Repository exceeds the asset metadata budget", 413)
                assets.append(path)
        if skipped_files and not selected:
            raise GitHubError("Repository file exceeds the size limit", 413)

        # Documents have their own small budget; those beyond it are left out, never an error.
        fetched_documents: list[tuple[str, str, int]] = []
        document_bytes = 0
        for document in sorted(documents, key=lambda item: document_order(item[0])):
            if len(fetched_documents) < MAX_HOSTED_DOCUMENTS and document_bytes + document[2] <= MAX_TOTAL_BYTES:
                fetched_documents.append(document)
                document_bytes += document[2]
            elif PurePosixPath(document[0]).suffix.lower() in ASSET_EXTENSIONS and len(assets) < _MAX_ASSET_FILES:
                assets.append(document[0])

        to_fetch = selected + configs + fetched_documents
        staging = Path(tempfile.mkdtemp(prefix=".incoming-", dir=self.base))
        try:
            root = staging / "source"
            root.mkdir()
            for path in assets:
                target = root.joinpath(*path.split("/"))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"")

            fetched: dict[str, bytes] = {}
            if len(to_fetch) <= 4:
                for path, blob_sha, size in to_fetch:
                    if time.monotonic() > deadline:
                        raise GitHubError("GitHub import exceeded its time budget", 504)
                    fetched[path] = self._read_blob(owner, repo, blob_sha, size)
            else:
                cancel = threading.Event()

                def _download(item: tuple[str, str, int]) -> tuple[str, bytes]:
                    item_path, item_sha, item_size = item
                    if cancel.is_set() or time.monotonic() > deadline:
                        raise GitHubError("GitHub import exceeded its time budget", 504)
                    return item_path, self._read_blob(owner, repo, item_sha, item_size)

                with ThreadPoolExecutor(max_workers=_MAX_BLOB_WORKERS) as pool:
                    futures = [pool.submit(_download, item) for item in to_fetch]
                    try:
                        for future in as_completed(futures):
                            if time.monotonic() > deadline:
                                cancel.set()
                                raise GitHubError("GitHub import exceeded its time budget", 504)
                            item_path, content = future.result()
                            fetched[item_path] = content
                    except Exception:
                        cancel.set()
                        for f in futures:
                            f.cancel()
                        raise

            for path, _blob_sha, _size in to_fetch:
                target = root.joinpath(*path.split("/"))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(fetched[path])
            token = "gh:" + secrets.token_hex(24)
            now = time.time()
            partial = bool(skipped_files)
            manifest = {
                "token": token, "session": session, "owner": owner, "repo": repo,
                "commit": commit.lower(), "requested_ref": requested,
                "created_at": now, "file_count": len(selected),
                "skipped_files": skipped_files, "partial": partial,
            }
            (staging / "manifest.json").write_text(json.dumps(manifest, sort_keys=True),
                                                   encoding="utf-8")
            try:
                staging.replace(destination)
            except OSError as error:
                if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
                existing = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
                return self.find(existing["token"], session)
            self.cleanup()
            return Snapshot(
                token, owner, repo, commit.lower(), requested,
                destination / "source", now, len(selected),
                skipped_files=tuple(skipped_files), partial=partial,
            )
        finally:
            if staging.exists():
                shutil.rmtree(staging)
