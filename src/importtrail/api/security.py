"""Lightweight security middleware for ImportTrail's FastAPI application."""

from __future__ import annotations

from collections import deque
import os
import threading
import time
from urllib.parse import urlsplit

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import JSONResponse

DEFAULT_MAX_REQUEST_BYTES = 1_048_576  # 1 MiB
DEFAULT_RATE_LIMIT_RPM = 120
DEFAULT_IMPORT_RATE_LIMIT_RPM = 20
DEFAULT_HEAVY_RATE_LIMIT_RPM = 30
DEFAULT_PREVIEW_RATE_LIMIT_RPM = 30
_MAX_TRACKED_KEYS = 4096
_WINDOW_SECONDS = 60.0

_PREVIEW_PATHS = frozenset({
    "/api/lexical/chat/preview",
})

_HEAVY_PATHS = frozenset({
    "/api/lexical/index",
    "/api/lexical/search",
    "/api/lexical/chat",
    "/api/ml/index",
    "/api/ml/search",
    "/api/ml/similar",
    "/api/ml/clusters",
    "/api/ml/lexical/similar",
    "/api/ml/lexical/clusters",
    "/api/ml/lexical/chunks",
    "/api/ml/anomalies",
    "/api/rag/index",
    "/api/rag/chat",
})


def parse_cors_origins(raw: str | None = None) -> list[str]:
    """Parse an explicit comma-separated CORS allowlist, rejecting wildcards."""
    value = os.environ.get("IMPORTTRAIL_CORS_ORIGINS", "") if raw is None else raw
    origins: list[str] = []
    for item in value.split(","):
        origin = item.strip().rstrip("/")
        if not origin or origin == "*":
            continue
        parsed = urlsplit(origin)
        if parsed.scheme in ("http", "https") and parsed.netloc and not parsed.path:
            origins.append(f"{parsed.scheme}://{parsed.netloc}")
    return origins


def max_request_bytes() -> int:
    """Return the configured maximum HTTP request body size in bytes."""
    raw = os.environ.get("IMPORTTRAIL_MAX_REQUEST_BYTES", "").strip()
    if not raw:
        return DEFAULT_MAX_REQUEST_BYTES
    try:
        parsed = int(raw)
        return parsed if parsed > 0 else DEFAULT_MAX_REQUEST_BYTES
    except ValueError:
        return DEFAULT_MAX_REQUEST_BYTES


def rate_limit_enabled() -> bool:
    """Return whether in-process API rate limiting is enabled."""
    raw = os.environ.get("IMPORTTRAIL_RATE_LIMIT_ENABLED", "").strip()
    if raw == "0":
        return False
    return True


def _limit_for_path(path: str) -> int:
    override = os.environ.get("IMPORTTRAIL_RATE_LIMIT_RPM", "").strip()
    if override:
        try:
            parsed = int(override)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    if path == "/api/github/import":
        return DEFAULT_IMPORT_RATE_LIMIT_RPM
    if path in _PREVIEW_PATHS:
        return DEFAULT_PREVIEW_RATE_LIMIT_RPM
    if path in _HEAVY_PATHS:
        return DEFAULT_HEAVY_RATE_LIMIT_RPM
    return DEFAULT_RATE_LIMIT_RPM


class SlidingWindowRateLimiter:
    """Thread-safe, memory-bounded per-key sliding-window rate limiter."""

    def __init__(self, max_keys: int = _MAX_TRACKED_KEYS) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}
        self._max_keys = max_keys

    def reset(self) -> None:
        """Clear all tracked buckets (intended for tests)."""
        with self._lock:
            self._buckets.clear()

    def allow(self, key: str, limit: int, window: float = _WINDOW_SECONDS) -> tuple[bool, int]:
        """Record a request and return ``(allowed, retry_after_seconds)``."""
        now = time.monotonic()
        cutoff = now - window
        with self._lock:
            if key not in self._buckets and len(self._buckets) >= self._max_keys:
                stale = [item for item, timestamps in self._buckets.items()
                         if not timestamps or timestamps[-1] <= cutoff]
                for item in stale:
                    self._buckets.pop(item, None)
                if len(self._buckets) >= self._max_keys:
                    oldest_key = next(iter(self._buckets))
                    self._buckets.pop(oldest_key, None)
            bucket = self._buckets.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= limit:
                retry_after = max(1, int(bucket[0] + window - now) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Apply baseline security headers to every HTTP response."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        response.headers.setdefault("Cross-Origin-Embedder-Policy", "credentialless")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Content-Security-Policy",
                                        "default-src 'none'; frame-ancestors 'none'")
        return response


class RequestLimitMiddleware(BaseHTTPMiddleware):
    """Enforce request body size limits and sliding-window API rate limits."""

    def __init__(self, app, limiter: SlidingWindowRateLimiter | None = None) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.limiter = limiter or SlidingWindowRateLimiter()

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        path = request.url.path
        limit_bytes = max_request_bytes()
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                declared = int(content_length)
            except ValueError:
                return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header"})
            if declared < 0:
                return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header"})
            if declared > limit_bytes:
                return JSONResponse(status_code=413, content={"detail": "Request body exceeds size limit"})
        if path.startswith("/api/") and path != "/api/health" and rate_limit_enabled():
            client_host = request.client.host if request.client else "unknown"
            session = request.cookies.get("it_session", "")
            scope = session[:16] if len(session) == 64 else client_host
            group = "import" if path == "/api/github/import" else (
                "preview" if path in _PREVIEW_PATHS else (
                    "heavy" if path in _HEAVY_PATHS else "api"))
            allowed, retry_after = self.limiter.allow(f"{group}:{scope}", _limit_for_path(path))
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded; retry shortly"},
                    headers={"Retry-After": str(retry_after)},
                )
        return await call_next(request)
