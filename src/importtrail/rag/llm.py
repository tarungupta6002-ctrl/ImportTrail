"""Small, explicit chat-provider adapters with no network work at import time."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version as package_version
import json
import os
import random
import socket
import time
from typing import Any, Literal, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from importtrail.rag.config import load_local_env

try:
    _USER_AGENT = f"ImportTrail/{package_version('importtrail')}"
except PackageNotFoundError:
    _USER_AGENT = "ImportTrail/0+unknown"


@dataclass(frozen=True, slots=True)
class LLMMessage:
    """One instruction or conversation turn sent to a chat provider."""

    role: Literal["system", "user", "assistant"]
    content: str


class LLMProvider(Protocol):
    """Common synchronous chat interface used by the answer service."""

    @property
    def name(self) -> str: ...

    @property
    def model(self) -> str: ...

    @property
    def is_remote(self) -> bool: ...

    def generate(self, messages: tuple[LLMMessage, ...]) -> str: ...


LLMErrorCode = Literal[
    "rate_limited",
    "provider_unavailable",
    "auth_failed",
    "bad_request",
    "timeout",
    "invalid_response",
    "provider_error",
]
# Retry ONLY definitive pre-execution HTTP 429 rejections.
# 502/503/504 are ambiguous on non-idempotent paid POST generation endpoints:
# the upstream provider may already have executed and billed the request.
_TRANSIENT_HTTP_STATUSES = frozenset({429})
_MAX_RETRY_AFTER_SECONDS = 5.0


class LLMProviderError(RuntimeError):
    """A sanitized transport or response failure from a chat provider."""

    def __init__(
        self,
        message: str,
        *,
        code: LLMErrorCode = "provider_error",
        retryable: bool = False,
        retry_after: float | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code: LLMErrorCode = code
        self.retryable = retryable
        self.retry_after = retry_after
        self.status_code = status_code


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        seconds = float(header_value.strip())
    except ValueError:
        return None
    if seconds <= 0:
        return None
    return min(seconds, _MAX_RETRY_AFTER_SECONDS)


def _classify_http_error(error: HTTPError) -> LLMProviderError:
    status = int(error.code)
    retry_after = _parse_retry_after(error.headers.get("Retry-After") if error.headers else None)
    if status == 429:
        return LLMProviderError(
            "LLM provider rate limit reached (HTTP 429)",
            code="rate_limited",
            retryable=True,
            retry_after=retry_after,
            status_code=status,
        )
    if status in (502, 503, 504):
        return LLMProviderError(
            f"LLM provider temporarily unavailable (HTTP {status}); not retried automatically because execution status is uncertain",
            code="provider_unavailable",
            retryable=False,
            retry_after=retry_after,
            status_code=status,
        )
    if status in (401, 403):
        return LLMProviderError(
            f"LLM provider rejected credentials or access (HTTP {status})",
            code="auth_failed",
            retryable=False,
            status_code=status,
        )
    if status in (400, 404, 422):
        return LLMProviderError(
            f"LLM request rejected (HTTP {status})",
            code="bad_request",
            retryable=False,
            status_code=status,
        )
    return LLMProviderError(
        f"LLM request failed (HTTP {status})",
        code="provider_error",
        retryable=False,
        status_code=status,
    )


class JSONTransport(Protocol):
    """Injectable HTTP boundary for offline provider tests."""

    def post_json(self, url: str, headers: dict[str, str],
                  payload: dict[str, Any], timeout: float) -> dict[str, Any]: ...


class UrllibTransport:
    """Standard-library JSON POST transport with bounded responses and safe 429 retries.

    Retries ONLY definitive pre-execution HTTP 429 rate-limit rejections within
    the caller's remaining wall-clock timeout budget. Never retries 502/503/504,
    socket timeouts, or ambiguous dropped connections, avoiding duplicate
    generation and billing when upstream execution status is uncertain.
    """

    def __init__(self, *, max_retries: int = 1, sleeper: Any = time.sleep) -> None:
        self.max_retries = max(0, min(max_retries, 2))
        self._sleeper = sleeper

    def post_json(self, url: str, headers: dict[str, str],
                  payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        encoded = json.dumps(payload).encode("utf-8")
        req_headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
            **headers,
        }
        attempt = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.05:
                raise LLMProviderError(
                    "LLM request timed out", code="timeout", retryable=False
                ) from None
            request = Request(url, data=encoded, headers=req_headers, method="POST")
            try:
                # A redirect could silently send source text or an API key elsewhere.
                handlers = [_NoRedirect()]
                if urlparse(url).hostname in {"localhost", "127.0.0.1", "::1"}:
                    handlers.append(ProxyHandler({}))
                with build_opener(*handlers).open(request, timeout=remaining) as response:
                    body = response.read(2_000_001)
                break
            except HTTPError as error:
                classified = _classify_http_error(error)
                if classified.retryable and attempt < self.max_retries:
                    delay = classified.retry_after if classified.retry_after is not None else min(
                        1.0, (0.35 * (2 ** attempt)) + random.uniform(0.05, 0.2)
                    )
                    if deadline - time.monotonic() > delay + 0.5:
                        self._sleeper(delay)
                        attempt += 1
                        continue
                raise classified from None
            except (TimeoutError, socket.timeout):
                # Ambiguous: remote provider may have already processed and billed the request.
                raise LLMProviderError(
                    "LLM request timed out", code="timeout", retryable=False
                ) from None
            except URLError as error:
                if isinstance(error.reason, (TimeoutError, socket.timeout)):
                    raise LLMProviderError(
                        "LLM request timed out", code="timeout", retryable=False
                    ) from None
                raise LLMProviderError(
                    "LLM service is unavailable", code="provider_unavailable", retryable=False
                ) from None
            except OSError:
                raise LLMProviderError(
                    "LLM service is unavailable", code="provider_unavailable", retryable=False
                ) from None
        if len(body) > 2_000_000:
            raise LLMProviderError(
                "LLM response exceeded the size limit", code="invalid_response", retryable=False
            )
        try:
            result = json.loads(body)
        except (UnicodeDecodeError, ValueError, RecursionError):
            raise LLMProviderError(
                "LLM returned invalid JSON", code="invalid_response", retryable=False
            ) from None
        if not isinstance(result, dict):
            raise LLMProviderError(
                "LLM returned an unexpected response", code="invalid_response", retryable=False
            )
        return result

    def stream_lines(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
        *,
        max_bytes: int = 262_144,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> Iterator[str]:
        """Single-attempt streaming POST yielding lines with bounded memory and zero retries."""
        if _stream_cancelled(is_cancelled):
            return
        encoded = json.dumps(payload).encode("utf-8")
        req_headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/x-ndjson, application/json",
            "User-Agent": _USER_AGENT,
            **headers,
        }
        request = Request(url, data=encoded, headers=req_headers, method="POST")
        handlers = [_NoRedirect()]
        if urlparse(url).hostname in {"localhost", "127.0.0.1", "::1"}:
            handlers.append(ProxyHandler({}))
        deadline = time.monotonic() + timeout
        bytes_read = 0
        try:
            with build_opener(*handlers).open(request, timeout=timeout) as response:
                while True:
                    if _stream_cancelled(is_cancelled):
                        return
                    if time.monotonic() >= deadline:
                        raise LLMProviderError(
                            "LLM request timed out", code="timeout", retryable=False
                        ) from None
                    raw_line = response.readline(65_536)
                    if not raw_line:
                        break
                    bytes_read += len(raw_line)
                    if bytes_read > max_bytes:
                        raise LLMProviderError(
                            "LLM response exceeded the size limit",
                            code="invalid_response",
                            retryable=False,
                        ) from None
                    yield raw_line.decode("utf-8", errors="replace")
        except HTTPError as error:
            raise _classify_http_error(error) from None
        except (TimeoutError, socket.timeout):
            raise LLMProviderError(
                "LLM request timed out", code="timeout", retryable=False
            ) from None
        except URLError as error:
            if isinstance(error.reason, (TimeoutError, socket.timeout)):
                raise LLMProviderError(
                    "LLM request timed out", code="timeout", retryable=False
                ) from None
            raise LLMProviderError(
                "LLM service is unavailable", code="provider_unavailable", retryable=False
            ) from None
        except OSError:
            raise LLMProviderError(
                "LLM service is unavailable", code="provider_unavailable", retryable=False
            ) from None


class _NoRedirect(HTTPRedirectHandler):
    """Reject redirects rather than forwarding source or credentials."""

    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None


def _stream_cancelled(is_cancelled: Callable[[], bool] | None) -> bool:
    return bool(is_cancelled is not None and is_cancelled())


def _post_stream_lines(
    transport: Any,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float,
    *,
    max_bytes: int = 262_144,
    is_cancelled: Callable[[], bool] | None = None,
) -> Iterator[str]:
    """Open a single non-retried streaming POST and yield decoded UTF-8 lines.

    Never retries after dispatch so ambiguous disconnects cannot double-bill.
    Closes the upstream socket immediately when cancelled or size-capped.
    """
    if hasattr(transport, "stream_lines"):
        yield from transport.stream_lines(
            url, headers, payload, timeout, max_bytes=max_bytes, is_cancelled=is_cancelled
        )
        return
    raise NotImplementedError("Transport does not support streaming")


def _parse_stream_cap(max_chars: int | None) -> int:
    if max_chars is None:
        return 64_000
    return max(256, min(max_chars, 128_000))


def _stream_accumulate(
    parts: list[str],
    total: int,
    chunk: str,
    max_chars: int,
    on_progress: Callable[[int], None] | None,
) -> int:
    if not chunk:
        return total
    next_total = total + len(chunk)
    if next_total > max_chars:
        raise LLMProviderError(
            "LLM response exceeded the size limit",
            code="invalid_response",
            retryable=False,
        )
    parts.append(chunk)
    if on_progress is not None:
        on_progress(next_total)
    return next_total


def ollama_available(base_url: str = "http://127.0.0.1:11434", timeout: float = 0.25) -> bool:
    """Probe the fixed loopback Ollama endpoint without pulling models or raising."""
    try:
        resolved, _remote = _valid_base_url(base_url, local_only=True)
        request = Request(
            f"{resolved}/api/tags",
            headers={"Accept": "application/json", "User-Agent": _USER_AGENT},
            method="GET",
        )
        opener = build_opener(ProxyHandler({}), _NoRedirect())
        with opener.open(request, timeout=timeout) as response:
            if response.status != 200:
                return False
            body = response.read(256_001)
            return len(body) <= 256_000
    except (OSError, URLError, ValueError, TimeoutError):
        return False


def _valid_base_url(base_url: str, *, local_only: bool = False) -> tuple[str, bool]:
    parsed = urlparse(base_url)
    local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    if (parsed.scheme not in {"http", "https"} or not parsed.netloc or
            parsed.username or parsed.password or parsed.query or parsed.fragment or
            (not local and parsed.scheme != "https") or (local_only and not local)):
        raise ValueError("Provider URL must use HTTPS, or HTTP on a loopback host")
    return base_url.rstrip("/"), not local


def _model_name(model: str) -> str:
    if not model.strip() or model != model.strip():
        raise ValueError("An explicit model name is required")
    return model


def _content(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LLMProviderError("LLM returned no answer text")
    return value


def _api_key(env_name: str, provider: str) -> str:
    """Read a key and reject characters unsafe in HTTP headers without echoing it."""
    load_local_env()
    key = os.environ.get(env_name)
    if not key:
        raise LLMProviderError(f"Set {env_name} to use {provider}")
    if not key.isascii() or any(ord(character) < 32 or ord(character) == 127
                                for character in key):
        raise LLMProviderError("Invalid API key value")
    return key


class OllamaProvider:
    """Use an already available model on a loopback Ollama server."""

    name = "ollama"
    is_remote = False

    def __init__(self, model: str, *, base_url: str = "http://127.0.0.1:11434",
                 timeout: float = 60, max_output_tokens: int | None = None,
                 transport: JSONTransport | None = None) -> None:
        self.model = _model_name(model)
        self.base_url, _remote = _valid_base_url(base_url, local_only=True)
        if timeout <= 0:
            raise ValueError("Timeout must be positive")
        if max_output_tokens is not None and max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")
        self.timeout = timeout
        self.max_output_tokens = max_output_tokens
        self._transport = transport or UrllibTransport()

    def generate(self, messages: tuple[LLMMessage, ...]) -> str:
        """Call the local chat API without pulling a model."""
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": item.role, "content": item.content} for item in messages],
        }
        if self.max_output_tokens is not None:
            payload["options"] = {"num_predict": self.max_output_tokens}
        result = self._transport.post_json(f"{self.base_url}/api/chat", {}, payload, self.timeout)
        try:
            return _content(result["message"]["content"])
        except (KeyError, TypeError):
            raise LLMProviderError("Ollama returned an unexpected response") from None

    def stream_generate(
        self,
        messages: tuple[LLMMessage, ...],
        *,
        on_progress: Callable[[int], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
        max_chars: int | None = None,
    ) -> str:
        """Buffer Ollama NDJSON stream safely and report metadata-only progress."""
        if not hasattr(self._transport, "stream_lines"):
            raw = self.generate(messages)
            if on_progress is not None:
                on_progress(len(raw))
            return raw
        cap = _parse_stream_cap(max_chars)
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": True,
            "messages": [{"role": item.role, "content": item.content} for item in messages],
        }
        if self.max_output_tokens is not None:
            payload["options"] = {"num_predict": self.max_output_tokens}
        parts: list[str] = []
        total = 0
        for line in _post_stream_lines(
            self._transport, f"{self.base_url}/api/chat", {}, payload, self.timeout,
            max_bytes=max(262_144, cap * 4), is_cancelled=is_cancelled,
        ):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except (ValueError, RecursionError):
                raise LLMProviderError("Ollama returned invalid stream JSON", code="invalid_response") from None
            if isinstance(obj, dict) and obj.get("error"):
                raise LLMProviderError("Ollama returned an error", code="provider_error") from None
            text = (obj.get("message") or {}).get("content") if isinstance(obj, dict) else None
            if isinstance(text, str) and text:
                total = _stream_accumulate(parts, total, text, cap, on_progress)
        return _content("".join(parts))


class GeminiProvider:
    """Use Gemini generateContent with a key read from the environment."""

    name = "gemini"
    is_remote = True

    def __init__(self, model: str, *, base_url: str = "https://generativelanguage.googleapis.com/v1beta",
                 api_key_env: str = "GEMINI_API_KEY", timeout: float = 60,
                 max_output_tokens: int | None = None,
                 response_mime_type: str | None = None,
                 transport: JSONTransport | None = None) -> None:
        self.model = _model_name(model)
        self.base_url, remote = _valid_base_url(base_url)
        self.is_remote = remote
        if not api_key_env or timeout <= 0:
            raise ValueError("API key variable and positive timeout are required")
        if max_output_tokens is not None and max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.max_output_tokens = max_output_tokens
        self.response_mime_type = response_mime_type
        self._transport = transport or UrllibTransport()

    def generate(self, messages: tuple[LLMMessage, ...]) -> str:
        """Convert shared chat turns to Gemini roles and text parts."""
        key = _api_key(self.api_key_env, "Gemini")
        system = "\n".join(item.content for item in messages if item.role == "system")
        contents = [{"role": "model" if item.role == "assistant" else "user",
                     "parts": [{"text": item.content}]}
                    for item in messages if item.role != "system"]
        payload: dict[str, Any] = {"contents": contents}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        gen_cfg: dict[str, Any] = {}
        if self.max_output_tokens is not None:
            gen_cfg["maxOutputTokens"] = self.max_output_tokens
        if self.response_mime_type:
            gen_cfg["responseMimeType"] = self.response_mime_type
        if gen_cfg:
            payload["generationConfig"] = gen_cfg
        url = f"{self.base_url}/models/{quote(self.model, safe='')}:generateContent"
        result = self._transport.post_json(url, {"x-goog-api-key": key}, payload, self.timeout)
        try:
            parts = result["candidates"][0]["content"]["parts"]
            return _content("".join(part["text"] for part in parts if "text" in part))
        except (KeyError, IndexError, TypeError):
            raise LLMProviderError("Gemini returned an unexpected response") from None

    def stream_generate(
        self,
        messages: tuple[LLMMessage, ...],
        *,
        on_progress: Callable[[int], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
        max_chars: int | None = None,
    ) -> str:
        """Buffer Gemini SSE stream safely and report metadata-only progress."""
        if not hasattr(self._transport, "stream_lines"):
            raw = self.generate(messages)
            if on_progress is not None:
                on_progress(len(raw))
            return raw
        cap = _parse_stream_cap(max_chars)
        key = _api_key(self.api_key_env, "Gemini")
        system = "\n".join(item.content for item in messages if item.role == "system")
        contents = [{"role": "model" if item.role == "assistant" else "user",
                     "parts": [{"text": item.content}]}
                    for item in messages if item.role != "system"]
        payload: dict[str, Any] = {"contents": contents}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        gen_cfg: dict[str, Any] = {}
        if self.max_output_tokens is not None:
            gen_cfg["maxOutputTokens"] = self.max_output_tokens
        if self.response_mime_type:
            gen_cfg["responseMimeType"] = self.response_mime_type
        if gen_cfg:
            payload["generationConfig"] = gen_cfg
        url = f"{self.base_url}/models/{quote(self.model, safe='')}:streamGenerateContent?alt=sse"
        parts: list[str] = []
        total = 0
        for line in _post_stream_lines(
            self._transport, url, {"x-goog-api-key": key}, payload, self.timeout,
            max_bytes=max(262_144, cap * 8), is_cancelled=is_cancelled,
        ):
            stripped = line.strip()
            if not stripped.startswith("data:"):
                continue
            data_str = stripped[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                obj = json.loads(data_str)
            except (ValueError, RecursionError):
                raise LLMProviderError("Gemini returned invalid stream JSON", code="invalid_response") from None
            try:
                chunk_parts = obj["candidates"][0]["content"]["parts"]
            except (KeyError, IndexError, TypeError):
                continue
            chunk_text = "".join(p["text"] for p in chunk_parts if isinstance(p, dict) and isinstance(p.get("text"), str))
            if chunk_text:
                total = _stream_accumulate(parts, total, chunk_text, cap, on_progress)
        return _content("".join(parts))


_COMPATIBLE = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}


class OpenAICompatibleProvider:
    """Chat Completions adapter for OpenAI, Groq, OpenRouter, or a custom API."""

    def __init__(self, name: Literal["openai", "groq", "openrouter", "custom"], model: str,
                 *, base_url: str | None = None, api_key_env: str | None = None,
                 timeout: float = 60, max_output_tokens: int | None = None,
                 transport: JSONTransport | None = None) -> None:
        if name not in (*_COMPATIBLE, "custom"):
            raise ValueError("Unsupported OpenAI-compatible provider")
        if name == "custom" and (not base_url or not api_key_env):
            raise ValueError("Custom providers require a base URL and API key variable")
        default_url, default_env = _COMPATIBLE.get(name, ("", ""))
        self.name = name
        self.model = _model_name(model)
        self.base_url, self.is_remote = _valid_base_url(base_url or default_url)
        self.api_key_env = api_key_env or default_env
        if timeout <= 0:
            raise ValueError("Timeout must be positive")
        if max_output_tokens is not None and max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")
        self.timeout = timeout
        self.max_output_tokens = max_output_tokens
        self._transport = transport or UrllibTransport()

    def generate(self, messages: tuple[LLMMessage, ...]) -> str:
        """Call a nonstreaming OpenAI-compatible chat endpoint."""
        key = _api_key(self.api_key_env, self.name)
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": item.role, "content": item.content} for item in messages],
        }
        if self.max_output_tokens is not None:
            payload["max_tokens"] = self.max_output_tokens
        result = self._transport.post_json(f"{self.base_url}/chat/completions",
                                           {"Authorization": f"Bearer {key}"},
                                           payload, self.timeout)
        try:
            return _content(result["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError):
            raise LLMProviderError(f"{self.name} returned an unexpected response") from None

    def stream_generate(
        self,
        messages: tuple[LLMMessage, ...],
        *,
        on_progress: Callable[[int], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
        max_chars: int | None = None,
    ) -> str:
        """Buffer OpenAI-compatible SSE stream safely and report metadata-only progress."""
        if not hasattr(self._transport, "stream_lines"):
            raw = self.generate(messages)
            if on_progress is not None:
                on_progress(len(raw))
            return raw
        cap = _parse_stream_cap(max_chars)
        key = _api_key(self.api_key_env, self.name)
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": True,
            "messages": [{"role": item.role, "content": item.content} for item in messages],
        }
        if self.max_output_tokens is not None:
            payload["max_tokens"] = self.max_output_tokens
        parts: list[str] = []
        total = 0
        for line in _post_stream_lines(
            self._transport, f"{self.base_url}/chat/completions",
            {"Authorization": f"Bearer {key}"}, payload, self.timeout,
            max_bytes=max(262_144, cap * 8), is_cancelled=is_cancelled,
        ):
            stripped = line.strip()
            if not stripped.startswith("data:"):
                continue
            data_str = stripped[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                obj = json.loads(data_str)
            except (ValueError, RecursionError):
                raise LLMProviderError(f"{self.name} returned invalid stream JSON", code="invalid_response") from None
            try:
                delta = obj["choices"][0]["delta"]["content"]
            except (KeyError, IndexError, TypeError):
                continue
            if isinstance(delta, str) and delta:
                total = _stream_accumulate(parts, total, delta, cap, on_progress)
        return _content("".join(parts))
