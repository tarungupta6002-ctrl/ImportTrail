"""FastAPI application backed by the shared ImportTrail analyzer."""

from collections.abc import Iterable, Iterator
from contextlib import asynccontextmanager, contextmanager
from importlib.metadata import PackageNotFoundError, version as package_version
import asyncio
import json
import os
from pathlib import Path
import queue
import secrets
import threading
import time

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.types import Scope

from importtrail.analysis import analyze_repository
from importtrail.api.graph_view import graph_payload
from importtrail.api.ml import create_ml_router
from importtrail.api.wiki import create_wiki_router
from importtrail.api.schemas import (AnalyzeRequest, AnalyzeResponse, GitHubImportRequest,
                                     GitHubRefreshRequest, ImpactRequest,
                                     ImpactResponse, LexicalChatPreviewRequest,
                                     LexicalChatRequest,
                                     LexicalRepositoryRequest,
                                     LexicalSearchRequest, RAGChatRequest,
                                     RAGRepositoryRequest, RAGSearchRequest)
from importtrail.api.security import (RequestLimitMiddleware, SecurityHeadersMiddleware,
                                      SlidingWindowRateLimiter, parse_cors_origins)
from importtrail.github import GitHubError, SnapshotStore
from importtrail.impact import UnscannedFileError, analyze_impact
from importtrail.ml.dashboard import (MLBusyError, MLLimitError, index_codebase_once,
                                      lexical_dashboard_index, lexical_dashboard_search)
from importtrail.rag.hosted_chat import (ChatQuotaError, HostedChatGuard, chat_limits,
                                         client_ip_key, public_chat_config,
                                         validate_hosted_chat_choice)
from importtrail.rag import postgres as _postgres
from importtrail.rag import wiki
from importtrail.rag.llm import ollama_available
from importtrail.rag.qa import ConsentMismatchError, ConversationTurn
from importtrail.rag.service import (answer_codebase, answer_codebase_lexical,
                                      chat_provider, embedding_model,
                                      index_status, lexical_index_status,
                                      preview_codebase_lexical,
                                      provider_details, provider_status,
                                      search_codebase)
from importtrail.scanner import scan_repository

try:
    _VERSION = package_version("importtrail")
except PackageNotFoundError:
    _VERSION = "0+unknown"

_DEFAULT_HOSTED_MAX_FILES = 1000
_DEFAULT_HOSTED_MAX_BYTES = 32_000_000

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    try:
        yield
    finally:
        _postgres.close_pool()


app = FastAPI(title="ImportTrail", version=_VERSION, lifespan=_lifespan)
_rate_limiter = SlidingWindowRateLimiter()
_chat_guard = HostedChatGuard(persist=True)


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, error: RequestValidationError) -> Response:
    """Answer 422 even when the rejected input holds NaN or infinity, which JSON cannot echo."""
    try:
        return await request_validation_exception_handler(request, error)
    except ValueError:
        details = [{key: item[key] for key in ("type", "loc", "msg")} for item in error.errors()]
        return await request_validation_exception_handler(request, RequestValidationError(details))


app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(RequestLimitMiddleware, limiter=_rate_limiter)
_cors_origins = parse_cors_origins()
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
        expose_headers=["Retry-After"],
    )
_snapshots = SnapshotStore()


def _hosted() -> bool:
    return os.environ.get("IMPORTTRAIL_HOSTED") == "1"


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
        return parsed if parsed > 0 else default
    except ValueError:
        return default


def _check_analysis_budget(root: Path, exclude: Iterable[str]) -> None:
    """Enforce optional or hosted-mode file and byte budgets before analysis."""
    max_files = _int_env("IMPORTTRAIL_MAX_FILES", _DEFAULT_HOSTED_MAX_FILES if _hosted() else 0)
    max_bytes = _int_env("IMPORTTRAIL_MAX_BYTES", _DEFAULT_HOSTED_MAX_BYTES if _hosted() else 0)
    if not max_files and not max_bytes:
        return
    paths = scan_repository(root, exclude)
    if max_files and len(paths) > max_files:
        raise MLLimitError(f"Repository exceeds the {max_files} source file limit")
    if max_bytes:
        total = 0
        for relative in paths:
            total += (root / relative).stat().st_size
            if total > max_bytes:
                raise MLLimitError(f"Repository exceeds the {max_bytes} byte analysis limit")


def _session(request: Request) -> str:
    value = request.cookies.get("it_session", "")
    return value if len(value) == 64 and all(c in "0123456789abcdef" for c in value) else ""


@app.get("/api/health")
async def health() -> dict[str, object]:
    """Report service liveness without exposing secrets or host paths."""
    return {
        "status": "ok",
        "version": _VERSION,
        "hosted": _hosted(),
        "storage": "postgres" if _postgres.is_postgres_configured() else "sqlite",
    }


@app.post("/api/github/import")
async def github_import(payload: GitHubImportRequest, request: Request,
                        response: Response) -> dict[str, object]:
    """Import a public commit as a bounded, session-owned snapshot."""
    session = _session(request) or secrets.token_hex(32)
    try:
        snapshot = await run_in_threadpool(_snapshots.import_repository,
                                           payload.url, payload.ref, session, payload.refresh)
    except GitHubError as error:
        raise HTTPException(status_code=error.status, detail=str(error), headers=error.headers) from error
    response.set_cookie("it_session", session, httponly=True, samesite="strict",
                        secure=_hosted(), max_age=7 * 24 * 3600)
    return snapshot.to_dict()


@app.post("/api/github/refresh")
async def github_refresh(payload: GitHubRefreshRequest, request: Request) -> dict[str, object]:
    """Resolve the original ref again without trusting a client cache path."""
    try:
        snapshot = _snapshots.find(payload.repository_id, _session(request))
        return (await run_in_threadpool(
            _snapshots.import_repository,
            f"https://github.com/{snapshot.owner}/{snapshot.repo}",
            snapshot.requested_ref, _session(request), True)).to_dict()
    except GitHubError as error:
        raise HTTPException(status_code=error.status, detail=str(error), headers=error.headers) from error


@app.get("/api/github/repositories/{repository_id}")
async def github_repository(repository_id: str, request: Request) -> dict[str, object]:
    """Return commit provenance to the session that imported it."""
    try:
        return _snapshots.find(repository_id, _session(request)).to_dict()
    except GitHubError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error


def _validate_root(value: str, request: Request) -> Path:
    """Resolve an absolute path and reject missing or inaccessible roots."""
    if value.startswith("gh:"):
        try:
            return _snapshots.find(value, _session(request)).root
        except GitHubError as error:
            raise HTTPException(status_code=error.status, detail=str(error)) from error
    if _hosted():
        raise HTTPException(status_code=403, detail="Local repository paths are disabled in hosted mode")
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise HTTPException(status_code=422, detail="Repository path must be absolute")
    if os.name == "nt" and (path.drive.startswith("\\\\") or value.startswith("\\\\?\\")):
        raise HTTPException(status_code=422, detail="Repository path must be on a local drive")
    try:
        resolved = path.resolve(strict=True)
        if not resolved.is_dir():
            raise HTTPException(status_code=422, detail="Repository path must be a directory")
    except (OSError, RuntimeError, ValueError) as error:
        raise HTTPException(status_code=422, detail=f"Invalid repository path: {error}") from error
    return resolved


@contextmanager
def _hold_root(value: str, request: Request) -> Iterator[Path]:
    """Validate a root and protect GitHub snapshots from eviction while in use."""
    if value.startswith("gh:"):
        try:
            with _snapshots.hold_snapshot(value, _session(request)) as snapshot:
                yield snapshot.root
        except GitHubError as error:
            raise HTTPException(status_code=error.status, detail=str(error)) from error
    else:
        yield _validate_root(value, request)


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze(request: AnalyzeRequest, http_request: Request) -> AnalyzeResponse:
    """Analyze a local repository and return actual core graph data."""
    try:
        def _run() -> AnalyzeResponse:
            with _hold_root(request.path, http_request) as root:
                _check_analysis_budget(root, request.exclude)
                result = analyze_repository(root, request.exclude)
                payload = result.to_dict()
                payload.update(graph_payload(result))
                if request.path.startswith("gh:"):
                    payload["root"] = request.path
                    try:
                        snap = _snapshots.find(request.path, _session(http_request))
                    except GitHubError:
                        snap = None
                    if snap is not None and snap.skipped_files:
                        existing = list(payload.get("skipped_files", []))
                        for item in snap.skipped_files:
                            existing.append({
                                "path": str(item.get("path", "")),
                                "reason": str(item.get("reason", "exceeds_file_size_limit")),
                                "size_bytes": item.get("size_bytes"),
                            })
                            payload["diagnostics"].append({
                                "source": str(item.get("path", "")),
                                "line": 1,
                                "code": "skipped_file",
                                "message": f"Skipped oversized source file during GitHub import ({item.get('size_bytes', 'unknown')} bytes).",
                                "specifier": None,
                                "candidates": [],
                                "severity": "warning",
                                "suggestion": "Exclude generated/vendored files or inspect this file locally.",
                            })
                        payload["skipped_files"] = existing
                        payload["partial"] = True
                else:
                    payload["root"] = str(root)
                return AnalyzeResponse.model_validate(payload)
        return await run_in_threadpool(_run)
    except MLLimitError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=422, detail=f"Unable to analyze repository: {error}") from error


@app.post("/api/impact", response_model=ImpactResponse)
async def impact(request: ImpactRequest, http_request: Request) -> ImpactResponse:
    """Return potential static dependents of a scanned source file."""
    try:
        def _run() -> ImpactResponse:
            with _hold_root(request.path, http_request) as root:
                _check_analysis_budget(root, request.exclude)
                result = analyze_impact(root, request.file, request.exclude)
                payload = result.to_dict()
                if request.path.startswith("gh:"):
                    payload["root"] = request.path
                return ImpactResponse.model_validate(payload)
        return await run_in_threadpool(_run)
    except MLLimitError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except UnscannedFileError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=422, detail=f"Unable to analyze impact: {error}") from error


def _rag_error(error: Exception) -> HTTPException:
    if isinstance(error, MLLimitError):
        return HTTPException(status_code=413, detail=str(error))
    if isinstance(error, PermissionError):
        return HTTPException(status_code=403, detail=str(error))
    if isinstance(error, RuntimeError):
        lower = str(error).lower()
        if "model" in lower or "ml extra" in lower or "hosted server" in lower:
            if _hosted():
                return HTTPException(
                    status_code=409,
                    detail=("Semantic embedding search is not enabled on this hosted server. "
                            "Keyword search (FTS5 · BM25) and syntax anomalies are available."),
                )
            return HTTPException(status_code=409, detail=str(error))
    return HTTPException(status_code=422, detail=str(error))


@app.get("/api/rag/providers")
async def rag_providers() -> dict[str, bool]:
    """Show provider availability and key presence without exposing credentials."""
    return await run_in_threadpool(provider_status, hosted=_hosted())


@app.get("/api/rag/providers/status")
async def rag_provider_details() -> dict[str, dict[str, object]]:
    """Distinguish verified loopback Ollama availability from configured remote keys."""
    return await run_in_threadpool(provider_details, hosted=_hosted())


@app.post("/api/lexical/status")
async def lexical_status(request: LexicalRepositoryRequest, http_request: Request) -> dict[str, object]:
    """Check whether a repository has a usable FTS5/BM25 lexical index."""
    try:
        def _run() -> dict[str, object]:
            with _hold_root(request.path, http_request) as root:
                return lexical_index_status(root)
        return await run_in_threadpool(_run)
    except (OSError, ValueError, RuntimeError) as error:
        raise _rag_error(error) from error


@app.post("/api/lexical/index")
async def lexical_index(request: LexicalRepositoryRequest, http_request: Request) -> dict[str, object]:
    """Incrementally build a lexical FTS5 index without any ML model or API key."""
    try:
        def _run() -> dict[str, object]:
            with _hold_root(request.path, http_request) as root:
                return lexical_dashboard_index(root)
        return await run_in_threadpool(_run)
    except MLBusyError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except MLLimitError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except (OSError, ValueError, RuntimeError) as error:
        raise _rag_error(error) from error


@app.post("/api/lexical/search")
async def lexical_search(request: LexicalSearchRequest, http_request: Request) -> dict[str, object]:
    """Search the separate lexical FTS5/BM25 index without embeddings or AI."""
    try:
        def _run() -> dict[str, object]:
            with _hold_root(request.path, http_request) as root:
                return lexical_dashboard_search(root, request.query, limit=request.limit)
        return await run_in_threadpool(_run)
    except MLLimitError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except ValueError as error:
        if "index" in str(error).lower():
            raise HTTPException(status_code=409, detail=str(error)) from error
        raise HTTPException(status_code=422, detail=str(error)) from error
    except (OSError, RuntimeError) as error:
        raise _rag_error(error) from error


@app.get("/api/lexical/chat/config")
async def lexical_chat_config() -> dict[str, object]:
    """Return secret-free provider/model allowlists and chat limits."""
    def _run() -> dict[str, object]:
        hosted = _hosted()
        ollama_ready = False if hosted else ollama_available()
        return public_chat_config(hosted=hosted, ollama_ready=ollama_ready)
    return await run_in_threadpool(_run)


@app.post("/api/lexical/chat/preview")
async def lexical_chat_preview(
    request: LexicalChatPreviewRequest, http_request: Request
) -> dict[str, object]:
    """Preview exact redacted GraphRAG/lexical evidence before remote consent (zero LLM calls/quota)."""
    try:
        def _run() -> dict[str, object]:
            hosted = _hosted()
            limits = chat_limits(hosted=hosted)
            if len(request.question) > limits.max_question_chars:
                raise HTTPException(
                    status_code=422,
                    detail=f"Question must be at most {limits.max_question_chars} characters.",
                )
            if len(request.history) > limits.max_history_turns:
                raise HTTPException(
                    status_code=422,
                    detail=f"Conversation history supports at most {limits.max_history_turns} turns.",
                )
            with _hold_root(request.path, http_request) as root:
                status = lexical_index_status(root)
                if not status["indexed"]:
                    raise HTTPException(
                        status_code=409,
                        detail="Keyword index missing or empty; index this repository first.",
                    )
                history = tuple(ConversationTurn(turn.role, turn.content)
                                for turn in request.history)
                repo_scope = request.path if request.path.startswith("gh:") else str(root)
                if wiki.wiki_enabled() and request.path.startswith("gh:"):
                    # Refreshes the visibility check that shared wiki summaries depend on.
                    wiki.verify_public(_snapshots.client, wiki.repository_key(root, ""))
                preview = preview_codebase_lexical(
                    root,
                    request.question,
                    retrieval="lexical_graph" if request.graph else "lexical",
                    direction=request.direction,
                    hint_chunk_ids=tuple(request.hint_chunk_ids),
                    history=history,
                    provider=request.provider,
                    model=request.model,
                    limit=request.limit,
                    max_context_chars=limits.max_context_chars,
                    repo_scope=repo_scope,
                    semantic=request.semantic.to_candidates() if request.semantic else None,
                )
                return preview.to_dict()
        return await run_in_threadpool(_run)
    except HTTPException:
        raise
    except (OSError, ValueError, RuntimeError) as error:
        raise _rag_error(error) from error


@app.post("/api/lexical/chat")
async def lexical_chat(request: LexicalChatRequest, http_request: Request) -> dict[str, object]:
    """Ask an evidence-grounded question over the SQLite GraphRAG or flat lexical index."""
    try:
        def _run() -> dict[str, object]:
            hosted = _hosted()
            limits = chat_limits(hosted=hosted)
            if len(request.question) > limits.max_question_chars:
                raise HTTPException(
                    status_code=422,
                    detail=f"Question must be at most {limits.max_question_chars} characters.",
                )
            if len(request.history) > limits.max_history_turns:
                raise HTTPException(
                    status_code=422,
                    detail=f"Conversation history supports at most {limits.max_history_turns} turns.",
                )
            with _hold_root(request.path, http_request) as root:
                if hosted:
                    validate_hosted_chat_choice(request.provider, request.model)
                status = lexical_index_status(root)
                if not status["indexed"]:
                    raise HTTPException(
                        status_code=409,
                        detail="Keyword index missing or empty; index this repository first.",
                    )
                llm = chat_provider(
                    request.provider,
                    request.model,
                    timeout=limits.timeout_seconds,
                    max_output_tokens=limits.max_output_tokens,
                )
                if llm.is_remote and not request.consent_remote_source:
                    raise HTTPException(
                        status_code=403,
                        detail="Explicit source-sharing consent is required.",
                    )
                session_key = _session(http_request)[:16]
                ip_key = client_ip_key(
                    http_request.client.host if http_request.client else None,
                    http_request.headers.get("x-forwarded-for"),
                )
                history = tuple(ConversationTurn(turn.role, turn.content)
                                for turn in request.history)
                repo_scope = request.path if request.path.startswith("gh:") else str(root)

                with _chat_guard.concurrency_slot(limits.max_concurrent):
                    def _consume_quota() -> None:
                        if hosted:
                            _chat_guard.check_and_consume(
                                session_key=session_key, ip_key=ip_key, limits=limits
                            )

                    report = answer_codebase_lexical(
                        root,
                        request.question,
                        llm,
                        retrieval="lexical_graph" if request.graph else "lexical",
                        direction=request.direction,
                        hint_chunk_ids=tuple(request.hint_chunk_ids),
                        history=history,
                        consent_remote_source=request.consent_remote_source,
                        limit=request.limit,
                        max_context_chars=limits.max_context_chars,
                        max_output_chars=limits.max_output_chars,
                        before_generate=_consume_quota,
                        repo_scope=repo_scope,
                        semantic=request.semantic.to_candidates() if request.semantic else None,
                        expected_snapshot_id=request.expected_snapshot_id,
                        expected_evidence_digest=request.expected_evidence_digest,
                        expected_consent_digest=request.expected_consent_digest,
                        require_preview_consent=bool(hosted and llm.is_remote),
                    )
                    return report.to_dict()
        return await run_in_threadpool(_run)
    except ConsentMismatchError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ChatQuotaError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    except HTTPException:
        raise
    except (OSError, ValueError, RuntimeError, PermissionError) as error:
        raise _rag_error(error) from error


@app.post("/api/lexical/chat/stream")
async def lexical_chat_stream(request: LexicalChatRequest, http_request: Request) -> StreamingResponse:
    """Stream metadata-only progress via SSE and emit one atomically validated AnswerReport.

    Never streams unvalidated answer prose or fake citations. Existing POST /api/lexical/chat
    remains unchanged for backward compatibility.
    """
    hosted = _hosted()
    limits = chat_limits(hosted=hosted)
    if len(request.question) > limits.max_question_chars:
        raise HTTPException(
            status_code=422,
            detail=f"Question must be at most {limits.max_question_chars} characters.",
        )
    if len(request.history) > limits.max_history_turns:
        raise HTTPException(
            status_code=422,
            detail=f"Conversation history supports at most {limits.max_history_turns} turns.",
        )
    try:
        # Synchronously validate session ownership, allowlist, index readiness, and consent flag
        # so auth/consent/missing-index failures return real HTTP 403/404/409 codes before SSE opens.
        with _hold_root(request.path, http_request) as root:
            if hosted:
                validate_hosted_chat_choice(request.provider, request.model)
            status = lexical_index_status(root)
            if not status["indexed"]:
                raise HTTPException(
                    status_code=409,
                    detail="Keyword index missing or empty; index this repository first.",
                )
            llm = chat_provider(
                request.provider,
                request.model,
                timeout=limits.timeout_seconds,
                max_output_tokens=limits.max_output_tokens,
            )
            if llm.is_remote and not request.consent_remote_source:
                raise HTTPException(
                    status_code=403,
                    detail="Explicit source-sharing consent is required.",
                )
    except HTTPException:
        raise
    except (OSError, ValueError, RuntimeError, PermissionError) as error:
        raise _rag_error(error) from error

    session_key = _session(http_request)[:16]
    ip_key = client_ip_key(
        http_request.client.host if http_request.client else None,
        http_request.headers.get("x-forwarded-for"),
    )
    history = tuple(ConversationTurn(turn.role, turn.content) for turn in request.history)
    repo_scope = request.path if request.path.startswith("gh:") else str(root)
    started = time.monotonic()
    events: queue.Queue[tuple[str, dict[str, object]] | None] = queue.Queue(maxsize=64)
    cancel_event = threading.Event()
    last_progress_at = [0.0]

    def _enqueue(event_name: str, payload: dict[str, object]) -> None:
        if cancel_event.is_set():
            return
        try:
            events.put_nowait((event_name, payload))
        except queue.Full:
            # Drop only intermediate progress frames so terminal complete/error never blocks.
            if event_name == "progress":
                return
            try:
                events.get_nowait()
            except queue.Empty:
                pass
            try:
                events.put_nowait((event_name, payload))
            except queue.Full:
                pass

    def _on_stage(stage: str, meta: dict[str, object]) -> None:
        _enqueue("stage", {
            "stage": stage,
            "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
            **meta,
        })

    def _on_progress(chars_received: int) -> None:
        now = time.monotonic()
        if last_progress_at[0] > 0 and (now - last_progress_at[0]) < 0.2:
            return
        last_progress_at[0] = now
        _enqueue("progress", {
            "chars_received": int(chars_received),
            "elapsed_ms": round((now - started) * 1000, 1),
        })

    def _worker() -> None:
        try:
            with _hold_root(request.path, http_request) as live_root:
                with _chat_guard.concurrency_slot(limits.max_concurrent):
                    def _consume_quota() -> None:
                        if hosted:
                            _chat_guard.check_and_consume(
                                session_key=session_key, ip_key=ip_key, limits=limits
                            )

                    report = answer_codebase_lexical(
                        live_root,
                        request.question,
                        llm,
                        retrieval="lexical_graph" if request.graph else "lexical",
                        direction=request.direction,
                        hint_chunk_ids=tuple(request.hint_chunk_ids),
                        history=history,
                        consent_remote_source=request.consent_remote_source,
                        limit=request.limit,
                        max_context_chars=limits.max_context_chars,
                        max_output_chars=limits.max_output_chars,
                        before_generate=_consume_quota,
                        repo_scope=repo_scope,
                        semantic=request.semantic.to_candidates() if request.semantic else None,
                        expected_snapshot_id=request.expected_snapshot_id,
                        expected_evidence_digest=request.expected_evidence_digest,
                        expected_consent_digest=request.expected_consent_digest,
                        require_preview_consent=bool(hosted and llm.is_remote),
                        on_stage=_on_stage,
                        on_progress=_on_progress,
                        is_cancelled=cancel_event.is_set,
                        use_streaming=True,
                    )
                    if not cancel_event.is_set():
                        _enqueue("complete", report.to_dict())
        except ConsentMismatchError as error:
            _enqueue("error", {"status": 409, "error_code": "consent_mismatch", "message": str(error)})
        except ChatQuotaError as error:
            _enqueue("error", {"status": error.status_code, "error_code": "quota_exceeded", "message": str(error)})
        except HTTPException as error:
            _enqueue("error", {"status": error.status_code, "error_code": "request_error", "message": str(error.detail)})
        except (OSError, ValueError, RuntimeError, PermissionError) as error:
            _enqueue("error", {"status": 500, "error_code": "provider_error", "message": str(error)})
        finally:
            try:
                events.put_nowait(None)
            except queue.Full:
                pass

    thread = threading.Thread(target=_worker, name="it-chat-stream", daemon=True)
    thread.start()

    async def _sse_generator():
        try:
            while True:
                if await http_request.is_disconnected():
                    cancel_event.set()
                    return
                try:
                    item = events.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.05)
                    continue
                if item is None:
                    return
                event_name, payload = item
                yield f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        finally:
            cancel_event.set()

    return StreamingResponse(
        _sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.post("/api/rag/status")
async def rag_status(request: RAGRepositoryRequest, http_request: Request) -> dict[str, object]:
    """Check whether a repository has a compatible, usable index."""
    try:
        def _run() -> dict[str, object]:
            with _hold_root(request.path, http_request) as root:
                return index_status(root, embedding_model(request.embedding_model,
                                                          request.embedding_revision),
                                    hosted=_hosted())
        return await run_in_threadpool(_run)
    except (OSError, ValueError, RuntimeError) as error:
        raise _rag_error(error) from error


@app.post("/api/rag/index")
async def rag_index(request: RAGRepositoryRequest, http_request: Request) -> dict[str, object]:
    """Index current repository files without downloading a model."""
    try:
        def _run() -> dict[str, object]:
            with _hold_root(request.path, http_request) as root:
                report = index_codebase_once(
                    root,
                    embedding_model(request.embedding_model, request.embedding_revision),
                    bounded=True,
                )
                return report.to_dict()
        return await run_in_threadpool(_run)
    except MLBusyError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except (OSError, ValueError, RuntimeError) as error:
        raise _rag_error(error) from error


@app.post("/api/rag/search")
async def rag_search(request: RAGSearchRequest, http_request: Request) -> dict[str, object]:
    """Search actual stored chunks with optional dependency context."""
    try:
        def _run() -> dict[str, object]:
            with _hold_root(request.path, http_request) as root:
                provider = embedding_model(request.embedding_model, request.embedding_revision)
                status = index_status(root, provider, hosted=_hosted())
                if not status["indexed"]:
                    raise HTTPException(status_code=409,
                                        detail="Index missing or empty; index this repository first")
                report = search_codebase(root, request.query, provider,
                                         graph=request.graph, limit=request.limit)
                return report.to_dict()
        return await run_in_threadpool(_run)
    except HTTPException:
        raise
    except (OSError, ValueError, RuntimeError) as error:
        raise _rag_error(error) from error


@app.post("/api/rag/chat")
async def rag_chat(request: RAGChatRequest, http_request: Request) -> dict[str, object]:
    """Ask over retrieved evidence; remote source sharing is opt-in."""
    try:
        def _run() -> dict[str, object]:
            hosted = _hosted()
            limits = chat_limits(hosted=hosted)
            if len(request.question) > limits.max_question_chars:
                raise HTTPException(
                    status_code=422,
                    detail=f"Question must be at most {limits.max_question_chars} characters.",
                )
            if len(request.history) > limits.max_history_turns:
                raise HTTPException(
                    status_code=422,
                    detail=f"Conversation history supports at most {limits.max_history_turns} turns.",
                )
            with _hold_root(request.path, http_request) as root:
                if hosted:
                    validate_hosted_chat_choice(request.provider, request.model)
                provider = embedding_model(request.embedding_model, request.embedding_revision)
                status = index_status(root, provider, hosted=hosted)
                if not status["indexed"]:
                    raise HTTPException(status_code=409,
                                        detail="Index missing or empty; index this repository first")
                llm = chat_provider(
                    request.provider,
                    request.model,
                    timeout=limits.timeout_seconds,
                    max_output_tokens=limits.max_output_tokens,
                )
                if llm.is_remote and not request.consent_remote_source:
                    raise HTTPException(status_code=403,
                                        detail="Explicit source-sharing consent is required")
                session_key = _session(http_request)[:16]
                ip_key = client_ip_key(
                    http_request.client.host if http_request.client else None,
                    http_request.headers.get("x-forwarded-for"),
                )
                history = tuple(ConversationTurn(turn.role, turn.content)
                                for turn in request.history)
                with _chat_guard.concurrency_slot(limits.max_concurrent):
                    def _consume_quota() -> None:
                        if hosted:
                            _chat_guard.check_and_consume(
                                session_key=session_key, ip_key=ip_key, limits=limits
                            )

                    report = answer_codebase(root, request.question, provider, llm,
                                             history=history,
                                             consent_remote_source=request.consent_remote_source,
                                             retrieval="graph" if request.graph else "hybrid",
                                             limit=request.limit,
                                             max_context_chars=limits.max_context_chars,
                                             max_output_chars=limits.max_output_chars,
                                             before_generate=_consume_quota)
                    return report.to_dict()
        return await run_in_threadpool(_run)
    except ChatQuotaError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    except HTTPException:
        raise
    except (OSError, ValueError, RuntimeError, PermissionError) as error:
        raise _rag_error(error) from error


class _StudioFiles(StaticFiles):
    """Revalidate Studio's entry page while leaving hashed assets cacheable."""

    def file_response(
        self,
        full_path: str | os.PathLike[str],
        stat_result: os.stat_result,
        scope: Scope,
        status_code: int = 200,
    ) -> Response:
        response = super().file_response(full_path, stat_result, scope, status_code)
        # Both / and /index.html refer to the same file, including on a 304.
        if Path(full_path).name == "index.html":
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response


def _resolve_static_dir() -> Path | None:
    """Resolve explicit IMPORTTRAIL_STATIC_DIR or fall back to bundled Studio assets."""
    configured = os.environ.get("IMPORTTRAIL_STATIC_DIR", "").strip()
    if configured:
        candidate = Path(configured)
        return candidate if candidate.is_dir() else None
    bundled = Path(__file__).resolve().parent / "static"
    if bundled.is_dir() and (bundled / "index.html").is_file():
        return bundled
    return None


app.include_router(create_ml_router(_validate_root, hold_root=_hold_root, is_hosted=_hosted))
app.include_router(create_wiki_router(_hold_root, lambda: _snapshots.client))

_static_dir = _resolve_static_dir()
if _static_dir is not None:
    app.mount("/", _StudioFiles(directory=str(_static_dir), html=True), name="static")
