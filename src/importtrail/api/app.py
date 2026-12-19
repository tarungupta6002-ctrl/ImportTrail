"""FastAPI application backed by the shared ImportTrail analyzer."""

from collections.abc import Iterator
from contextlib import contextmanager
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from importtrail.analysis import analyze_repository
from importtrail.api.graph_view import graph_payload
from importtrail.api.ml import create_ml_router
from importtrail.api.schemas import (AnalyzeRequest, AnalyzeResponse, GitHubImportRequest,
                                     GitHubRefreshRequest, ImpactRequest,
                                     ImpactResponse, RAGChatRequest, RAGRepositoryRequest,
                                     RAGSearchRequest)
from importtrail.impact import UnscannedFileError, analyze_impact
from importtrail.github import GitHubError, SnapshotStore
from importtrail.ml.dashboard import MLBusyError, index_codebase_once
import secrets
from importtrail.rag.qa import ConversationTurn
from importtrail.rag.service import (answer_codebase, chat_provider, embedding_model,
                                      index_status, provider_status,
                                      search_codebase)

app = FastAPI(title="ImportTrail", version="0.4.0")
_snapshots = SnapshotStore()


def _hosted() -> bool:
    return os.environ.get("IMPORTTRAIL_HOSTED") == "1"


def _session(request: Request) -> str:
    value = request.cookies.get("it_session", "")
    return value if len(value) == 64 and all(c in "0123456789abcdef" for c in value) else ""


@app.post("/api/github/import")
async def github_import(payload: GitHubImportRequest, request: Request,
                        response: Response) -> dict[str, object]:
    """Import a public commit as a bounded, session-owned snapshot."""
    session = _session(request) or secrets.token_hex(32)
    try:
        snapshot = await run_in_threadpool(_snapshots.import_repository,
                                           payload.url, payload.ref, session, payload.refresh)
    except GitHubError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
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
        raise HTTPException(status_code=error.status, detail=str(error)) from error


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
                result = analyze_repository(root, request.exclude)
                payload = result.to_dict()
                payload.update(graph_payload(result))
                payload["root"] = request.path if request.path.startswith("gh:") else str(root)
                return AnalyzeResponse.model_validate(payload)
        return await run_in_threadpool(_run)
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=422, detail=f"Unable to analyze repository: {error}") from error


@app.post("/api/impact", response_model=ImpactResponse)
async def impact(request: ImpactRequest, http_request: Request) -> ImpactResponse:
    """Return potential static dependents of a scanned source file."""
    try:
        def _run() -> ImpactResponse:
            with _hold_root(request.path, http_request) as root:
                result = analyze_impact(root, request.file, request.exclude)
                payload = result.to_dict()
                if request.path.startswith("gh:"):
                    payload["root"] = request.path
                return ImpactResponse.model_validate(payload)
        return await run_in_threadpool(_run)
    except UnscannedFileError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=422, detail=f"Unable to analyze impact: {error}") from error


def _rag_error(error: Exception) -> HTTPException:
    if isinstance(error, PermissionError):
        return HTTPException(status_code=403, detail=str(error))
    return HTTPException(status_code=422, detail=str(error))


@app.get("/api/rag/providers")
async def rag_providers() -> dict[str, bool]:
    """Show configuration presence only, never credentials."""
    return provider_status()


@app.post("/api/rag/status")
async def rag_status(request: RAGRepositoryRequest, http_request: Request) -> dict[str, object]:
    """Check whether a repository has a compatible local index."""
    root = _validate_root(request.path, http_request)
    try:
        return await run_in_threadpool(index_status, root,
                                       embedding_model(request.embedding_model,
                                                       request.embedding_revision))
    except (OSError, ValueError, RuntimeError) as error:
        raise _rag_error(error) from error


@app.post("/api/rag/index")
async def rag_index(request: RAGRepositoryRequest, http_request: Request) -> dict[str, object]:
    """Index current repository files without downloading a model."""
    root = _validate_root(request.path, http_request)
    try:
        report = await run_in_threadpool(index_codebase_once, root,
                                         embedding_model(request.embedding_model,
                                                         request.embedding_revision))
        return report.to_dict()
    except MLBusyError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except (OSError, ValueError, RuntimeError) as error:
        raise _rag_error(error) from error


@app.post("/api/rag/search")
async def rag_search(request: RAGSearchRequest, http_request: Request) -> dict[str, object]:
    """Search actual stored chunks with optional dependency context."""
    root = _validate_root(request.path, http_request)
    try:
        provider = embedding_model(request.embedding_model, request.embedding_revision)
        status = await run_in_threadpool(index_status, root, provider)
        if not status["indexed"]:
            raise HTTPException(status_code=409, detail="Index missing; index this repository first")
        report = await run_in_threadpool(search_codebase, root, request.query, provider,
                                         graph=request.graph, limit=request.limit)
        return report.to_dict()
    except HTTPException:
        raise
    except (OSError, ValueError, RuntimeError) as error:
        raise _rag_error(error) from error


@app.post("/api/rag/chat")
async def rag_chat(request: RAGChatRequest, http_request: Request) -> dict[str, object]:
    """Ask over retrieved evidence; remote source sharing is opt-in."""
    root = _validate_root(request.path, http_request)
    try:
        provider = embedding_model(request.embedding_model, request.embedding_revision)
        status = await run_in_threadpool(index_status, root, provider)
        if not status["indexed"]:
            raise HTTPException(status_code=409, detail="Index missing; index this repository first")
        llm = chat_provider(request.provider, request.model)
        if llm.is_remote and not request.consent_remote_source:
            raise HTTPException(status_code=403, detail="Explicit source-sharing consent is required")
        history = tuple(ConversationTurn(turn.role, turn.content) for turn in request.history)
        report = await run_in_threadpool(answer_codebase, root, request.question,
                                         provider, llm, history=history,
                                         consent_remote_source=request.consent_remote_source,
                                         retrieval="graph" if request.graph else "hybrid",
                                         limit=request.limit)
        return report.to_dict()
    except HTTPException:
        raise
    except (OSError, ValueError, RuntimeError, PermissionError) as error:
        raise _rag_error(error) from error


app.include_router(create_ml_router(_validate_root))
