"""FastAPI application backed by the shared ImportTrail analyzer."""

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from starlette.concurrency import run_in_threadpool

from importtrail.analysis import analyze_repository
from importtrail.api.graph_view import graph_payload
from importtrail.api.schemas import (AnalyzeRequest, AnalyzeResponse, ImpactRequest,
                                     ImpactResponse, RAGChatRequest, RAGRepositoryRequest,
                                     RAGSearchRequest)
from importtrail.impact import UnscannedFileError, analyze_impact
from importtrail.rag.qa import ConversationTurn
from importtrail.rag.service import (answer_codebase, chat_provider, embedding_model,
                                      index_codebase, index_status, provider_status,
                                      search_codebase)

app = FastAPI(title="ImportTrail", version="0.4.0")


def _validate_root(value: str) -> Path:
    """Resolve an absolute path and reject missing or inaccessible roots."""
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


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    """Analyze a local repository and return actual core graph data."""
    root = _validate_root(request.path)
    try:
        result = await run_in_threadpool(analyze_repository, root, request.exclude)
        payload = result.to_dict()
        payload.update(graph_payload(result))
        payload["root"] = str(root)
        return AnalyzeResponse.model_validate(payload)
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=422, detail=f"Unable to analyze repository: {error}") from error


@app.post("/api/impact", response_model=ImpactResponse)
async def impact(request: ImpactRequest) -> ImpactResponse:
    """Return potential static dependents of a scanned source file."""
    root = _validate_root(request.path)
    try:
        result = await run_in_threadpool(analyze_impact, root, request.file, request.exclude)
        return ImpactResponse.model_validate(result.to_dict())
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
async def rag_status(request: RAGRepositoryRequest) -> dict[str, object]:
    """Check whether a repository has a compatible local index."""
    root = _validate_root(request.path)
    try:
        return await run_in_threadpool(index_status, root,
                                       embedding_model(request.embedding_model,
                                                       request.embedding_revision))
    except (OSError, ValueError, RuntimeError) as error:
        raise _rag_error(error) from error


@app.post("/api/rag/index")
async def rag_index(request: RAGRepositoryRequest) -> dict[str, object]:
    """Index current repository files without downloading a model."""
    root = _validate_root(request.path)
    try:
        report = await run_in_threadpool(index_codebase, root,
                                         embedding_model(request.embedding_model,
                                                         request.embedding_revision))
        return report.to_dict()
    except (OSError, ValueError, RuntimeError) as error:
        raise _rag_error(error) from error


@app.post("/api/rag/search")
async def rag_search(request: RAGSearchRequest) -> dict[str, object]:
    """Search actual stored chunks with optional dependency context."""
    root = _validate_root(request.path)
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
async def rag_chat(request: RAGChatRequest) -> dict[str, object]:
    """Ask over retrieved evidence; remote source sharing is opt-in."""
    root = _validate_root(request.path)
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
