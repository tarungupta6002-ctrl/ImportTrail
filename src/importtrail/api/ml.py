"""Bounded ML dashboard routes that reuse the repository-scoped core index."""

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from importtrail.ml.dashboard import (MLBusyError, MLLimitError, dashboard_anomalies,
                                      dashboard_clusters, dashboard_index,
                                      dashboard_search, dashboard_similar,
                                      dashboard_status, lexical_dashboard_chunks,
                                      lexical_dashboard_clusters,
                                      lexical_dashboard_similar)
from importtrail.rag.service import embedding_model


class MLRepositoryRequest(BaseModel):
    """One validated local path or session-owned GitHub snapshot."""

    path: str = Field(min_length=1)
    model: str | None = None
    revision: str | None = None


class MLSearchRequest(MLRepositoryRequest):
    query: str = Field(min_length=1, max_length=4096)
    limit: int = Field(default=10, ge=1, le=30)


class MLSimilarRequest(MLRepositoryRequest):
    threshold: float = Field(default=0.8, ge=-1, le=1)
    limit: int = Field(default=30, ge=1, le=50)


class MLClusterRequest(MLRepositoryRequest):
    count: int = Field(default=3, ge=2, le=20)


class LexicalSimilarRequest(BaseModel):
    path: str = Field(min_length=1)
    threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    limit: int = Field(default=30, ge=1, le=50)


class LexicalClusterRequest(BaseModel):
    path: str = Field(min_length=1)
    count: int = Field(default=3, ge=2, le=20)


class LexicalChunksRequest(BaseModel):
    path: str = Field(min_length=1)
    limit: int = Field(default=2000, ge=1, le=2000)
    offset: int = Field(default=0, ge=0, le=5000)
    include_graph_summary: bool = True


def _error(error: Exception, *, hosted: bool = False) -> HTTPException:
    if isinstance(error, MLLimitError):
        return HTTPException(status_code=413, detail=str(error))
    if isinstance(error, MLBusyError):
        return HTTPException(status_code=409, detail=str(error))
    if isinstance(error, ValueError) and "index" in str(error).lower():
        return HTTPException(status_code=409, detail=str(error))
    if isinstance(error, RuntimeError):
        lower = str(error).lower()
        if "model" in lower or "ml extra" in lower or "hosted server" in lower:
            if hosted:
                return HTTPException(
                    status_code=409,
                    detail=("Semantic embedding search is not enabled on this hosted server. "
                            "Keyword search (FTS5 · BM25) and syntax anomalies are available."),
                )
            return HTTPException(status_code=409, detail=str(error))
    return HTTPException(status_code=422, detail=str(error))


def create_ml_router(
    validate_root: Callable[[str, Request], Path],
    hold_root: Callable[[str, Request], AbstractContextManager[Path]] | None = None,
    is_hosted: Callable[[], bool] | None = None,
) -> APIRouter:
    """Bind routes to the same local/GitHub path gate used by analysis and RAG."""
    router = APIRouter(prefix="/api/ml")

    def _hosted() -> bool:
        return is_hosted() if is_hosted is not None else False

    def _root_ctx(path: str, request: Request) -> AbstractContextManager[Path]:
        if hold_root is not None:
            return hold_root(path, request)
        return nullcontext(validate_root(path, request))

    @router.post("/status")
    async def status(payload: MLRepositoryRequest, request: Request) -> dict[str, object]:
        try:
            def _run() -> dict[str, object]:
                with _root_ctx(payload.path, request) as root:
                    return dashboard_status(root, embedding_model(payload.model, payload.revision),
                                            hosted=_hosted())
            return await run_in_threadpool(_run)
        except (OSError, ValueError, RuntimeError, RecursionError) as error:
            raise _error(error, hosted=_hosted()) from error

    @router.post("/index")
    async def index(payload: MLRepositoryRequest, request: Request) -> dict[str, object]:
        try:
            def _run() -> dict[str, object]:
                with _root_ctx(payload.path, request) as root:
                    return dashboard_index(root, embedding_model(payload.model, payload.revision),
                                           hosted=_hosted())
            return await run_in_threadpool(_run)
        except (OSError, ValueError, RuntimeError, RecursionError) as error:
            raise _error(error, hosted=_hosted()) from error

    @router.post("/search")
    async def search(payload: MLSearchRequest, request: Request) -> dict[str, object]:
        try:
            def _run() -> dict[str, object]:
                with _root_ctx(payload.path, request) as root:
                    return dashboard_search(root, payload.query,
                                            embedding_model(payload.model, payload.revision),
                                            payload.limit)
            return await run_in_threadpool(_run)
        except (OSError, ValueError, RuntimeError, RecursionError) as error:
            raise _error(error, hosted=_hosted()) from error

    @router.post("/similar")
    async def similar(payload: MLSimilarRequest, request: Request) -> dict[str, object]:
        try:
            def _run() -> dict[str, object]:
                with _root_ctx(payload.path, request) as root:
                    return dashboard_similar(root,
                                             embedding_model(payload.model, payload.revision),
                                             payload.threshold, payload.limit)
            return await run_in_threadpool(_run)
        except (OSError, ValueError, RuntimeError, RecursionError) as error:
            raise _error(error, hosted=_hosted()) from error

    @router.post("/clusters")
    async def clusters(payload: MLClusterRequest, request: Request) -> dict[str, object]:
        try:
            def _run() -> dict[str, object]:
                with _root_ctx(payload.path, request) as root:
                    return dashboard_clusters(root,
                                              embedding_model(payload.model, payload.revision),
                                              payload.count)
            return await run_in_threadpool(_run)
        except (OSError, ValueError, RuntimeError, RecursionError) as error:
            raise _error(error, hosted=_hosted()) from error

    @router.post("/lexical/similar")
    async def lexical_similar(payload: LexicalSimilarRequest, request: Request) -> dict[str, object]:
        try:
            def _run() -> dict[str, object]:
                with _root_ctx(payload.path, request) as root:
                    return lexical_dashboard_similar(root, payload.threshold, payload.limit)
            return await run_in_threadpool(_run)
        except (OSError, ValueError, RuntimeError, RecursionError) as error:
            raise _error(error, hosted=_hosted()) from error

    @router.post("/lexical/clusters")
    async def lexical_clusters(payload: LexicalClusterRequest, request: Request) -> dict[str, object]:
        try:
            def _run() -> dict[str, object]:
                with _root_ctx(payload.path, request) as root:
                    return lexical_dashboard_clusters(root, payload.count)
            return await run_in_threadpool(_run)
        except (OSError, ValueError, RuntimeError, RecursionError) as error:
            raise _error(error, hosted=_hosted()) from error

    @router.post("/lexical/chunks")
    async def lexical_chunks(payload: LexicalChunksRequest, request: Request) -> dict[str, object]:
        try:
            def _run() -> dict[str, object]:
                with _root_ctx(payload.path, request) as root:
                    return lexical_dashboard_chunks(
                        root,
                        payload.limit,
                        offset=payload.offset,
                        include_graph_summary=payload.include_graph_summary,
                    )
            return await run_in_threadpool(_run)
        except (OSError, ValueError, RuntimeError, RecursionError) as error:
            raise _error(error, hosted=_hosted()) from error

    @router.post("/anomalies")
    async def anomalies(payload: MLRepositoryRequest, request: Request) -> dict[str, object]:
        try:
            def _run() -> dict[str, object]:
                with _root_ctx(payload.path, request) as root:
                    return dashboard_anomalies(root)
            return await run_in_threadpool(_run)
        except (OSError, ValueError, RuntimeError, RecursionError) as error:
            raise _error(error, hosted=_hosted()) from error

    return router
