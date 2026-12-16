"""FastAPI application backed by the shared ImportTrail analyzer."""

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from starlette.concurrency import run_in_threadpool

from importtrail.analysis import analyze_repository
from importtrail.api.graph_view import graph_payload
from importtrail.api.schemas import AnalyzeRequest, AnalyzeResponse, ImpactRequest, ImpactResponse
from importtrail.impact import UnscannedFileError, analyze_impact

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
