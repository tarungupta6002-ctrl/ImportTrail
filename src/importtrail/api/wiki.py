"""Wiki endpoints: free structure, previewed consent and one generated page per request."""

from collections.abc import Callable
from contextlib import AbstractContextManager
import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from importtrail.rag import wiki, wiki_v2
from importtrail.rag.config import KEY_VARIABLES, detailed_wiki_enabled, load_local_env
from importtrail.rag.hosted_chat import (client_ip_key, hosted_chat_enabled, parse_model_allowlist)
from importtrail.rag.llm import GeminiProvider, LLMProvider, LLMProviderError, UrllibTransport
from importtrail.rag.service import lexical_index_status, open_lexical_index


class WikiRequest(BaseModel):
    path: str = Field(min_length=1, max_length=4096)


class WikiGenerateRequest(WikiRequest):
    page_id: str = Field(min_length=1, max_length=64)
    consent_digest: str = Field(min_length=1, max_length=64)
    consent_remote_source: bool = False
    consent_share: bool = False


class DetailedWikiReadRequest(WikiRequest):
    refresh: bool = False


class DetailedWikiPreviewRequest(WikiRequest):
    feature_ids: list[str] | None = Field(default=None, max_length=200)
    include_subfeatures: bool = False


class DetailedWikiGenerateRequest(DetailedWikiPreviewRequest):
    section_id: str = Field(min_length=1, max_length=128)
    consent_digest: str = Field(min_length=1, max_length=64)
    consent_remote_source: bool = False
    consent_share: bool = False


class DetailedWikiBatchGenerateRequest(DetailedWikiPreviewRequest):
    section_ids: list[str] = Field(min_length=1, max_length=wiki_v2.MAX_SECTIONS_PER_BATCH)
    consent_digest: str = Field(min_length=1, max_length=64)
    consent_remote_source: bool = False
    consent_share: bool = False


def wiki_model() -> tuple[str | None, str | None]:
    """The server's Gemini model, or why generation is unavailable. Visitor keys are not accepted."""
    load_local_env()
    model = (os.environ.get("IMPORTTRAIL_WIKI_MODEL", "").strip()
             or next(iter(parse_model_allowlist().get("gemini", ())), ""))
    if not hosted_chat_enabled():
        return None, "AI features are disabled on this server."
    if not os.environ.get(KEY_VARIABLES["gemini"]) or not model:
        return None, "The server has no Gemini key and model configured."
    return model, None


def make_provider(
    model: str,
    max_output_tokens: int = wiki.MAX_OUTPUT_TOKENS,
    *,
    json_mode: bool = False,
) -> LLMProvider:
    # No transport retry: every request has to pass through the wiki's own budget and pacing.
    return GeminiProvider(
        model,
        max_output_tokens=max_output_tokens,
        response_mime_type="application/json" if json_mode else None,
        timeout=45,
        transport=UrllibTransport(max_retries=0),
    )


def create_wiki_router(hold_root: Callable[[str, Request], AbstractContextManager[Path]],
                       github_client: Callable[[], Any]) -> APIRouter:
    router = APIRouter(prefix="/api/wiki")

    async def with_plan(path: str, request: Request, work: Callable[[wiki.Plan], Any]) -> Any:
        if not wiki.wiki_enabled():
            raise HTTPException(status_code=404, detail="The repository wiki is not enabled.")

        def run() -> Any:
            with hold_root(path, request) as root:
                if not lexical_index_status(root)["indexed"]:
                    raise HTTPException(status_code=409, detail="Index this repository first.")
                with open_lexical_index(root) as index:
                    plan = wiki.build_plan(index)
                # Shared content is only read or written while the repository is verifiably public.
                if not wiki.verify_public(github_client(), plan.key):
                    raise HTTPException(status_code=403, detail="Could not confirm that this repository is public.")
                return work(plan)

        try:
            return await run_in_threadpool(run)
        except wiki.WikiError as error:
            headers = {"Retry-After": str(error.retry_after)} if error.retry_after else None
            raise HTTPException(status_code=error.status_code, detail=str(error), headers=headers) from error
        except LLMProviderError as error:
            if error.code in ("timeout", "provider_unavailable", "rate_limited"):
                raise HTTPException(status_code=503, detail="The model service did not respond. Try again later.") from error
            raise HTTPException(status_code=502, detail="The model request failed. Try again later.") from error
        except HTTPException:
            raise
        except (OSError, ValueError, RuntimeError) as error:
            raise HTTPException(status_code=422, detail="The wiki could not be built for this repository.") from error

    async def with_detailed_plan(path: str, request: Request, work: Callable[[wiki_v2.DetailedPlan, Any], Any]) -> Any:
        if not wiki.wiki_enabled() or not detailed_wiki_enabled():
            raise HTTPException(status_code=404, detail="Detailed Wiki is not enabled.")

        def run() -> Any:
            with hold_root(path, request) as root:
                if not lexical_index_status(root)["indexed"]:
                    raise HTTPException(status_code=409, detail="Index this repository first.")
                with open_lexical_index(root) as index:
                    plan = wiki_v2.build_detailed_plan(index)
                    if not wiki.verify_public(github_client(), plan.key):
                        raise HTTPException(status_code=403, detail="Could not confirm that this repository is public.")
                    return work(plan, index)

        try:
            return await run_in_threadpool(run)
        except wiki.WikiError as error:
            headers = {"Retry-After": str(error.retry_after)} if error.retry_after else None
            raise HTTPException(status_code=error.status_code, detail=str(error), headers=headers) from error
        except LLMProviderError as error:
            if error.code in ("timeout", "provider_unavailable", "rate_limited"):
                raise HTTPException(status_code=503, detail="The model service did not respond. Try again later.") from error
            raise HTTPException(status_code=502, detail="The model request failed. Try again later.") from error
        except HTTPException:
            raise
        except (OSError, ValueError, RuntimeError) as error:
            raise HTTPException(status_code=422, detail="Detailed Wiki could not be built for this repository.") from error

    @router.get("/config")
    async def config() -> dict[str, object]:
        enabled = wiki.wiki_enabled()
        model, reason = wiki_model() if enabled else (None, None)
        return {
            "enabled": enabled,
            "detailed_enabled": enabled and detailed_wiki_enabled(),
            "model": model,
            "reason": reason,
        }

    @router.post("")
    async def read(payload: WikiRequest, request: Request) -> dict[str, Any]:
        return await with_plan(payload.path, request, wiki.read_wiki)

    @router.post("/preview")
    async def preview(payload: WikiRequest, request: Request) -> dict[str, Any]:
        model, reason = wiki_model()
        if not model:
            raise HTTPException(status_code=409, detail=reason)
        return await with_plan(payload.path, request, lambda plan: wiki.preview(plan, model))

    @router.post("/generate")
    async def generate(payload: WikiGenerateRequest, request: Request) -> dict[str, Any]:
        model, reason = wiki_model()
        if not model:
            raise HTTPException(status_code=409, detail=reason)
        visitor = client_ip_key(request.client.host if request.client else None,
                                request.headers.get("x-forwarded-for"))

        def work(plan: wiki.Plan) -> dict[str, Any]:
            if not payload.consent_remote_source or (plan.key.shared and not payload.consent_share):
                raise HTTPException(status_code=403, detail="Explicit consent is required.")
            return wiki.generate(plan, payload.page_id, model=model, consent_digest=payload.consent_digest,
                                 visitor=visitor, provider=lambda: make_provider(model))

        return await with_plan(payload.path, request, work)

    # --- Detailed Wiki v2 endpoints (gated behind IMPORTTRAIL_WIKI_DETAILED=1) -----------------

    @router.post("/v2")
    async def read_v2(payload: DetailedWikiReadRequest, request: Request) -> dict[str, Any]:
        if not wiki.wiki_enabled() or not detailed_wiki_enabled():
            raise HTTPException(status_code=404, detail="Detailed Wiki is not enabled.")
        model, _reason = wiki_model()

        def run() -> Any:
            with hold_root(payload.path, request) as root:
                if not lexical_index_status(root)["indexed"]:
                    raise HTTPException(status_code=409, detail="Index this repository first.")
                with open_lexical_index(root) as index:
                    snap_id = wiki_v2.compute_snapshot_id(index)
                    key = wiki.repository_key(root, snap_id)
                    if not wiki.verify_public(github_client(), key):
                        raise HTTPException(status_code=403, detail="Could not confirm that this repository is public.")
                    return wiki_v2.read_detailed_wiki_cached(index, model=model, refresh=payload.refresh)

        try:
            return await run_in_threadpool(run)
        except wiki.WikiError as error:
            headers = {"Retry-After": str(error.retry_after)} if error.retry_after else None
            raise HTTPException(status_code=error.status_code, detail=str(error), headers=headers) from error
        except HTTPException:
            raise
        except (OSError, ValueError, RuntimeError) as error:
            raise HTTPException(status_code=422, detail="Detailed Wiki could not be built for this repository.") from error

    @router.post("/v2/preview")
    async def preview_v2(payload: DetailedWikiPreviewRequest, request: Request) -> dict[str, Any]:
        model, reason = wiki_model()
        if not model:
            raise HTTPException(status_code=409, detail=reason)
        return await with_detailed_plan(
            payload.path,
            request,
            lambda plan, idx: wiki_v2.preview_detailed(
                plan, idx, model=model, feature_ids=payload.feature_ids,
                include_subfeatures=payload.include_subfeatures,
            ),
        )

    @router.post("/v2/generate")
    async def generate_v2(payload: DetailedWikiGenerateRequest, request: Request) -> dict[str, Any]:
        model, reason = wiki_model()
        if not model:
            raise HTTPException(status_code=409, detail=reason)
        visitor = client_ip_key(request.client.host if request.client else None,
                                request.headers.get("x-forwarded-for"))

        def work(plan: wiki_v2.DetailedPlan, idx: Any) -> dict[str, Any]:
            if not payload.consent_remote_source or (plan.key.shared and not payload.consent_share):
                raise HTTPException(status_code=403, detail="Explicit consent is required.")
            return wiki_v2.generate_detailed_section(
                plan,
                idx,
                payload.section_id,
                model=model,
                consent_digest=payload.consent_digest,
                visitor=visitor,
                feature_ids=payload.feature_ids,
                include_subfeatures=payload.include_subfeatures,
                provider=lambda: make_provider(model, wiki_v2.MAX_OUTPUT_TOKENS, json_mode=True),
            )

        return await with_detailed_plan(payload.path, request, work)

    @router.post("/v2/generate-batch")
    async def generate_v2_batch(payload: DetailedWikiBatchGenerateRequest, request: Request) -> dict[str, Any]:
        model, reason = wiki_model()
        if not model:
            raise HTTPException(status_code=409, detail=reason)
        visitor = client_ip_key(request.client.host if request.client else None,
                                request.headers.get("x-forwarded-for"))

        def work(plan: wiki_v2.DetailedPlan, idx: Any) -> dict[str, Any]:
            if not payload.consent_remote_source or (plan.key.shared and not payload.consent_share):
                raise HTTPException(status_code=403, detail="Explicit consent is required.")
            return wiki_v2.generate_detailed_batch(
                plan,
                idx,
                payload.section_ids,
                model=model,
                consent_digest=payload.consent_digest,
                visitor=visitor,
                feature_ids=payload.feature_ids,
                include_subfeatures=payload.include_subfeatures,
                provider=lambda: make_provider(model, wiki_v2.MAX_BATCH_OUTPUT_TOKENS, json_mode=True),
            )

        return await with_detailed_plan(payload.path, request, work)

    return router
