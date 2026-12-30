"""Public repository-scoped entry points shared by the SDK, CLI, and API."""

from collections.abc import Callable, Iterable
from pathlib import Path
import sqlite3
from typing import Literal
import os

from importtrail.rag.config import experimental_retrieval_enabled
from importtrail.rag.experimental import MAX_CONTEXT_CHARS
from importtrail.ml.embeddings import (EmbeddingProvider, MLConfig, SentenceTransformerProvider,
                                       is_model_cached, ml_extra_installed)
from importtrail.rag.config import KEY_VARIABLES, load_local_env
from importtrail.rag.graph_retrieval import GraphRetrievalReport, TraversalDirection, retrieve_graph
from importtrail.rag.indexing import (IndexReport, _lexical_metadata, _metadata,
                                        index_repository, index_repository_lexical,
                                        open_lexical_index, open_repository_index)
from importtrail.rag.llm import (GeminiProvider, LLMProvider, OllamaProvider,
                                 OpenAICompatibleProvider, ollama_available)
from importtrail.rag.qa import (AnswerReport, ConversationTurn, EvidencePreview,
                                 ask_codebase, preview_codebase_evidence)
from importtrail.rag.retrieval import RetrievalReport, retrieve
from importtrail.rag.semantic_fusion import SemanticCandidates
from importtrail.rag.storage import SQLiteIndex, default_index_path

ProviderName = Literal["ollama", "gemini", "openai", "groq", "openrouter"]


def _availability(provider: EmbeddingProvider, *, hosted: bool = False) -> dict[str, object]:
    """Report dependency and local cache readiness without importing torch or downloading."""
    extra = ml_extra_installed()
    if isinstance(provider, SentenceTransformerProvider):
        cached = is_model_cached(provider.config.model, provider.config.revision,
                                 provider.config.cache_dir)
        ready = extra and cached
        if ready:
            reason: str | None = None
        elif hosted:
            reason = ("Semantic embedding search is not enabled on this hosted server. "
                      "Keyword search (FTS5 · BM25) and syntax anomalies are available.")
        elif not extra:
            reason = 'Optional ML dependencies are not installed. Run pip install "importtrail[ml]" locally.'
        else:
            reason = "Selected embedding model is not in the local cache. Model downloads are disabled."
    else:
        cached = True
        ready = True
        reason = None
    return {
        "ml_extra_installed": extra,
        "model_cached": cached,
        "model_ready": ready,
        "availability_reason": reason,
    }


def embedding_model(model: str | None = None, revision: str | None = None) -> EmbeddingProvider:
    """Select an already cached embedding model; never permit downloads."""
    defaults = MLConfig()
    return SentenceTransformerProvider(MLConfig(model=model or defaults.model,
                                                revision=revision or defaults.revision,
                                                allow_download=False))


def chat_provider(name: ProviderName, model: str, *, timeout: float = 60.0,
                  max_output_tokens: int | None = None) -> LLMProvider:
    """Construct a configured chat adapter without contacting the service."""
    load_local_env()
    if name == "ollama":
        return OllamaProvider(model, timeout=timeout, max_output_tokens=max_output_tokens)
    if name == "gemini":
        return GeminiProvider(model, timeout=timeout, max_output_tokens=max_output_tokens)
    if name in ("openai", "groq", "openrouter"):
        return OpenAICompatibleProvider(name, model, timeout=timeout, max_output_tokens=max_output_tokens)
    raise ValueError("Unsupported chat provider")


def provider_status(*, hosted: bool = False) -> dict[str, bool]:
    """Report actual loopback Ollama availability and remote key presence only."""
    load_local_env()
    ollama = False if hosted else ollama_available()
    return {"ollama": ollama, **{name: bool(os.environ.get(variable))
                                   for name, variable in KEY_VARIABLES.items()}}


def provider_details(*, hosted: bool = False) -> dict[str, dict[str, object]]:
    """Distinguish verified loopback availability from unverified remote key presence."""
    load_local_env()
    if hosted:
        ollama_state: dict[str, object] = {
            "configured": False, "available": False, "state": "local_only",
        }
    elif ollama_available():
        ollama_state = {"configured": True, "available": True, "state": "available"}
    else:
        ollama_state = {"configured": False, "available": False, "state": "unavailable"}
    details: dict[str, dict[str, object]] = {"ollama": ollama_state}
    for name, variable in KEY_VARIABLES.items():
        configured = bool(os.environ.get(variable))
        details[name] = {
            "configured": configured,
            "available": None if configured else False,
            "state": "configured" if configured else "not_configured",
        }
    return details


def _inspect_index_status(repository: Path, path: Path, opener, base: dict[str, object]) -> dict[str, object]:
    """Read file/chunk counts and staleness without creating a new database."""
    if not path.is_file():
        return {"indexed": False, "state": "missing", "file_count": 0, "chunk_count": 0,
                "configuration_stale": False, **base}
    try:
        with opener(path) as index, index.snapshot():
            file_count = index.count_files()
            chunk_count = index.count_chunks()
            stale = index.needs_rebuild
            schema_outdated = index.schema_outdated
    except (sqlite3.Error, ValueError, OSError):
        return {"indexed": False, "state": "failed", "file_count": 0, "chunk_count": 0,
                "configuration_stale": False, **base}
    if file_count == 0 or chunk_count == 0:
        return {"indexed": False, "state": "empty", "file_count": file_count,
                "chunk_count": chunk_count, "configuration_stale": stale, **base}
    state = "stale" if stale else "ready"
    return {"indexed": not schema_outdated, "state": state, "file_count": file_count,
            "chunk_count": chunk_count, "configuration_stale": stale,
            **({"schema_outdated": True} if schema_outdated else {}), **base}


def index_status(root: Path | str, provider: EmbeddingProvider, *,
                 exclude: Iterable[str] = (), database_path: Path | str | None = None,
                 hosted: bool = False) -> dict[str, object]:
    """Inspect a repository's index without creating one or treating empty DBs as ready."""
    repository = Path(root).resolve(strict=True)
    if not repository.is_dir():
        raise ValueError("Repository root must be a directory")
    exclusions = tuple(sorted(set(exclude)))
    identity = _metadata(repository, exclusions, provider)
    path = Path(database_path) if database_path is not None else default_index_path(identity)
    availability = _availability(provider, hosted=hosted)
    base = {
        "model": provider.identity.model,
        "revision": provider.identity.revision,
        **availability,
    }
    return _inspect_index_status(
        repository,
        path,
        lambda db: SQLiteIndex(identity, db),
        base,
    )


def lexical_index_status(root: Path | str, *,
                         exclude: Iterable[str] = (),
                         database_path: Path | str | None = None) -> dict[str, object]:
    """Inspect the separate lexical-only FTS5 index without any ML dependency."""
    repository = Path(root).resolve(strict=True)
    if not repository.is_dir():
        raise ValueError("Repository root must be a directory")
    exclusions = tuple(sorted(set(exclude)))
    identity = _lexical_metadata(repository, exclusions)
    path = Path(database_path) if database_path is not None else default_index_path(identity)
    return _inspect_index_status(
        repository,
        path,
        lambda db: SQLiteIndex(identity, db),
        {"mode": "lexical", "lexical_ready": True},
    )


def index_codebase(root: Path | str, provider: EmbeddingProvider, *,
                   exclude: Iterable[str] = (), database_path: Path | str | None = None,
                   max_files: int | None = None, max_bytes: int | None = None,
                   max_file_bytes: int | None = None, max_chunks: int | None = None) -> IndexReport:
    """Incrementally index a local repository using the existing core engine."""
    return index_repository(root, provider, exclude=exclude, database_path=database_path,
                            max_files=max_files, max_bytes=max_bytes,
                            max_file_bytes=max_file_bytes, max_chunks=max_chunks)


def index_codebase_lexical(root: Path | str, *,
                           exclude: Iterable[str] = (),
                           database_path: Path | str | None = None,
                           max_files: int | None = None, max_bytes: int | None = None,
                           max_file_bytes: int | None = None,
                           max_chunks: int | None = None) -> IndexReport:
    """Incrementally index AST chunks for FTS5/BM25 keyword search only."""
    return index_repository_lexical(root, exclude=exclude, database_path=database_path,
                                    max_files=max_files, max_bytes=max_bytes,
                                    max_file_bytes=max_file_bytes, max_chunks=max_chunks)


def search_codebase(root: Path | str, query: str, provider: EmbeddingProvider, *,
                    graph: bool = False, direction: TraversalDirection = "both",
                    max_hops: int = 2, limit: int = 10,
                    exclude: Iterable[str] = (), database_path: Path | str | None = None
                    ) -> RetrievalReport | GraphRetrievalReport:
    """Return real indexed chunks, optionally expanded through dependency edges."""
    with open_repository_index(root, provider, exclude=exclude, database_path=database_path) as index:
        if graph:
            return retrieve_graph(index, query, provider, direction=direction,
                                  max_hops=max_hops, limit=limit)
        return retrieve(index, query, provider=provider, limit=limit)


def search_codebase_lexical(root: Path | str, query: str, *,
                            graph: bool = False,
                            direction: TraversalDirection = "both",
                            max_hops: int = 2,
                            seed_limit: int = 5,
                            context_limit: int = 20,
                            file_limit: int = 50,
                            hint_chunk_ids: Iterable[str] = (),
                            limit: int = 10, exclude: Iterable[str] = (),
                            database_path: Path | str | None = None
                            ) -> RetrievalReport | GraphRetrievalReport:
    """Search the separate lexical FTS5/BM25 index, optionally with SQLite GraphRAG."""
    if direction not in ("dependencies", "dependents", "both"):
        raise ValueError("direction must be 'dependencies', 'dependents', or 'both'")
    if max_hops < 1 or max_hops > 4:
        raise ValueError("max_hops must be between 1 and 4")
    if limit < 1:
        raise ValueError("limit must be positive")
    with open_lexical_index(root, exclude=exclude, database_path=database_path) as index:
        if graph:
            hints = tuple(item.strip() for item in hint_chunk_ids if isinstance(item, str) and item.strip())
            return retrieve_graph(
                index, query, None,
                direction=direction,
                max_hops=max_hops,
                seed_limit=seed_limit,
                context_limit=context_limit,
                file_limit=file_limit,
                limit=limit,
                seed_chunk_ids=hints,
                filter_stop_words=True,
                require_coverage=True,
            )
        return retrieve(index, query, mode="lexical", provider=None, limit=limit)


def _lexical_context_chars() -> int:
    """The same default on every surface, so preview and consent digests stay comparable."""
    return MAX_CONTEXT_CHARS if experimental_retrieval_enabled() else 8_000


def preview_codebase_lexical(root: Path | str, question: str, *,
                             retrieval: Literal["lexical", "lexical_graph"] = "lexical_graph",
                             direction: TraversalDirection | None = None,
                             max_hops: int = 2,
                             seed_limit: int = 5,
                             context_limit: int = 20,
                             file_limit: int = 50,
                             hint_chunk_ids: Iterable[str] = (),
                             history: tuple[ConversationTurn, ...] = (),
                             provider: str | None = None,
                             model: str | None = None,
                             limit: int = 6,
                             max_context_chars: int | None = None,
                             max_input_tokens: int | None = None,
                             repo_scope: str | None = None,
                             semantic: SemanticCandidates | None = None,
                             exclude: Iterable[str] = (),
                             database_path: Path | str | None = None) -> EvidencePreview:
    """Preview the exact redacted lexical/GraphRAG evidence without calling any LLM."""
    if max_hops < 1 or max_hops > 4:
        raise ValueError("max_hops must be between 1 and 4")
    if direction is not None and direction not in ("dependencies", "dependents", "both"):
        raise ValueError("direction must be 'dependencies', 'dependents', or 'both'")
    with open_lexical_index(root, exclude=exclude, database_path=database_path) as index:
        return preview_codebase_evidence(
            index, question, None,
            retrieval=retrieval,
            direction=direction,
            max_hops=max_hops,
            seed_limit=seed_limit,
            context_limit=context_limit,
            file_limit=file_limit,
            hint_chunk_ids=hint_chunk_ids,
            history=history,
            provider=provider,
            model=model,
            limit=limit,
            max_context_chars=max_context_chars or _lexical_context_chars(),
            max_input_tokens=max_input_tokens,
            repo_scope=repo_scope,
            semantic=semantic,
        )


def answer_codebase_lexical(root: Path | str, question: str, llm: LLMProvider, *,
                            retrieval: Literal["lexical", "lexical_graph"] = "lexical_graph",
                            direction: TraversalDirection | None = None,
                            max_hops: int = 2,
                            seed_limit: int = 5,
                            context_limit: int = 20,
                            file_limit: int = 50,
                            hint_chunk_ids: Iterable[str] = (),
                            history: tuple[ConversationTurn, ...] = (),
                            consent_remote_source: bool = False,
                            limit: int = 6, max_context_chars: int | None = None,
                            max_input_tokens: int | None = None,
                            max_output_chars: int | None = 4_000,
                            before_generate: Callable[[], None] | None = None,
                            repo_scope: str | None = None,
                            semantic: SemanticCandidates | None = None,
                            expected_snapshot_id: str | None = None,
                            expected_evidence_digest: str | None = None,
                            expected_consent_digest: str | None = None,
                            require_preview_consent: bool = False,
                            exclude: Iterable[str] = (),
                            database_path: Path | str | None = None,
                            on_stage: Callable[[str, dict[str, object]], None] | None = None,
                            on_progress: Callable[[int], None] | None = None,
                            is_cancelled: Callable[[], bool] | None = None,
                            use_streaming: bool = False) -> AnswerReport:
    """Ask over lexical FTS5/BM25 or GraphRAG evidence without any embedding model."""
    if max_hops < 1 or max_hops > 4:
        raise ValueError("max_hops must be between 1 and 4")
    if direction is not None and direction not in ("dependencies", "dependents", "both"):
        raise ValueError("direction must be 'dependencies', 'dependents', or 'both'")
    with open_lexical_index(root, exclude=exclude, database_path=database_path) as index:
        return ask_codebase(
            index, question, None, llm,
            retrieval=retrieval,
            direction=direction,
            max_hops=max_hops,
            seed_limit=seed_limit,
            context_limit=context_limit,
            file_limit=file_limit,
            hint_chunk_ids=hint_chunk_ids,
            history=history,
            consent_remote_source=consent_remote_source,
            limit=limit,
            max_context_chars=max_context_chars or _lexical_context_chars(),
            max_input_tokens=max_input_tokens,
            max_output_chars=max_output_chars,
            before_generate=before_generate,
            repo_scope=repo_scope,
            semantic=semantic,
            expected_snapshot_id=expected_snapshot_id,
            expected_evidence_digest=expected_evidence_digest,
            expected_consent_digest=expected_consent_digest,
            require_preview_consent=require_preview_consent,
            on_stage=on_stage,
            on_progress=on_progress,
            is_cancelled=is_cancelled,
            use_streaming=use_streaming,
        )


def answer_codebase(root: Path | str, question: str, provider: EmbeddingProvider,
                    llm: LLMProvider, *, history: tuple[ConversationTurn, ...] = (),
                    consent_remote_source: bool = False,
                    retrieval: Literal["hybrid", "graph"] = "graph",
                    direction: TraversalDirection = "both", max_hops: int = 2,
                    limit: int = 6, max_context_chars: int = 12_000,
                    max_output_chars: int | None = None,
                    before_generate: Callable[[], None] | None = None,
                    exclude: Iterable[str] = (),
                    database_path: Path | str | None = None) -> AnswerReport:
    """Ask over indexed evidence; remote source sharing requires explicit consent."""
    with open_repository_index(root, provider, exclude=exclude, database_path=database_path) as index:
        return ask_codebase(index, question, provider, llm, history=history,
                            consent_remote_source=consent_remote_source,
                            retrieval=retrieval, direction=direction,
                            max_hops=max_hops, limit=limit,
                            max_context_chars=max_context_chars,
                            max_output_chars=max_output_chars,
                            before_generate=before_generate)
