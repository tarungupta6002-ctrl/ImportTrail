"""Public repository-scoped entry points shared by the SDK, CLI, and API."""

from collections.abc import Iterable
from pathlib import Path
from typing import Literal
import os

from importtrail.ml.embeddings import EmbeddingProvider, MLConfig, SentenceTransformerProvider
from importtrail.rag.graph_retrieval import GraphRetrievalReport, TraversalDirection, retrieve_graph
from importtrail.rag.indexing import IndexReport, _metadata, index_repository, open_repository_index
from importtrail.rag.llm import GeminiProvider, LLMProvider, OllamaProvider, OpenAICompatibleProvider
from importtrail.rag.qa import AnswerReport, ConversationTurn, ask_codebase
from importtrail.rag.retrieval import RetrievalReport, retrieve
from importtrail.rag.storage import default_index_path

ProviderName = Literal["ollama", "gemini", "openai", "groq", "openrouter"]
KEY_VARIABLES = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY",
                 "groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}


def embedding_model(model: str | None = None, revision: str | None = None) -> EmbeddingProvider:
    """Select an already cached embedding model; never permit downloads."""
    defaults = MLConfig()
    return SentenceTransformerProvider(MLConfig(model=model or defaults.model,
                                                revision=revision or defaults.revision,
                                                allow_download=False))


def chat_provider(name: ProviderName, model: str) -> LLMProvider:
    """Construct a configured chat adapter without contacting the service."""
    if name == "ollama":
        return OllamaProvider(model)
    if name == "gemini":
        return GeminiProvider(model)
    if name in ("openai", "groq", "openrouter"):
        return OpenAICompatibleProvider(name, model)
    raise ValueError("Unsupported chat provider")


def provider_status() -> dict[str, bool]:
    """Report key presence only; never return key values."""
    return {"ollama": True, **{name: bool(os.environ.get(variable))
                                 for name, variable in KEY_VARIABLES.items()}}


def index_status(root: Path | str, provider: EmbeddingProvider, *,
                 exclude: Iterable[str] = (), database_path: Path | str | None = None) -> dict[str, object]:
    """Inspect a repository's index without creating one when absent."""
    repository = Path(root).resolve(strict=True)
    if not repository.is_dir():
        raise ValueError("Repository root must be a directory")
    exclusions = tuple(sorted(set(exclude)))
    path = Path(database_path) if database_path is not None else default_index_path(
        _metadata(repository, exclusions, provider))
    if not path.is_file():
        return {"indexed": False, "file_count": 0, "chunk_count": 0,
                "configuration_stale": False, "model": provider.identity.model,
                "revision": provider.identity.revision}
    with open_repository_index(repository, provider, exclude=exclusions,
                               database_path=path) as index:
        return {"indexed": True, "file_count": len(index.list_files()),
                "chunk_count": len(index.list_chunks()),
                "configuration_stale": index.needs_rebuild,
                "model": provider.identity.model, "revision": provider.identity.revision}


def index_codebase(root: Path | str, provider: EmbeddingProvider, *,
                   exclude: Iterable[str] = (), database_path: Path | str | None = None) -> IndexReport:
    """Incrementally index a local repository using the existing core engine."""
    return index_repository(root, provider, exclude=exclude, database_path=database_path)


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


def answer_codebase(root: Path | str, question: str, provider: EmbeddingProvider,
                    llm: LLMProvider, *, history: tuple[ConversationTurn, ...] = (),
                    consent_remote_source: bool = False,
                    retrieval: Literal["hybrid", "graph"] = "graph",
                    direction: TraversalDirection = "both", max_hops: int = 2,
                    limit: int = 6, exclude: Iterable[str] = (),
                    database_path: Path | str | None = None) -> AnswerReport:
    """Ask over indexed evidence; remote source sharing requires explicit consent."""
    with open_repository_index(root, provider, exclude=exclude, database_path=database_path) as index:
        return ask_codebase(index, question, provider, llm, history=history,
                            consent_remote_source=consent_remote_source,
                            retrieval=retrieval, direction=direction,
                            max_hops=max_hops, limit=limit)
