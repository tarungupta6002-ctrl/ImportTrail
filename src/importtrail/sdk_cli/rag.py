"""Local-first and lexical GraphRAG CLI commands over the public SDK."""

from pathlib import Path
import json
from typing import Literal, cast

import typer

from importtrail.rag.graph_retrieval import TraversalDirection
from importtrail.rag.qa import ConsentMismatchError
from importtrail.rag.service import (answer_codebase, answer_codebase_lexical,
                                      chat_provider, embedding_model,
                                      index_codebase, index_codebase_lexical,
                                      index_status, lexical_index_status,
                                      preview_codebase_lexical, search_codebase,
                                      search_codebase_lexical)

rag_app = typer.Typer(
    help="Index, search, preview evidence, and ask about a local codebase.",
    add_completion=False,
)

_VALID_DIRECTIONS = ("dependencies", "dependents", "both")


def _print(value: object) -> None:
    typer.echo(json.dumps(value, indent=2, ensure_ascii=True))


def _error(error: Exception) -> None:
    typer.echo(f"Error: {error}", err=True)
    raise typer.Exit(2) from error


def _direction(value: str | None) -> TraversalDirection | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized not in _VALID_DIRECTIONS:
        raise ValueError("Invalid --direction; choose dependencies, dependents, or both.")
    return cast(TraversalDirection, normalized)


@rag_app.command("index")
def index(
    root: Path = typer.Argument(..., help="Local repository root"),
    lexical: bool = typer.Option(
        False, "--lexical", help="Build the lightweight SQLite FTS5/GraphRAG index (no ML dependencies).",
    ),
    exclude: list[str] | None = typer.Option(None, "--exclude", help="Glob pattern to exclude."),
    model: str | None = typer.Option(None, "--embedding-model"),
    revision: str | None = typer.Option(None, "--embedding-revision"),
) -> None:
    """Incrementally index source files with lexical GraphRAG or a cached embedding model."""
    try:
        exclusions = tuple(exclude or ())
        if lexical:
            report = index_codebase_lexical(root, exclude=exclusions)
        else:
            report = index_codebase(root, embedding_model(model, revision), exclude=exclusions)
        _print(report.to_dict())
    except (OSError, ValueError, RuntimeError) as error:
        _error(error)


@rag_app.command("search")
def search(
    root: Path = typer.Argument(...),
    query: str = typer.Argument(...),
    lexical: bool = typer.Option(
        False, "--lexical", help="Search the lightweight SQLite FTS5/GraphRAG index (no ML dependencies).",
    ),
    graph: bool = typer.Option(False, "--graph", help="Expand results across verified dependency and call edges."),
    direction: str = typer.Option(
        "both", "--direction", help="Graph traversal direction: dependencies, dependents, or both.",
    ),
    hops: int = typer.Option(2, "--hops", min=1, max=4, help="Maximum graph traversal hops (1-4)."),
    limit: int = typer.Option(10, "--limit", min=1),
    exclude: list[str] | None = typer.Option(None, "--exclude", help="Glob pattern to exclude."),
    model: str | None = typer.Option(None, "--embedding-model"),
    revision: str | None = typer.Option(None, "--embedding-revision"),
) -> None:
    """Find indexed code chunks and optional graph context."""
    try:
        exclusions = tuple(exclude or ())
        resolved_dir = _direction(direction) or "both"
        if lexical:
            status = lexical_index_status(root, exclude=exclusions)
            if not status["indexed"]:
                raise ValueError("Lexical index missing; run 'rag index --lexical' first")
            report = search_codebase_lexical(
                root, query, graph=graph, direction=resolved_dir,
                max_hops=hops, limit=limit, exclude=exclusions,
            )
            _print(report.to_dict())
            return
        provider = embedding_model(model, revision)
        if not index_status(root, provider, exclude=exclusions)["indexed"]:
            raise ValueError("Index missing; run rag index first")
        _print(search_codebase(
            root, query, provider, graph=graph, direction=resolved_dir,
            max_hops=hops, limit=limit, exclude=exclusions,
        ).to_dict())
    except (OSError, ValueError, RuntimeError) as error:
        _error(error)


@rag_app.command("preview")
def preview(
    root: Path = typer.Argument(...),
    question: str = typer.Argument(...),
    lexical: bool = typer.Option(
        True, "--lexical/--no-lexical",
        help="Preview evidence from the lightweight SQLite FTS5/GraphRAG index (no ML dependencies).",
    ),
    graph: bool = typer.Option(True, "--graph/--no-graph", help="Include dependency/call GraphRAG context."),
    direction: str | None = typer.Option(
        None, "--direction", help="Optional traversal direction: dependencies, dependents, or both.",
    ),
    hops: int = typer.Option(2, "--hops", min=1, max=4, help="Maximum graph traversal hops (1-4)."),
    limit: int = typer.Option(6, "--limit", min=1, max=12),
    provider: str | None = typer.Option(None, "--provider", help="Target provider to bind consent_digest."),
    model: str | None = typer.Option(None, "--model", help="Target model to bind consent_digest."),
    hint_chunk_id: list[str] | None = typer.Option(
        None, "--hint-chunk-id", help="Optional indexed chunk ID hint (repeatable, max 20).",
    ),
    exclude: list[str] | None = typer.Option(None, "--exclude", help="Glob pattern to exclude."),
) -> None:
    """Preview exact redacted code evidence and consent digests without calling any LLM."""
    try:
        if not lexical:
            raise ValueError("Evidence preview currently supports --lexical indexes only.")
        exclusions = tuple(exclude or ())
        status = lexical_index_status(root, exclude=exclusions)
        if not status["indexed"]:
            raise ValueError("Lexical index missing; run 'rag index --lexical' first")
        resolved_dir = _direction(direction)
        mode: Literal["lexical", "lexical_graph"] = "lexical_graph" if graph else "lexical"
        result = preview_codebase_lexical(
            root, question,
            retrieval=mode,
            direction=resolved_dir,
            max_hops=hops,
            hint_chunk_ids=tuple(hint_chunk_id or ()),
            provider=provider,
            model=model,
            limit=limit,
            exclude=exclusions,
        )
        _print(result.to_dict())
    except (OSError, ValueError, RuntimeError) as error:
        _error(error)


@rag_app.command("ask")
def ask(
    root: Path = typer.Argument(...),
    question: str = typer.Argument(...),
    provider: str = typer.Option("ollama", "--provider"),
    model: str = typer.Option(..., "--model", help="Explicit chat model name"),
    lexical: bool = typer.Option(
        False, "--lexical", help="Use the lightweight SQLite FTS5/GraphRAG index (no ML dependencies).",
    ),
    share_source: bool = typer.Option(
        False, "--share-source", "--consent-remote-source",
        help="Consent to send retrieved source excerpts to a remote provider.",
    ),
    preview_only: bool = typer.Option(
        False, "--preview", help="Show redacted evidence and consent digests without calling any LLM.",
    ),
    graph: bool = typer.Option(True, "--graph/--no-graph"),
    direction: str | None = typer.Option(
        None, "--direction", help="Optional traversal direction: dependencies, dependents, or both.",
    ),
    hops: int = typer.Option(2, "--hops", min=1, max=4, help="Maximum graph traversal hops (1-4)."),
    limit: int = typer.Option(6, "--limit", min=1),
    expected_snapshot_id: str | None = typer.Option(None, "--expected-snapshot-id"),
    expected_evidence_digest: str | None = typer.Option(None, "--expected-evidence-digest"),
    expected_consent_digest: str | None = typer.Option(None, "--expected-consent-digest"),
    hint_chunk_id: list[str] | None = typer.Option(
        None, "--hint-chunk-id", help="Optional indexed chunk ID hint (repeatable, max 20).",
    ),
    exclude: list[str] | None = typer.Option(None, "--exclude", help="Glob pattern to exclude."),
    embedding_name: str | None = typer.Option(None, "--embedding-model"),
    embedding_revision: str | None = typer.Option(None, "--embedding-revision"),
) -> None:
    """Ask a chat provider using cited, indexed source evidence."""
    try:
        exclusions = tuple(exclude or ())
        resolved_dir = _direction(direction)
        if lexical:
            status = lexical_index_status(root, exclude=exclusions)
            if not status["indexed"]:
                raise ValueError("Lexical index missing; run 'rag index --lexical' first")
            mode: Literal["lexical", "lexical_graph"] = "lexical_graph" if graph else "lexical"
            if preview_only:
                result = preview_codebase_lexical(
                    root, question,
                    retrieval=mode,
                    direction=resolved_dir,
                    max_hops=hops,
                    hint_chunk_ids=tuple(hint_chunk_id or ()),
                    provider=provider,
                    model=model,
                    limit=limit,
                    exclude=exclusions,
                )
                _print(result.to_dict())
                return
            llm = chat_provider(provider, model)
            if llm.is_remote and not share_source:
                raise PermissionError(
                    "Explicit consent is required before sending source code to a remote provider. "
                    "Run with --preview first to inspect exact redacted excerpts, then pass "
                    "--share-source (or --consent-remote-source)."
                )
            report = answer_codebase_lexical(
                root, question, llm,
                retrieval=mode,
                direction=resolved_dir,
                max_hops=hops,
                hint_chunk_ids=tuple(hint_chunk_id or ()),
                consent_remote_source=share_source,
                limit=limit,
                expected_snapshot_id=expected_snapshot_id,
                expected_evidence_digest=expected_evidence_digest,
                expected_consent_digest=expected_consent_digest,
                exclude=exclusions,
            )
            _print(report.to_dict())
            if report.status in ("provider_error", "retrieval_error"):
                raise typer.Exit(2)
            return

        if preview_only:
            raise ValueError("--preview requires --lexical.")
        embeddings = embedding_model(embedding_name, embedding_revision)
        if not index_status(root, embeddings, exclude=exclusions)["indexed"]:
            raise ValueError("Index missing; run rag index first")
        llm = chat_provider(provider, model)
        if llm.is_remote and not share_source:
            raise PermissionError(
                "Explicit consent is required before sending source code to a remote provider. "
                "Pass --share-source to confirm."
            )
        report = answer_codebase(
            root, question, embeddings, llm,
            consent_remote_source=share_source,
            retrieval="graph" if graph else "hybrid",
            direction=resolved_dir or "both",
            max_hops=hops,
            limit=limit,
            exclude=exclusions,
        )
        _print(report.to_dict())
        if report.status in ("provider_error", "retrieval_error"):
            raise typer.Exit(2)
    except (ConsentMismatchError, OSError, ValueError, RuntimeError, PermissionError) as error:
        _error(error)
