"""Local-first RAG commands over the public SDK."""

from pathlib import Path
import json

import typer

from importtrail.rag.service import (answer_codebase, chat_provider, embedding_model,
                                      index_codebase, index_status, search_codebase)

rag_app = typer.Typer(help="Index, search, and ask about a local codebase.", add_completion=False)


def _print(value: object) -> None:
    typer.echo(json.dumps(value, indent=2, ensure_ascii=True))


def _error(error: Exception) -> None:
    typer.echo(f"Error: {error}", err=True)
    raise typer.Exit(2) from error


@rag_app.command("index")
def index(root: Path = typer.Argument(..., help="Local repository root"),
          model: str | None = typer.Option(None, "--embedding-model"),
          revision: str | None = typer.Option(None, "--embedding-revision")) -> None:
    """Incrementally index source files with a cached embedding model."""
    try:
        report = index_codebase(root, embedding_model(model, revision))
        _print(report.to_dict())
    except (OSError, ValueError, RuntimeError) as error:
        _error(error)


@rag_app.command("search")
def search(root: Path = typer.Argument(...), query: str = typer.Argument(...),
           graph: bool = typer.Option(False, "--graph"),
           limit: int = typer.Option(10, "--limit", min=1),
           model: str | None = typer.Option(None, "--embedding-model"),
           revision: str | None = typer.Option(None, "--embedding-revision")) -> None:
    """Find indexed code chunks and optional graph context."""
    try:
        provider = embedding_model(model, revision)
        if not index_status(root, provider)["indexed"]:
            raise ValueError("Index missing; run rag index first")
        _print(search_codebase(root, query, provider, graph=graph, limit=limit).to_dict())
    except (OSError, ValueError, RuntimeError) as error:
        _error(error)


@rag_app.command("ask")
def ask(root: Path = typer.Argument(...), question: str = typer.Argument(...),
        provider: str = typer.Option("ollama", "--provider"),
        model: str = typer.Option(..., "--model", help="Explicit chat model name"),
        share_source: bool = typer.Option(False, "--share-source", help="Consent to send source to a remote provider"),
        graph: bool = typer.Option(True, "--graph/--no-graph"),
        limit: int = typer.Option(6, "--limit", min=1),
        embedding_name: str | None = typer.Option(None, "--embedding-model"),
        embedding_revision: str | None = typer.Option(None, "--embedding-revision")) -> None:
    """Ask a chat provider using cited, indexed source evidence."""
    try:
        embeddings = embedding_model(embedding_name, embedding_revision)
        if not index_status(root, embeddings)["indexed"]:
            raise ValueError("Index missing; run rag index first")
        llm = chat_provider(provider, model)
        report = answer_codebase(root, question, embeddings, llm,
                                 consent_remote_source=share_source,
                                 retrieval="graph" if graph else "hybrid", limit=limit)
        _print(report.to_dict())
        if report.status in ("provider_error", "retrieval_error"):
            raise typer.Exit(2)
    except (OSError, ValueError, RuntimeError, PermissionError) as error:
        _error(error)
