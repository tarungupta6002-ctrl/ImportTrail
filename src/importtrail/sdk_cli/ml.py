"""Optional ML subcommands sharing the core chunking and analysis engine."""

import json
from pathlib import Path

from rich.console import Console
from rich.table import Table
import typer

from importtrail.analysis import _analyze_scanned
from importtrail.ml import (MLConfig, SentenceTransformerProvider, chunk_repository,
                            cluster_code, detect_code_anomalies, find_similar_code,
                            semantic_search)
from importtrail.ml.chunking import _chunk_scanned
from importtrail.scanner import scan_repository

ml_app = typer.Typer(help="Optional local code intelligence tools.", add_completion=False)
console = Console()
error_console = Console(stderr=True)


def _emit(
    data: dict, json_output: bool, title: str,
    columns: tuple[str, ...], rows: list[tuple[str, ...]],
) -> None:
    """Render JSON or a concise Rich table."""
    if json_output:
        typer.echo(json.dumps(data, indent=2, ensure_ascii=True))
        return
    table = Table(title=title)
    for column in columns:
        table.add_column(column)
    for row in rows:
        table.add_row(*row)
    console.print(table)
    if "model" in data:
        console.print(f"Model: {data['model']}@{data['revision']}")


def _provider(model: str, revision: str, cache_dir: Path | None, allow_download: bool) -> SentenceTransformerProvider:
    return SentenceTransformerProvider(MLConfig(model=model, revision=revision,
                                               cache_dir=cache_dir, allow_download=allow_download))


def _fail(error: Exception) -> None:
    error_console.print(f"Error: {error}")
    raise typer.Exit(code=2) from error


@ml_app.command()
def chunks(
    root: Path = typer.Argument(...),
    exclude: list[str] | None = typer.Option(None, "--exclude"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """List AST-derived code spans without loading an embedding model."""
    try:
        report = chunk_repository(root, exclude or ())
        _emit(report.to_dict(), json_output, "Chunks", ("File", "Lines", "Kind", "Name"), [
            (x.path, f"{x.start_line}-{x.end_line}", x.kind, x.name or "")
            for x in report.chunks])
    except (OSError, ValueError, RuntimeError) as error:
        _fail(error)


@ml_app.command()
def search(
    root: Path = typer.Argument(...), query: str = typer.Argument(...),
    model: str = typer.Option(MLConfig().model, "--model"),
    revision: str = typer.Option(MLConfig().revision, "--revision"),
    cache_dir: Path | None = typer.Option(None, "--cache-dir"),
    allow_download: bool = typer.Option(False, "--allow-download"),
    limit: int = typer.Option(10, "--limit", min=1),
    exclude: list[str] | None = typer.Option(None, "--exclude"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Search code semantically with an explicitly selected cached model."""
    try:
        paths = scan_repository(root, exclude or ())
        report = semantic_search(query, _chunk_scanned(root, paths).chunks,
                                 _provider(model, revision, cache_dir, allow_download),
                                 limit=limit, analysis=_analyze_scanned(root, paths))
        _emit(report.to_dict(), json_output, "Search", ("Score", "File", "Lines", "Name"), [
            (f"{x.score:.3f}", x.chunk.path, f"{x.chunk.start_line}-{x.chunk.end_line}", x.chunk.name or "")
            for x in report.hits])
    except (OSError, ValueError, RuntimeError) as error:
        _fail(error)


@ml_app.command()
def similar(
    root: Path = typer.Argument(...),
    model: str = typer.Option(MLConfig().model, "--model"),
    revision: str = typer.Option(MLConfig().revision, "--revision"),
    cache_dir: Path | None = typer.Option(None, "--cache-dir"),
    allow_download: bool = typer.Option(False, "--allow-download"),
    threshold: float = typer.Option(0.8, "--threshold"),
    limit: int = typer.Option(100, "--limit", min=1),
    exclude: list[str] | None = typer.Option(None, "--exclude"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Find candidates with similar embeddings, without equivalence claims."""
    try:
        report = find_similar_code(chunk_repository(root, exclude or ()).chunks,
                                   _provider(model, revision, cache_dir, allow_download),
                                   threshold=threshold, limit=limit)
        _emit(report.to_dict(), json_output, "Similar", ("Score", "Left", "Right", "Exact text"), [
            (f"{x.score:.3f}", x.left.id, x.right.id, str(x.exact_text)) for x in report.pairs])
        if not json_output:
            console.print("Similarity does not prove functional equivalence.")
    except (OSError, ValueError, RuntimeError) as error:
        _fail(error)


@ml_app.command()
def cluster(
    root: Path = typer.Argument(...),
    model: str = typer.Option(MLConfig().model, "--model"),
    revision: str = typer.Option(MLConfig().revision, "--revision"),
    cache_dir: Path | None = typer.Option(None, "--cache-dir"),
    allow_download: bool = typer.Option(False, "--allow-download"),
    count: int = typer.Option(2, "--count", min=1),
    exclude: list[str] | None = typer.Option(None, "--exclude"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Group code chunks using seeded K-means."""
    try:
        report = cluster_code(chunk_repository(root, exclude or ()).chunks,
                              _provider(model, revision, cache_dir, allow_download), clusters=count)
        _emit(report.to_dict(), json_output, "Clusters", ("Cluster", "Members", "Representative"), [
            (str(x.id), str(len(x.chunk_ids)), x.representative_id) for x in report.clusters])
    except (OSError, ValueError, RuntimeError) as error:
        _fail(error)


@ml_app.command()
def anomalies(
    root: Path = typer.Argument(...),
    exclude: list[str] | None = typer.Option(None, "--exclude"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Show experimental, explainable code metric review hints."""
    try:
        report = detect_code_anomalies(chunk_repository(root, exclude or ()).chunks)
        _emit(report.to_dict(), json_output, "Anomalies", ("File", "Metric", "Value", "Threshold"), [
            (x.path, x.metric, str(x.value), str(x.threshold)) for x in report.anomalies])
    except (OSError, ValueError, RuntimeError) as error:
        _fail(error)
