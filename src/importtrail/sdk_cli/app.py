"""Professional local-first Typer CLI backed by the shared Python SDK."""

from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum
import json
from pathlib import Path

from rich.console import Console
from rich.text import Text
import typer

from importtrail import __version__
from importtrail.analysis import analyze_repository
from importtrail.api.serve import main as serve_backend
from importtrail.cycles import find_cycles
from importtrail.export import export_graph
from importtrail.impact import analyze_impact
from importtrail.scanner import scan_repository
from importtrail.sdk_cli.render import show_analysis, show_cycles, show_impact, show_scan
from importtrail.sdk_cli.ml import ml_app
from importtrail.sdk_cli.rag import rag_app

app = typer.Typer(
    help="Local JavaScript and TypeScript dependency tools.",
    add_completion=False,
    invoke_without_command=True,
    no_args_is_help=True,
)
console = Console()
error_console = Console(stderr=True)
app.add_typer(ml_app, name="ml")
app.add_typer(rag_app, name="rag")


class ExportFormat(str, Enum):
    """Supported graph export formats."""

    json = "json"
    graphml = "graphml"


@contextmanager
def _errors() -> Iterator[None]:
    """Turn expected SDK and filesystem failures into stable CLI exits."""
    try:
        yield
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        error_console.print(Text(f"Error: {error}"))
        raise typer.Exit(code=2) from error
    except OSError as error:
        error_console.print(Text(f"Error: {error}"))
        raise typer.Exit(code=1) from error


def _json(value: object) -> None:
    """Write unstyled JSON to stdout for scripts and pipelines."""
    typer.echo(json.dumps(value, indent=2, ensure_ascii=True))


@app.command()
def scan(
    root: Path = typer.Argument(Path("."), help="Repository root"),
    exclude: list[str] | None = typer.Option(None, "--exclude", help="Repeatable path or name glob"),
    json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON"),
) -> None:
    """List JavaScript and TypeScript source files."""
    with _errors():
        paths = scan_repository(root, exclude or ())
        if json_output:
            _json([path.as_posix() for path in paths])
        else:
            show_scan(console, paths)


@app.command()
def analyze(
    root: Path = typer.Argument(Path("."), help="Repository root"),
    exclude: list[str] | None = typer.Option(None, "--exclude", help="Repeatable path or name glob"),
    json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON"),
) -> None:
    """Report resolved dependencies and diagnostics."""
    with _errors():
        result = analyze_repository(root, exclude or ())
        if json_output:
            _json(result.to_dict())
        else:
            show_analysis(console, result)


@app.command()
def cycles(
    root: Path = typer.Argument(Path("."), help="Repository root"),
    exclude: list[str] | None = typer.Option(None, "--exclude", help="Repeatable path or name glob"),
    json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON"),
    fail_on_cycles: bool = typer.Option(False, "--fail-on-cycles", help="Exit 3 when cycles exist"),
    limit: int = typer.Option(100, "--limit", min=1, help="Maximum cycles to report"),
) -> None:
    """Report circular dependencies among source files."""
    with _errors():
        report = find_cycles(analyze_repository(root, exclude or ()), limit=limit)
        if json_output:
            _json(report.to_dict())
        else:
            show_cycles(console, report)
        if fail_on_cycles and report.cycles:
            raise typer.Exit(code=3)


@app.command()
def impact(
    root: Path = typer.Argument(..., help="Repository root"),
    file: str = typer.Argument(..., help="Root-relative source file"),
    exclude: list[str] | None = typer.Option(None, "--exclude", help="Repeatable path or name glob"),
    json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON"),
) -> None:
    """Find files potentially affected by a source-file change."""
    with _errors():
        report = analyze_impact(root, file, exclude or ())
        if json_output:
            _json(report.to_dict())
        else:
            show_impact(console, report)


@app.command(name="export")
def export_command(
    root: Path = typer.Argument(Path("."), help="Repository root"),
    format: ExportFormat = typer.Option(..., "--format", help="Graph format"),
    output: Path = typer.Option(..., "--output", "-o", help="Output file"),
    exclude: list[str] | None = typer.Option(None, "--exclude", help="Repeatable path or name glob"),
    force: bool = typer.Option(False, "--force", help="Replace an existing file"),
) -> None:
    """Export the actual directed dependency graph."""
    with _errors():
        result = analyze_repository(root, exclude or ())
        destination = export_graph(result, output, format.value, overwrite=force)
        console.print(f"Wrote {format.value} graph to {destination}")


@app.command()
def serve(
    port: int | None = typer.Option(
        None,
        "--port",
        min=1,
        max=65535,
        help="Port to listen on (defaults to IMPORTTRAIL_PORT or 8000)",
    ),
) -> None:
    """Start the local website backend on 127.0.0.1:8000."""
    with _errors():
        serve_backend(port=port)


@app.callback()
def callback(
    version: bool = typer.Option(False, "--version", is_eager=True, help="Show package version"),
) -> None:
    """Local-first repository analysis."""
    if version:
        typer.echo(__version__)
        raise typer.Exit()


def main() -> None:
    """Console-script entry point for the Typer application."""
    app()


if __name__ == "__main__":
    main()
