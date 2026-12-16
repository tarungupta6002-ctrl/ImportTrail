"""Human-readable Rich reports for SDK command results."""

from pathlib import Path

from rich.console import Console
from rich.table import Table

from importtrail.cycles import CycleReport
from importtrail.impact_models import ImpactReport
from importtrail.models import AnalysisResult


def show_scan(console: Console, paths: list[Path]) -> None:
    """Show sorted root-relative source paths."""
    table = Table(title=f"Source files ({len(paths)})")
    table.add_column("Path")
    for path in paths:
        table.add_row(path.as_posix())
    console.print(table)


def show_analysis(console: Console, result: AnalysisResult) -> None:
    """Show source, dependency, and diagnostic counts with occurrences."""
    console.print(
        f"[bold]Files:[/bold] {len(result.files)}  "
        f"[bold]Dependencies:[/bold] {len(result.dependencies)}  "
        f"[bold]Diagnostics:[/bold] {len(result.diagnostics)}"
    )
    table = Table(title="Resolved dependencies")
    table.add_column("Source")
    table.add_column("Line", justify="right")
    table.add_column("Specifier")
    table.add_column("Target")
    for item in result.dependencies:
        table.add_row(item.source, str(item.line), item.specifier, item.target)
    console.print(table)
    if result.diagnostics:
        issues = Table(title="Diagnostics")
        issues.add_column("Location")
        issues.add_column("Issue")
        for item in result.diagnostics:
            issues.add_row(f"{item.source}:{item.line}", item.message)
        console.print(issues)


def show_cycles(console: Console, report: CycleReport) -> None:
    """Show local-file cycles and any truncation."""
    table = Table(title=f"Circular dependencies ({len(report.cycles)}{'+' if report.truncated else ''})")
    table.add_column("Cycle")
    for cycle in report.cycles:
        table.add_row(" → ".join((*cycle, cycle[0])))
    console.print(table)
    if report.truncated:
        console.print("[yellow]Additional cycles were omitted.[/yellow]")


def show_impact(console: Console, report: ImpactReport) -> None:
    """Show potential static impact counts and shortest chains."""
    console.print(f"[bold]Changed file:[/bold] {report.changed_file}")
    console.print(
        f"[bold]Direct:[/bold] {report.direct_count}  "
        f"[bold]Indirect:[/bold] {report.indirect_count}  "
        f"[bold]Total:[/bold] {report.total_count}"
    )
    console.print("[dim]Potential static impact; runtime behavior may differ.[/dim]")
    table = Table(title="Affected files")
    table.add_column("File")
    table.add_column("Distance", justify="right")
    table.add_column("Shortest chain")
    for item in report.affected_files:
        table.add_row(item.path, str(item.distance), " → ".join(item.chain))
    console.print(table)
