"""Coordinate scanning, parsing, resolution, and graph construction."""

from collections.abc import Iterable
from pathlib import Path

import networkx as nx

from importtrail.models import AnalysisResult, Dependency, Diagnostic, FileRecord, ImportRecord
from importtrail.parser import extract_source
from importtrail.resolver import resolve_asset_import, resolve_import
from importtrail.scanner import scan_repository


def analyze_repository(root: Path | str, exclude: Iterable[str] = ()) -> AnalysisResult:
    """Analyze static dependencies in a repository.

    The Phase 1 scanner defines the file inventory and exclusions. Only
    uniquely resolved local imports and bare package imports create edges.
    ``ValueError`` is raised for an invalid repository root, as in Phase 1.
    """
    repository = Path(root)
    paths = scan_repository(repository, exclude)
    return _analyze_scanned(repository, paths)


def _analyze_scanned(repository: Path, paths: list[Path]) -> AnalysisResult:
    """Analyze one already scanned inventory without changing its exclusions."""
    available = frozenset(path.as_posix() for path in paths)
    graph = nx.DiGraph()
    graph.add_nodes_from((path, {"kind": "file"}) for path in sorted(available))
    files: list[FileRecord] = []
    dependencies: list[Dependency] = []
    diagnostics: list[Diagnostic] = []

    for path in paths:
        source = path.as_posix()
        try:
            contents = (repository / path).read_bytes()
            raw_imports, exports, parse_diagnostics = extract_source(source, contents)
        except (OSError, UnicodeDecodeError) as error:
            diagnostics.append(Diagnostic(source, 1, "read_error", str(error)))
            files.append(FileRecord(source))
            continue
        diagnostics.extend(parse_diagnostics)
        imports: list[ImportRecord] = []
        for occurrence in raw_imports:
            status, target, candidates = resolve_import(source, occurrence.specifier, available)
            if status == "unresolved":
                asset = resolve_asset_import(repository, source, occurrence.specifier)
                if asset is not None:
                    status, target = "asset", asset
            record = ImportRecord(
                source, occurrence.line, occurrence.specifier, occurrence.kind,
                status, target, candidates,
            )
            imports.append(record)
            if status == "asset":
                continue
            if status in ("unresolved", "ambiguous"):
                code = "ambiguous_import" if status == "ambiguous" else "unresolved_import"
                diagnostics.append(Diagnostic(
                    source, occurrence.line, code, f"{status.capitalize()} import: {occurrence.specifier}",
                    occurrence.specifier, candidates,
                ))
                continue
            assert target is not None
            dependency = Dependency(
                source, target, occurrence.line, occurrence.specifier,
                occurrence.kind, status == "external",
            )
            dependencies.append(dependency)
            graph_target = f"package:{target}" if status == "external" else target
            if status == "external":
                graph.add_node(graph_target, kind="external", package=target)
            if not graph.has_edge(source, graph_target):
                graph.add_edge(source, graph_target, occurrences=[])
            graph[source][graph_target]["occurrences"].append(dependency.to_dict())
        files.append(FileRecord(source, tuple(imports), exports))

    diagnostics.sort(key=lambda item: (item.source, item.line, item.code, item.specifier or ""))
    return AnalysisResult(tuple(files), tuple(dependencies), tuple(diagnostics), graph)
