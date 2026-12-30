"""Coordinate scanning, parsing, resolution, and graph construction."""

from collections.abc import Iterable
from pathlib import Path

import networkx as nx

from importtrail.models import (AnalysisResult, Dependency, Diagnostic, FileRecord,
                                 ImportRecord, SkippedFile)
from importtrail.parser import extract_source
from importtrail.resolver import resolve_asset_import, resolve_import
from importtrail.scanner import scan_repository
from importtrail.tsconfig import config_for_source, load_alias_configs, match_alias_rule


def analyze_repository(
    root: Path | str,
    exclude: Iterable[str] = (),
    *,
    max_file_bytes: int | None = None,
) -> AnalysisResult:
    """Analyze static dependencies in a repository.

    Loads local ``tsconfig.json``/``jsconfig.json`` path aliases safely without
    executing repository code. When *max_file_bytes* is specified, oversized
    source files are skipped explicitly with ``partial=True``.
    """
    repository = Path(root)
    paths = scan_repository(repository, exclude)
    return _analyze_scanned(repository, paths, max_file_bytes=max_file_bytes)


def _analyze_scanned(
    repository: Path,
    paths: list[Path],
    *,
    max_file_bytes: int | None = None,
) -> AnalysisResult:
    """Analyze one already scanned inventory without changing its exclusions."""
    available = frozenset(path.as_posix() for path in paths)
    aliases = load_alias_configs(repository)
    graph = nx.DiGraph()
    files: list[FileRecord] = []
    dependencies: list[Dependency] = []
    diagnostics: list[Diagnostic] = []
    skipped_files: list[SkippedFile] = []

    analyzed_paths: list[Path] = []
    for path in paths:
        source = path.as_posix()
        if max_file_bytes is not None:
            try:
                size = (repository / path).stat().st_size
            except OSError as error:
                diagnostics.append(Diagnostic(
                    source, 1, "read_error", str(error),
                    severity="error",
                    suggestion="Verify file permissions and availability.",
                ))
                files.append(FileRecord(source))
                continue
            if size > max_file_bytes:
                skipped_files.append(SkippedFile(source, "exceeds_file_size_limit", size))
                diagnostics.append(Diagnostic(
                    source, 1, "skipped_file",
                    f"Skipped oversized source file ({size:,} bytes > {max_file_bytes:,} bytes limit).",
                    severity="warning",
                    suggestion="Exclude generated/vendored files or increase the file size limit.",
                ))
                continue
        analyzed_paths.append(path)

    graph.add_nodes_from((path.as_posix(), {"kind": "file"}) for path in sorted(analyzed_paths))

    for path in analyzed_paths:
        source = path.as_posix()
        try:
            contents = (repository / path).read_bytes()
            raw_imports, exports, parse_diagnostics = extract_source(source, contents)
        except (OSError, UnicodeDecodeError) as error:
            diagnostics.append(Diagnostic(
                source, 1, "read_error", str(error),
                severity="error",
                suggestion="Ensure the file is readable UTF-8 text.",
            ))
            files.append(FileRecord(source))
            continue
        diagnostics.extend(parse_diagnostics)
        imports: list[ImportRecord] = []
        source_cfg = config_for_source(source, aliases) if aliases else None
        for occurrence in raw_imports:
            # An existing asset file wins over a source file whose name merely starts with it.
            asset = resolve_asset_import(repository, source, occurrence.specifier, aliases)
            if asset is None:
                status, target, candidates = resolve_import(source, occurrence.specifier, available, aliases)
            else:
                status, target, candidates = "asset", asset, ()
            record = ImportRecord(
                source, occurrence.line, occurrence.specifier, occurrence.kind,
                status, target, candidates,
                type_only=occurrence.type_only,
                dynamic=occurrence.dynamic,
            )
            imports.append(record)
            if status == "asset":
                continue
            if status in ("unresolved", "ambiguous"):
                is_alias = (
                    status == "unresolved"
                    and source_cfg is not None
                    and match_alias_rule(occurrence.specifier, source_cfg) is not None
                )
                if status == "ambiguous":
                    code = "ambiguous_import"
                    msg = f"Ambiguous import: {occurrence.specifier}"
                    suggestion = "Add an explicit file extension or remove duplicate matching filenames."
                elif is_alias:
                    code = "unresolved_alias"
                    msg = f"Unresolved alias import: {occurrence.specifier}"
                    suggestion = "Verify tsconfig.json/jsconfig.json paths mapping and target file existence."
                elif occurrence.specifier.startswith("node:"):
                    code = "unresolved_import"
                    msg = f"Node built-in module: {occurrence.specifier}"
                    suggestion = "Built-in Node.js modules have no local source file in the repository."
                    diagnostics.append(Diagnostic(
                        source, occurrence.line, code, msg,
                        occurrence.specifier, candidates,
                        severity="info", suggestion=suggestion,
                    ))
                    continue
                else:
                    code = "unresolved_import"
                    msg = f"Unresolved import: {occurrence.specifier}"
                    suggestion = "Check the target path, extension, or add a tsconfig/jsconfig alias."
                diagnostics.append(Diagnostic(
                    source, occurrence.line, code, msg,
                    occurrence.specifier, candidates,
                    severity="warning", suggestion=suggestion,
                ))
                continue
            assert target is not None
            dependency = Dependency(
                source, target, occurrence.line, occurrence.specifier,
                occurrence.kind, status == "external",
                type_only=occurrence.type_only,
                dynamic=occurrence.dynamic,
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
    return AnalysisResult(
        tuple(files), tuple(dependencies), tuple(diagnostics), graph,
        skipped_files=tuple(skipped_files),
        partial=bool(skipped_files),
    )
