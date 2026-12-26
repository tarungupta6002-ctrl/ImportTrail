"""Typed, JSON-safe records produced by dependency analysis."""

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import networkx as nx

ImportKind = Literal["import", "reexport", "require", "dynamic_import"]
Resolution = Literal["local", "external", "asset", "unresolved", "ambiguous"]
Severity = Literal["error", "warning", "info"]


@dataclass(frozen=True, slots=True)
class ImportRecord:
    """One static import-like source occurrence and its resolution.

    ``asset`` keeps a verified local file path but creates no code dependency.
    """

    source: str
    line: int
    specifier: str
    kind: ImportKind
    resolution: Resolution
    target: str | None = None
    candidates: tuple[str, ...] = ()
    type_only: bool = False
    dynamic: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a representation accepted by ``json.dumps``."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ImportedSymbol:
    """One named, default, or namespace symbol imported from a module specifier."""

    source: str
    line: int
    specifier: str
    imported_name: str
    local_name: str
    type_only: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe imported symbol binding."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ExportRecord:
    """One export declaration or re-export occurrence."""

    source: str
    line: int
    kind: str
    names: tuple[str, ...] = ()
    specifier: str | None = None
    type_only: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a representation accepted by ``json.dumps``."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FileRecord:
    """Imports and exports found in one source file."""

    path: str
    imports: tuple[ImportRecord, ...] = ()
    exports: tuple[ExportRecord, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a representation accepted by ``json.dumps``."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Dependency:
    """One resolved directed relationship from a source occurrence."""

    source: str
    target: str
    line: int
    specifier: str
    kind: ImportKind
    external: bool
    type_only: bool = False
    dynamic: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a representation accepted by ``json.dumps``."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Diagnostic:
    """A parse, read, or resolution problem tied to a source location."""

    source: str
    line: int
    code: str
    message: str
    specifier: str | None = None
    candidates: tuple[str, ...] = ()
    severity: Severity = "warning"
    suggestion: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a representation accepted by ``json.dumps``."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SkippedFile:
    """A source file intentionally omitted from analysis with a reason."""

    path: str
    reason: str
    size_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe skipped file entry."""
        return asdict(self)


@dataclass(slots=True)
class AnalysisResult:
    """Complete analysis with a directed NetworkX graph.

    Graph nodes use root-relative paths for files and ``package:NAME`` for
    external packages. The graph is excluded from JSON because its edges are
    already represented by ``dependencies``.
    """

    files: tuple[FileRecord, ...]
    dependencies: tuple[Dependency, ...]
    diagnostics: tuple[Diagnostic, ...]
    graph: nx.DiGraph = field(repr=False)
    skipped_files: tuple[SkippedFile, ...] = ()
    partial: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic, JSON-safe analysis representation."""
        return {
            "files": [record.to_dict() for record in self.files],
            "dependencies": [dependency.to_dict() for dependency in self.dependencies],
            "diagnostics": [diagnostic.to_dict() for diagnostic in self.diagnostics],
            "skipped_files": [item.to_dict() for item in self.skipped_files],
            "partial": self.partial,
        }
