"""Typed, JSON-safe records produced by dependency analysis."""

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import networkx as nx

ImportKind = Literal["import", "reexport", "require"]
Resolution = Literal["local", "external", "asset", "unresolved", "ambiguous"]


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

    def to_dict(self) -> dict[str, Any]:
        """Return a representation accepted by ``json.dumps``."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ExportRecord:
    """One export declaration or re-export occurrence."""

    source: str
    line: int
    kind: str
    names: tuple[str, ...] = ()
    specifier: str | None = None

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

    def to_dict(self) -> dict[str, Any]:
        """Return a representation accepted by ``json.dumps``."""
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

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic, JSON-safe analysis representation."""
        return {
            "files": [record.to_dict() for record in self.files],
            "dependencies": [dependency.to_dict() for dependency in self.dependencies],
            "diagnostics": [diagnostic.to_dict() for diagnostic in self.diagnostics],
        }
