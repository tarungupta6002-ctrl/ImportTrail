"""Validated request and response types for the local analysis API."""

from typing import Literal

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    """An absolute local repository path and optional scanner exclusions."""

    path: str = Field(min_length=1)
    exclude: list[str] = Field(default_factory=list)


class ImportData(BaseModel):
    """A source import occurrence and its resolution."""

    source: str
    line: int
    specifier: str
    kind: Literal["import", "reexport", "require"]
    resolution: Literal["local", "external", "asset", "unresolved", "ambiguous"]
    target: str | None
    candidates: list[str]


class ExportData(BaseModel):
    """A source export declaration."""

    source: str
    line: int
    kind: str
    names: list[str]
    specifier: str | None


class FileData(BaseModel):
    """Imports and exports belonging to one scanned file."""

    path: str
    imports: list[ImportData]
    exports: list[ExportData]


class DependencyData(BaseModel):
    """A resolved dependency occurrence."""

    source: str
    target: str
    line: int
    specifier: str
    kind: Literal["import", "reexport", "require"]
    external: bool


class DiagnosticData(BaseModel):
    """A parse or resolution issue."""

    source: str
    line: int
    code: str
    message: str
    specifier: str | None
    candidates: list[str]


class GraphNode(BaseModel):
    """A source file or external package in the graph."""

    id: str
    label: str
    kind: Literal["file", "external"]


class GraphEdge(BaseModel):
    """One directed graph edge with all import occurrences."""

    source: str
    target: str
    occurrences: list[DependencyData]


class AnalyzeResponse(BaseModel):
    """Serializable core analysis plus graph and cycle information."""

    root: str
    files: list[FileData]
    dependencies: list[DependencyData]
    diagnostics: list[DiagnosticData]
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    cycles: list[list[str]]
    cycles_truncated: bool
