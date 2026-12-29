"""Validated request and response types for the local analysis API."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from importtrail.rag.semantic_fusion import SemanticCandidates

MAX_EXCLUDE_PATTERNS = 64
MAX_EXCLUDE_PATTERN_LENGTH = 200


def _validate_exclude(patterns: list[str]) -> list[str]:
    for pattern in patterns:
        if (not pattern or len(pattern) > MAX_EXCLUDE_PATTERN_LENGTH
                or any(char in pattern for char in "\x00\r\n")):
            raise ValueError("Invalid exclusion pattern")
    return patterns


class AnalyzeRequest(BaseModel):
    """An absolute local repository path and optional scanner exclusions."""

    path: str = Field(min_length=1)
    exclude: list[str] = Field(default_factory=list, max_length=MAX_EXCLUDE_PATTERNS)

    _check_exclude = field_validator("exclude")(_validate_exclude)


class GitHubImportRequest(BaseModel):
    """A public GitHub repository and an optional branch or full commit."""

    url: str = Field(min_length=1, max_length=300)
    ref: str | None = Field(default=None, max_length=200)
    refresh: bool = False


class GitHubRefreshRequest(BaseModel):
    """Refresh the branch originally used for a snapshot."""

    repository_id: str = Field(min_length=1)


class ImportData(BaseModel):
    """A source import occurrence and its resolution."""

    source: str
    line: int
    specifier: str
    kind: Literal["import", "reexport", "require", "dynamic_import"]
    resolution: Literal["local", "external", "asset", "unresolved", "ambiguous"]
    target: str | None
    candidates: list[str]
    type_only: bool = False
    dynamic: bool = False


class ExportData(BaseModel):
    """A source export declaration."""

    source: str
    line: int
    kind: str
    names: list[str]
    specifier: str | None
    type_only: bool = False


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
    kind: Literal["import", "reexport", "require", "dynamic_import"]
    external: bool
    type_only: bool = False
    dynamic: bool = False


class DiagnosticData(BaseModel):
    """A parse or resolution issue."""

    source: str
    line: int
    code: str
    message: str
    specifier: str | None
    candidates: list[str]
    severity: Literal["error", "warning", "info"] = "warning"
    suggestion: str | None = None


class SkippedFileData(BaseModel):
    """A source file omitted from analysis with an explicit reason."""

    path: str
    reason: str
    size_bytes: int | None = None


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
    type_only_cycles: list[list[str]] = Field(default_factory=list)
    skipped_files: list[SkippedFileData] = Field(default_factory=list)
    partial: bool = False


class ImpactRequest(BaseModel):
    """Select a repository and one root-relative scanned source file."""

    path: str = Field(min_length=1)
    file: str = Field(min_length=1)
    exclude: list[str] = Field(default_factory=list, max_length=MAX_EXCLUDE_PATTERNS)

    _check_exclude = field_validator("exclude")(_validate_exclude)


class AffectedFileData(BaseModel):
    """A potential dependent with one shortest reverse dependency chain."""

    path: str
    distance: int
    chain: list[str]


class ImpactResponse(BaseModel):
    """Potential static impact report returned by the shared Python core."""

    root: str
    changed_file: str
    direct_dependents: list[str]
    indirect_dependents: list[str]
    affected_files: list[AffectedFileData]
    direct_count: int
    indirect_count: int
    total_count: int


class RAGRepositoryRequest(BaseModel):
    """Select one local index and optional cached embedding identity."""

    path: str = Field(min_length=1)
    embedding_model: str | None = None
    embedding_revision: str | None = None


class LexicalRepositoryRequest(BaseModel):
    """Select one local path or session-owned GitHub snapshot for lexical indexing."""

    path: str = Field(min_length=1)


class LexicalSearchRequest(LexicalRepositoryRequest):
    """Search one lexical FTS5/BM25 repository index."""

    query: str = Field(min_length=1, max_length=4096)
    limit: int = Field(default=10, ge=1, le=30)


class ChatTurnData(BaseModel):
    """One conversation turn scoped by the caller to a repository."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4096)


def _validate_hint_chunk_ids(ids: list[str]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in ids:
        item = raw.strip()
        if not item or len(item) > 256 or any(ord(ch) < 32 or ord(ch) == 127 for ch in item):
            continue
        if item not in seen:
            seen.add(item)
            cleaned.append(item)
    return cleaned


def _reject_mixed_semantic_input(request: Any) -> Any:
    if request.semantic is not None and request.hint_chunk_ids:
        raise ValueError("Send either semantic candidates or hint_chunk_ids, not both")
    return request


class SemanticCandidateData(BaseModel):
    """One untrusted browser similarity score; the server decides what it is worth."""

    chunk_id: str = Field(min_length=1, max_length=256)
    score: float = Field(strict=True)


class SemanticEvidenceData(BaseModel):
    """Explicit opt-in to graded semantic evidence, bound to one index snapshot."""

    snapshot_id: str = Field(min_length=8, max_length=64)
    candidates: list[SemanticCandidateData] = Field(default_factory=list, max_length=60)

    def to_candidates(self) -> SemanticCandidates:
        """Convert the request to the retrieval layer's input."""
        return SemanticCandidates(
            self.snapshot_id, tuple((item.chunk_id, item.score) for item in self.candidates))


class LexicalChatPreviewRequest(LexicalRepositoryRequest):
    """Read-only preview of the exact evidence that would be sent to an LLM."""

    question: str = Field(min_length=1, max_length=4096)
    provider: Literal["ollama", "gemini", "openai", "groq", "openrouter"] | None = None
    model: str | None = Field(default=None, max_length=200)
    limit: int = Field(default=6, ge=1, le=12)
    graph: bool = True
    direction: Literal["dependencies", "dependents", "both"] | None = None
    hint_chunk_ids: list[str] = Field(default_factory=list, max_length=20)
    semantic: SemanticEvidenceData | None = None
    history: list[ChatTurnData] = Field(default_factory=list, max_length=20)

    _check_hints = field_validator("hint_chunk_ids")(_validate_hint_chunk_ids)
    _check_semantic = model_validator(mode="after")(_reject_mixed_semantic_input)


class LexicalChatRequest(LexicalRepositoryRequest):
    """Ask an evidence-grounded question over the lexical/GraphRAG index."""

    question: str = Field(min_length=1, max_length=4096)
    provider: Literal["ollama", "gemini", "openai", "groq", "openrouter"]
    model: str = Field(min_length=1, max_length=200)
    consent_remote_source: bool = False
    limit: int = Field(default=6, ge=1, le=12)
    graph: bool = True
    direction: Literal["dependencies", "dependents", "both"] | None = None
    hint_chunk_ids: list[str] = Field(default_factory=list, max_length=20)
    semantic: SemanticEvidenceData | None = None
    expected_snapshot_id: str | None = Field(default=None, min_length=8, max_length=64)
    expected_evidence_digest: str | None = Field(default=None, min_length=8, max_length=64)
    expected_consent_digest: str | None = Field(default=None, min_length=8, max_length=64)
    history: list[ChatTurnData] = Field(default_factory=list, max_length=20)

    _check_hints = field_validator("hint_chunk_ids")(_validate_hint_chunk_ids)
    _check_semantic = model_validator(mode="after")(_reject_mixed_semantic_input)


class RAGSearchRequest(RAGRepositoryRequest):
    """Search one indexed repository."""

    query: str = Field(min_length=1)
    graph: bool = False
    limit: int = Field(default=10, ge=1, le=50)


class RAGChatRequest(RAGRepositoryRequest):
    """A question, explicit provider, history, and source-sharing choice."""

    question: str = Field(min_length=1, max_length=4096)
    provider: Literal["ollama", "gemini", "openai", "groq", "openrouter"]
    model: str = Field(min_length=1)
    consent_remote_source: bool = False
    graph: bool = True
    limit: int = Field(default=6, ge=1, le=20)
    history: list[ChatTurnData] = Field(default_factory=list, max_length=20)
