"""Typed and JSON-safe records for optional code intelligence reports."""

from dataclasses import asdict, dataclass
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class MLDiagnostic:
    """A file or model problem that prevented some ML analysis."""

    path: str
    code: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Chunk:
    """A stable AST-derived span of source code."""

    id: str
    path: str
    kind: Literal["module", "function", "class", "method"]
    name: str | None
    start_line: int
    end_line: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ChunkReport:
    """Sorted chunks and diagnostics for one repository scan."""

    chunks: tuple[Chunk, ...]
    diagnostics: tuple[MLDiagnostic, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"chunks": [x.to_dict() for x in self.chunks],
                "diagnostics": [x.to_dict() for x in self.diagnostics]}


@dataclass(frozen=True, slots=True)
class ModelIdentity:
    """Exact embedding model and revision recorded with each model report."""

    model: str
    revision: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SearchHit:
    """One ranked semantic code search match."""

    chunk: Chunk
    score: float
    graph_context: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"chunk": self.chunk.to_dict(), "score": self.score,
                "graph_context": self.graph_context}


@dataclass(frozen=True, slots=True)
class SearchReport:
    """Semantic search result with the model used for scoring."""

    query: str
    identity: ModelIdentity
    hits: tuple[SearchHit, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"query": self.query, **self.identity.to_dict(),
                "hits": [x.to_dict() for x in self.hits]}


@dataclass(frozen=True, slots=True)
class SimilarPair:
    """A candidate pair, never a claim of functional equivalence."""

    left: Chunk
    right: Chunk
    score: float
    exact_text: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SimilarityReport:
    """Ranked embedding-similar chunk pairs."""

    identity: ModelIdentity
    threshold: float
    pairs: tuple[SimilarPair, ...]

    def to_dict(self) -> dict[str, Any]:
        return {**self.identity.to_dict(), "threshold": self.threshold,
                "pairs": [x.to_dict() for x in self.pairs],
                "warning": "Similarity does not prove functional equivalence."}


@dataclass(frozen=True, slots=True)
class Cluster:
    """One deterministic cluster and its representative chunk."""

    id: int
    chunk_ids: tuple[str, ...]
    representative_id: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ClusterReport:
    """K-means clusters and optional silhouette quality measure."""

    identity: ModelIdentity
    clusters: tuple[Cluster, ...]
    silhouette: float | None

    def to_dict(self) -> dict[str, Any]:
        return {**self.identity.to_dict(), "clusters": [x.to_dict() for x in self.clusters],
                "silhouette": self.silhouette}


@dataclass(frozen=True, slots=True)
class Anomaly:
    """An explainable metric threshold exceeded by one declaration."""

    chunk_id: str
    path: str
    metric: str
    value: int
    threshold: int
    name: str | None = None
    kind: str = "function"
    start_line: int = 1
    end_line: int = 1
    reason: str = ""
    suggestion: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AnomalyReport:
    """Experimental review hints; no model inference is involved."""

    anomalies: tuple[Anomaly, ...]
    files_analyzed: int = 0
    declarations_measured: int = 0

    def to_dict(self) -> dict[str, Any]:
        by_metric: dict[str, int] = {}
        for item in self.anomalies:
            by_metric[item.metric] = by_metric.get(item.metric, 0) + 1
        return {
            "experimental": True,
            "anomalies": [x.to_dict() for x in self.anomalies],
            "summary": {
                "total": len(self.anomalies),
                "by_metric": dict(sorted(by_metric.items())),
                "files_analyzed": self.files_analyzed,
                "declarations_measured": self.declarations_measured,
            },
        }
