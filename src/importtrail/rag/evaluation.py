"""Labeled retrieval evaluation using actual indexed code chunks."""

from dataclasses import dataclass
from typing import Any

from importtrail.ml.embeddings import EmbeddingProvider
from importtrail.rag.retrieval import RetrievalMode, retrieve
from importtrail.rag.storage import SQLiteIndex


@dataclass(frozen=True, slots=True)
class RetrievalExample:
    """A query with one relevant indexed chunk ID."""

    query: str
    target_chunk_id: str


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    """Recall@k and MRR across one labeled query set."""

    recall_at_k: float
    mrr: float

    def to_dict(self) -> dict[str, float]:
        return {"recall_at_k": self.recall_at_k, "mrr": self.mrr}


@dataclass(frozen=True, slots=True)
class HybridEvaluation:
    """Comparable lexical, semantic, and hybrid quality measurements."""

    count: int
    k: int
    lexical: RetrievalMetrics
    semantic: RetrievalMetrics
    hybrid: RetrievalMetrics

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-native evaluation results."""
        return {"count": self.count, "k": self.k, "lexical": self.lexical.to_dict(),
                "semantic": self.semantic.to_dict(), "hybrid": self.hybrid.to_dict()}


def evaluate_hybrid(index: SQLiteIndex, examples: tuple[RetrievalExample, ...],
                    provider: EmbeddingProvider, *, k: int = 5) -> HybridEvaluation:
    """Score full rankings so MRR includes targets beyond the top k."""
    if not examples or k < 1 or any(not example.query.strip() for example in examples):
        raise ValueError("Evaluation requires labeled queries and a positive k")
    with index.snapshot():
        ids = {chunk.id for chunk in index.list_chunks()}
        token = index.change_token()
    if index.change_token() != token:
        raise RuntimeError("Index changed during evaluation; retry with a stable index")
    if any(example.target_chunk_id not in ids for example in examples):
        raise ValueError("Evaluation target is absent from the index")
    metrics: dict[RetrievalMode, RetrievalMetrics] = {}
    for mode in ("lexical", "semantic", "hybrid"):
        found = 0
        reciprocal = 0.0
        for example in examples:
            report = retrieve(index, example.query, mode=mode, provider=provider,
                              limit=max(1, len(ids)))
            if index.change_token() != token:
                raise RuntimeError("Index changed during evaluation; retry with a stable index")
            position = next((hit.rank for hit in report.hits
                             if hit.chunk.id == example.target_chunk_id), None)
            if position is not None:
                found += position <= k
                reciprocal += 1 / position
        metrics[mode] = RetrievalMetrics(found / len(examples), reciprocal / len(examples))
    if index.change_token() != token:
        raise RuntimeError("Index changed during evaluation; retry with a stable index")
    return HybridEvaluation(len(examples), k, metrics["lexical"], metrics["semantic"],
                            metrics["hybrid"])
