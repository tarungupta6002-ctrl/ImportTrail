"""Measure whether bounded graph context improves labeled retrieval."""

from dataclasses import dataclass
from typing import Any

from importtrail.ml.embeddings import EmbeddingProvider
from importtrail.rag.evaluation import RetrievalExample, RetrievalMetrics
from importtrail.rag.graph_retrieval import TraversalDirection, retrieve_graph
from importtrail.rag.retrieval import retrieve
from importtrail.rag.storage import SQLiteIndex


@dataclass(frozen=True, slots=True)
class GraphComparison:
    """Hybrid and hybrid-plus-graph Recall@k and MRR on the same labels."""

    count: int
    k: int
    hybrid: RetrievalMetrics
    hybrid_plus_graph: RetrievalMetrics

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-native comparison metrics."""
        return {"count": self.count, "k": self.k,
                "hybrid": self.hybrid.to_dict(),
                "hybrid_plus_graph": self.hybrid_plus_graph.to_dict()}


def evaluate_graph_retrieval(
        index: SQLiteIndex, examples: tuple[RetrievalExample, ...],
        provider: EmbeddingProvider, *, k: int = 5,
        direction: TraversalDirection = "both", max_hops: int = 2,
        seed_limit: int = 5, context_limit: int = 20,
        file_limit: int = 50) -> GraphComparison:
    """Compare full rankings and reject a corpus changed during evaluation."""
    if not examples or k < 1 or any(not example.query.strip() for example in examples):
        raise ValueError("Evaluation requires labeled queries and a positive k")
    with index.snapshot():
        ids = {chunk.id for chunk in index.list_chunks()}
        token = index.change_token()
    if any(example.target_chunk_id not in ids for example in examples):
        raise ValueError("Evaluation target is absent from the index")
    if index.change_token() != token:
        raise RuntimeError("Index changed during evaluation; retry")

    found = [0, 0]
    reciprocal = [0.0, 0.0]
    for example in examples:
        baseline = retrieve(index, example.query, provider=provider, limit=max(1, len(ids)))
        graph = retrieve_graph(index, example.query, provider, direction=direction,
                               max_hops=max_hops, seed_limit=seed_limit,
                               context_limit=context_limit, file_limit=file_limit,
                               limit=max(1, len(ids)))
        if index.change_token() != token:
            raise RuntimeError("Index changed during evaluation; retry")
        for position, hits in enumerate((baseline.hits, graph.hits)):
            rank = next((hit.rank for hit in hits if hit.chunk.id == example.target_chunk_id), None)
            if rank is not None:
                found[position] += rank <= k
                reciprocal[position] += 1 / rank
    if index.change_token() != token:
        raise RuntimeError("Index changed during evaluation; retry")
    count = len(examples)
    return GraphComparison(count, k,
                           RetrievalMetrics(found[0] / count, reciprocal[0] / count),
                           RetrievalMetrics(found[1] / count, reciprocal[1] / count))
