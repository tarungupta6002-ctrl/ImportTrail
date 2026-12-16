"""Small, reproducible retrieval and similarity evaluation metrics."""

from dataclasses import dataclass
from typing import Any

from importtrail.ml.embeddings import EmbeddingProvider
from importtrail.ml.models import Chunk, ModelIdentity
from importtrail.ml.search import find_similar_code, semantic_search


@dataclass(frozen=True, slots=True)
class RetrievalEvaluation:
    """Recall@k and mean reciprocal rank over labeled code queries."""

    identity: ModelIdentity
    count: int
    k: int
    recall_at_k: float
    mrr: float

    def to_dict(self) -> dict[str, Any]:
        return {**self.identity.to_dict(), "count": self.count, "k": self.k,
                "recall_at_k": self.recall_at_k, "mrr": self.mrr}


@dataclass(frozen=True, slots=True)
class SimilarityEvaluation:
    """Pair classification precision and recall at a stated threshold."""

    identity: ModelIdentity
    threshold: float
    precision: float
    recall: float
    true_positive: int
    false_positive: int
    false_negative: int

    def to_dict(self) -> dict[str, Any]:
        return {**self.identity.to_dict(), "threshold": self.threshold,
                "precision": self.precision, "recall": self.recall,
                "true_positive": self.true_positive, "false_positive": self.false_positive,
                "false_negative": self.false_negative}


def evaluate_retrieval(
    chunks: tuple[Chunk, ...], examples: tuple[tuple[str, str], ...],
    provider: EmbeddingProvider, *, k: int = 5,
) -> RetrievalEvaluation:
    """Measure whether each query retrieves its labeled chunk ID."""
    if not examples or k < 1:
        raise ValueError("Evaluation needs examples and a positive k")
    ids = {chunk.id for chunk in chunks}
    if any(target not in ids for _, target in examples):
        raise ValueError("Evaluation target is absent from chunks")
    found = 0
    reciprocal = 0.0
    for query, target in examples:
        hits = semantic_search(query, chunks, provider, limit=len(chunks)).hits
        position = next((index for index, hit in enumerate(hits, 1) if hit.chunk.id == target), None)
        if position is not None:
            found += position <= k
            reciprocal += 1 / position
    return RetrievalEvaluation(provider.identity, len(examples), k,
                               found / len(examples), reciprocal / len(examples))


def evaluate_similarity(
    chunks: tuple[Chunk, ...], positive_pairs: frozenset[frozenset[str]],
    provider: EmbeddingProvider, *, threshold: float = 0.8,
) -> SimilarityEvaluation:
    """Compare thresholded pairs with a labeled positive pair set."""
    ids = {chunk.id for chunk in chunks}
    if any(len(pair) != 2 or not pair <= ids for pair in positive_pairs):
        raise ValueError("Positive pairs must contain two existing chunk IDs")
    report = find_similar_code(chunks, provider, threshold=threshold,
                               limit=max(1, len(chunks) * (len(chunks) - 1) // 2))
    predicted = {frozenset((pair.left.id, pair.right.id)) for pair in report.pairs}
    tp = len(predicted & positive_pairs)
    fp = len(predicted - positive_pairs)
    fn = len(positive_pairs - predicted)
    return SimilarityEvaluation(provider.identity, threshold, tp / (tp + fp) if tp + fp else 0.0,
                                tp / (tp + fn) if tp + fn else 0.0, tp, fp, fn)
