"""Semantic search and embedding-based candidate similarity."""

from math import sqrt, isfinite

from importtrail.ml.embeddings import EmbeddingProvider
from importtrail.ml.graph_context import file_graph_context
from importtrail.ml.models import Chunk, SearchHit, SearchReport, SimilarPair, SimilarityReport
from importtrail.models import AnalysisResult


def _cosine(left: list[float], right: list[float]) -> float:
    """Calculate cosine similarity with finite, matching vector validation."""
    if not left or len(left) != len(right) or not all(isfinite(x) for x in (*left, *right)):
        raise ValueError("Embeddings must be finite, nonempty vectors of equal dimension")
    left_norm = sqrt(sum(x * x for x in left))
    right_norm = sqrt(sum(x * x for x in right))
    if not left_norm or not right_norm:
        raise ValueError("Embeddings must have nonzero magnitude")
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def _vectors(provider: EmbeddingProvider, texts: list[str]) -> list[list[float]]:
    """Check a provider's output shape before ranking anything."""
    vectors = provider.encode(texts)
    if len(vectors) != len(texts):
        raise ValueError("Embedding provider returned the wrong number of vectors")
    return vectors


def semantic_search(
    query: str, chunks: tuple[Chunk, ...], provider: EmbeddingProvider,
    *, limit: int = 10, analysis: AnalysisResult | None = None,
) -> SearchReport:
    """Rank actual AST chunks for a text query using cosine similarity."""
    if not query.strip() or limit < 1:
        raise ValueError("Search requires a query and a positive limit")
    ordered = sorted(chunks, key=lambda chunk: chunk.id)
    if not ordered:
        return SearchReport(query, provider.identity, ())
    vectors = _vectors(provider, [query, *(chunk.text for chunk in ordered)])
    hits = [
        SearchHit(chunk, _cosine(vectors[0], vector),
                  file_graph_context(analysis, chunk.path) if analysis else {"imports": [], "dependents": []})
        for chunk, vector in zip(ordered, vectors[1:])
    ]
    hits.sort(key=lambda hit: (-hit.score, hit.chunk.id))
    return SearchReport(query, provider.identity, tuple(hits[:limit]))


def find_similar_code(
    chunks: tuple[Chunk, ...], provider: EmbeddingProvider,
    *, threshold: float = 0.8, limit: int = 100,
) -> SimilarityReport:
    """Rank candidate pairs; scores do not establish code equivalence."""
    if not -1 <= threshold <= 1 or limit < 1:
        raise ValueError("Similarity threshold must be in [-1, 1] and limit positive")
    ordered = sorted(chunks, key=lambda chunk: chunk.id)
    vectors = _vectors(provider, [chunk.text for chunk in ordered])
    pairs = []
    for index, left in enumerate(ordered):
        for right, right_vector in zip(ordered[index + 1:], vectors[index + 1:]):
            score = _cosine(vectors[index], right_vector)
            if score >= threshold:
                pairs.append(SimilarPair(left, right, score, left.text == right.text))
    pairs.sort(key=lambda pair: (-pair.score, pair.left.id, pair.right.id))
    return SimilarityReport(provider.identity, threshold, tuple(pairs[:limit]))
