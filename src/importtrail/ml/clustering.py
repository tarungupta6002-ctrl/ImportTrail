"""Deterministic K-means clustering of AST chunk embeddings."""

from importtrail.ml.embeddings import EmbeddingProvider
from importtrail.ml.models import Chunk, Cluster, ClusterReport
from importtrail.ml.search import _vectors


def cluster_code(
    chunks: tuple[Chunk, ...], provider: EmbeddingProvider, *, clusters: int = 2,
) -> ClusterReport:
    """Group chunks with seeded K-means and report valid silhouette scores."""
    ordered = sorted(chunks, key=lambda chunk: chunk.id)
    if clusters < 1 or clusters > len(ordered):
        raise ValueError("Cluster count must be between 1 and the number of chunks")
    try:
        import numpy as np
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
    except ImportError as error:
        raise RuntimeError("Install the optional ML extra: pip install importtrail[ml]") from error
    matrix = np.asarray(_vectors(provider, [chunk.text for chunk in ordered]), dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] == 0 or not np.isfinite(matrix).all():
        raise ValueError("Embeddings must form a finite, nonempty matrix")
    model = KMeans(n_clusters=clusters, random_state=0, n_init=10)
    labels = model.fit_predict(matrix)
    groups = []
    for label in sorted(set(int(value) for value in labels)):
        members = [index for index, value in enumerate(labels) if int(value) == label]
        representative = min(members, key=lambda index: (
            float(np.linalg.norm(matrix[index] - model.cluster_centers_[label])), ordered[index].id,
        ))
        groups.append((tuple(ordered[index].id for index in members), ordered[representative].id))
    groups.sort(key=lambda group: group[0])
    output = tuple(Cluster(index, member_ids, representative)
                   for index, (member_ids, representative) in enumerate(groups))
    quality = None
    if 2 <= len(groups) < len(ordered):
        quality = float(silhouette_score(matrix, labels))
    return ClusterReport(provider.identity, output, quality)
