"""Optional local machine-learning analysis for JavaScript and TypeScript."""

from importtrail.ml.chunking import chunk_repository
from importtrail.ml.clustering import cluster_code
from importtrail.ml.embeddings import EmbeddingProvider, MLConfig, SentenceTransformerProvider, encode_vectors
from importtrail.ml.evaluation import evaluate_retrieval, evaluate_similarity
from importtrail.ml.metrics import MetricThresholds, detect_code_anomalies
from importtrail.ml.models import (Anomaly, AnomalyReport, Chunk, ChunkReport,
                                   Cluster, ClusterReport, MLDiagnostic, ModelIdentity,
                                   SearchHit, SearchReport, SimilarPair, SimilarityReport)
from importtrail.ml.search import find_similar_code, semantic_search

__all__ = [
    "Anomaly", "AnomalyReport", "Chunk", "ChunkReport", "Cluster", "ClusterReport",
    "EmbeddingProvider", "MLConfig", "MLDiagnostic", "MetricThresholds", "ModelIdentity",
    "SearchHit", "SearchReport", "SimilarPair", "SimilarityReport",
    "SentenceTransformerProvider", "chunk_repository", "cluster_code",
    "detect_code_anomalies", "evaluate_retrieval", "evaluate_similarity",
    "encode_vectors", "find_similar_code", "semantic_search",
]
