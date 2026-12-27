"""Public SDK for local repository scanning and dependency analysis."""

from importlib.metadata import PackageNotFoundError, version

from importtrail.analysis import analyze_repository
from importtrail.cycles import CycleReport, find_cycles
from importtrail.export import export_graph, graph_to_dict
from importtrail.impact import analyze_impact
from importtrail.impact_models import AffectedFile, ImpactReport
from importtrail.models import AnalysisResult, Dependency, Diagnostic, ExportRecord, FileRecord, ImportRecord
from importtrail.ml import (Anomaly, AnomalyReport, Chunk, ChunkReport, Cluster,
                            ClusterReport, EmbeddingProvider, MLConfig, MLDiagnostic,
                            MetricThresholds, ModelIdentity, SearchHit, SearchReport,
                            SentenceTransformerProvider, SimilarPair, SimilarityReport,
                            chunk_repository, cluster_code, detect_code_anomalies,
                            evaluate_retrieval, evaluate_similarity,
                            find_similar_code, semantic_search)
from importtrail.scanner import DEFAULT_EXCLUDED_DIRS, SOURCE_EXTENSIONS, scan_repository
from importtrail.rag.service import (answer_codebase, answer_codebase_lexical,
                                     index_codebase, index_codebase_lexical,
                                     index_status, lexical_index_status,
                                     preview_codebase_lexical, search_codebase,
                                     search_codebase_lexical)
from importtrail.rag.qa import AnswerReport, ConsentMismatchError, ConversationTurn, EvidencePreview
from importtrail.rag.retrieval import RetrievalReport
from importtrail.rag.graph_retrieval import GraphRetrievalReport

try:
    __version__ = version("importtrail")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [
    "AffectedFile", "AnalysisResult", "CycleReport", "DEFAULT_EXCLUDED_DIRS", "Dependency",
    "Diagnostic", "ExportRecord", "FileRecord", "ImpactReport", "ImportRecord",
    "SOURCE_EXTENSIONS", "__version__", "analyze_impact", "analyze_repository",
    "export_graph", "find_cycles", "graph_to_dict", "scan_repository",
    "Chunk", "ChunkReport", "EmbeddingProvider", "MLConfig", "SentenceTransformerProvider",
    "chunk_repository", "cluster_code", "detect_code_anomalies", "find_similar_code",
    "semantic_search",
    "Anomaly", "AnomalyReport", "Cluster", "ClusterReport", "MLDiagnostic",
    "MetricThresholds", "ModelIdentity", "SearchHit", "SearchReport", "SimilarPair",
    "SimilarityReport", "evaluate_retrieval", "evaluate_similarity",
    "AnswerReport", "ConsentMismatchError", "ConversationTurn", "EvidencePreview",
    "RetrievalReport", "GraphRetrievalReport",
    "answer_codebase", "answer_codebase_lexical", "index_codebase", "index_codebase_lexical",
    "index_status", "lexical_index_status", "preview_codebase_lexical",
    "search_codebase", "search_codebase_lexical",
]
