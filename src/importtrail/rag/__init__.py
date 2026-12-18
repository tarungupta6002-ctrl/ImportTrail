"""Local persistence primitives for future retrieval features.

This package performs no model inference, indexing walk, or network access.
"""

from importtrail.rag.models import EmbeddingRecord, FileMetadata, IndexedFile, IndexMetadata
from importtrail.rag.indexing import IndexReport, index_repository, open_repository_index
from importtrail.rag.evaluation import (HybridEvaluation, RetrievalExample,
                                        RetrievalMetrics, evaluate_hybrid)
from importtrail.rag.retrieval import RetrievalHit, RetrievalReport, retrieve
from importtrail.rag.storage import SQLiteIndex, default_index_path

__all__ = ["EmbeddingRecord", "FileMetadata", "IndexedFile", "IndexMetadata",
           "HybridEvaluation", "IndexReport", "RetrievalExample", "RetrievalHit",
           "RetrievalMetrics", "RetrievalReport", "SQLiteIndex", "default_index_path",
           "evaluate_hybrid", "index_repository", "open_repository_index", "retrieve"]
