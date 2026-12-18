"""Local persistence primitives for future retrieval features.

This package performs no model inference, indexing walk, or network access.
"""

from importtrail.rag.models import EmbeddingRecord, FileMetadata, IndexedFile, IndexMetadata
from importtrail.rag.indexing import IndexReport, index_repository
from importtrail.rag.storage import SQLiteIndex, default_index_path

__all__ = ["EmbeddingRecord", "FileMetadata", "IndexedFile", "IndexMetadata",
           "IndexReport", "SQLiteIndex", "default_index_path", "index_repository"]
