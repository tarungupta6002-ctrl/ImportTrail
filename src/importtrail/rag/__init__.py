"""Local indexing, retrieval, and opt-in codebase question answering.

Importing this package performs no model inference, indexing walk, or network access.
"""

from importtrail.rag.models import EmbeddingRecord, FileMetadata, IndexedFile, IndexMetadata
from importtrail.rag.indexing import IndexReport, index_repository, open_repository_index
from importtrail.rag.evaluation import (HybridEvaluation, RetrievalExample,
                                        RetrievalMetrics, evaluate_hybrid)
from importtrail.rag.graph_evaluation import GraphComparison, evaluate_graph_retrieval
from importtrail.rag.graph_retrieval import (GraphRetrievalHit, GraphRetrievalReport,
                                             GraphStep, retrieve_graph)
from importtrail.rag.llm import (GeminiProvider, LLMMessage, LLMProvider,
                                 LLMProviderError, OllamaProvider,
                                 OpenAICompatibleProvider)
from importtrail.rag.qa import (AnswerCitation, AnswerReport, ConversationTurn,
                                 ask_codebase)
from importtrail.rag.retrieval import RetrievalHit, RetrievalReport, retrieve
from importtrail.rag.storage import SQLiteIndex, default_index_path

__all__ = ["AnswerCitation", "AnswerReport", "ConversationTurn", "EmbeddingRecord",
           "FileMetadata", "GeminiProvider", "IndexedFile", "IndexMetadata",
           "GraphComparison", "GraphRetrievalHit", "GraphRetrievalReport", "GraphStep",
           "HybridEvaluation", "IndexReport", "LLMMessage", "LLMProvider",
           "LLMProviderError", "OllamaProvider", "OpenAICompatibleProvider",
           "RetrievalExample", "RetrievalHit",
           "RetrievalMetrics", "RetrievalReport", "SQLiteIndex", "default_index_path",
           "ask_codebase", "evaluate_graph_retrieval", "evaluate_hybrid", "index_repository",
           "open_repository_index", "retrieve", "retrieve_graph"]
