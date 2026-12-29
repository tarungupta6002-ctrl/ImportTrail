"""Local indexing, lexical GraphRAG, retrieval, and opt-in codebase question answering.

Importing this package performs no model inference, indexing walk, or network access.
"""

from importtrail.rag.models import EmbeddingRecord, FileMetadata, IndexedFile, IndexMetadata
from importtrail.rag.indexing import (IndexReport, index_repository, index_repository_lexical,
                                      open_lexical_index, open_repository_index)
from importtrail.rag.evaluation import (HybridEvaluation, RetrievalExample,
                                        RetrievalMetrics, evaluate_hybrid)
from importtrail.rag.graph_evaluation import GraphComparison, evaluate_graph_retrieval
from importtrail.rag.graph_retrieval import (GraphRetrievalHit, GraphRetrievalReport,
                                             GraphStep, retrieve_graph)
from importtrail.rag.llm import (GeminiProvider, LLMMessage, LLMProvider,
                                 LLMProviderError, OllamaProvider,
                                 OpenAICompatibleProvider)
from importtrail.rag.qa import (AnswerCitation, AnswerReport, ConsentMismatchError,
                                ConversationTurn, EvidencePreview, ask_codebase,
                                preview_codebase_evidence)
from importtrail.rag.retrieval import RetrievalHit, RetrievalReport, retrieve
from importtrail.rag.semantic_fusion import SemanticAssessment, SemanticCandidates
from importtrail.rag.service import (answer_codebase_lexical, index_codebase_lexical,
                                     lexical_index_status, preview_codebase_lexical,
                                     search_codebase_lexical)
from importtrail.rag.storage import SQLiteIndex, default_index_path

__all__ = ["AnswerCitation", "AnswerReport", "ConsentMismatchError", "ConversationTurn",
           "EmbeddingRecord", "EvidencePreview", "FileMetadata", "GeminiProvider",
           "IndexedFile", "IndexMetadata", "GraphComparison", "GraphRetrievalHit",
           "GraphRetrievalReport", "GraphStep", "HybridEvaluation", "IndexReport",
           "LLMMessage", "LLMProvider", "LLMProviderError", "OllamaProvider",
           "OpenAICompatibleProvider", "RetrievalExample", "RetrievalHit",
           "RetrievalMetrics", "RetrievalReport", "SQLiteIndex",
           "SemanticAssessment", "SemanticCandidates",
           "answer_codebase_lexical", "ask_codebase", "default_index_path",
           "evaluate_graph_retrieval", "evaluate_hybrid", "index_codebase_lexical",
           "index_repository", "index_repository_lexical", "lexical_index_status",
           "open_lexical_index", "open_repository_index", "preview_codebase_evidence",
           "preview_codebase_lexical", "retrieve", "retrieve_graph",
           "search_codebase_lexical"]
