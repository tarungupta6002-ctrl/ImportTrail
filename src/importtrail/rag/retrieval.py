"""Local lexical, semantic, and reciprocal-rank-fused code retrieval."""

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite, sqrt
from pathlib import Path
import re
from typing import Any, Literal

from importtrail.ml.embeddings import EmbeddingProvider, encode_vectors
from importtrail.ml.models import Chunk
from importtrail.rag.models import FileMetadata
from importtrail.rag.storage import SQLiteIndex

RetrievalMode = Literal["lexical", "semantic", "hybrid"]
_QUERY_TERMS = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True, slots=True)
class RetrievalHit:
    """An actual indexed code span and its component and fused rankings."""

    chunk: Chunk
    rank: int
    score: float
    lexical_rank: int | None
    lexical_score: float | None
    semantic_rank: int | None
    semantic_score: float | None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe hit including source path and line range."""
        return {"chunk": self.chunk.to_dict(), "rank": self.rank, "score": self.score,
                "lexical_rank": self.lexical_rank, "lexical_score": self.lexical_score,
                "semantic_rank": self.semantic_rank, "semantic_score": self.semantic_score}


@dataclass(frozen=True, slots=True)
class RetrievalReport:
    """Ranked hits and explicit stale-index information."""

    query: str
    mode: RetrievalMode
    hits: tuple[RetrievalHit, ...]
    stale_files: tuple[str, ...]
    configuration_stale: bool
    missing_embeddings: int

    def to_dict(self) -> dict[str, Any]:
        """Return only JSON-native values."""
        return {"query": self.query, "mode": self.mode,
                "hits": [hit.to_dict() for hit in self.hits],
                "stale_files": list(self.stale_files),
                "configuration_stale": self.configuration_stale,
                "missing_embeddings": self.missing_embeddings}


def _fts_query(query: str) -> str:
    """Turn user text into literal FTS terms, never into FTS syntax."""
    return " OR ".join(f'"{term}"' for term in _QUERY_TERMS.findall(query)[:32])


def _cosine(left: list[float], right: tuple[float, ...]) -> float:
    if (not left or len(left) != len(right)
            or not all(isfinite(value) for value in (*left, *right))):
        raise ValueError("Embedding vectors must be finite and have matching dimensions")
    left_norm = sqrt(sum(value * value for value in left))
    right_norm = sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        raise ValueError("Embedding vectors must have nonzero magnitude")
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def _fresh_paths(root: Path, files: tuple[FileMetadata, ...]) -> tuple[set[str], set[str]]:
    """Compare current source bytes with the indexed hashes without following escapes."""
    valid: set[str] = set()
    stale: set[str] = set()
    for file in files:
        path = root / file.path
        try:
            if path.resolve(strict=True).relative_to(root) != Path(file.path):
                stale.add(file.path)
                continue
            current_hash = sha256(path.read_bytes()).hexdigest()
        except (OSError, ValueError, RuntimeError):
            stale.add(file.path)
            continue
        if current_hash == file.content_hash:
            valid.add(file.path)
        else:
            stale.add(file.path)
    return valid, stale


def retrieve(index: SQLiteIndex, query: str, *, mode: RetrievalMode = "hybrid",
             provider: EmbeddingProvider | None = None, limit: int = 10,
             rrf_k: int = 60) -> RetrievalReport:
    """Search stored chunks; never re-index or embed repository source.

    Semantic modes encode only the query with the explicitly supplied provider.
    Stale or missing source files are excluded from results and reported.
    """
    if not query.strip() or len(query) > 4096:
        raise ValueError("Query must be nonempty and at most 4096 characters")
    if mode not in ("lexical", "semantic", "hybrid"):
        raise ValueError("Unsupported retrieval mode")
    if limit < 1 or rrf_k < 1:
        raise ValueError("Result limit and RRF constant must be positive")
    if mode != "lexical" and provider is None:
        raise ValueError("Semantic retrieval requires an embedding provider")
    if provider is not None and (provider.identity.model, provider.identity.revision) != (
            index.metadata.embedding_model, index.metadata.embedding_revision):
        raise ValueError("Provider identity does not match the index")

    with index.snapshot():
        if index.needs_rebuild:
            return RetrievalReport(query, mode, (), (), True, 0)
        root = Path(index.metadata.repository_root)
        files = index.list_files()
        valid_paths, stale = _fresh_paths(root, files)
        chunks = {chunk.id: chunk for chunk in index.list_chunks() if chunk.path in valid_paths}
        lexical: list[tuple[str, float]] = []
        if mode in ("lexical", "hybrid"):
            match = _fts_query(query)
            if match:
                lexical = [(chunk_id, score) for chunk_id, score in index.lexical_matches(match)
                           if chunk_id in chunks]
        semantic: list[tuple[str, float]] = []
        missing = 0
        vectors: dict[str, tuple[float, ...]] = {}
        if mode in ("semantic", "hybrid") and chunks:
            for chunk_id in chunks:
                stored = index.get_embedding(chunk_id)
                if stored is None:
                    missing += 1
                    continue
                if (stored.model, stored.revision) != (index.metadata.embedding_model,
                                                         index.metadata.embedding_revision):
                    missing += 1
                    continue
                vectors[chunk_id] = stored.vector

    if mode in ("semantic", "hybrid") and chunks:
        assert provider is not None
        query_vector = encode_vectors(provider, [query])[0]
        semantic = [(chunk_id, _cosine(query_vector, vector))
                    for chunk_id, vector in vectors.items()]
        semantic.sort(key=lambda item: (-item[1], item[0]))
        # Model loading can take time. Do not return a source file that changed
        # while the query was being encoded.
        fresh_after_inference, newly_stale = _fresh_paths(root, files)
        stale.update(newly_stale)
        valid_paths.intersection_update(fresh_after_inference)
        lexical = [(chunk_id, score) for chunk_id, score in lexical
                   if chunks[chunk_id].path in valid_paths]
        semantic = [(chunk_id, score) for chunk_id, score in semantic
                    if chunks[chunk_id].path in valid_paths]

    lexical_ranks = {chunk_id: rank for rank, (chunk_id, _) in enumerate(lexical, 1)}
    semantic_ranks = {chunk_id: rank for rank, (chunk_id, _) in enumerate(semantic, 1)}
    lexical_scores = dict(lexical)
    semantic_scores = dict(semantic)
    candidates = lexical_ranks.keys() | semantic_ranks.keys()
    fused = sorted(candidates, key=lambda chunk_id: (
        -(sum(1 / (rrf_k + rank) for rank in
               (lexical_ranks.get(chunk_id), semantic_ranks.get(chunk_id)) if rank is not None)),
        chunk_id))
    hits = tuple(RetrievalHit(
        chunks[chunk_id], rank,
        sum(1 / (rrf_k + component_rank) for component_rank in
            (lexical_ranks.get(chunk_id), semantic_ranks.get(chunk_id))
            if component_rank is not None),
        lexical_ranks.get(chunk_id), lexical_scores.get(chunk_id),
        semantic_ranks.get(chunk_id), semantic_scores.get(chunk_id))
        for rank, chunk_id in enumerate(fused[:limit], 1))
    return RetrievalReport(query, mode, hits, tuple(sorted(stale)), False, missing)
