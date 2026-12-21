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
_CAMEL_BOUNDARY = re.compile(r"([a-z0-9])([A-Z])|([A-Z]+)([A-Z][a-z])")
_STOP_WORDS = frozenset({
    "a", "about", "an", "and", "app", "application", "are", "as", "at", "be",
    "been", "being", "by", "can", "code", "codebase", "could", "did", "do",
    "does", "done", "file", "files", "find", "for", "from", "get", "got",
    "had", "has", "have", "how", "implemented", "in", "into", "is", "it",
    "its", "make", "makes", "me", "not", "of", "on", "or", "our", "repo",
    "repository", "should", "show", "tell", "that", "the", "these", "this",
    "those", "to", "us", "used", "using", "was", "we", "were", "what",
    "when", "where", "which", "who", "why", "will", "with", "work", "works",
    "would", "you", "your",
})
_KIND_BONUS = {"function": 1.35, "method": 1.3, "class": 1.25, "module": 0.9}


def _split_identifier(token: str) -> list[str]:
    """Split camelCase, PascalCase, and snake_case tokens into lowercase words."""
    spaced = _CAMEL_BOUNDARY.sub(lambda m: f"{m.group(1) or m.group(3)} {m.group(2) or m.group(4)}", token)
    parts = [part.lower() for part in spaced.replace("_", " ").split() if part]
    return parts or ([token.lower()] if token else [])


def extract_query_terms(query: str) -> tuple[str, ...]:
    """Extract deduplicated search terms, splitting identifiers and dropping stop words."""
    raw = _QUERY_TERMS.findall(query)
    if not raw:
        return ()
    ordered: list[str] = []
    seen: set[str] = set()
    for token in raw:
        low = token.lower()
        if low in _STOP_WORDS:
            continue
        if len(low) >= 2 and low not in seen:
            seen.add(low)
            ordered.append(token)
        for part in _split_identifier(token):
            if part not in _STOP_WORDS and len(part) >= 2 and part not in seen:
                seen.add(part)
                ordered.append(part)
        if len(ordered) >= 32:
            break
    if not ordered:
        # Pure stop-word queries should yield no terms for lexical QA gating.
        return ()
    return tuple(ordered[:32])


def _chunk_tokens(chunk: Chunk) -> set[str]:
    tokens: set[str] = set()
    for raw in _QUERY_TERMS.findall(f"{chunk.name or ''} {chunk.path} {chunk.text}"):
        tokens.add(raw.lower())
        tokens.update(_split_identifier(raw))
    return tokens


def _min_lexical_matches(raw_term_count: int) -> int:
    if raw_term_count <= 1:
        return 1
    if raw_term_count <= 3:
        return min(2, raw_term_count)
    return max(2, (raw_term_count + 1) // 2)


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


def _fts_query(query: str, *, terms: tuple[str, ...] | None = None) -> str:
    """Turn user text into literal FTS terms, never into FTS syntax."""
    selected = terms if terms is not None else tuple(_QUERY_TERMS.findall(query)[:32])
    return " OR ".join(f'"{term}"' for term in selected[:32])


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
    try:
        resolved_root = root.resolve(strict=True)
    except (OSError, RuntimeError):
        return valid, {file.path for file in files}
    for file in files:
        path = resolved_root / file.path
        try:
            if path.resolve(strict=True).relative_to(resolved_root) != Path(file.path):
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
             rrf_k: int = 60, filter_stop_words: bool = False,
             require_coverage: bool = False) -> RetrievalReport:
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
            terms = extract_query_terms(query) if (filter_stop_words or mode == "lexical") else None
            match = _fts_query(query, terms=terms)
            fts_scores: dict[str, float] = {}
            if match:
                fts_scores = {
                    chunk_id: score for chunk_id, score in index.lexical_matches(match)
                    if chunk_id in chunks
                }
            if mode == "lexical" and filter_stop_words:
                term_set = tuple(dict.fromkeys(t.lower() for t in (terms or ())))
                # Also match split camelCase/snake_case identifiers for natural questions.
                if term_set:
                    # Distinct root concepts (don't double-count "serverHealth" + "server" + "health").
                    raw_concepts = tuple(dict.fromkeys(
                        tok.lower() for tok in _QUERY_TERMS.findall(query)
                        if tok.lower() not in _STOP_WORDS and len(tok) >= 2
                    ))
                    concept_groups = [
                        {tok, *_split_identifier(tok)} - _STOP_WORDS
                        for tok in raw_concepts
                    ] or [{t} for t in term_set]
                    min_needed = _min_lexical_matches(len(concept_groups)) if require_coverage else 1
                    ranked: list[tuple[str, float]] = []
                    for chunk_id, chunk in chunks.items():
                        toks = _chunk_tokens(chunk)
                        matched_concepts = sum(1 for group in concept_groups if group & toks)
                        if matched_concepts < min_needed:
                            continue
                        name_toks = (
                            {chunk.name.lower(), *_split_identifier(chunk.name)}
                            if chunk.name else set()
                        )
                        name_hits = sum(1 for group in concept_groups if group & name_toks)
                        coverage = matched_concepts / len(concept_groups)
                        bm25_val = max(0.0, fts_scores.get(chunk_id, 0.0))
                        kind_mult = _KIND_BONUS.get(chunk.kind, 1.0)
                        if chunk.kind == "module" and len(chunk.text) > 1500:
                            kind_mult *= 0.65
                        elif len(chunk.text) > 4000:
                            # Prefer focused functions/classes over huge component bodies.
                            kind_mult *= 0.6
                        # Prefer direct file source over test files when otherwise similar.
                        lower_path = chunk.path.lower()
                        is_test = (
                            ".test." in lower_path or ".spec." in lower_path
                            or lower_path.startswith("tests/") or "/tests/" in lower_path
                        )
                        test_mult = 0.72 if is_test else 1.0
                        combined = (
                            (bm25_val + 2.0 * coverage + 1.5 * name_hits + 0.5 * matched_concepts)
                            * kind_mult
                            * test_mult
                        )
                        if combined > 0:
                            ranked.append((chunk_id, combined))
                    ranked.sort(key=lambda item: (-item[1], item[0]))
                    lexical = ranked
            elif fts_scores:
                lexical = sorted(fts_scores.items(), key=lambda item: (-item[1], item[0]))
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
