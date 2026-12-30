"""Server-side fusion of optional browser similarity scores with Strong/Weak/None grading.

The browser may send ``(chunk ID, similarity)`` pairs plus the index snapshot they were computed
from. All of it is untrusted: it can reorder candidates, but only relevance that the server
computes from its own index can raise the evidence to a level that permits an AI answer.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal

from importtrail.ml.models import Chunk
from importtrail.rag.config import experimental_retrieval_enabled
from importtrail.rag.retrieval import (
    _QUERY_TERMS,
    _concept_groups,
    _file_role_multiplier,
    _fresh_paths,
    _token_forms,
    retrieve,
)
from importtrail.rag.storage import SQLiteIndex

Confidence = Literal["strong", "weak", "none"]
FallbackReason = Literal["snapshot_mismatch", "no_valid_candidates"]
MAX_SEMANTIC_CANDIDATES = 60
_MAX_ID_CHARS = 256
_GRADED_SYMBOLS = 6
# Frozen on development suites before the holdout run; see evaluation/semantic/README.md.
_COSINE_CAP = 0.40      # a browser score can never count for more than this
_SUPPORT_WEIGHT = 0.40
_STRONG = 0.50
_WEAK = 0.45
_MIN_WEAK_SUPPORT = 0.20
# Experimental multi-signal grade, fitted on holdout4 and holdout5; see evaluation/retrieval_v2.
_SIGNAL_STRONG = 0.27
_SIGNAL_WEAK = 0.21
_ABSENT_WEIGHT = 0.20


@dataclass(frozen=True, slots=True)
class SemanticCandidates:
    """Untrusted browser similarity scores and the index snapshot they claim to describe."""

    snapshot_id: str
    scores: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class SemanticAssessment:
    """How browser scores were used; ``confidence`` is None when keyword rules applied instead."""

    confidence: Confidence | None
    accepted: int
    rejected: int
    fallback_reason: FallbackReason | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON payload shown next to the evidence."""
        return {
            "applied": self.fallback_reason is None,
            "confidence": self.confidence,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "fallback_reason": self.fallback_reason,
        }


@dataclass(frozen=True, slots=True)
class FusionResult:
    """Ranked chunks that passed the confidence gate."""

    chunks: tuple[Chunk, ...]
    stale_files: tuple[str, ...]
    configuration_stale: bool
    assessment: SemanticAssessment


def sanitize_scores(raw: Iterable[Any], known_ids: Collection[str]) -> tuple[list[tuple[str, float]], int]:
    """Keep bounded, finite, unique scores for known chunks; also return how many were dropped."""
    items = list(raw)
    kept: dict[str, float] = {}
    for item in items[:MAX_SEMANTIC_CANDIDATES]:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            continue
        chunk_id, score = item
        if (not isinstance(chunk_id, str) or len(chunk_id) > _MAX_ID_CHARS or chunk_id in kept
                or isinstance(score, bool) or not isinstance(score, (int, float))
                or not math.isfinite(score) or chunk_id not in known_ids):
            continue
        kept[chunk_id] = min(1.0, max(-1.0, float(score)))
    return sorted(kept.items(), key=lambda pair: (-pair[1], pair[0])), len(items) - len(kept)


def grade(lexical_ok: bool, top_cosine: float, support: float) -> Confidence:
    """Grade evidence so that a browser score alone can never raise confidence.

    Strong needs the server's own keyword answerability check; weak needs independently
    computed vocabulary support.
    """
    evidence = min(_COSINE_CAP, top_cosine) + _SUPPORT_WEIGHT * support
    if lexical_ok and evidence >= _STRONG:
        return "strong"
    if evidence >= _WEAK and support >= _MIN_WEAK_SUPPORT:
        return "weak"
    return "none"


class ConceptTable:
    """Which informative question concepts each chunk expresses, weighted by rarity."""

    def __init__(self, query: str, chunks: Collection[Chunk]) -> None:
        self.groups, _labels = _concept_groups(query)
        self._forms: dict[str, int] = {}  # source token -> bitmask of the concepts it expresses
        self.masks = {chunk.id: self.mask(chunk) for chunk in chunks}
        self.frequency = [sum(mask >> position & 1 for mask in self.masks.values())
                          for position in range(len(self.groups))]
        total = len(self.masks)
        self.idf = [math.log((1 + total) / (1 + count)) + 1 for count in self.frequency]
        self._whole = sum(self.idf) or 1.0
        self._informative = sum(1 << position for position, count in enumerate(self.frequency)
                                if 2 * count < total)

    def mask(self, chunk: Chunk) -> int:
        """Return a bitmask of the question concepts this chunk expresses."""
        found = 0
        for token in set(_QUERY_TERMS.findall(f"{chunk.path} {chunk.name or ''} {chunk.text[:4500]}")):
            mask = self._forms.get(token)
            if mask is None:
                forms = _token_forms(token)
                mask = self._forms[token] = sum(
                    1 << position for position, group in enumerate(self.groups) if group & forms)
            found |= mask
        return found

    def weight(self, mask: int) -> float:
        """IDF-weighted share of the question's informative concepts in a bitmask."""
        mask &= self._informative
        return sum(value for position, value in enumerate(self.idf) if mask >> position & 1) / self._whole

    def support(self, chunk_id: str) -> float:
        """Share of the question that one chunk covers."""
        return self.weight(self.masks[chunk_id])

    def absent(self) -> float:
        """Share of the question that no chunk in the repository mentions."""
        return sum(value for value, count in zip(self.idf, self.frequency) if not count) / self._whole


def concept_table(query: str, chunks: Collection[Chunk]) -> ConceptTable:
    """Tokenize the chunks once for every concept measure a question needs."""
    return ConceptTable(query, chunks)


def grade_signals(lexical_ok: bool, keyword_cosine: float, support: float, absent: float) -> Confidence:
    """Experimental grade that combines independent signals instead of requiring each one.

    ``keyword_cosine`` is the best browser score among the server's own leading keyword hits, so
    both searches must point at the same code. Strong still needs the server's keyword check. ``absent`` lowers the grade when the question uses
    words found nowhere in the repository. As in ``grade``, a browser score is capped and cannot
    authorize an answer without the server-side floor.
    """
    evidence = min(_COSINE_CAP, keyword_cosine) - _ABSENT_WEIGHT * absent
    if lexical_ok and evidence >= _SIGNAL_STRONG:
        return "strong"
    if evidence >= _SIGNAL_WEAK and support >= _MIN_WEAK_SUPPORT:
        return "weak"
    return "none"


def _leading_symbols(order: list[str], chunks: dict[str, Chunk]) -> list[str]:
    """First chunk of each leading symbol, so windows of one long function count once."""
    kept: dict[tuple[str, str], str] = {}
    for chunk_id in order:
        chunk = chunks[chunk_id]
        kept.setdefault((chunk.path, chunk.name or chunk_id), chunk_id)
        if len(kept) >= _GRADED_SYMBOLS:
            break
    return list(kept.values())


def fuse_semantic_candidates(
    index: SQLiteIndex, query: str, candidates: SemanticCandidates, *, snapshot_id: str, limit: int,
) -> FusionResult:
    """Rank keyword and browser candidates together, then grade the resulting evidence.

    A result with a ``fallback_reason`` carries no chunks: the caller must use the ordinary
    keyword path, exactly as if no scores had been sent.
    """
    def fallback(reason: FallbackReason, rejected: int) -> FusionResult:
        return FusionResult((), (), False, SemanticAssessment(None, 0, rejected, reason))

    if candidates.snapshot_id != snapshot_id:
        return fallback("snapshot_mismatch", len(candidates.scores))
    with index.snapshot():
        files, all_chunks = index.list_files(), index.list_chunks()
    fresh, stale = _fresh_paths(Path(index.metadata.repository_root), files)
    chunks = {chunk.id: chunk for chunk in all_chunks if chunk.path in fresh}
    scores, rejected = sanitize_scores(candidates.scores, chunks)
    if not scores:
        return fallback("no_valid_candidates", rejected)

    stale_files = tuple(sorted(stale))
    # The browser-score gate stays strict: it counts every word, filler included.
    lexical = retrieve(index, query, mode="lexical", ignore_filler=False, limit=MAX_SEMANTIC_CANDIDATES,
                       filter_stop_words=True)
    if lexical.configuration_stale:
        return FusionResult((), stale_files, True, SemanticAssessment("none", len(scores), rejected))
    lexical_ok = bool(retrieve(index, query, mode="lexical", ignore_filler=False, limit=1, filter_stop_words=True,
                               require_coverage=True).hits)

    fused: dict[str, float] = {}
    if lexical.hits:
        best = lexical.hits[0].lexical_score or 1.0
        fused = {hit.chunk.id: (hit.lexical_score or 0.0) / best for hit in lexical.hits}
    words = {token.lower() for token in _QUERY_TERMS.findall(query)}
    adjusted = {
        chunk_id: score * min(1.15, _file_role_multiplier(chunks[chunk_id].path, words))
        for chunk_id, score in scores
    }
    high, low = max(adjusted.values()), min(adjusted.values())
    for chunk_id, value in adjusted.items():
        fused[chunk_id] = fused.get(chunk_id, 0.0) + (
            (value - low) / (high - low) if high > low else 1.0)
    order = sorted((chunk_id for chunk_id in fused if chunk_id in chunks),
                   key=lambda chunk_id: (-fused[chunk_id], chunk_id))

    table = concept_table(query, chunks.values())
    support = max(table.support(chunk_id) for chunk_id in _leading_symbols(order, chunks))
    if experimental_retrieval_enabled():
        # Forged scores control the fused order and every similarity, so the combined signals may
        # not authorize what the established rule could not authorize under any scores.
        ceiling = grade(lexical_ok, _COSINE_CAP, support)
        leading = [hit.chunk.id for hit in lexical.hits[:_GRADED_SYMBOLS]]
        support = max([support, *(table.support(chunk_id) for chunk_id in leading if chunk_id in chunks)])
        similarity = dict(scores)
        keyword_cosine = max((similarity.get(chunk_id, 0.0) for chunk_id in leading), default=0.0)
        confidence = grade_signals(lexical_ok, keyword_cosine, support, table.absent())
        if confidence == "strong" and ceiling != "strong":
            confidence = "weak"
    else:
        confidence = grade(lexical_ok, scores[0][1], support)
    return FusionResult(
        () if confidence == "none" else tuple(chunks[chunk_id] for chunk_id in order[:limit]),
        stale_files, False, SemanticAssessment(confidence, len(scores), rejected))
