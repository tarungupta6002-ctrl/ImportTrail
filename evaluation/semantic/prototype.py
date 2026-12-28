"""EXPERIMENT ONLY: server-side semantic fusion with Strong / Weak / None evidence confidence.

Nothing here is imported by the product. The prototype swaps the seed ranking that feeds the
production evidence builder; packing, redaction, freshness, digests and consent stay the
unmodified production code.

Trust model: the browser sends ``(chunk ID, score)`` pairs plus the snapshot they were computed
from. All of it is untrusted. The server drops everything when the snapshot differs, drops IDs
that are not fresh chunks of this repository, and bounds the scores. Client scores can reorder
candidates, but they never reach a confidence level without a relevance check that the server
computes from its own index.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
import math
from pathlib import Path
import re
from typing import Any, Literal

import importtrail.rag.graph_retrieval as graph_module
import importtrail.rag.qa as qa_module
from importtrail.rag.llm import LLMMessage
from importtrail.rag.retrieval import (
    _QUERY_TERMS,
    RetrievalHit,
    RetrievalReport,
    _concept_groups,
    _file_role_multiplier,
    _fresh_paths,
    _text_token_set,
    retrieve,
)

Level = Literal["strong", "weak", "none"]
MAX_CANDIDATES = 60
MAX_ID_CHARS = 256
GRADED_HITS = 6

WEAK_NOTICE = (
    "Evidence confidence: WEAK. The excerpts are only possibly related to the question. "
    "State this limitation first, describe only what the excerpts show, and if they do not "
    "answer the question say so and return citations as []."
)
WEAK_ANSWER_PREFIX = "Limited evidence: the retrieved code may not fully answer this question. "


@dataclass(frozen=True)
class Policy:
    """Tuned on development suites only; see README for the frozen values."""

    semantic_weight: float = 1.0
    lexical_weight: float = 1.0  # 0 only for the semantic-only comparison
    cosine_cap: float = 0.40   # a client score cannot count for more than this
    support_weight: float = 0.40
    strong: float = 0.50
    weak: float = 0.45
    verify: float = 0.20       # minimum server-computed support for weak evidence
    graph: Literal["never", "always", "selective"] = "selective"
    graph_seeds: int = 4       # leaves room in the six evidence slots for related files


@dataclass(frozen=True)
class Assessment:
    """Server-side signals behind one confidence decision."""

    level: Level
    lexical_ok: bool
    top_cosine: float | None
    support: float
    accepted: int
    rejected: int


# Questions about relations between files rather than about one implementation.
_STRUCTURAL_RE = re.compile(
    r"\b(?:who|what|which)\s+(?:\w+\s+){0,3}(?:calls?|uses?|imports?|depends?|consumes?)\b"
    r"|\b(?:callers?|dependents?|dependenc(?:y|ies)|importers?|usages?)\b"
    r"|\bdepends?\s+on\b|\bimpact\b|\bbreaks?\b"
    r"|\b(?:architecture|end[- ]to[- ]end|pipeline|wired?|plugged|interact\w*|connect(?:s|ed)?)\b"
    r"|\bflows?\s+(?:from|through|to|between)\b|\b(?:from\s+.+\s+(?:to|until|into)\s+)"
    r"|\bacross\b|\bbetween\b.+\band\b|\bfit\s+together\b",
    re.IGNORECASE,
)


def is_structural(question: str) -> bool:
    """Return whether related files are likely part of the answer."""
    return bool(_STRUCTURAL_RE.search(question))


def sanitize_candidates(
    raw: Iterable[Any], fresh_ids: Iterable[str], *, same_snapshot: bool,
) -> tuple[list[tuple[str, float]], int]:
    """Keep bounded, finite, deduplicated scores for chunks that exist in this repository."""
    items = list(raw)
    if not same_snapshot:
        return [], len(items)
    known = fresh_ids if isinstance(fresh_ids, (set, dict)) else set(fresh_ids)
    kept: dict[str, float] = {}
    for item in items[:MAX_CANDIDATES]:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            continue
        chunk_id, score = item
        if (not isinstance(chunk_id, str) or len(chunk_id) > MAX_ID_CHARS or chunk_id in kept
                or isinstance(score, bool) or not isinstance(score, (int, float))
                or not math.isfinite(score) or chunk_id not in known):
            continue
        kept[chunk_id] = min(1.0, max(-1.0, float(score)))
    return sorted(kept.items(), key=lambda pair: (-pair[1], pair[0])), len(items) - len(kept)


class _Verifier:
    """Independent relevance: IDF share of the question's informative concepts in a chunk."""

    def __init__(self, query: str, chunks: dict[str, Any]) -> None:
        self.groups, _labels = _concept_groups(query)
        self.tokens = {
            chunk_id: _chunk_tokens(chunk.path, chunk.name or "", chunk.text[:4500])
            for chunk_id, chunk in chunks.items()
        }
        total = max(1, len(chunks))
        frequency = [sum(bool(group & tokens) for tokens in self.tokens.values())
                     for group in self.groups]
        self.idf = [math.log((1 + total) / (1 + count)) + 1 for count in frequency]
        self.informative = [2 * count < total for count in frequency]
        self.total = sum(self.idf) or 1.0

    def support(self, chunk_id: str) -> float:
        tokens = self.tokens[chunk_id]
        return sum(weight for group, weight, useful in
                   zip(self.groups, self.idf, self.informative)
                   if useful and group & tokens) / self.total


_TOKEN_CACHE: dict[tuple[str, str, str], frozenset[str]] = {}


def _chunk_tokens(path: str, name: str, text: str) -> frozenset[str]:
    key = (path, name, text)
    cached = _TOKEN_CACHE.get(key)
    if cached is None:
        if len(_TOKEN_CACHE) > 20_000:
            _TOKEN_CACHE.clear()
        cached = _TOKEN_CACHE[key] = frozenset(_text_token_set(f"{path} {name} {text}"))
    return cached


def fuse(
    index: Any, query: str, raw_candidates: Iterable[Any], *, same_snapshot: bool,
    policy: Policy, limit: int,
) -> tuple[RetrievalReport, Assessment]:
    """Rank lexical and semantic candidates together and grade the resulting evidence."""
    lexical = retrieve(index, query, mode="lexical", limit=MAX_CANDIDATES, filter_stop_words=True)
    lexical_ok = bool(retrieve(index, query, mode="lexical", limit=1, filter_stop_words=True,
                               require_coverage=True).hits)
    with index.snapshot():
        files, all_chunks = index.list_files(), index.list_chunks()
    fresh, stale = _fresh_paths(Path(index.metadata.repository_root), files)
    chunks = {chunk.id: chunk for chunk in all_chunks if chunk.path in fresh}
    stale_files = tuple(sorted(stale))
    candidates, rejected = sanitize_candidates(raw_candidates, chunks, same_snapshot=same_snapshot)

    if lexical.configuration_stale:
        return lexical, Assessment("none", False, None, 0.0, 0, rejected)

    scores: dict[str, float] = {}
    if lexical.hits and policy.lexical_weight:
        best = lexical.hits[0].lexical_score or 1.0
        scores = {hit.chunk.id: policy.lexical_weight * (hit.lexical_score or 0.0) / best
                  for hit in lexical.hits}
    if candidates:
        words = {token.lower() for token in _QUERY_TERMS.findall(query)}
        roles = {chunks[cid].path: 0.0 for cid, _ in candidates}
        roles = {path: min(1.15, _file_role_multiplier(path, words)) for path in roles}
        adjusted = {cid: score * roles[chunks[cid].path] for cid, score in candidates}
        high, low = max(adjusted.values()), min(adjusted.values())
        for cid, value in adjusted.items():
            scores[cid] = scores.get(cid, 0.0) + policy.semantic_weight * (
                (value - low) / (high - low) if high > low else 1.0)
    order = sorted((cid for cid in scores if cid in chunks), key=lambda cid: (-scores[cid], cid))

    top_cosine = candidates[0][1] if candidates else None
    support = 0.0
    if order and top_cosine is not None:
        verifier = _Verifier(query, chunks)
        support = max(verifier.support(cid) for cid in _distinct(order, chunks, GRADED_HITS))
    level = grade(lexical_ok, top_cosine, support, policy)
    assessment = Assessment(level, lexical_ok, top_cosine, support, len(candidates), rejected)
    if level == "none":
        return RetrievalReport(query, "lexical", (), stale_files, False, 0), assessment
    hits = tuple(
        RetrievalHit(chunks[cid], rank, scores[cid], None, None, None, None)
        for rank, cid in enumerate(order[:limit], 1))
    return RetrievalReport(query, "lexical", hits, stale_files, False, 0), assessment


def _distinct(order: list[str], chunks: dict[str, Any], limit: int) -> list[str]:
    """First chunk of each symbol, so windows of one long function count once."""
    kept: dict[tuple[str, str], str] = {}
    for cid in order:
        kept.setdefault((chunks[cid].path, chunks[cid].name or cid), cid)
        if len(kept) >= limit:
            break
    return list(kept.values())


def grade(lexical_ok: bool, top_cosine: float | None, support: float, policy: Policy) -> Level:
    """Combine independent signals; a client score alone can never raise confidence."""
    if top_cosine is None:
        return "strong" if lexical_ok else "none"   # production behaviour without semantics
    evidence = min(policy.cosine_cap, top_cosine) + policy.support_weight * support
    if lexical_ok and evidence >= policy.strong:
        return "strong"
    if evidence >= policy.weak and support >= policy.verify:
        return "weak"
    return "none"


@contextmanager
def _seeded(question: str, raw_candidates: Iterable[Any], same_snapshot: bool,
            policy: Policy, seen: list[Assessment]) -> Iterator[None]:
    """Feed fused seeds to the production evidence builder for one call."""
    candidates = list(raw_candidates)
    production_graph, production_retrieve = qa_module.retrieve_graph, graph_module.retrieve
    expand = policy.graph == "always" or (policy.graph == "selective" and is_structural(question))

    def seeds(index: Any, query: str, *, limit: int, **_: Any) -> RetrievalReport:
        report, assessment = fuse(index, query, candidates, same_snapshot=same_snapshot,
                                  policy=policy, limit=limit)
        seen.append(assessment)
        return report

    def run(index: Any, query: str, provider: Any = None, **options: Any) -> Any:
        if expand:
            return production_graph(index, query, provider,
                                    **{**options, "seed_limit": policy.graph_seeds})
        report = seeds(index, query, limit=options["limit"])
        hits = tuple(graph_module.GraphRetrievalHit(
            hit.chunk, hit.rank, hit.score, "hybrid_seed", hit.chunk.id, hit.rank, hit.score,
            (hit.chunk.path,), ()) for hit in report.hits)
        return graph_module.GraphRetrievalReport(
            query, options["direction"], 0, hits, report.stale_files, False, len(hits), 0)

    graph_module.retrieve, qa_module.retrieve_graph = seeds, run
    try:
        yield
    finally:
        graph_module.retrieve, qa_module.retrieve_graph = production_retrieve, production_graph


@dataclass(frozen=True)
class GradedPreview:
    """Production preview plus the confidence level the user must see before consenting."""

    preview: Any
    assessment: Assessment
    consent_digest: str | None
    notice: str | None

    @property
    def level(self) -> Level:
        return self.assessment.level if self.preview.status == "ready" else "none"


def _bind(preview: Any, level: Level) -> str | None:
    """Bind consent to the displayed confidence as well as to the evidence."""
    if preview.consent_digest is None:
        return None
    raw = f"{preview.consent_digest}\n{level}\n{WEAK_NOTICE if level == 'weak' else ''}"
    return sha256(raw.encode()).hexdigest()[:24]


def _budget(options: dict[str, Any]) -> dict[str, Any]:
    """Reserve room for the weak-evidence notice so the token limit still holds."""
    limit = options.get("max_input_tokens")
    if limit is None:
        return options
    return {**options, "max_input_tokens": limit - 2 * qa_module._estimate_tokens(WEAK_NOTICE)}


def preview(index: Any, question: str, candidates: Iterable[Any] = (), *,
            candidate_snapshot: str | None = None, policy: Policy = Policy(),
            **options: Any) -> GradedPreview:
    """Preview graded evidence; candidates from another snapshot fall back to keywords."""
    seen: list[Assessment] = []
    same = candidate_snapshot == qa_module.compute_snapshot_id(index)
    with _seeded(question, candidates, same, policy, seen):
        result = qa_module.preview_codebase_evidence(
            index, question, None, retrieval="lexical_graph", **_budget(options))
    assessment = seen[-1] if seen else Assessment("none", False, None, 0.0, 0, 0)
    if result.status != "ready":
        assessment = replace(assessment, level="none")
    level = assessment.level
    return GradedPreview(result, assessment, _bind(result, level),
                         WEAK_NOTICE if level == "weak" else None)


class _NoticeLLM:
    """Add the limitation to the instructions, never to the untrusted evidence payload."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.name, self.model, self.is_remote = inner.name, inner.model, inner.is_remote

    def generate(self, messages: list[LLMMessage]) -> str:
        system, *rest = messages
        return self.inner.generate(
            [replace(system, content=f"{system.content} {WEAK_NOTICE}"), *rest])


def ask(index: Any, question: str, llm: Any, candidates: Iterable[Any] = (), *,
        candidate_snapshot: str | None, expected: GradedPreview, policy: Policy = Policy(),
        **options: Any) -> tuple[Any, Level]:
    """Answer only from evidence, confidence and consent identical to the preview."""
    candidates = list(candidates)
    current = preview(index, question, candidates, candidate_snapshot=candidate_snapshot,
                      policy=policy, provider=llm.name, model=llm.model, **options)
    if current.consent_digest != expected.consent_digest or current.level != expected.level:
        raise qa_module.ConsentMismatchError("Evidence or confidence changed since the preview")
    weak = current.level == "weak"
    seen: list[Assessment] = []
    same = candidate_snapshot == qa_module.compute_snapshot_id(index)
    with _seeded(question, candidates, same, policy, seen):
        report = qa_module.ask_codebase(
            index, question, None, _NoticeLLM(llm) if weak else llm, retrieval="lexical_graph",
            expected_snapshot_id=current.preview.snapshot_id,
            expected_evidence_digest=current.preview.evidence_digest,
            expected_consent_digest=current.preview.consent_digest, **_budget(options))
    if weak and getattr(report, "answer", None):
        report = replace(report, answer=WEAK_ANSWER_PREFIX + report.answer)
    return report, current.level
