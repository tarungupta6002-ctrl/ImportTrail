"""Read-only, bounded, opt-in Detailed Wiki (DW-6.1) retrieval hints for AI Chat (Phase DW-7.3).

Design invariants:
- Strictly opt-in via ``IMPORTTRAIL_WIKI_DETAILED_HINTS=1`` (OFF by default).
- ZERO automatic Wiki building, ZERO AI generation, ZERO paid provider calls.
- Primary authority remains live repository source code + verified AST/call graph.
- Validates ``(repo, commit_sha, fingerprint, resolver, structure_version)`` before trusting
  any cached entry; rejects stale, corrupted, malformed, or cross-repo entries cleanly.
- Stores ONLY a compact, source-code-free hint index in a bounded in-memory LRU
  (``_MAX_CACHED_INDEXES = 4``) so large Wikis are never decompressed per chat question.
- Optional tertiary AI prose summaries are kept strictly separate and tagged untrusted.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
import re
import threading
import time
from typing import Any

from importtrail.rag import wiki, wiki_v2_cache
from importtrail.rag.config import detailed_wiki_hints_enabled
from importtrail.rag.retrieval import _MULTILINGUAL_FILLER, _STOP_WORDS, _concept_groups, _token_forms
from importtrail.rag.storage import SQLiteIndex
from importtrail.resolver import RESOLVER_VERSION

_MAX_CACHED_INDEXES = 4
_MAX_MISS_ENTRIES = 64
_MISS_TTL_SECONDS = 30.0
_MAX_HINT_FILES = 6
_MAX_HINT_EDGES = 8
_MAX_AI_SUMMARIES = 2
_MAX_AI_SUMMARY_CHARS = 500
_MIN_MATCH_SCORE = 1.6
_MIN_GAP_CONFIDENCE = 0.55
_MIN_CONCEPT_COVERAGE = 0.72
_DOC_OR_TYPE_INTENT_RE = re.compile(
    r"\b(?:types?|interfaces?|schema|readme|docs?|documentation|comments?|config|configuration|env)\b",
    re.IGNORECASE,
)
_FLOW_INTENT_RE = re.compile(
    r"\b(?:flow|workflow|architecture|lifecycle|pipeline|chain|end[- ]to[- ]end|connects?|calls?|callers?|callees?|how does|kaise)\b",
    re.IGNORECASE,
)

# Generic hierarchy/domain labels that should never dominate feature matching.
_GENERIC_FEATURE_LABELS = frozenset({
    "overview", "architecture", "core", "core modules", "infrastructure", "utils",
    "utilities", "components", "ui", "user interface", "general", "common", "shared",
    "helpers", "misc", "other", "features", "features & apis", "data layer", "types",
    "configuration", "config", "scripts", "lib", "src", "app", "index",
})
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_CALLER_QUERY_RE = re.compile(
    r"\b(?:who calls|callers?|dependents?|consumers?|importers?|impact of|breaks? if|usages? of)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class FeatureHintEntry:
    """Compact deterministic metadata for one Detailed Wiki feature/subfeature page."""

    page_id: str
    title: str
    domain: str
    level: int
    files: tuple[str, ...]
    shared_files: tuple[str, ...]
    routes: tuple[str, ...]
    symbols: tuple[str, ...]
    title_tokens: frozenset[str]
    meta_tokens: frozenset[str]
    is_generic_label: bool


@dataclass(frozen=True, slots=True)
class CompactWikiHintIndex:
    """Bounded, source-code-free retrieval index derived once from a DW-6.1 structure cache."""

    repo: str
    commit_sha: str
    fingerprint: str
    resolver: str
    features: tuple[FeatureHintEntry, ...]
    verified_neighbors: dict[str, tuple[str, ...]]
    schema_files: tuple[str, ...]
    route_files: dict[str, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class WikiHintResult:
    """Bounded deterministic secondary hints plus optional tertiary untrusted AI summaries."""

    status: str  # "disabled" | "miss" | "hit" | "low_confidence" | "error"
    cache_hit: bool
    matched_features: tuple[str, ...] = ()
    hint_files: tuple[str, ...] = ()
    edge_files: tuple[str, ...] = ()
    route_hints: tuple[str, ...] = ()
    schema_files: tuple[str, ...] = ()
    confidence: float = 0.0
    ai_summaries: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class EvidenceGap:
    """Generic assessment of whether primary retrieval has an evidence gap worth filling."""

    should_consult: bool
    reasons: tuple[str, ...]
    concept_coverage: float
    has_impl_def: bool
    has_verified_link: bool
    relevant_excerpts: int
    chain_gap_files: tuple[str, ...] = ()


_INDEX_LOCK = threading.Lock()
_INDEX_LRU: OrderedDict[tuple[str, str, str, str], CompactWikiHintIndex] = OrderedDict()
_MISS_LRU: OrderedDict[tuple[str, str, str, str], float] = OrderedDict()


def clear_hint_cache() -> None:
    """Clear both positive and negative bounded hint caches (used by tests and cleanup)."""
    with _INDEX_LOCK:
        _INDEX_LRU.clear()
        _MISS_LRU.clear()


def invalidate_hint_cache(repo: str, commit_sha: str | None = None) -> None:
    """Drop positive and negative cache entries for a repo (or specific commit) after writes."""
    with _INDEX_LOCK:
        for cache in (_INDEX_LRU, _MISS_LRU):
            stale_keys = [
                key for key in cache
                if key[0] == repo and (commit_sha is None or key[1] == commit_sha)
            ]
            for key in stale_keys:
                del cache[key]


def hint_cache_size() -> int:
    """Current number of compact hint indexes held in memory."""
    with _INDEX_LOCK:
        return len(_INDEX_LRU)


def hint_miss_cache_size() -> int:
    """Current number of negative (miss/stale/corrupt) cache entries held in memory."""
    with _INDEX_LOCK:
        return len(_MISS_LRU)


def _norm_tokens(text: str) -> frozenset[str]:
    out: set[str] = set()
    for raw in _TOKEN_RE.findall(text):
        low = raw.lower()
        if len(low) < 2 or low in _STOP_WORDS or low in _MULTILINGUAL_FILLER:
            continue
        out.update(_token_forms(raw))
    out -= _STOP_WORDS
    out -= _MULTILINGUAL_FILLER
    return frozenset(out)


def _extract_symbols_from_page(page: Mapping[str, Any]) -> tuple[str, ...]:
    syms: list[str] = []
    seen: set[str] = set()
    for sec in page.get("sections") or ():
        tbl = sec.get("table")
        if not isinstance(tbl, Mapping):
            continue
        for row in (tbl.get("rows") or ())[:40]:
            if not isinstance(row, Mapping):
                continue
            for key in ("symbol", "name", "handler", "entity"):
                val = row.get(key)
                if isinstance(val, str) and 2 <= len(val) <= 80 and val not in seen:
                    seen.add(val)
                    syms.append(val)
            if len(syms) >= 32:
                return tuple(syms)
    return tuple(syms)


def _compile_hint_index(
    *,
    repo: str,
    commit_sha: str,
    fingerprint: str,
    structure: Mapping[str, Any],
) -> CompactWikiHintIndex:
    features: list[FeatureHintEntry] = []
    schema_files: set[str] = set()
    route_files: dict[str, set[str]] = {}
    for page in structure.get("pages") or ():
        if not isinstance(page, Mapping):
            continue
        title = str(page.get("title") or "").strip()
        domain = str(page.get("domain") or "").strip()
        files = tuple(str(p).replace("\\", "/") for p in (page.get("files") or ()) if isinstance(p, str))
        shared = tuple(str(p).replace("\\", "/") for p in (page.get("shared_files") or ()) if isinstance(p, str))
        routes = tuple(str(r) for r in (page.get("routes") or ()) if isinstance(r, str))
        symbols = _extract_symbols_from_page(page)
        title_low = title.lower()
        is_generic = title_low in _GENERIC_FEATURE_LABELS or (
            str(page.get("page_id") or "") in ("overview", "data-layer")
        )
        if str(page.get("page_id") or "") == "data-layer":
            schema_files.update(files)
        for r in routes:
            for fp in files[:4]:
                route_files.setdefault(r, set()).add(fp)
        title_toks = _norm_tokens(title)
        meta_toks = _norm_tokens(
            " ".join((*files[:12], *routes[:8], *symbols[:16], domain))
        )
        features.append(
            FeatureHintEntry(
                page_id=str(page.get("page_id") or ""),
                title=title,
                domain=domain,
                level=int(page.get("level") or 2),
                files=files,
                shared_files=shared,
                routes=routes,
                symbols=symbols,
                title_tokens=title_toks,
                meta_tokens=meta_toks,
                is_generic_label=is_generic,
            )
        )

    neighbors: dict[str, set[str]] = {}
    for edge in structure.get("edges") or ():
        if not isinstance(edge, (list, tuple)) or len(edge) < 3:
            continue
        src = str(edge[0]).replace("\\", "/")
        tgt = str(edge[1]).replace("\\", "/")
        kind = str(edge[2])
        if not src or not tgt or src == tgt:
            continue
        # Preserve only explicit static dependency/call/route/middleware/schema links.
        if kind in ("call", "import", "http_route", "schema_ref", "reexport", "middleware"):
            neighbors.setdefault(src, set()).add(tgt)
            neighbors.setdefault(tgt, set()).add(src)

    return CompactWikiHintIndex(
        repo=repo,
        commit_sha=commit_sha,
        fingerprint=fingerprint,
        resolver=RESOLVER_VERSION,
        features=tuple(features),
        verified_neighbors={k: tuple(sorted(v)[:_MAX_HINT_EDGES]) for k, v in neighbors.items()},
        schema_files=tuple(sorted(schema_files)),
        route_files={k: tuple(sorted(v)[:4]) for k, v in route_files.items()},
    )


def _load_hint_index(
    repo: str,
    commit_sha: str,
    fingerprint: str,
) -> tuple[CompactWikiHintIndex | None, bool]:
    """Fetch bounded hint index from LRU, negative TTL cache, or DW-6.1 cache (read-only)."""
    lru_key = (repo, commit_sha, fingerprint, RESOLVER_VERSION)
    now = time.monotonic()
    with _INDEX_LOCK:
        cached = _INDEX_LRU.get(lru_key)
        if cached is not None:
            _INDEX_LRU.move_to_end(lru_key)
            return cached, True
        miss_ts = _MISS_LRU.get(lru_key)
        if miss_ts is not None:
            if now - miss_ts < _MISS_TTL_SECONDS:
                _MISS_LRU.move_to_end(lru_key)
                return None, True
            del _MISS_LRU[lru_key]
    try:
        found = wiki_v2_cache.get_structure(
            repo=repo,
            commit_sha=commit_sha,
            fingerprint=fingerprint,
            discovery_version=wiki_v2_cache.STRUCTURE_CACHE_VERSION,
            resolver=RESOLVER_VERSION,
        )
    except wiki_v2_cache.WikiV2CacheError:
        return None, False
    if found is None or not isinstance(found[0], Mapping) or not isinstance(found[0].get("pages"), list):
        with _INDEX_LOCK:
            _MISS_LRU[lru_key] = now
            _MISS_LRU.move_to_end(lru_key)
            while len(_MISS_LRU) > _MAX_MISS_ENTRIES:
                _MISS_LRU.popitem(last=False)
        return None, False
    structure, _matched_commit = found
    compiled = _compile_hint_index(
        repo=repo,
        commit_sha=commit_sha,
        fingerprint=fingerprint,
        structure=structure,
    )
    with _INDEX_LOCK:
        _MISS_LRU.pop(lru_key, None)
        _INDEX_LRU[lru_key] = compiled
        _INDEX_LRU.move_to_end(lru_key)
        while len(_INDEX_LRU) > _MAX_CACHED_INDEXES:
            _INDEX_LRU.popitem(last=False)
    return compiled, False


def detect_evidence_gap(
    question: str,
    candidates: Iterable[Any],
    hint_result: WikiHintResult,
    *,
    limit: int = 6,
) -> EvidenceGap:
    """Decide generically whether primary retrieval exhibits an evidence gap worth filling.

    Never relies solely on candidate count, never weakens the primary sufficiency gate,
    and avoids adding Wiki-derived candidates when existing evidence is strong and complete.
    """
    leading = list(candidates)[:max(limit, 1)]
    if not leading:
        return EvidenceGap(False, ("no_primary_candidates",), 0.0, False, False, 0, ())

    groups, _labels = _concept_groups(question)
    active_groups = [g for g in groups if not (g <= _MULTILINGUAL_FILLER)]
    q_all_toks = _norm_tokens(question)

    leading_paths = {item[0].path for item in leading}
    matched_group_idxs: set[int] = set()
    relevant_excerpts = 0
    has_impl_def = False
    has_verified_link = False
    top_name_overlap = 0

    for rank, item in enumerate(leading):
        chunk = item[0]
        if getattr(chunk, "kind", None) in ("function", "method", "class"):
            has_impl_def = True
        if len(item) >= 3 and item[2]:
            has_verified_link = True
        if len(item) >= 6 and item[5]:
            has_verified_link = True
        name_toks = _norm_tokens(chunk.name or "")
        body_toks = _norm_tokens((chunk.text or "")[:1500])
        combined = name_toks | body_toks
        if rank == 0:
            top_name_overlap = len(name_toks & q_all_toks)
        hit_any = False
        for idx, grp in enumerate(active_groups):
            if grp & combined:
                matched_group_idxs.add(idx)
                hit_any = True
        if hit_any or (not active_groups and (q_all_toks & combined)):
            relevant_excerpts += 1

    concept_cov = (len(matched_group_idxs) / len(active_groups)) if active_groups else 1.0
    if hint_result.status != "hit" or hint_result.confidence < _MIN_GAP_CONFIDENCE:
        return EvidenceGap(
            False, ("weak_or_absent_wiki_match",), round(concept_cov, 3),
            has_impl_def, has_verified_link, relevant_excerpts, (),
        )

    reasons: list[str] = []
    if len(active_groups) >= 2 and concept_cov < _MIN_CONCEPT_COVERAGE:
        reasons.append("low_concept_coverage")
    elif len(active_groups) == 1 and concept_cov < 1.0:
        reasons.append("low_concept_coverage")

    if not has_impl_def and not _DOC_OR_TYPE_INTENT_RE.search(question):
        reasons.append("missing_impl_definition")

    if relevant_excerpts < min(2, max(limit, 1)):
        reasons.append("insufficient_relevant_excerpts")

    if top_name_overlap == 0 and concept_cov < 0.85:
        reasons.append("ambiguous_candidates")

    # Feature-chain gap: matched Wiki feature spans multiple files, yet leading covers <2.
    feature_files = [p for p in (*hint_result.hint_files, *hint_result.schema_files) if p]
    covered_feature_files = leading_paths & set(feature_files)
    novel_feature = [p for p in feature_files if p not in leading_paths]
    novel_edges = [p for p in hint_result.edge_files if p not in leading_paths and p not in novel_feature]
    if len(feature_files) >= 2 and len(covered_feature_files) < 2 and novel_feature:
        reasons.append("incomplete_chain")

    if (
        (_FLOW_INTENT_RE.search(question) or len(feature_files) >= 2)
        and not has_verified_link
        and (novel_feature or novel_edges)
    ):
        reasons.append("missing_verified_relationship")

    # Prioritize novel files from the matched feature before broader edge neighbors.
    ordered_gaps = tuple(dict.fromkeys((*novel_feature, *novel_edges)))
    should = bool(reasons) and bool(ordered_gaps)
    return EvidenceGap(
        should_consult=should,
        reasons=tuple(reasons),
        concept_coverage=round(concept_cov, 3),
        has_impl_def=has_impl_def,
        has_verified_link=has_verified_link,
        relevant_excerpts=relevant_excerpts,
        chain_gap_files=ordered_gaps if should else (),
    )


def query_detailed_wiki_hints(
    index: SQLiteIndex,
    question: str,
    *,
    snapshot_id: str,
    valid_paths: set[str],
    seed_paths: Iterable[str] = (),
    model: str | None = None,
    include_ai_summaries: bool = False,
    force_enable: bool = False,
) -> WikiHintResult:
    """Return bounded read-only DW-6.1 retrieval hints for an already-accepted query.

    Never builds a Wiki, never calls an LLM, never exposes cross-repo entries, and
    returns ``status="disabled"`` unless ``IMPORTTRAIL_WIKI_DETAILED_HINTS=1`` (or explicit
    ``force_enable=True`` inside offline evaluation harnesses).
    """
    if not force_enable and not detailed_wiki_hints_enabled():
        return WikiHintResult(status="disabled", cache_hit=False)
    root = Path(index.metadata.repository_root)
    with index.snapshot():
        indexed = index.list_files()
    hashes = {f.path: f.content_hash for f in indexed}
    key = wiki.repository_key(root, snapshot_id)
    fp = wiki_v2_cache.manifest_fingerprint(hashes)
    hint_idx, mem_hit = _load_hint_index(key.repo, key.commit, fp)
    if hint_idx is None:
        return WikiHintResult(status="miss", cache_hit=False)

    groups, labels = _concept_groups(question)
    q_tokens = set().union(*groups) if groups else set()
    # Also include camelCase/snake_case sub-tokens so symbol queries like "calculateInvoice"
    # match human-readable feature titles ("Invoice Discount Calculation").
    q_tokens |= _norm_tokens(question)
    q_tokens -= _MULTILINGUAL_FILLER
    if not q_tokens:
        return WikiHintResult(status="low_confidence", cache_hit=mem_hit)
    q_raw_idents = {tok.lower() for tok in _TOKEN_RE.findall(question) if len(tok) >= 3}

    wants_callers = bool(_CALLER_QUERY_RE.search(question))
    scored: list[tuple[float, FeatureHintEntry]] = []
    for feat in hint_idx.features:
        title_overlap = len(q_tokens & feat.title_tokens)
        meta_overlap = len(q_tokens & feat.meta_tokens)
        sym_lows = {s.lower() for s in feat.symbols}
        exact_sym_hits = len(q_raw_idents & sym_lows)
        raw_score = 1.6 * title_overlap + 0.65 * meta_overlap + 2.2 * exact_sym_hits
        if feat.is_generic_label:
            raw_score *= 0.45
        if feat.level == 3:
            raw_score *= 1.08  # slightly favor specific subfeature over broad parent
        if raw_score >= _MIN_MATCH_SCORE:
            scored.append((raw_score, feat))
    scored.sort(key=lambda item: (-item[0], item[1].page_id))

    if not scored:
        return WikiHintResult(status="low_confidence", cache_hit=mem_hit)

    top_score = scored[0][0]
    chosen_feats = [feat for sc, feat in scored[:2] if sc >= top_score * 0.70]
    hint_files: list[str] = []
    seen_files: set[str] = set()
    route_hints: list[str] = []
    for feat in chosen_feats:
        for fp_item in feat.files:
            if fp_item in valid_paths and fp_item not in seen_files:
                seen_files.add(fp_item)
                hint_files.append(fp_item)
                if len(hint_files) >= _MAX_HINT_FILES:
                    break
        for r in feat.routes[:4]:
            if r not in route_hints:
                route_hints.append(r)
        if len(hint_files) >= _MAX_HINT_FILES:
            break

    # Verified static neighbor expansion around active seed paths (bounded fan-out).
    edge_files: list[str] = []
    edge_seen: set[str] = set(seen_files)
    seed_set = list(dict.fromkeys(seed_paths))[:4]
    for sp in seed_set:
        for nbr in hint_idx.verified_neighbors.get(sp, ()):
            if nbr in valid_paths and nbr not in edge_seen and nbr not in seed_set:
                edge_seen.add(nbr)
                edge_files.append(nbr)
                if len(edge_files) >= _MAX_HINT_EDGES:
                    break
        if len(edge_files) >= _MAX_HINT_EDGES:
            break
    # Only include caller-direction neighbors strongly when caller intent is present.
    if not wants_callers and len(edge_files) > 4:
        edge_files = edge_files[:4]

    ai_summaries: tuple[str, ...] = ()
    if include_ai_summaries and model and chosen_feats:
        try:
            sec_rows = wiki_v2_cache.list_sections_for_commit(
                repo=key.repo, commit_sha=key.commit, model=model
            )
        except wiki_v2_cache.WikiV2CacheError:
            sec_rows = {}
        collected: list[str] = []
        target_prefixes = tuple(f"{f.page_id}:" for f in chosen_feats)
        for sid, (body, _ck, row_res) in sorted(sec_rows.items()):
            if row_res != RESOLVER_VERSION or not sid.startswith(target_prefixes):
                continue
            summary = str(body.get("summary") or "").strip()
            if summary:
                summary = re.sub(r"\s*\[E[0-9]+\]", "", summary)[:_MAX_AI_SUMMARY_CHARS]
                collected.append(summary)
                if len(collected) >= _MAX_AI_SUMMARIES:
                    break
        ai_summaries = tuple(collected)

    return WikiHintResult(
        status="hit",
        cache_hit=mem_hit,
        matched_features=tuple(f.title for f in chosen_feats),
        hint_files=tuple(hint_files),
        edge_files=tuple(edge_files),
        route_hints=tuple(route_hints[:6]),
        schema_files=hint_idx.schema_files[:4] if any("schema" in l or "db" in l or "table" in l or "database" in l for l in labels) else (),
        confidence=round(min(1.0, top_score / 4.0), 3),
        ai_summaries=ai_summaries,
    )
