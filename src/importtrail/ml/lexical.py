"""Lightweight, dependency-free sparse TF-IDF similarity and deterministic clustering."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log, sqrt
import re
from typing import Any

from importtrail.ml.models import Chunk

LEXICAL_SIM_MODEL = "lexical-tfidf"
LEXICAL_SIM_REVISION = "sparse-2"
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])|([A-Z]+)([A-Z][a-z])")
_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "async", "at", "await", "be", "bool", "boolean",
    "by", "case", "catch", "class", "const", "default", "do", "else", "enum",
    "export", "extends", "false", "finally", "for", "from", "function", "get",
    "if", "implements", "import", "in", "index", "interface", "is", "it", "let",
    "new", "null", "number", "of", "on", "or", "private", "protected", "public",
    "readonly", "return", "set", "static", "string", "switch", "the", "this",
    "throw", "to", "true", "try", "type", "typeof", "undefined", "var", "void",
    "while", "with",
})
# Extra boilerplate tokens suppressed for clustering/labeling so groups reflect domain logic.
_CLUSTER_STOP_WORDS = _STOP_WORDS | frozenset({
    "any", "app", "array", "border", "button", "children", "classname", "clsx", "color",
    "component", "components", "console", "data", "div", "element", "err", "error",
    "event", "flex", "focus", "font", "gap", "grid", "hover", "href", "html", "http",
    "icon", "id", "img", "info", "input", "item", "items", "json", "jsx", "key", "label",
    "left", "length", "lib", "link", "list", "main", "map", "margin", "max", "min", "mjs",
    "mt", "mx", "my", "name", "next", "node", "none", "nullish", "object", "onclick",
    "onchange", "onsubmit", "padding", "page", "param", "params", "path", "pb", "pl",
    "pr", "prev", "promise", "props", "pt", "px", "py", "react", "record", "ref", "req",
    "res", "response", "result", "right", "route", "row", "section", "select", "self",
    "size", "slate", "sm", "span", "src", "state", "status", "style", "styles", "svg",
    "target", "text", "title", "top", "ts", "tsx", "uint", "unknown", "url", "use",
    "util", "utils", "val", "value", "values", "var", "white", "width", "xs", "zinc",
    "bg", "md", "lg", "xl", "flex", "rounded", "shadow", "space", "leading", "tracking",
    "gray", "neutral", "stone", "amber", "emerald", "rose", "indigo", "blue", "red",
    "green", "dark", "light", "auto", "full", "hidden", "inline", "block", "relative",
    "absolute", "fixed", "inset", "overflow", "cursor", "pointer", "disabled", "opacity",
    "transition", "duration", "aria", "role", "tab", "aria", "placeholder", "name",
    "center", "justify", "between", "bold", "semibold", "medium", "uppercase", "lowercase",
    "truncate", "whitespace", "nowrap", "shrink", "grow", "grid", "cols", "rows", "auto",
})
_SIMILARITY_WARNING = (
    "Lexical TF-IDF similarity reflects shared identifiers and tokens, "
    "not semantic or functional equivalence."
)
_SILHOUETTE_EXACT_LIMIT = 300
_SILHOUETTE_SAMPLE_SIZE = 240
_SIM_MAX_DF_RATIO = 0.25
_SIM_MAX_CANDIDATES_PER_CHUNK = 40
_CLUSTER_MAX_DF_RATIO = 0.50
_CLUSTER_MAX_ITER = 20
_CLUSTER_N_INIT = 4
_HEX_LITERAL_RE = re.compile(r"^[0-9a-f]{4,8}$")


def tokenize_code(text: str, *, stop_words: frozenset[str] = _STOP_WORDS) -> list[str]:
    """Tokenize JS/TS code with camelCase, PascalCase, and snake_case splitting."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        spaced = _CAMEL_RE.sub(
            lambda m: f"{m.group(1) or m.group(3)} {m.group(2) or m.group(4)}",
            raw,
        )
        for part in spaced.replace("_", " ").split():
            low = part.lower()
            if len(low) >= 2 and low not in stop_words and not low.isdigit():
                tokens.append(low)
        # Keep short exact identifier too when compound so exact names boost similarity.
        if ("_" in raw or any(ch.isupper() for ch in raw[1:])) and len(raw) <= 64:
            whole = raw.lower()
            if whole not in stop_words:
                tokens.append(whole)
    return tokens


def _tfidf_vectors(
    chunks: tuple[Chunk, ...],
    *,
    include_path: bool = False,
    min_df: int = 1,
    max_df_ratio: float = 1.0,
    stop_words: frozenset[str] = _STOP_WORDS,
) -> list[dict[str, float]]:
    """Build L2-normalized sparse sublinear TF-IDF vectors without numpy/sklearn."""
    if not chunks:
        return []
    term_counts: list[Counter[str]] = []
    doc_freq: Counter[str] = Counter()
    for chunk in chunks:
        # Boost symbol name and path stem lightly when requested for grouping.
        parts = []
        if include_path:
            stem = chunk.path.rsplit(".", 1)[0].replace("/", " ").replace("-", " ").replace("_", " ")
            parts.append(stem)
        if chunk.name:
            parts.append(chunk.name)
            if include_path:
                parts.append(chunk.name)
        parts.append(chunk.text[:6000])
        counts = Counter(tokenize_code(" ".join(parts), stop_words=stop_words))
        term_counts.append(counts)
        for term in counts:
            doc_freq[term] += 1
    total_docs = len(chunks)
    max_df = max(2, int(total_docs * max_df_ratio)) if max_df_ratio < 1.0 and total_docs >= 6 else total_docs
    vectors: list[dict[str, float]] = []
    for counts in term_counts:
        if not counts:
            vectors.append({})
            continue
        raw: dict[str, float] = {}
        for term, freq in counts.items():
            df = doc_freq[term]
            if df < min_df or df > max_df:
                continue
            if stop_words is _CLUSTER_STOP_WORDS and _HEX_LITERAL_RE.match(term):
                continue
            idf = log((1.0 + total_docs) / (1.0 + df)) + 1.0
            raw[term] = (1.0 + log(freq)) * idf
        if stop_words is _CLUSTER_STOP_WORDS and len(raw) > 64:
            raw = dict(sorted(raw.items(), key=lambda kv: -kv[1])[:64])
        norm = sqrt(sum(value * value for value in raw.values()))
        vectors.append({term: value / norm for term, value in raw.items()} if norm > 0 else {})
    return vectors


def _sparse_dot(left: dict[str, float], right: dict[str, float]) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right[term] for term, value in left.items() if term in right)


def _overlaps(left: Chunk, right: Chunk) -> bool:
    return (
        left.path == right.path
        and not (left.end_line < right.start_line or left.start_line > right.end_line)
    )


def find_similar_lexical(
    chunks: tuple[Chunk, ...],
    *,
    threshold: float = 0.25,
    limit: int = 30,
    total_chunks: int | None = None,
    truncated: bool = False,
) -> dict[str, Any]:
    """Find non-overlapping lexically similar chunk pairs via bounded sparse TF-IDF."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Lexical similarity threshold must be between 0 and 1")
    if limit < 1 or limit > 50:
        raise ValueError("Pair limit must be between 1 and 50")
    ordered = tuple(sorted(chunks, key=lambda chunk: chunk.id))
    vectors = _tfidf_vectors(ordered)
    n_docs = len(ordered)
    # Build posting lists skipping ubiquitous terms so large repos stay sub-quadratic.
    doc_freq: Counter[str] = Counter()
    for vec in vectors:
        for term in vec:
            doc_freq[term] += 1
    max_posting = max(12, int(n_docs * _SIM_MAX_DF_RATIO)) if n_docs >= 40 else n_docs
    inverted: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for idx, vec in enumerate(vectors):
        # Keep only the highest-weight terms for posting lookup to cap fan-out.
        items = sorted(vec.items(), key=lambda kv: -kv[1])[:48]
        for term, weight in items:
            if doc_freq[term] <= max_posting:
                inverted[term].append((idx, weight))

    candidates: list[tuple[float, str, str, Chunk, Chunk]] = []
    seen_pairs: set[tuple[int, int]] = set()
    checked = 0
    for i, left in enumerate(ordered):
        vec = vectors[i]
        if not vec:
            continue
        approx: dict[int, float] = defaultdict(float)
        for term, weight in sorted(vec.items(), key=lambda kv: -kv[1])[:48]:
            if doc_freq[term] > max_posting:
                continue
            for j, other_weight in inverted[term]:
                if j > i:
                    approx[j] += weight * other_weight
        if not approx:
            continue
        # Only exact-score the top bounded candidate neighbors per chunk.
        top_neighbors = sorted(approx.items(), key=lambda kv: (-kv[1], kv[0]))[:_SIM_MAX_CANDIDATES_PER_CHUNK]
        for j, _approx_score in top_neighbors:
            if (i, j) in seen_pairs:
                continue
            seen_pairs.add((i, j))
            right = ordered[j]
            if left.id == right.id or _overlaps(left, right):
                continue
            checked += 1
            score = _sparse_dot(vec, vectors[j])
            if score < threshold:
                continue
            clamped = min(1.0, max(0.0, float(score)))
            candidates.append((clamped, left.id, right.id, left, right))

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    pairs = [
        {
            "left": left.to_dict(),
            "right": right.to_dict(),
            "score": round(score, 6),
            "exact_text": left.text == right.text,
        }
        for score, _lid, _rid, left, right in candidates[:limit]
    ]
    return {
        "model": LEXICAL_SIM_MODEL,
        "revision": LEXICAL_SIM_REVISION,
        "mode": "lexical_tfidf",
        "threshold": threshold,
        "pairs": pairs,
        "warning": _SIMILARITY_WARNING,
        "coverage": {
            "analyzed_chunks": n_docs,
            "total_chunks": total_chunks if total_chunks is not None else n_docs,
            "truncated": truncated,
            "candidate_pairs_checked": checked,
        },
    }


def _normalize(vec: dict[str, float]) -> dict[str, float]:
    norm = sqrt(sum(value * value for value in vec.values()))
    if norm <= 0:
        return {}
    return {term: value / norm for term, value in vec.items()}


def _centroid(indices: list[int], vectors: list[dict[str, float]]) -> dict[str, float]:
    acc: dict[str, float] = defaultdict(float)
    for idx in indices:
        for term, weight in vectors[idx].items():
            acc[term] += weight
    return _normalize(acc)


def _label_for_centroid(centroid: dict[str, float], top_n: int = 3) -> tuple[str, list[str]]:
    if not centroid:
        return "misc", []
    ranked = sorted(centroid.items(), key=lambda item: (-item[1], item[0]))
    chosen: list[str] = []
    seen_parts: set[str] = set()
    for term, _weight in ranked:
        if len(term) > 22 or term in _CLUSTER_STOP_WORDS or len(term) < 3 or _HEX_LITERAL_RE.match(term):
            continue
        # Avoid redundant compound + sub-token pairs (e.g. "wishlist" and "wishlistitem").
        if any(term == s or (len(s) >= 5 and s in term) for s in seen_parts):
            continue
        chosen.append(term)
        seen_parts.add(term)
        if len(chosen) >= top_n:
            break
    if not chosen:
        chosen = [term for term, _weight in ranked[:top_n]]
    return " · ".join(chosen), chosen


def _kmeans_pp_seeds(
    non_empty: list[int],
    vectors: list[dict[str, float]],
    k: int,
    seed_offset: int,
) -> list[dict[str, float]]:
    """Deterministic D^2-weighted k-means++ seeding using cosine distance."""
    if not non_empty:
        return []
    first_pos = (seed_offset * max(1, len(non_empty) // max(1, _CLUSTER_N_INIT))) % len(non_empty)
    first = non_empty[first_pos]
    centers = [vectors[first]]
    chosen = {first}
    while len(centers) < k:
        dists: list[tuple[int, float]] = []
        total = 0.0
        for idx in non_empty:
            if idx in chosen:
                continue
            max_sim = max(_sparse_dot(vectors[idx], c) for c in centers)
            d2 = max(0.0, 1.0 - max_sim) ** 2
            dists.append((idx, d2))
            total += d2
        if not dists:
            break
        if total <= 0:
            best_idx = dists[0][0]
        else:
            # Deterministic quantile selection (no global RNG state mutation).
            frac = ((len(centers) * 0.6180339887498949 + seed_offset * 0.3819660112501051) % 1.0)
            target = total * frac
            acc = 0.0
            best_idx = dists[-1][0]
            for idx, d2 in dists:
                acc += d2
                if acc >= target:
                    best_idx = idx
                    break
        chosen.add(best_idx)
        centers.append(vectors[best_idx])
    return centers


def _run_spherical_kmeans(
    vectors: list[dict[str, float]],
    non_empty: list[int],
    k: int,
    seed_offset: int,
) -> tuple[list[int], float]:
    """Run one deterministic spherical K-means pass and return (assignments, objective)."""
    centers = _kmeans_pp_seeds(non_empty, vectors, k, seed_offset)
    assignments = [0] * len(vectors)
    objective = -1.0
    for _ in range(_CLUSTER_MAX_ITER):
        new_assignments: list[int] = []
        obj = 0.0
        for idx, vec in enumerate(vectors):
            if not vec:
                new_assignments.append(0)
                continue
            best_cluster = 0
            best_sim = -2.0
            for c_idx, center in enumerate(centers):
                sim = _sparse_dot(vec, center)
                if sim > best_sim:
                    best_sim = sim
                    best_cluster = c_idx
            new_assignments.append(best_cluster)
            obj += best_sim
        objective = obj
        if new_assignments == assignments:
            break
        assignments = new_assignments
        grouped: dict[int, list[int]] = defaultdict(list)
        for idx, label in enumerate(assignments):
            if vectors[idx]:
                grouped[label].append(idx)
        for c_idx in range(len(centers)):
            members = grouped.get(c_idx, [])
            if members:
                updated = _centroid(members, vectors)
                if updated:
                    centers[c_idx] = updated
    return assignments, objective


def _silhouette_score(
    ordered: tuple[Chunk, ...],
    vectors: list[dict[str, float]],
    id_to_cluster: dict[str, int],
) -> tuple[float | None, bool, int]:
    """Compute exact or deterministically sampled cosine silhouette score."""
    n = len(ordered)
    if n < 3 or len(set(id_to_cluster.values())) < 2:
        return None, False, 0
    if n > _SILHOUETTE_EXACT_LIMIT:
        step = n / _SILHOUETTE_SAMPLE_SIZE
        sample = sorted({min(n - 1, int(i * step)) for i in range(_SILHOUETTE_SAMPLE_SIZE)})
        sampled = True
    else:
        sample = list(range(n))
        sampled = False
    scores: list[float] = []
    for i in sample:
        own = id_to_cluster[ordered[i].id]
        by_cluster: dict[int, list[float]] = defaultdict(list)
        for j in sample:
            if j == i:
                continue
            dist = max(0.0, 1.0 - _sparse_dot(vectors[i], vectors[j]))
            by_cluster[id_to_cluster[ordered[j].id]].append(dist)
        own_dists = by_cluster.get(own, [])
        if not own_dists:
            scores.append(0.0)
            continue
        a = sum(own_dists) / len(own_dists)
        other_means = [
            sum(dists) / len(dists)
            for cid, dists in by_cluster.items()
            if cid != own and dists
        ]
        if not other_means:
            scores.append(0.0)
            continue
        b = min(other_means)
        denom = max(a, b)
        scores.append((b - a) / denom if denom > 0 else 0.0)
    return (round(sum(scores) / len(scores), 6) if scores else None), sampled, len(sample)


@dataclass(frozen=True, slots=True)
class _ClusterResult:
    id: int
    label: str
    top_terms: tuple[str, ...]
    chunk_ids: tuple[str, ...]
    representative_id: str


def cluster_lexical(
    chunks: tuple[Chunk, ...],
    *,
    count: int = 3,
    total_chunks: int | None = None,
    truncated: bool = False,
) -> dict[str, Any]:
    """Deterministically group chunks using multi-start spherical K-means++."""
    if count < 2 or count > 20:
        raise ValueError("Cluster count must be between 2 and 20")
    ordered = tuple(sorted(chunks, key=lambda chunk: chunk.id))
    if len(ordered) < 2:
        return {
            "model": LEXICAL_SIM_MODEL,
            "revision": LEXICAL_SIM_REVISION,
            "mode": "lexical_tfidf",
            "clusters": [],
            "chunks": {chunk.id: chunk.to_dict() for chunk in ordered},
            "silhouette": None,
            "silhouette_sampled": False,
            "silhouette_sample_size": 0,
            "insufficient_data": True,
            "message": "At least 2 indexed non-overlapping code chunks are required for clustering.",
            "coverage": {
                "analyzed_chunks": len(ordered),
                "total_chunks": total_chunks if total_chunks is not None else len(ordered),
                "truncated": truncated,
            },
        }

    # Filter ubiquitous boilerplate terms + UI styling noise so groups reflect domain concepts.
    vectors = _tfidf_vectors(
        ordered,
        include_path=True,
        min_df=2 if len(ordered) >= 8 else 1,
        max_df_ratio=_CLUSTER_MAX_DF_RATIO,
        stop_words=_CLUSTER_STOP_WORDS,
    )
    non_empty = [idx for idx, vec in enumerate(vectors) if vec]
    if len(non_empty) < 2:
        vectors = _tfidf_vectors(ordered, include_path=True, min_df=1, stop_words=_STOP_WORDS)
        non_empty = [idx for idx, vec in enumerate(vectors) if vec]
    if len(non_empty) < 2:
        return {
            "model": LEXICAL_SIM_MODEL,
            "revision": LEXICAL_SIM_REVISION,
            "mode": "lexical_tfidf",
            "clusters": [],
            "chunks": {chunk.id: chunk.to_dict() for chunk in ordered},
            "silhouette": None,
            "silhouette_sampled": False,
            "silhouette_sample_size": 0,
            "insufficient_data": True,
            "message": "Indexed chunks do not contain enough distinct identifiers to form clusters.",
            "coverage": {
                "analyzed_chunks": len(ordered),
                "total_chunks": total_chunks if total_chunks is not None else len(ordered),
                "truncated": truncated,
            },
        }

    k = min(count, len(non_empty))
    best_assignments: list[int] = [0] * len(ordered)
    best_obj = -1e18
    n_init = 2 if len(non_empty) > 800 else _CLUSTER_N_INIT
    starts = n_init if len(non_empty) >= k * 2 else 1
    for seed_offset in range(starts):
        assignments, obj = _run_spherical_kmeans(vectors, non_empty, k, seed_offset)
        if obj > best_obj:
            best_obj = obj
            best_assignments = assignments

    groups_map: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(best_assignments):
        groups_map[label].append(idx)

    clusters_out: list[_ClusterResult] = []
    for raw_label in sorted(groups_map):
        members = groups_map[raw_label]
        center = _centroid(members, vectors)
        rep_idx = min(
            members,
            key=lambda idx: (-_sparse_dot(vectors[idx], center), ordered[idx].id),
        )
        label_text, top_terms = _label_for_centroid(center)
        clusters_out.append(_ClusterResult(
            id=len(clusters_out),
            label=label_text,
            top_terms=tuple(top_terms),
            chunk_ids=tuple(ordered[idx].id for idx in members),
            representative_id=ordered[rep_idx].id,
        ))
    clusters_out.sort(key=lambda item: item.chunk_ids)
    final_clusters = [
        {
            "id": idx,
            "label": item.label,
            "top_terms": list(item.top_terms),
            "chunk_ids": list(item.chunk_ids),
            "representative_id": item.representative_id,
        }
        for idx, item in enumerate(clusters_out)
    ]

    id_to_cluster = {cid: c["id"] for c in final_clusters for cid in c["chunk_ids"]}
    silhouette, sampled, sample_size = _silhouette_score(ordered, vectors, id_to_cluster)

    return {
        "model": LEXICAL_SIM_MODEL,
        "revision": LEXICAL_SIM_REVISION,
        "mode": "lexical_tfidf",
        "clusters": final_clusters,
        "chunks": {chunk.id: chunk.to_dict() for chunk in ordered},
        "silhouette": silhouette,
        "silhouette_sampled": sampled,
        "silhouette_sample_size": sample_size,
        "insufficient_data": False,
        "message": None,
        "coverage": {
            "analyzed_chunks": len(ordered),
            "total_chunks": total_chunks if total_chunks is not None else len(ordered),
            "truncated": truncated,
        },
    }
