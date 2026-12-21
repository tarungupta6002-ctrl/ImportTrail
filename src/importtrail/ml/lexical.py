"""Lightweight, dependency-free sparse TF-IDF similarity and deterministic clustering."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log, sqrt
import re
from typing import Any

from importtrail.ml.models import Chunk

LEXICAL_SIM_MODEL = "lexical-tfidf"
LEXICAL_SIM_REVISION = "sparse-1"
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
_SIMILARITY_WARNING = (
    "Lexical TF-IDF similarity reflects shared identifiers and tokens, "
    "not semantic or functional equivalence."
)


def tokenize_code(text: str) -> list[str]:
    """Tokenize JS/TS code with camelCase, PascalCase, and snake_case splitting."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        spaced = _CAMEL_RE.sub(
            lambda m: f"{m.group(1) or m.group(3)} {m.group(2) or m.group(4)}",
            raw,
        )
        for part in spaced.replace("_", " ").split():
            low = part.lower()
            if len(low) >= 2 and low not in _STOP_WORDS and not low.isdigit():
                tokens.append(low)
        # Keep short exact identifier too when compound so exact names boost similarity.
        if ("_" in raw or any(ch.isupper() for ch in raw[1:])) and len(raw) <= 64:
            whole = raw.lower()
            if whole not in _STOP_WORDS:
                tokens.append(whole)
    return tokens


def _tfidf_vectors(
    chunks: tuple[Chunk, ...],
    *,
    include_path: bool = False,
    min_df: int = 1,
) -> list[dict[str, float]]:
    """Build L2-normalized sparse sublinear TF-IDF vectors without numpy/sklearn."""
    if not chunks:
        return []
    term_counts: list[Counter[str]] = []
    doc_freq: Counter[str] = Counter()
    for chunk in chunks:
        prefix = f"{chunk.path.replace('/', ' ').replace('.', ' ')} " if include_path else ""
        counts = Counter(tokenize_code(f"{prefix}{chunk.name or ''} {chunk.text}"))
        term_counts.append(counts)
        for term in counts:
            doc_freq[term] += 1
    total_docs = len(chunks)
    vectors: list[dict[str, float]] = []
    for counts in term_counts:
        if not counts:
            vectors.append({})
            continue
        raw: dict[str, float] = {}
        for term, freq in counts.items():
            if doc_freq[term] < min_df:
                continue
            idf = log((1.0 + total_docs) / (1.0 + doc_freq[term])) + 1.0
            raw[term] = (1.0 + log(freq)) * idf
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
) -> dict[str, Any]:
    """Find non-overlapping lexically similar chunk pairs using sparse TF-IDF cosine."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Lexical similarity threshold must be between 0 and 1")
    if limit < 1 or limit > 50:
        raise ValueError("Pair limit must be between 1 and 50")
    ordered = tuple(sorted(chunks, key=lambda chunk: chunk.id))
    vectors = _tfidf_vectors(ordered)
    inverted: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for idx, vec in enumerate(vectors):
        for term, weight in vec.items():
            inverted[term].append((idx, weight))

    candidates: list[tuple[float, str, str, Chunk, Chunk]] = []
    for i, left in enumerate(ordered):
        vec = vectors[i]
        if not vec:
            continue
        scores: dict[int, float] = defaultdict(float)
        for term, weight in vec.items():
            for j, other_weight in inverted[term]:
                if j > i:
                    scores[j] += weight * other_weight
        for j, score in scores.items():
            if score < threshold:
                continue
            right = ordered[j]
            if left.id == right.id or _overlaps(left, right):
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
    # Prefer readable simple tokens over long concatenated camelCase tokens for display.
    chosen: list[str] = []
    for term, _weight in ranked:
        if len(term) > 24 and term not in chosen:
            continue
        chosen.append(term)
        if len(chosen) >= top_n:
            break
    if not chosen:
        chosen = [term for term, _weight in ranked[:top_n]]
    return " · ".join(chosen), chosen


@dataclass(frozen=True, slots=True)
class _ClusterResult:
    id: int
    label: str
    top_terms: tuple[str, ...]
    chunk_ids: tuple[str, ...]
    representative_id: str


def cluster_lexical(chunks: tuple[Chunk, ...], *, count: int = 3) -> dict[str, Any]:
    """Deterministically group chunks using sparse TF-IDF spherical K-means."""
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
            "insufficient_data": True,
            "message": "At least 2 indexed non-overlapping code chunks are required for clustering.",
        }

    # Use path stems + min_df=2 to avoid single-chunk hapax noise while keeping
    # similarity strictly content-based; fall back to min_df=1 for tiny corpora.
    vectors = _tfidf_vectors(ordered, include_path=True, min_df=2)
    non_empty = [idx for idx, vec in enumerate(vectors) if vec]
    if len(non_empty) < 2:
        vectors = _tfidf_vectors(ordered, include_path=True, min_df=1)
        non_empty = [idx for idx, vec in enumerate(vectors) if vec]
    if len(non_empty) < 2:
        return {
            "model": LEXICAL_SIM_MODEL,
            "revision": LEXICAL_SIM_REVISION,
            "mode": "lexical_tfidf",
            "clusters": [],
            "chunks": {chunk.id: chunk.to_dict() for chunk in ordered},
            "silhouette": None,
            "insufficient_data": True,
            "message": "Indexed chunks do not contain enough distinct identifiers to form clusters.",
        }

    k = min(count, len(non_empty))
    # Deterministic farthest-first seeding (cosine distance = 1 - dot).
    centers: list[dict[str, float]] = [vectors[non_empty[0]]]
    chosen_seeds = {non_empty[0]}
    while len(centers) < k:
        best_idx = -1
        best_dist = -1.0
        for idx in non_empty:
            if idx in chosen_seeds:
                continue
            max_sim = max(_sparse_dot(vectors[idx], center) for center in centers)
            dist = 1.0 - max_sim
            if dist > best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx < 0:
            break
        chosen_seeds.add(best_idx)
        centers.append(vectors[best_idx])

    assignments = [0] * len(ordered)
    for _ in range(20):
        new_assignments: list[int] = []
        for idx, vec in enumerate(vectors):
            if not vec:
                new_assignments.append(0)
                continue
            best_cluster = max(
                range(len(centers)),
                key=lambda c_idx: (_sparse_dot(vec, centers[c_idx]), -c_idx),
            )
            new_assignments.append(best_cluster)
        if new_assignments == assignments:
            break
        assignments = new_assignments
        grouped: dict[int, list[int]] = defaultdict(list)
        for idx, label in enumerate(assignments):
            grouped[label].append(idx)
        for c_idx in range(len(centers)):
            members = grouped.get(c_idx, [])
            if members:
                updated = _centroid(members, vectors)
                if updated:
                    centers[c_idx] = updated

    groups_map: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(assignments):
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

    # Exact cosine silhouette when 2 <= len(clusters) < len(ordered).
    silhouette: float | None = None
    if 2 <= len(final_clusters) < len(ordered):
        id_to_cluster = {
            cid: c["id"] for c in final_clusters for cid in c["chunk_ids"]
        }
        scores: list[float] = []
        for i, chunk in enumerate(ordered):
            own = id_to_cluster[chunk.id]
            by_cluster: dict[int, list[float]] = defaultdict(list)
            for j, other in enumerate(ordered):
                if j == i:
                    continue
                dist = max(0.0, 1.0 - _sparse_dot(vectors[i], vectors[j]))
                by_cluster[id_to_cluster[other.id]].append(dist)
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
        silhouette = round(sum(scores) / len(scores), 6) if scores else None

    return {
        "model": LEXICAL_SIM_MODEL,
        "revision": LEXICAL_SIM_REVISION,
        "mode": "lexical_tfidf",
        "clusters": final_clusters,
        "chunks": {chunk.id: chunk.to_dict() for chunk in ordered},
        "silhouette": silhouette,
        "insufficient_data": False,
        "message": None,
    }
