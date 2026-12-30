"""Flag-gated wider context: hybrid ranking, concept discovery, call neighbours, overview.

Enabled only by ``IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL=1``. This module only proposes extra
chunks. Whether anything may be sent is still decided by the established retrieval path, which
runs first; its chunks stay in front with their graph metadata, and everything goes through the
ordinary redaction, citation and consent path. No model or network call is made here.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
import re
from typing import Any

from importtrail.ml.models import Chunk
from importtrail.rag.retrieval import (
    _QUERY_TERMS,
    _concept_groups,
    _fresh_paths,
    _has_test_intent,
    _is_non_prod_path,
    _token_forms,
    retrieve,
)
from importtrail.rag.semantic_fusion import SemanticCandidates, sanitize_scores
from importtrail.rag.storage import SQLiteIndex

MAX_INPUT_TOKENS = 10_000
MAX_CONTEXT_CHARS = 32_000
MAX_ITEMS = 20
MAX_CANDIDATES = 60
_RRF_K = 60
_NEIGHBOUR_SEEDS = 5
_NEIGHBOURS = 6
_NEIGHBOUR_AT = 8          # callees join after the strongest direct hits
_EXCERPT_CHARS = 2_400
_MAX_DOC_BYTES = 200_000
_MAX_DOC_FILES = 20
_MAX_EXPANSION = 8
_OVERVIEW_LINES = 40
_TEST_PATH = re.compile(r"(^|/)(tests?|__tests__|__mocks__|spec|fixtures?|e2e)/|\.(test|spec)\.[cm]?[jt]sx?$", re.I)
_BROAD = re.compile(
    r"\b(?:what (?:does|is) (?:this|the) (?:project|app|application|repo|repository|codebase|library)"
    r"|overview|architecture|how is (?:this|the) .{0,30}(?:organi[sz]ed|structured)|where (?:do|should) i start)\b",
    re.I)
_IDENTIFIER = re.compile(r"`([A-Za-z_$][\w$]*)`|\b([a-z]+[A-Z]\w*|[A-Za-z]+_\w+)\b")


def _rrf(*orders: Iterable[str]) -> list[str]:
    score: dict[str, float] = {}
    for order in orders:
        for rank, key in enumerate(order, 1):
            score[key] = score.get(key, 0.0) + 1 / (_RRF_K + rank)
    return sorted(score, key=lambda key: (-score[key], key))


def _safe_text(root: Path, path: Path) -> str | None:
    """Read a small regular file that really lives inside the repository."""
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_DOC_BYTES:
            return None
        if not path.resolve().is_relative_to(root.resolve()):
            return None
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _documents(root: Path) -> list[tuple[str, str]]:
    """README and documentation Markdown, when the indexed checkout has them."""
    paths = sorted(root.glob("*.md")) + sorted(root.glob("docs/**/*.md"))
    paths.sort(key=lambda p: (not p.name.lower().startswith("readme"), p.as_posix()))
    found = []
    for path in paths[:_MAX_DOC_FILES]:
        text = _safe_text(root, path)
        if text:
            found.append((path.relative_to(root).as_posix(), text))
    return found


def _expansion(query: str, documents: list[tuple[str, str]], chunks: Iterable[Chunk]) -> list[str]:
    """Source symbols that the documentation mentions beside a word the code does not use."""
    if not documents:
        return []
    groups, _ = _concept_groups(query)
    names: set[str] = set()
    used: set[str] = set()
    for chunk in chunks:
        if chunk.name:
            names.add(chunk.name)
        for token in set(_QUERY_TERMS.findall(f"{chunk.path} {chunk.name or ''} {chunk.text[:4500]}")):
            used |= _token_forms(token)
    missing = [group for group in groups if not group & used]
    if not missing:
        return []
    terms: dict[str, None] = {}
    for _, text in documents:
        for paragraph in re.split(r"\n\s*\n", text):
            forms: set[str] = set()
            for token in set(_QUERY_TERMS.findall(paragraph)):
                forms |= _token_forms(token)
            if not any(group & forms for group in missing):
                continue
            for quoted, bare in _IDENTIFIER.findall(paragraph):
                if (quoted or bare) in names:
                    terms.setdefault(quoted or bare)
    return list(terms)[:_MAX_EXPANSION]


def _overview(root: Path, documents: list[tuple[str, str]]) -> list[Chunk]:
    """Macro context for broad questions: the start of the README and package.json."""
    sources = [(path, text) for path, text in documents[:1] if path.lower().startswith("readme")]
    manifest = _safe_text(root, root / "package.json")
    if manifest:
        sources.append(("package.json", manifest))
    result = []
    for path, text in sources:
        lines = text.split("\n")[:_OVERVIEW_LINES]
        result.append(Chunk(f"overview:{path}", path, "module", None, 1, len(lines), "\n".join(lines)))
    return result


def _neighbours(index: SQLiteIndex, seeds: list[str], known: dict[str, Chunk]) -> list[str]:
    """Functions directly called by the strongest hits."""
    with index.snapshot():
        rows = index.list_all_chunk_calls()
    calls: dict[str, list[tuple[int, str]]] = {}
    for row in rows:
        calls.setdefault(str(row["caller_chunk_id"]), []).append((int(row["line"]), str(row["callee_chunk_id"])))
    found: dict[str, None] = {}
    for seed in seeds:
        for _, callee in sorted(calls.get(seed, [])):
            if callee in known and callee not in seeds:
                found.setdefault(callee)
    return list(found)[:_NEIGHBOURS]


def extra_chunks(index: SQLiteIndex, query: str, semantic: SemanticCandidates | None, *,
                 snapshot_id: str) -> list[Chunk]:
    """Keyword, browser-score and documentation hits plus direct callees, best first."""
    with index.snapshot():
        files, all_chunks = index.list_files(), index.list_chunks()
    root = Path(index.metadata.repository_root)
    fresh, _ = _fresh_paths(root, files)
    words = {token.lower() for token in _QUERY_TERMS.findall(query)}
    keep_tests = _has_test_intent(query, words)
    chunks = {
        chunk.id: chunk for chunk in all_chunks
        if chunk.path in fresh and (keep_tests or not (_is_non_prod_path(chunk.path)
                                                       or _TEST_PATH.search(chunk.path)))
    }
    lexical = retrieve(index, query, mode="lexical", limit=MAX_CANDIDATES, filter_stop_words=True)
    keyword = [hit.chunk.id for hit in lexical.hits if hit.chunk.id in chunks]
    scores: list[tuple[str, float]] = []
    if semantic is not None and semantic.snapshot_id == snapshot_id:
        scores, _ = sanitize_scores(semantic.scores, chunks)

    documents = _documents(root)
    expanded: list[str] = []
    terms = _expansion(query, documents, chunks.values())
    if terms:
        hits = retrieve(index, " ".join(terms), mode="lexical", limit=_NEIGHBOURS * 2).hits
        expanded = [hit.chunk.id for hit in hits if hit.chunk.id in chunks]

    order = _rrf(keyword, [chunk_id for chunk_id, _ in scores], expanded)
    neighbours = _neighbours(index, order[:_NEIGHBOUR_SEEDS], chunks)
    others = [chunk_id for chunk_id in order if chunk_id not in neighbours]
    ranked = [chunks[c] for c in others[:_NEIGHBOUR_AT] + neighbours + others[_NEIGHBOUR_AT:]]
    if _BROAD.search(query):
        ranked = _overview(root, documents) + ranked
    return ranked[:MAX_CANDIDATES]


def merge(candidates: list[Any], extras: list[Chunk]) -> list[Any]:
    """Established candidates first; an overview chunk, present only for broad questions, leads."""
    if not candidates:
        return candidates
    seen = {item[0].id for item in candidates}
    added = [(chunk, "lexical_match", (), (chunk.path,), (), ()) for chunk in extras if chunk.id not in seen]
    overview = [item for item in added if item[0].id.startswith("overview:")]
    return overview + candidates + [item for item in added if not item[0].id.startswith("overview:")]


def pack(candidates: list[Any], qterms: set[str], max_chars: int, max_input_tokens: int,
         build_item: Callable[..., dict[str, Any]], total_tokens: Callable[[list[dict[str, Any]]], int],
         excerpt: Callable[..., Any], clean: Callable[..., str],
         budgeted: Callable[[int], int]) -> list[tuple[dict[str, Any], Any]]:
    """Add whole chunks in rank order while the margin-adjusted request stays inside the budget."""
    packed: list[tuple[dict[str, Any], Any]] = []
    used = 0
    for candidate in candidates:
        chunk, *context = candidate
        if len(packed) >= MAX_ITEMS:
            break
        if any(item["path"] == chunk.path and item["start_line"] <= chunk.start_line
               and chunk.end_line <= item["end_line"] for item, _ in packed):
            continue
        room = max_chars - used
        # A chunk too large for what is left is excerpted rather than dropped.
        for share in (min(len(chunk.text), room), _EXCERPT_CHARS):
            if share > room or share < min(180, len(chunk.text)):
                continue
            piece = excerpt(chunk, qterms, share)
            if piece is None:
                continue
            code = clean(piece[0], multiline=True)
            item = build_item(f"E{len(packed) + 1}", chunk, *context, code, piece[1])
            if budgeted(total_tokens([i for i, _ in packed] + [item])) <= max_input_tokens:
                packed.append((item, candidate))
                used += len(code)
                break
    return packed
