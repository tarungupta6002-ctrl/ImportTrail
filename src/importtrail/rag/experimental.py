"""Flag-gated retrieval: multi-hop search, junk removal, re-ranking and macro + micro context.

Enabled only by ``IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL=1``. This module proposes and orders chunks.
Whether anything may be sent is decided beforehand by the evidence gate, and everything goes
through the ordinary redaction, citation and consent path. No model or network call is made here.

1. Hop 0 fuses keyword hits, optional browser scores and symbols found through documentation.
2. Later hops follow calls and named references outward, scored by the question at every step.
3. Generated, bundled, test-only and duplicate code is dropped.
4. A greedy pass re-ranks by relevance plus the question concepts not yet covered.
5. Project-level context (README, package.json, schema) joins code-level evidence.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
import re
from typing import Any

from importtrail.ml.models import Chunk
from importtrail.rag.priority import Priority, core_chunks
from importtrail.rag.project_docs import document_chunks, load_documents
from importtrail.rag.retrieval import (
    _QUERY_TERMS,
    _concept_groups,
    _has_test_intent,
    _is_non_prod_path,
    _is_type_only_path,
    _token_forms,
    retrieve,
)
from importtrail.rag.semantic_fusion import ConceptTable, SemanticCandidates, concept_table, sanitize_scores
from importtrail.rag.storage import SQLiteIndex
from importtrail.rag.wiki_topics import declares_routes, prefix_chunks

MAX_INPUT_TOKENS = 10_000
MAX_CONTEXT_CHARS = 32_000
MAX_ITEMS = 24
MAX_CANDIDATES = 60
# Separately measurable parts; evaluation/retrieval_v2 switches them off one at a time.
COMPONENTS = frozenset({"concepts", "hops", "filter", "rerank", "macro"})
_RRF_K = 60
_RANK_SCALE = 8            # rank at which relevance has halved
_HOPS = 2
_BEAM = 6                  # chunks expanded per hop
_FANOUT = 8                # links followed from one chunk
_DECAY = 0.55              # share of a parent's relevance that a linked chunk inherits
_LINKED_FLOOR = 0.05       # a linked chunk must itself share this much with the question...
_COVERAGE_GAIN = 0.5       # weight of question concepts not covered by better evidence
_EXCERPT_CHARS = 2_400
_PACK_MISSES = 4           # stop once this many candidates in a row did not fit
_MAX_EXPANSION = 8
_MACRO_SECTIONS = 2
_MACRO_SUPPORT = 0.34      # share of the question a section must cover to join a code question
_TEST_PATH = re.compile(r"(^|/)(tests?|__tests__|__mocks__|spec|fixtures?|e2e)/|\.(test|spec)\.[cm]?[jt]sx?$", re.I)
_GENERATED = re.compile(
    r"@generated\b|do not (?:edit|modify)|(?:file|code) (?:is|was|has been) (?:automatically |auto-?)?generated", re.I)
_IDENTIFIER = re.compile(r"`([A-Za-z_$][\w$]*)`|\b([a-z]+[A-Z]\w*|[A-Za-z]+_\w+)\b")
_NAME = re.compile(r"[A-Za-z_$][\w$]{3,}")
_BROAD = re.compile(
    r"\b(?:what (?:does|is|can)|overview|architecture|explain|describe|summar\w+|purpose"
    r"|organi[sz]ed|structured?|tech(?:nology)? stack|where (?:do|should) i (?:start|begin)"
    r"|where does (?:the |this )?(?:app|application|project|program) (?:start|begin))\b", re.I)
# Words a question about the project as a whole may use; any other word makes it specific.
_PROJECT_WORDS = frozenset(
    "project app application repo repository codebase library package tool system overview architecture "
    "structure structured organized organised purpose summary summarize summarise main high level explain "
    "describe start begin reading understand built build tech stack technology technologies framework "
    "code folder folders directory layout whole entire overall about works work give short brief new "
    "contributor beginner developer thing things does used use made kind "
    # What a newcomer asks a whole project about: what is in it and what one meets first.
    "page pages screen visitor visitors see sees first function functions feature features core key "
    "important offer offers provide provides export exports public".split())


def is_project_question(query: str) -> bool:
    """Whether the question asks about the project as a whole and names nothing specific."""
    words = {word.lower() for word in _QUERY_TERMS.findall(query)}
    _, labels = _concept_groups(query)
    return bool(_BROAD.search(query) and words & _PROJECT_WORDS and set(labels) <= _PROJECT_WORDS)


def _rrf(*orders: Iterable[str]) -> list[str]:
    score: dict[str, float] = {}
    for order in orders:
        for rank, key in enumerate(order, 1):
            score[key] = score.get(key, 0.0) + 1 / (_RRF_K + rank)
    return sorted(score, key=lambda key: (-score[key], key))


def _generated_paths(chunks: Iterable[Chunk]) -> set[str]:
    """Files whose first lines say that a tool wrote them."""
    return {chunk.path for chunk in chunks if chunk.start_line <= 5 and _GENERATED.search(chunk.text[:400])}


def _junk(chunk: Chunk, keep_tests: bool, generated: set[str]) -> bool:
    """Bundled, generated, declaration-only or (unless asked for) test and sample code."""
    if not keep_tests and (_is_non_prod_path(chunk.path) or _TEST_PATH.search(chunk.path)):
        return True
    if "filter" not in COMPONENTS:
        return False
    lines = chunk.text.count("\n") + 1
    return (_is_type_only_path(chunk.path) or len(chunk.text) > 400 * lines
            or chunk.path in generated)


def _expansion(table: ConceptTable, documents: list[tuple[str, str]], chunks: Iterable[Chunk]) -> list[str]:
    """Source symbols that the documentation mentions beside a word the code does not use."""
    missing = [group for group, count in zip(table.groups, table.frequency) if not count]
    if not documents or not missing:
        return []
    names = {chunk.name for chunk in chunks if chunk.name}
    terms: dict[str, None] = {}
    for path, text in documents:
        if not path.lower().endswith(("md", "readme", "markdown")):
            continue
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


class _Links:
    """Calls in both directions plus same-repository names that a chunk mentions."""

    def __init__(self, index: SQLiteIndex, chunks: dict[str, Chunk]) -> None:
        with index.snapshot():
            rows = index.list_all_chunk_calls()
        self._calls: dict[str, dict[str, None]] = {}
        for row in sorted(rows, key=lambda row: (int(row["line"]), str(row["callee_chunk_id"]))):
            caller, callee = str(row["caller_chunk_id"]), str(row["callee_chunk_id"])
            self._calls.setdefault(caller, {}).setdefault(callee)
        for caller, callees in list(self._calls.items()):
            for callee in list(callees):
                self._calls.setdefault(callee, {}).setdefault(caller)
        self._chunks = chunks
        self._defined: dict[str, list[str]] = {}
        for chunk in chunks.values():
            if chunk.name and chunk.kind != "module":
                self._defined.setdefault(chunk.name, []).append(chunk.id)

    def of(self, chunk_id: str) -> list[str]:
        """Linked chunks; an ambiguous name (several definitions) is not followed."""
        found = dict.fromkeys(c for c in self._calls.get(chunk_id, {}) if c in self._chunks)
        for name in dict.fromkeys(_NAME.findall(self._chunks[chunk_id].text)):
            defined = self._defined.get(name, ())
            if len(defined) == 1:
                found.setdefault(defined[0])
        found.pop(chunk_id, None)
        return list(found)


def _redundant(new: Chunk, kept: Chunk) -> bool:
    """The kept chunk already contains the new one, or is a copy of it in another file."""
    if new.path == kept.path:
        shared = min(new.end_line, kept.end_line) - max(new.start_line, kept.start_line) + 1
        return shared >= 0.8 * (new.end_line - new.start_line + 1)
    if new.name != kept.name or new.kind != kept.kind:
        return False
    first, second = ({line.strip() for line in c.text.splitlines() if line.strip()} for c in (new, kept))
    return len(first & second) >= 0.9 * max(len(first), len(second), 1)


def search(index: SQLiteIndex, query: str, semantic: SemanticCandidates | None, *, snapshot_id: str,
           established: list[Chunk]) -> list[Chunk]:
    """Return ordered evidence chunks for a question that the evidence gate already accepted."""
    with index.snapshot():
        all_chunks = index.list_chunks()
    root = Path(index.metadata.repository_root)
    found = retrieve(index, query, mode="lexical", limit=MAX_CANDIDATES, filter_stop_words=True)
    stale = set(found.stale_files)  # the search has just compared every file with its indexed hash
    words = {token.lower() for token in _QUERY_TERMS.findall(query)}
    keep_tests = _has_test_intent(query, words)
    generated = _generated_paths(all_chunks)
    trusted = {chunk.id for chunk in established}
    chunks = {chunk.id: chunk for chunk in all_chunks
              if chunk.path not in stale and (chunk.id in trusted or not _junk(chunk, keep_tests, generated))}
    table = concept_table(query, chunks.values())
    documents = load_documents(root) if {"concepts", "macro"} & COMPONENTS else []

    keyword = [hit.chunk.id for hit in found.hits if hit.chunk.id in chunks]
    cosine: dict[str, float] = {}
    if semantic is not None and semantic.snapshot_id == snapshot_id:
        cosine = dict(sanitize_scores(semantic.scores, chunks)[0])
    expanded: list[str] = []
    terms = _expansion(table, documents, chunks.values()) if "concepts" in COMPONENTS else []
    if terms:
        hits = retrieve(index, " ".join(terms), mode="lexical", limit=12).hits
        expanded = [hit.chunk.id for hit in hits if hit.chunk.id in chunks]
    chosen = [chunk.id for chunk in established if chunk.id in chunks]
    order = _rrf(chosen, keyword, list(cosine), expanded)
    priority = Priority((chunk.path for chunk in all_chunks), words)
    weight = {chunk_id: priority.weight(chunk.path) for chunk_id, chunk in chunks.items()}
    relevance = {chunk_id: weight[chunk_id] / (1 + rank / _RANK_SCALE) for rank, chunk_id in enumerate(order)}
    order = sorted(relevance, key=lambda c: -relevance[c])

    if "hops" in COMPONENTS and order:
        links = _Links(index, chunks)
        expanded_ids: set[str] = set()
        for _ in range(_HOPS):
            beam = [c for c in sorted(relevance, key=lambda c: (-relevance[c], c))
                    if c not in expanded_ids][:_BEAM]
            for parent in beam:
                expanded_ids.add(parent)
                scored = sorted(((table.support(c), c) for c in links.of(parent)),
                                key=lambda pair: (-pair[0], pair[1]))
                for support, linked in scored[:_FANOUT]:
                    if support < _LINKED_FLOOR and parent != order[0]:
                        continue
                    value = relevance[parent] * (_DECAY + (1 - _DECAY) * support) * weight[linked]
                    relevance[linked] = max(relevance.get(linked, 0.0), value)

    ranked = sorted(relevance, key=lambda c: (-relevance[c], c))[:2 * MAX_CANDIDATES]
    result: list[Chunk] = []
    if "rerank" in COMPONENTS:
        covered = 0
        pending = list(ranked)
        while pending and len(result) < MAX_CANDIDATES:
            best = max(pending, key=lambda c: (
                relevance[c] * (1 + _COVERAGE_GAIN * table.weight(table.masks[c] & ~covered)), -ranked.index(c)))
            pending.remove(best)
            if any(_redundant(chunks[best], kept) for kept in result):
                continue
            covered |= table.masks[best]
            result.append(chunks[best])
    else:
        result = [chunks[c] for c in ranked[:MAX_CANDIDATES]]
    if "hops" in COMPONENTS and order:
        result = _with_handlers(links, chunks, weight, result)
    if "macro" in COMPONENTS:
        result = _with_macro(query, table, documents, result)
        result = _with_prefix(chunks.values(), result)
    return result


def _with_handlers(links: _Links, chunks: dict[str, Chunk], weight: dict[str, float],
                   code: list[Chunk]) -> list[Chunk]:
    """Follow the execution path back: a chosen function brings the request handler that calls it."""
    routed = {chunk.path for chunk in chunks.values() if declares_routes(chunk.text)}
    result = list(code)
    for picked in code[:8]:
        if not picked.name or picked.kind == "module" or picked.path in routed:
            continue
        callers = [chunks[c] for c in links.of(picked.id)
                   if chunks[c].path in routed and chunks[c].kind in ("function", "method")
                   and f".{picked.name}(" in chunks[c].text]
        if not callers:
            continue
        handler = max(callers, key=lambda chunk: (weight[chunk.id], chunk.id))
        if handler in result[:result.index(picked) + 2]:
            continue
        if handler in result:
            result.remove(handler)
        result.insert(result.index(picked) + 1, handler)
    return result


def _with_prefix(chunks: Iterable[Chunk], code: list[Chunk]) -> list[Chunk]:
    """Route code alone gives wrong addresses when a prefix is set elsewhere, so include that line."""
    if not any(declares_routes(chunk.text) for chunk in code[:8]):
        return code
    have = {chunk.id for chunk in code[:8]}
    extra = [chunk for chunk in prefix_chunks(chunks) if chunk.id not in have]
    return code[:4] + extra + [chunk for chunk in code[4:] if chunk not in extra]


def project_overview(root: Path, code: Iterable[Chunk] = ()) -> list[Chunk]:
    """README introduction, package.json and schema declarations for a project-level question.

    With the repository's ``code``, its entry points and public exports follow.
    """
    sections = document_chunks(load_documents(root))
    readme = [c for c in sections if c.path.lower().startswith("readme")][:3]
    manifest = [c for c in sections if c.path == "package.json"]
    schema = [c for c in sections if c.path.lower().endswith((".prisma", ".graphql", ".gql", ".sql"))][:6]
    return readme + manifest + schema + core_chunks(root, code)


def _with_macro(query: str, table: ConceptTable, documents: list[tuple[str, str]],
                code: list[Chunk]) -> list[Chunk]:
    """Add the few documentation or schema sections that cover much of the question."""
    scored = [(table.weight(table.mask(chunk)), chunk) for chunk in document_chunks(documents)]
    scored = sorted((pair for pair in scored if pair[0] >= _MACRO_SUPPORT),
                    key=lambda pair: (-pair[0], pair[1].id))[:_MACRO_SECTIONS]
    sections = [chunk for _, chunk in scored]
    return code[:4] + sections + code[4:]


def pack(candidates: list[Any], qterms: set[str], max_chars: int, max_input_tokens: int,
         build_item: Callable[..., dict[str, Any]], total_tokens: Callable[[list[dict[str, Any]]], int],
         excerpt: Callable[..., Any], clean: Callable[..., str],
         budgeted: Callable[[int], int]) -> list[tuple[dict[str, Any], Any]]:
    """Add whole chunks in rank order while the margin-adjusted request stays inside the budget."""
    packed: list[tuple[dict[str, Any], Any]] = []
    used = misses = 0
    for candidate in candidates:
        chunk, *context = candidate
        if len(packed) >= MAX_ITEMS or misses >= _PACK_MISSES:
            break
        if any(item["path"] == chunk.path and item["start_line"] <= chunk.start_line
               and chunk.end_line <= item["end_line"] and len(item["excerpt_ranges"]) == 1
               for item, _ in packed):
            continue
        room = max_chars - used
        misses += 1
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
                misses = 0
                break
    return packed
