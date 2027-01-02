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
from importtrail.rag.route_facts import repository_routes
from importtrail.rag.semantic_fusion import ConceptTable, SemanticCandidates, concept_table, sanitize_scores
from importtrail.rag.storage import SQLiteIndex
from importtrail.rag.wiki_topics import called_routes, declares_routes, prefix_chunks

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
_EXCERPT_CHARS = 2_000
_PACK_MISSES = 4           # stop once this many candidates in a row did not fit
_MAX_EXPANSION = 8
_FOLLOWED = 10             # leading chunks whose requests are followed to their handlers
_MAX_HANDLERS = 3
_NEARBY_LINES = 30
_HELPER_CHARS = 1_800
_HELPERS_EACH = 1
_MAX_HELPERS = 4
_HELPERS_CHARS = 2_000     # all helpers together, so that they cannot crowd out ranked evidence
_OWN_CALL = re.compile(r"(?:(?<![\w$.#])|\bthis\.#?)([A-Za-z_$][\w$]*)\s*\(")
_MACRO_SECTIONS = 1
_MACRO_SUPPORT = 0.45      # share of the question a section must cover to join a code question
# Internal DW-7.1 / DW-7.2 ablation toggles (default True; zero env var changes).
_ENABLE_STRICT_JUNK_FILTER = True
_ENABLE_ADAPTIVE_PACK = True
_ENABLE_IMPL_OWNERSHIP = False
_ENABLE_DW72_FUSION = True
_ENABLE_DW72_MONOREPO = True
_ENABLE_DW75_MODULE_DEFS = False
_ENABLE_DW75_ENTRYPOINT_HOPS = False
_ENABLE_DW751_SPARE_MOD_DEFS = False
_ENABLE_DW752_REDUNDANCY_REPLACE = True
_ENABLE_DW752_ADAPTIVE_ITEMS = False
_IMPORT_ONLY_LINE_RE = re.compile(r"^\s*(?:import\b|export\s+(?:type\s+)?\{|export\s+\*|const\s+\w+\s*=\s*require\(|//|\*|/\*|$)")


def _is_import_only_chunk(chunk: Chunk) -> bool:
    return not any(not _IMPORT_ONLY_LINE_RE.match(ln) for ln in chunk.text.splitlines()[:40])
_NON_CORE_MONOREPO_RE = re.compile(r"(^|/)(?:bench|benchmarks?|examples?|fixtures?|__mocks__|test-d)/", re.I)
_COMPLEX_QUERY_RE = re.compile(
    r"\b(?:flow|end[- ]to[- ]end|lifecycle|across|between|calls?|callers?|depend\w*|"
    r"impact|breaks?|auth\w*|login|token|session|middleware|database|schema|migration|"
    r"error|exception|fallback|retry|architect\w*|overview|structure|pipeline|webhook|"
    r"checkout|transaction|frontend|backend|server action|api route|and|both)\b",
    re.IGNORECASE,
)
_ARCH_STARTUP_RE = re.compile(
    r"\b(?:startup|start[- ]up|bootstrap\w*|initializ\w*|entry\s*point|ordered|order\s+at|"
    r"mount(?:ed|ing)?|regist(?:er|ered|ration)|middleware\s+order)\b",
    re.IGNORECASE,
)


def adaptive_budget(
    query: str,
    *,
    max_context_chars: int = MAX_CONTEXT_CHARS,
    max_input_tokens: int = MAX_INPUT_TOKENS,
) -> tuple[int, int, int]:
    """Return ``(target_chars, target_tokens, max_items)`` scaled by question complexity."""
    if not _ENABLE_ADAPTIVE_PACK:
        return max_context_chars, max_input_tokens, MAX_ITEMS
    if _ARCH_STARTUP_RE.search(query):
        return min(max_context_chars, 28_000), min(max_input_tokens, MAX_INPUT_TOKENS), 16
    complex_q = bool(_COMPLEX_QUERY_RE.search(query)) or len(query.split()) >= 11
    if complex_q:
        return min(max_context_chars, 24_000), min(max_input_tokens, 7_200), 16
    return min(max_context_chars, 16_000), min(max_input_tokens, 5_000), 10
_TEST_PATH = re.compile(r"(^|/)(tests?|__tests__|__mocks__|spec|fixtures?|e2e)/|\.(test|spec)\.[cm]?[jt]sx?$"
                        r"|(^|/)(test-d|bench|benchmarks?)/|(^|/)bench(mark)?\.[cm]?[jt]sx?$|\.(test-d|bench)\.", re.I)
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
    "top entry entrypoint point factory core exports "
    # What a newcomer asks a whole project about: what is in it and what one meets first.
    "page pages screen visitor visitors see sees first function functions feature features key "
    "important offer offers provide provides export public".split())


def is_project_question(query: str, *, repo_name: str | None = None) -> bool:
    """Whether the question asks about the project as a whole and names nothing specific."""
    words = {word.lower() for word in _QUERY_TERMS.findall(query)}
    _, labels = _concept_groups(query)
    allowed = set(_PROJECT_WORDS)
    if repo_name:
        for tok in _QUERY_TERMS.findall(repo_name):
            allowed.add(tok.lower())
    return bool(_BROAD.search(query) and words & _PROJECT_WORDS and set(labels) <= allowed)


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
                self._defined.setdefault(chunk.name.lstrip("#"), []).append(chunk.id)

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
    if _ENABLE_STRICT_JUNK_FILTER:
        # Never allow test/bench/fixture chunks from established seeds to bypass filtering
        # when the user did NOT ask about tests (fallback only if nothing else survives).
        filtered = {chunk.id: chunk for chunk in all_chunks
                    if chunk.path not in stale and not _junk(chunk, keep_tests, generated)}
        if filtered:
            chunks = filtered
        else:
            chunks = {chunk.id: chunk for chunk in all_chunks
                      if chunk.path not in stale and (chunk.id in trusted or not _junk(chunk, keep_tests, generated))}
    else:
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
    if _ENABLE_DW72_MONOREPO and not keep_tests:
        for cid, chunk in chunks.items():
            if _NON_CORE_MONOREPO_RE.search(chunk.path):
                weight[cid] *= 0.45
    if _ENABLE_DW72_FUSION:
        # Generic executable-code signal: gently dampen pure import/re-export barrel chunks
        # relative to chunks containing executable statements (no filename/stem hardcoding).
        for cid, chunk in chunks.items():
            non_import = sum(1 for ln in chunk.text.splitlines()[:40] if not _IMPORT_ONLY_LINE_RE.match(ln))
            if non_import == 0:
                weight[cid] *= 0.65
    if _ENABLE_IMPL_OWNERSHIP and not re.search(r"\b(?:who calls|callers?|dependents?|consumers?|importers?|impact of|breaks? if|usages? of)\b", query, re.IGNORECASE):
        q_tokens = {tok.lower() for tok in _QUERY_TERMS.findall(query) if len(tok) >= 3}
        for cid, chunk in chunks.items():
            if chunk.kind not in ("function", "method", "class"):
                continue
            stem = chunk.path.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
            name_low = (chunk.name or "").lower()
            stem_hit = any(t in stem or stem in t for t in q_tokens if len(t) >= 4)
            name_hit = bool(name_low) and any(t in name_low for t in q_tokens if len(t) >= 4)
            if name_hit or stem_hit:
                weight[cid] *= 1.18 if (name_hit and stem_hit) else 1.10
    relevance = {chunk_id: weight[chunk_id] / (1 + rank / _RANK_SCALE) for rank, chunk_id in enumerate(order)}
    order = sorted(relevance, key=lambda c: -relevance[c])

    if "hops" in COMPONENTS and order:
        links = _Links(index, chunks)
        wants_callers = bool(re.search(r"\b(?:who calls|callers?|dependents?|consumers?|importers?|impact of|breaks? if|usages? of)\b", query, re.IGNORECASE))
        expanded_ids: set[str] = set()
        for _ in range(_HOPS):
            beam = [c for c in sorted(relevance, key=lambda c: (-relevance[c], c))
                    if c not in expanded_ids][:_BEAM]
            for parent in beam:
                expanded_ids.add(parent)
                neighbors = links.of(parent)
                scored = sorted(((table.support(c), c) for c in neighbors),
                                key=lambda pair: (-pair[0], pair[1]))
                for support, linked in scored[:_FANOUT]:
                    if support < _LINKED_FLOOR and parent != order[0]:
                        continue
                    # Generic hub damping during expansion when query is not asking for callers/impact.
                    hub = 1.0
                    if _ENABLE_DW72_FUSION and not wants_callers:
                        deg = len(links._calls.get(linked, ()))
                        if deg > 6:
                            hub = 1.0 / (1.0 + 0.12 * (deg - 6))
                    value = relevance[parent] * (_DECAY + (1 - _DECAY) * support) * weight[linked] * hub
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
        result = _with_handlers(links, chunks, weight, table, repository_routes(index), result)
        result = _with_callees(chunks.values(), table, result)
        if _ENABLE_DW75_ENTRYPOINT_HOPS:
            result = _with_small_entrypoints(links, chunks, result)
    if "macro" in COMPONENTS:
        result = _with_macro(query, table, documents, result)
        result = _with_prefix(chunks.values(), result)
    return result


def _with_handlers(links: _Links, chunks: dict[str, Chunk], weight: dict[str, float], table: ConceptTable,
                   routes: Iterable[Any], code: list[Chunk]) -> list[Chunk]:
    """Follow the execution path through requests, in both directions.

    A chosen function brings the request handler that calls it, and chosen client code that spells
    out an address of this repository brings the handler of that address.
    """
    routes = [route for route in routes if route.handler]
    routed = {chunk.path for chunk in chunks.values() if declares_routes(chunk.text)}
    routed |= {route.handler for route in routes}
    result = list(code)
    by_path: dict[str, list[Chunk]] = {}
    for chunk in chunks.values():
        by_path.setdefault(chunk.path, []).append(chunk)
    added = 0
    for picked in code[:_FOLLOWED]:
        if picked.path in routed or added >= _MAX_HANDLERS:
            continue
        found: dict[tuple[str, str], list[Chunk]] = {}
        for route in called_routes(_surroundings(picked, by_path[picked.path]), routes):
            serving = [c for c in by_path.get(route.handler, ()) if c.kind in ("function", "method")
                       and (c.name == route.method or (route.local or route.url) in c.text)]
            # Where the method is not written, the handler closest to the question is meant.
            key = (route.handler, route.url)
            if serving and max(table.support(c.id) for c in serving) > max(
                    (table.support(c.id) for c in found.get(key, ())), default=_LINKED_FLOOR):
                found[key] = serving
        for serving in found.values():
            # The start says what is accepted; the best-matching part answers the question.
            first = min(serving, key=lambda c: (c.start_line, c.id))
            best = max(serving, key=lambda c: (table.support(c.id), -c.start_line, c.id))
            for chunk in dict.fromkeys((first.id, best.id)):
                if chunks[chunk] not in result[:_FOLLOWED] and added < _MAX_HANDLERS:
                    if chunks[chunk] in result:
                        result.remove(chunks[chunk])
                    result.insert(result.index(picked) + 1, chunks[chunk])
                    added += 1
    for picked in code[:_FOLLOWED]:
        if not picked.name or picked.kind == "module" or picked.path in routed:
            continue
        callers = [chunks[c] for c in links.of(picked.id)
                   if chunks[c].path in routed and chunks[c].kind in ("function", "method")
                   and re.search(rf"(?<![\w$]){re.escape(picked.name)}\(", chunks[c].text)]
        if not callers:
            continue
        handler = max(callers, key=lambda chunk: (weight[chunk.id], chunk.id))
        if handler in result[:result.index(picked) + 2]:
            continue
        if handler in result:
            result.remove(handler)
        result.insert(result.index(picked) + 1, handler)
    return result


def _surroundings(chunk: Chunk, siblings: Iterable[Chunk]) -> str:
    """A chunk with the lines just around it: the address is often written beside a callback."""
    lines = {}
    for other in siblings:
        if other.start_line <= chunk.end_line and chunk.start_line <= other.end_line:
            for number, line in enumerate(other.text.split("\n"), other.start_line):
                if chunk.start_line - _NEARBY_LINES <= number <= chunk.end_line + _NEARBY_LINES:
                    lines.setdefault(number, line)
    return "\n".join(lines[number] for number in sorted(lines))


def _with_callees(chunks: Iterable[Chunk], table: ConceptTable, code: list[Chunk]) -> list[Chunk]:
    """Bring the helpers in the same file that a chosen function calls: they do the actual work.

    The functions of a very small file belong together and are brought the same way.
    """
    defined: dict[str, dict[str, list[Chunk]]] = {}
    for chunk in chunks:
        if chunk.name and chunk.kind in ("function", "method"):
            defined.setdefault(chunk.path, {}).setdefault(chunk.name.lstrip("#"), []).append(chunk)
    calls: dict[str, set[str]] = {}

    def called(chunk: Chunk) -> set[str]:
        if chunk.id not in calls:
            calls[chunk.id] = set(_OWN_CALL.findall(chunk.text)) - {(chunk.name or "").lstrip("#")}
        return calls[chunk.id]

    wanted: list[list[tuple[Chunk, Chunk]]] = []
    for picked in code[:_FOLLOWED]:
        if picked.kind not in ("function", "method"):
            continue
        local = defined[picked.path]
        every = [c for same in local.values() for c in same]
        small = len(every) <= _HELPERS_EACH + 1 and sum(len(c.text) for c in every) <= _HELPER_CHARS
        names = set(local) if small else called(picked)
        found = [local[name][0] for name in sorted(names) if len(local.get(name, ())) == 1]
        found = [c for c in found if len(c.text) <= _HELPER_CHARS and c not in code[:_FOLLOWED]
                 and not (picked.start_line <= c.start_line and c.end_line <= picked.end_line)]
        # A helper that everything calls (an event emitter) explains less than a specific one.
        users = {c.id: sum(c.name.lstrip("#") in called(other) for other in every) for c in found if c.name}
        found.sort(key=lambda c: (users[c.id] - 4 * table.support(c.id), c.start_line))
        wanted.append([(picked, helper) for helper in found[:_HELPERS_EACH]])
    result, added, used = list(code), set(), 0
    for turn in range(_HELPERS_EACH):  # every chosen function gets one before any gets two
        for pairs in wanted:
            if turn >= len(pairs) or len(added) >= _MAX_HELPERS or pairs[turn][1].id in added:
                continue
            picked, helper = pairs[turn]
            if used + len(helper.text) > _HELPERS_CHARS:
                continue
            used += len(helper.text)
            if helper in result:
                result.remove(helper)
            result.insert(result.index(picked) + 1, helper)
            added.add(helper.id)
    return result


def _with_small_entrypoints(links: _Links, chunks: dict[str, Chunk], code: list[Chunk]) -> list[Chunk]:
    """Bounded one-hop discovery of small wrapper/route/entrypoint files calling top callees.

    Strict guards: caller file must be compact (<= 60 lines), connected via a verified
    link to one of the top-3 matched callees, and NOT a high-degree hub (<= 8 links).
    """
    if not code:
        return code
    have_paths = {c.path for c in code[:8]}
    have_ids = {c.id for c in code}
    file_lines: dict[str, int] = {}
    for ch in chunks.values():
        file_lines[ch.path] = max(file_lines.get(ch.path, 0), ch.end_line)
    additions: list[Chunk] = []
    for picked in code[:3]:
        if picked.kind not in ("function", "method", "module"):
            continue
        for linked_id in sorted(links.of(picked.id)):
            ch = chunks.get(linked_id)
            if ch is None or ch.id in have_ids or ch.path in have_paths:
                continue
            if file_lines.get(ch.path, 999) > 60:
                continue
            if len(links.of(linked_id)) > 8:
                continue
            if ch.kind not in ("function", "method", "module"):
                continue
            # Prefer non-test production entrypoints.
            if _TEST_PATH.search(ch.path) or _NON_CORE_MONOREPO_RE.search(ch.path):
                continue
            additions.append(ch)
            have_paths.add(ch.path)
            have_ids.add(ch.id)
            if len(additions) >= 2:
                break
        if len(additions) >= 2:
            break
    if not additions:
        return code
    return code[:4] + additions + code[4:]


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
         budgeted: Callable[[int], int], *, max_items: int | None = None) -> list[tuple[dict[str, Any], Any]]:
    """Add whole chunks with file-diversity-first ordering inside the margin-adjusted budget."""
    cap_items = MAX_ITEMS if max_items is None else max(1, min(MAX_ITEMS, max_items))
    # First pass covers top-ranked distinct files ONLY inside the leading pool (never pulling
    # weak tail files ahead of a second implementation chunk in the #1 file).
    if _ENABLE_ADAPTIVE_PACK and len(candidates) > 1:
        lead = candidates[:8]
        tail = candidates[8:]
        first_per_file: list[Any] = []
        overflow: list[Any] = []
        seen_paths: set[str] = set()
        for cand in lead:
            fp = cand[0].path
            if fp not in seen_paths:
                seen_paths.add(fp)
                first_per_file.append(cand)
            else:
                overflow.append(cand)
        ordered = first_per_file + overflow + tail
    else:
        ordered = candidates
    # Preserve compact module-level definition chunks (constants, formulas, config objects)
    # for already-matched high-relevance files so they aren't starved out by distant helpers.
    if _ENABLE_DW75_MODULE_DEFS and len(ordered) > 3:
        top_paths = {cand[0].path for cand in candidates[:6]}
        mod_defs: list[Any] = []
        rest: list[Any] = []
        head = ordered[:3]
        for cand in ordered[3:]:
            ch = cand[0]
            span = ch.end_line - ch.start_line + 1
            if (
                ch.kind == "module"
                and ch.path in top_paths
                and span <= 80
                and len(ch.text) <= 2_400
                and not _is_import_only_chunk(ch)
            ):
                mod_defs.append(cand)
            else:
                rest.append(cand)
        if mod_defs:
            ordered = head + mod_defs[:2] + rest + mod_defs[2:]
    packed: list[tuple[dict[str, Any], Any]] = []
    used = misses = 0
    for candidate in ordered:
        chunk, *context = candidate
        if len(packed) >= cap_items or misses >= _PACK_MISSES:
            break
        # Drop exact containment OR heavy overlap (>=70%) on the same file to eliminate redundant excerpts.
        c_len = max(1, chunk.end_line - chunk.start_line + 1)
        if any(
            item["path"] == chunk.path
            and (min(chunk.end_line, item["end_line"]) - max(chunk.start_line, item["start_line"]) + 1)
            >= 0.70 * c_len
            for item, _ in packed
        ):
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
    # DW-7.5.1 non-displacing spare-budget module definition pass (experimental, default OFF):
    # Strictly appends compact non-import-only module-level definitions belonging to already-packed
    # top-3 files ONLY when spare item, char, and token budget remain. Zero displacement!
    if _ENABLE_DW751_SPARE_MOD_DEFS and packed and len(packed) < cap_items:
        top_packed_paths = {item["path"] for item, _ in packed[:3]}
        packed_ids = {cand[0].id for _, cand in packed}
        for candidate in candidates:
            if len(packed) >= cap_items:
                break
            chunk, *context = candidate
            if chunk.id in packed_ids or chunk.kind != "module" or chunk.path not in top_packed_paths:
                continue
            span = chunk.end_line - chunk.start_line + 1
            if span > 80 or len(chunk.text) > 2_400 or _is_import_only_chunk(chunk):
                continue
            c_len = max(1, span)
            if any(
                item["path"] == chunk.path
                and (min(chunk.end_line, item["end_line"]) - max(chunk.start_line, item["start_line"]) + 1)
                >= 0.70 * c_len
                for item, _ in packed
            ):
                continue
            room = max_chars - used
            if len(chunk.text) > room:
                continue
            piece = excerpt(chunk, qterms, len(chunk.text))
            if piece is None:
                continue
            code = clean(piece[0], multiline=True)
            item = build_item(f"E{len(packed) + 1}", chunk, *context, code, piece[1])
            if budgeted(total_tokens([i for i, _ in packed] + [item])) <= max_input_tokens:
                packed.append((item, candidate))
                packed_ids.add(chunk.id)
                used += len(code)
    # DW-7.5.2 (redundancy replace ON, adaptive items OFF): preserve compact module-level definitions belonging
    # to already-packed top-3 files without displacing unique symbols or breaking multi-file chains.
    if (_ENABLE_DW752_REDUNDANCY_REPLACE or _ENABLE_DW752_ADAPTIVE_ITEMS) and packed:
        top_packed_paths = {item["path"] for item, _ in packed[:3]}
        packed_ids = {cand[0].id for _, cand in packed}

        def _eligible_mod_defs() -> list[tuple[Any, Any, str]]:
            found: list[tuple[Any, Any, str]] = []
            for candidate in candidates:
                chunk, *context = candidate
                if chunk.id in packed_ids or chunk.kind != "module" or chunk.path not in top_packed_paths:
                    continue
                span = chunk.end_line - chunk.start_line + 1
                if span > 80 or len(chunk.text) > 2_400 or _is_import_only_chunk(chunk):
                    continue
                c_len = max(1, span)
                if any(
                    item["path"] == chunk.path
                    and (min(chunk.end_line, item["end_line"]) - max(chunk.start_line, item["start_line"]) + 1)
                    >= 0.70 * c_len
                    for item, _ in packed
                ):
                    continue
                piece = excerpt(chunk, qterms, len(chunk.text))
                if piece is None:
                    continue
                found.append((candidate, piece, clean(piece[0], multiline=True)))
            return found

        def _term_set(text: str) -> set[str]:
            return {tok.lower() for tok in _QUERY_TERMS.findall(text)} & qterms

        mod_defs = _eligible_mod_defs()
        if _ENABLE_DW752_ADAPTIVE_ITEMS and mod_defs:
            extra_cap = min(MAX_ITEMS, cap_items + 2)
            for candidate, piece, code in mod_defs:
                if len(packed) >= extra_cap:
                    break
                cur_tokens = budgeted(total_tokens([i for i, _ in packed]))
                if max_input_tokens - cur_tokens < 400 or used + len(code) > max_chars:
                    continue
                chunk, *context = candidate
                item = build_item(f"E{len(packed) + 1}", chunk, *context, code, piece[1])
                if budgeted(total_tokens([i for i, _ in packed] + [item])) <= max_input_tokens:
                    packed.append((item, candidate))
                    packed_ids.add(chunk.id)
                    used += len(code)
        elif _ENABLE_DW752_REDUNDANCY_REPLACE and mod_defs:
            # Replace only a genuinely redundant tail chunk (same file has >=2 packed chunks AND
            # chunk adds zero novel query terms beyond the other packed chunks in that same file).
            by_file: dict[str, list[int]] = {}
            for idx, (item, _c) in enumerate(packed):
                by_file.setdefault(item["path"], []).append(idx)
            replaced = 0
            for candidate, piece, code in mod_defs[:2]:
                if len(packed) < cap_items and used + len(code) <= max_chars:
                    chunk, *context = candidate
                    item = build_item(f"E{len(packed) + 1}", chunk, *context, code, piece[1])
                    if budgeted(total_tokens([i for i, _ in packed] + [item])) <= max_input_tokens:
                        packed.append((item, candidate))
                        packed_ids.add(chunk.id)
                        used += len(code)
                        continue
                victim_idx: int | None = None
                top_code_blob = "\n".join(it.get("code", "") for it, _ in packed[:6])
                for idx in range(len(packed) - 1, 5, -1):
                    v_item, _vc = packed[idx]
                    v_path = v_item["path"]
                    if v_path in top_packed_paths or len(by_file.get(v_path, ())) < 2:
                        continue
                    # Never evict a chunk that carries a verified graph edge or call chain.
                    if v_item.get("graph_evidence") or v_item.get("call_edges"):
                        continue
                    v_sym = v_item.get("symbol_name")
                    # Never evict a unique symbol referenced directly inside leading evidence.
                    if v_sym and len(v_sym) >= 3 and re.search(rf"\b{re.escape(v_sym)}\b", top_code_blob):
                        continue
                    v_terms = _term_set(v_item.get("code", ""))
                    other_terms: set[str] = set()
                    vs, ve = int(v_item["start_line"]), int(v_item["end_line"])
                    v_span = max(1, ve - vs + 1)
                    overlaps_peer = False
                    for oidx in by_file[v_path]:
                        if oidx == idx:
                            continue
                        o_item = packed[oidx][0]
                        other_terms |= _term_set(o_item.get("code", ""))
                        os_, oe = int(o_item["start_line"]), int(o_item["end_line"])
                        if min(ve, oe) - max(vs, os_) + 1 >= 0.5 * v_span:
                            overlaps_peer = True
                    # Zero novel query terms alone is NOT sufficient: require either >=50% line
                    # overlap with a same-file peer OR an unreferenced compact helper/wrapper.
                    if v_terms <= other_terms and (overlaps_peer or v_span <= 15):
                        victim_idx = idx
                        break
                if victim_idx is None:
                    continue
                chunk, *context = candidate
                trial = list(packed)
                new_item = build_item(f"E{victim_idx + 1}", chunk, *context, code, piece[1])
                old_len = len(trial[victim_idx][0].get("code", ""))
                trial[victim_idx] = (new_item, candidate)
                if used - old_len + len(code) <= max_chars and budgeted(total_tokens([i for i, _ in trial])) <= max_input_tokens:
                    packed = trial
                    packed_ids.add(chunk.id)
                    used = used - old_len + len(code)
                    by_file = {}
                    for i2, (it2, _c2) in enumerate(packed):
                        by_file.setdefault(it2["path"], []).append(i2)
                    replaced += 1
            if replaced:
                packed = [({**it, "id": f"E{i + 1}"}, cand) for i, (it, cand) in enumerate(packed)]
    return packed
