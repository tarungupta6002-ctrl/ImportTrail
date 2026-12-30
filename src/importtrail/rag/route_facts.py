"""Full request addresses computed from the code, and their use on model-written text.

Route declarations rarely spell the whole address: a NestJS global prefix, a router mount or a
base path is set elsewhere. These are resolved deterministically here, so an answer or wiki page
that quotes only the local part can be completed without asking a model.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path
import re

from importtrail.analysis import analyze_repository
from importtrail.rag.storage import SQLiteIndex
from importtrail.rag.wiki_topics import Route, find_routes

MAX_FACTS = 20
_MAX_SOURCE_CHARS = 200_000
_METHOD = re.compile(r"\b(GET|POST|PUT|PATCH|DELETE)\b")
_ROUTE_TALK = re.compile(r"\b(?:GET|POST|PUT|PATCH|DELETE)\b|(?i:\b(?:endpoint|route|request)s?\b)")
_FENCE = re.compile(r"(```.*?```)", re.S)


@lru_cache(maxsize=8)
def _routes(root: str, fingerprint: tuple[tuple[str, str], ...]) -> tuple[Route, ...]:
    paths = {path for path, _content_hash in fingerprint}
    analysis = analyze_repository(Path(root))
    targets = {(d.source, d.specifier): d.target for d in analysis.dependencies
               if d.source in paths and d.target in paths and d.source != d.target}
    sources = {}
    for path in sorted(paths):
        try:
            sources[path] = (Path(root) / path).read_text(encoding="utf-8", errors="replace")[:_MAX_SOURCE_CHARS]
        except OSError:
            continue
    return tuple(find_routes(sources, targets))


def repository_routes(index: SQLiteIndex) -> tuple[Route, ...]:
    """Every route of the indexed repository, cached until an indexed file changes."""
    with index.snapshot():
        hashes = {f.path: f.content_hash for f in index.list_files()}
    return routes_for(index.metadata.repository_root, hashes)


def routes_for(root: Path | str, hashes: Mapping[str, str]) -> tuple[Route, ...]:
    """Routes declared by the production files among ``hashes`` (path to content hash)."""
    from importtrail.rag.retrieval import _is_non_prod_path

    return _routes(str(root), tuple(sorted((p, h) for p, h in hashes.items() if not _is_non_prod_path(p))))


def route_facts(routes: Iterable[Route], paths: Iterable[str]) -> tuple[str, ...]:
    """Full addresses declared or handled by the given files."""
    wanted = set(paths)
    found = sorted({f"{r.method} {r.url} ({r.declared_in})" for r in routes
                    if r.declared_in in wanted or r.handler in wanted})
    return tuple(found[:MAX_FACTS])


def _spellings(routes: Iterable[Route]) -> Mapping[str, list[Route]]:
    """Every partial spelling of an address (without its leading slash) and the routes it can mean."""
    found: dict[str, list[Route]] = {}
    for route in routes:
        local = [part for part in route.local.split("/") if part]
        full = [part for part in route.url.split("/") if part]
        if not local or len(full) <= len(local):
            continue
        for start in range(1, len(full) - len(local) + 1):
            found.setdefault("/".join(full[start:]), []).append(route)
    return found


def complete_paths(text: str, routes: Iterable[Route]) -> str:
    """Replace a partly written request address with the full one when only one can be meant.

    A one-word address is only completed where the text is clearly talking about a request, and
    an address that several routes could mean, or that also exists as written, is left alone.
    """
    routes = tuple(routes)
    spellings = _spellings(routes)
    if not spellings:
        return text
    real = {route.url.strip("/") for route in routes}
    # One pass, longest first, so that a completed address is never completed again.
    pattern = re.compile(r"(?<![\w/.:-])(/?)(" + "|".join(
        re.escape(s) for s in sorted(spellings, key=len, reverse=True)) + r")(?![\w/-]|\.\w|:\w)")

    def replace(match: re.Match[str]) -> str:
        slash, spelled = match.group(1), match.group(2)
        if spelled in real or (not slash and "/" not in spelled):
            return match.group()
        before = match.string[max(0, match.start() - 60):match.start()]
        if "/" not in spelled and not _ROUTE_TALK.search(before + match.string[match.end():match.end() + 30]):
            return match.group()
        meant = spellings[spelled]
        method = _METHOD.findall(before)
        if method:
            meant = [r for r in meant if r.method in (method[-1], "ANY", "ALL")] or meant
        urls = {r.url for r in meant}
        return urls.pop() if len(urls) == 1 else match.group()

    return "".join(part if part.startswith("```") else pattern.sub(replace, part)
                   for part in _FENCE.split(text))
