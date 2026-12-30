"""Feature discovery for the wiki from routes, handlers, file names, symbols and imports.

Deterministic and repository independent: only common JavaScript and TypeScript web conventions
are used. A feature is named by what serves a route or by a file stem repeated across layers, then
grows along imports to files whose path or symbols use the same word.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import PurePosixPath
import re
from typing import Any

_LAYERS = {"controllers", "controller", "routes", "router", "models", "model", "services", "service",
           "handlers", "views", "middleware", "middlewares", "repositories", "entities", "schemas",
           "store", "stores", "reducers", "actions", "hooks", "components", "pages", "api", "resolvers"}
_ROLE_SUFFIX = re.compile(
    r"(?:[._-](?:controller|service|model|routes?|router|module|entity|dto|schema|middleware|handler|resolver|"
    r"repository|store|slice)|(?<=[a-z])(?:Controller|Service|Model|Routes?|Router|Handler|Repository))$", re.I)
_GENERIC = {"index", "main", "app", "util", "type", "config", "constant", "helper", "common", "server",
            # Framework file conventions, not feature names.
            "route", "page", "layout", "loading", "error", "template", "default"}
# A stem repeated in more files than this is a naming convention, not one feature.
_MAX_STEM_FILES = 12
_URL_NOISE = {"api", "rest", "v1", "v2", "v3"}
_RECEIVER = r"(?:app|server|api|fastify|route|\w*[Rr]outer)"
_CALL_ROUTE = re.compile(
    rf"\b{_RECEIVER}\s*\.\s*(get|post|put|patch|delete|all)\s*\(\s*(['\"`])(/[^'\"`\n]*)\2\s*,")
_CHAIN_ROUTE = re.compile(rf"\b{_RECEIVER}\s*\.\s*route\s*\(\s*(['\"`])(/[^'\"`\n]*)\1\s*\)")
_CONTROLLER = re.compile(r"@Controller\s*\(\s*(?:['\"`]([^'\"`\n]*)['\"`])?")
_DECORATOR = re.compile(r"@(Get|Post|Put|Patch|Delete)\s*\(\s*(?:['\"`]([^'\"`\n]*)['\"`])?")
_EXPORTED_METHOD = re.compile(r"export\s+(?:async\s+)?(?:function|const)\s+(GET|POST|PUT|PATCH|DELETE)\b")
_REQUIRE = re.compile(r"(?:const|let|var)\s+(\w+|\{[^}]*\})\s*=\s*require\(\s*['\"]([^'\"]+)['\"]")
_IMPORT = re.compile(r"import\s+([^'\";]+?)\s+from\s*['\"]([^'\"]+)['\"]")
_GLOBAL_PREFIX = re.compile(r"\.setGlobalPrefix\s*\(\s*['\"`]([^'\"`\n]*)['\"`]")
_BASE_PATH = re.compile(r"\bbasePath\s*:\s*['\"`](/[^'\"`\n]*)['\"`]")
_MOUNT = re.compile(
    rf"\b{_RECEIVER}\s*\.\s*use\s*\(\s*(?:['\"`](/[^'\"`\n]*)['\"`]\s*,\s*)?"
    r"(?:require\(\s*['\"]([^'\"]+)['\"]\s*\)|([A-Za-z_$][\w$]*))\s*\)")
_REGISTER = re.compile(
    r"\.register\s*\(\s*(?:require\(\s*['\"]([^'\"]+)['\"]\s*\)|([A-Za-z_$][\w$]*))\s*,"
    r"\s*\{[^}]*\bprefix\s*:\s*['\"`](/[^'\"`\n]*)['\"`]")
_ROUTING = re.compile(rf"@(?:Controller|Get|Post|Put|Patch|Delete)\b|\b{_RECEIVER}\s*\.\s*(?:get|post|put|patch|delete)\s*\(\s*['\"`]/")
_ADDRESS = re.compile(r"['\"`](?:\$\{[^}]*\}|https?://[^/'\"`\s]*)?(/(?:\$\{[^}]*\}|[^'\"`\s?#])+)")
_ROOTS = {"src", "source", "lib", "server", "client"}
_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")


def stem(name: str) -> str:
    """A singular, role-free feature word for a file or URL segment."""
    name = _ROLE_SUFFIX.sub("", name)
    return name[:-1].lower() if name.lower().endswith("s") and len(name) > 3 else name.lower()


def words(text: str) -> set[str]:
    return {stem(word) for word in _WORD.findall(text)}


def file_stem(path: str) -> str:
    return stem(PurePosixPath(path).name.rsplit(".", 1)[0])


@dataclass(frozen=True, slots=True)
class Route:
    """One HTTP route, the file that declares it and the file that handles it."""

    method: str
    url: str
    declared_in: str
    handler: str
    local: str = ""  # the address as written, before any prefix

    @property
    def label(self) -> str:
        return f"{self.method} {self.url}"


def _bindings(path: str, text: str, targets: Mapping[tuple[str, str], str]) -> dict[str, str]:
    """Local names that stand for another file of this repository."""
    found: dict[str, str] = {}
    for clause, specifier in [*_REQUIRE.findall(text), *_IMPORT.findall(text)]:
        target = targets.get((path, specifier))
        if target:
            for name in re.findall(r"[A-Za-z_$][\w$]*", clause):
                if name not in ("as", "type"):
                    found[name] = target
    return found


def _file_url(path: str) -> str | None:
    """The URL of a file-based (Next.js style) API route."""
    parts = list(PurePosixPath(path).parts)
    name = parts[-1].rsplit(".", 1)[0]
    if name == "route" and "app" in parts[:-1]:
        parts = parts[parts.index("app") + 1:-1]
    elif "pages" in parts[:-1] and "api" in parts[parts.index("pages") + 1:-1]:
        parts = parts[parts.index("pages") + 1:-1] + ([] if name == "index" else [name])
    else:
        return None
    return "/" + "/".join(part for part in parts if not part.startswith("("))


def declares_routes(text: str) -> bool:
    return bool(_ROUTING.search(text))


def _sets_prefix(text: str) -> bool:
    """A real prefix: not every ``use('/x', ...)``, which also serves static files and middleware."""
    return bool(_GLOBAL_PREFIX.search(text) or _BASE_PATH.search(text) or _REGISTER.search(text)
                or any(address for address, _specifier, _name in _MOUNT.findall(text)))


def prefix_chunks(chunks: Iterable[Any], limit: int = 1) -> list[Any]:
    """The smallest chunk that sets an address prefix for routes declared elsewhere."""
    found = sorted((c for c in chunks if _sets_prefix(c.text)), key=lambda c: (len(c.text), c.path, c.start_line))
    return found[:limit]


def _join(*parts: str) -> str:
    return "/" + "/".join(part.strip("/") for part in parts if part.strip("/"))


def _mounts(sources: Mapping[str, str], targets: Mapping[tuple[str, str], str]) -> dict[str, str]:
    """The prefix under which each router file is mounted, following nested routers."""
    parents: dict[str, tuple[str, str]] = {}
    for path in sorted(sources):
        names = _bindings(path, sources[path], targets)
        found = [(address, specifier, name) for address, specifier, name in _MOUNT.findall(sources[path])]
        found += [(address, specifier, name) for specifier, name, address in _REGISTER.findall(sources[path])]
        for address, specifier, name in found:
            child = targets.get((path, specifier)) if specifier else names.get(name)
            if child and child != path:
                parents.setdefault(child, (path, address))

    def prefix(path: str, seen: frozenset[str]) -> str:
        if path not in parents or path in seen:
            return ""
        parent, address = parents[path]
        return _join(prefix(parent, seen | {path}), address)

    return {path: prefix(path, frozenset()) for path in parents}


def find_routes(sources: Mapping[str, str], targets: Mapping[tuple[str, str], str]) -> list[Route]:
    """Routes declared by Express-like calls, NestJS decorators or file-based API folders.

    Addresses include the prefix a framework adds: a NestJS global prefix, the path a router
    is mounted or registered under, and a Next.js base path.
    """
    routes: list[Route] = []
    middleware: set[str] = set()
    for path in sorted(sources):
        text = sources[path]
        url = _file_url(path)
        if url is not None:
            methods = _EXPORTED_METHOD.findall(text) or ["ANY"]
            routes.extend(Route(method, url, path, path) for method in dict.fromkeys(methods))
            continue
        controller = _CONTROLLER.search(text)
        if controller:
            prefix = (controller.group(1) or "").strip("/")
            for method, tail in _DECORATOR.findall(text):
                full = "/" + "/".join(part for part in (prefix, tail.strip("/")) if part)
                routes.append(Route(method.upper(), full, path, path))
            continue
        calls = [(m.start(), m.end(), m.group(1).upper(), m.group(3)) for m in _CALL_ROUTE.finditer(text)]
        calls += [(m.start(), m.end(), "ANY", m.group(2)) for m in _CHAIN_ROUTE.finditer(text)]
        if not calls:
            continue
        names = _bindings(path, text, targets)
        calls.sort()
        for position, (_start, end, method, address) in enumerate(calls):
            limit = calls[position + 1][0] if position + 1 < len(calls) else len(text)
            # Options such as a schema may be long; a handler written in place ends the arguments.
            arguments = text[end:min(limit, end + 4_000)]
            inline = re.search(r"=>|\bfunction\b", arguments)
            arguments = arguments[:inline.start()] if inline else arguments[:400].split(";")[0]
            # Earlier arguments are middleware; the last imported name is the handler.
            used = [names[name] for name in re.findall(r"(?<![.\w$])([A-Za-z_$][\w$]*)", arguments) if name in names]
            middleware.update(used if inline else used[:-1])
            routes.append(Route(method, address, path, used[-1] if used and not inline else path))
    everything = "\n".join(sources[path] for path in sorted(sources))
    global_prefix = next(iter(_GLOBAL_PREFIX.findall(everything)), "")
    base_path = next((found for path in sorted(sources) if PurePosixPath(path).name.startswith("next.config.")
                      for found in _BASE_PATH.findall(sources[path])), "")
    mounted = _mounts(sources, targets)

    def full(route: Route) -> Route:
        if _file_url(route.declared_in) is not None:
            prefix = base_path
        elif _CONTROLLER.search(sources[route.declared_in]):
            prefix = global_prefix
        else:
            prefix = mounted.get(route.declared_in, "")
        url = _join(prefix, route.url) if prefix else route.url
        # A file that runs before other handlers is middleware, even where it comes last.
        handler = route.declared_in if route.handler in middleware else route.handler
        return replace(route, url=url, handler=handler, local=route.url)

    return [full(route) for route in routes]


def route_spans(text: str) -> list[tuple[int, int, str]]:
    """``(start, end, label)`` offsets of each Express-like route, its declaration with its body."""
    calls = [(m.start(), f"{m.group(1).upper()} {m.group(3)}") for m in _CALL_ROUTE.finditer(text)]
    ends = [start for start, _label in calls[1:]] + [len(text)]
    return [(start, end, label) for (start, label), end in zip(calls, ends)]


def called_routes(text: str, routes: Iterable[Route]) -> list[Route]:
    """Routes whose whole address the code spells out, as a client calling them does."""
    shapes: dict[tuple[str, ...], list[Route]] = {}
    for route in routes:
        shapes.setdefault(_address(route.url), []).append(route)
    found: dict[Route, None] = {}
    for match in _ADDRESS.finditer(text):
        shape = _address(match.group(1))
        if any(part != "*" and part not in _URL_NOISE for part in shape):
            asked = re.search(r"\bmethod\s*:\s*['\"`](\w+)", text[match.end():match.end() + 200])
            same = shapes.get(shape, [])
            exact = [r for r in same if asked and r.method == asked.group(1).upper()]
            found.update(dict.fromkeys(exact or same))
    return list(found)


def _address(url: str) -> tuple[str, ...]:
    return tuple("*" if part[0] in ":[{$*" else part.lower() for part in url.split("/") if part)


def file_term(path: str) -> str | None:
    """What a route file is about: its own name, or its folder's when the name is a convention."""
    parts = PurePosixPath(path).parts
    for name in (parts[-1].rsplit(".", 1)[0], *parts[-2:-1]):
        term = stem(name)
        if (term not in _GENERIC and len(term) > 1 and name.lower() not in _LAYERS | _URL_NOISE | _ROOTS
                and name[0] not in "([_"):
            return term
    return None


def _url_word(url: str) -> str | None:
    for part in url.split("/"):
        if part and part.lower() not in _URL_NOISE and part[0] not in ":[{*$":
            return stem(part)
    return None


@dataclass
class Feature:
    term: str
    files: set[str] = field(default_factory=set)
    routes: list[str] = field(default_factory=list)


def find_features(files: Iterable[str], imports: Iterable[tuple[str, str]], routes: Iterable[Route],
                  symbols: Mapping[str, Iterable[str]]) -> list[Feature]:
    """Group files into features; each file belongs to at most one."""
    files = sorted(files)
    features: dict[str, Feature] = {}
    owner: dict[str, str] = {}

    def claim(term: str, path: str) -> None:
        feature = features.setdefault(term, Feature(term))
        if path in files and path not in owner:
            owner[path] = term
            feature.files.add(path)

    for route in routes:
        term = file_stem(route.handler) if route.handler != route.declared_in else None
        if term is None or term in _GENERIC:
            term = _url_word(route.local or route.url)
            # "/:id/assign" in tasks/index.ts is about tasks: the file names the topic unless the
            # address agrees with it. A file-based address already is its folder.
            if _file_url(route.declared_in) is None and (term is None or term not in words(route.declared_in)):
                term = file_term(route.declared_in) or term
            term = term or _url_word(route.url)
        if term is None or term in _GENERIC or len(term) < 2:
            continue
        features.setdefault(term, Feature(term)).routes.append(route.label)
        claim(term, route.handler)

    # A folder named after a routed feature belongs to it, subfolders included (one folder per module).
    for path in files:
        for folder in reversed(PurePosixPath(path).parts[:-1]):
            term = stem(folder)
            if term in features and features[term].routes:
                claim(term, path)
                break

    stems: dict[str, list[str]] = {}
    for path in files:
        if set(part.lower() for part in PurePosixPath(path).parts[:-1]) & _LAYERS:
            stems.setdefault(file_stem(path), []).append(path)
    for term, members in stems.items():
        repeated = len({str(PurePosixPath(p).parent) for p in members}) >= 2 and len(members) <= _MAX_STEM_FILES
        if term not in _GENERIC and (repeated or term in features):
            for path in members:
                claim(term, path)

    # Grow along imports, but only into files that talk about the same thing.
    neighbours: dict[str, set[str]] = {}
    for source, target in imports:
        neighbours.setdefault(source, set()).add(target)
        neighbours.setdefault(target, set()).add(source)
    for path in files:
        if path in owner:
            continue
        said = words(path) | {word for name in symbols.get(path, ()) for word in words(name)}
        near = [owner[other] for other in neighbours.get(path, ()) if other in owner and owner[other] in said]
        if near:
            claim(min(near, key=lambda term: (term not in words(path), -near.count(term), term)), path)

    kept = [f for f in features.values() if f.files and (len(f.files) >= 2 or f.routes)]
    for feature in kept:
        feature.routes = sorted(dict.fromkeys(feature.routes))
    return sorted(kept, key=lambda f: (-(len(f.files) + len(f.routes)), f.term))
