"""Which files are the core of a repository, judged from its layout and manifest alone.

Deterministic and repository-independent: application entry points and public exports come first;
documentation sites, examples, tool configuration and unrequested variants of a module come later.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any

# Folders that show or document a project rather than being it.
_SIDE = frozenset("website docs docs-site documentation examples example demo demos playground site "
                  "www benchmarks bench".split())
_CODE_ROOTS = frozenset(("src", "app", "lib"))
_TOOL_CONFIG = re.compile(r"(?:^\.[^/]*|\.config|rc)\.[cm]?[jt]s$")
_CONFIG_WORDS = frozenset("config configuration configure configured lint linting build tooling bundle "
                          "bundler setup test tests testing".split())
_SEVERAL_VARIANTS = frozenset("social provider providers oauth third party every each all".split())
_SOURCE = (".ts", ".tsx", ".js", ".jsx", ".mts", ".mjs", ".cjs", ".cts")
# Where applications and libraries conventionally start, most telling first.
_ENTRY_NAMES = ("src/main", "src/index", "index", "app/page", "src/app/page", "pages/index", "src/pages/index",
                "src/app.module", "src/server", "server", "src/app", "app", "app/layout", "src/main/index",
                "source/index", "source/main", "lib/index")
_REQUEST_FILE = re.compile(r"^(?:src/)?(?:middleware|proxy)\.[cm]?[jt]s$")
_BUILD_FOLDER = re.compile(r"^(?:dist|build|lib|out)/(?:(?:esm|cjs|es|module)/)?")
_EXPORT_FROM = re.compile(r"export\s+(?!type\b)(?:\{([^}]*)\}|\*)\s*from\s*['\"](\.[^'\"]+)['\"]")
_MAX_EXPORTS = 10
_MAX_METHODS = 4


def is_tool_config(path: str) -> bool:
    """Lint, bundler and test configuration near the repository root, not application settings."""
    parts = PurePosixPath(path).parts
    return len(parts) <= 2 and parts[0] not in _CODE_ROOTS and bool(_TOOL_CONFIG.search(parts[-1]))


def side_folder(path: str) -> str | None:
    """The documentation-site or example folder a code file sits in, if any."""
    if not path.endswith(_SOURCE):
        return None
    return next((part for part in PurePosixPath(path).parts[:-1][:2] if part.lower() in _SIDE), None)


class Priority:
    """A weight per path for one question: 1 for core code, lower for what was not asked about."""

    def __init__(self, paths: Iterable[str], words: Iterable[str] = ()) -> None:
        paths = set(paths)
        self._words = {word.lower() for word in words}
        self._folders = {"/".join(PurePosixPath(p).parts[:i]) for p in paths
                         for i in range(1, len(PurePosixPath(p).parts))}
        self._has_core = any(not side_folder(p) and not is_tool_config(p)
                             for p in paths if p.endswith(_SOURCE))

    def _asked(self, name: str) -> bool:
        forms = {name, name + "s", name.rstrip("s")}
        return bool(forms & self._words)

    def _unrequested_variant(self, path: str) -> bool:
        """``auth-facebook/`` beside ``auth/`` is one variant; prefer ``auth/`` unless it is named."""
        if self._words & _SEVERAL_VARIANTS:
            return False
        parts = PurePosixPath(path).parts[:-1]
        for depth, folder in enumerate(parts):
            pieces = re.split(r"[-_]", folder.lower())
            for cut in range(1, len(pieces)):
                for base, rest in ((pieces[:cut], pieces[cut:]), (pieces[cut:], pieces[:cut])):
                    sibling = "/".join((*parts[:depth], "-".join(base)))
                    if sibling in self._folders and not any(self._asked(piece) for piece in rest):
                        return True
        return False

    def weight(self, path: str) -> float:
        value = 1.0
        side = side_folder(path)
        if side and self._has_core and not self._asked(side.lower()):
            value *= 0.4
        if is_tool_config(path) and not self._words & _CONFIG_WORDS:
            value *= 0.5
        if self._unrequested_variant(path):
            value *= 0.6
        return value


def _manifest_targets(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _manifest_targets(item)
    elif isinstance(value, list):
        for item in value:
            yield from _manifest_targets(item)


def _resolve(stem: str, paths: set[str]) -> str | None:
    base = re.sub(r"\.d\.ts$|\.[cm]?[jt]sx?$", "", stem)
    for candidate in (stem, *(base + ext for ext in _SOURCE), *(f"{base}/index{ext}" for ext in _SOURCE)):
        if candidate in paths:
            return candidate
    return None


def entry_points(root: Path, paths: Iterable[str]) -> list[str]:
    """Files where the application or package starts, from package.json and common conventions."""
    paths = set(paths)
    found: dict[str, None] = {}
    try:
        manifest = json.loads((root / "package.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        manifest = {}
    if isinstance(manifest, dict):
        for key in ("exports", "main", "module", "bin"):
            for target in _manifest_targets(manifest.get(key)):
                plain = target.removeprefix("./")
                # A published build folder usually mirrors the source folder.
                for option in (plain, *(_BUILD_FOLDER.sub(folder, plain) for folder in ("src/", "source/", "lib/"))):
                    if (hit := _resolve(option, paths)) and not side_folder(hit):
                        found.setdefault(hit)
                        break
    # A route group such as ``app/(shop)/page.tsx`` serves the address without the group.
    plain_paths: dict[str, str] = {}
    for path in sorted(paths):
        plain_paths.setdefault(re.sub(r"(?<=/)\([^/]+\)/", "", path), path)
    for name in _ENTRY_NAMES:
        if hit := _resolve(name, set(plain_paths)):
            found.setdefault(plain_paths[hit])
    return list(found)


def request_files(paths: Iterable[str]) -> list[str]:
    """Next.js middleware (``proxy`` in newer versions), which decides what a visitor reaches first."""
    return sorted(path for path in paths if _REQUEST_FILE.search(path))


def readme_calls(root: Path) -> Counter[str]:
    """How often the README shows each function being called, as in ``queue.add(``."""
    text = "\n".join(p.read_text(encoding="utf-8", errors="replace")[:100_000]
                     for p in sorted(root.glob("[Rr][Ee][Aa][Dd][Mm][Ee]*")) if p.is_file())
    return Counter(re.findall(r"[.`#]([A-Za-z_$][\w$]*)\(", text))


def public_exports(entries: Iterable[str], texts: dict[str, str]) -> list[tuple[str, str | None]]:
    """``(file, name)`` for what the entry files re-export from this repository; ``None`` means all."""
    paths, result = set(texts), []
    for entry in entries:
        for names, source in _EXPORT_FROM.findall(texts.get(entry, "")):
            parts: list[str] = []
            for part in (*PurePosixPath(entry).parts[:-1], *source.split("/")):
                if part == "..":
                    parts = parts[:-1]
                elif part != ".":
                    parts.append(part)
            target = _resolve("/".join(parts), paths)
            if not target:
                continue
            wanted = [n.split(" as ")[0].strip() for n in names.split(",")] if names else [None]
            result.extend((target, name) for name in wanted
                          if name is None or (name and not name.startswith(("unstable_", "type "))))
    return result


def package_scripts(root: Path) -> dict[str, list[str]]:
    """Source files that a package.json script names, with those script names."""
    try:
        scripts = json.loads((root / "package.json").read_text(encoding="utf-8")).get("scripts", {})
        items = sorted(scripts.items())
    except (OSError, ValueError, AttributeError):
        return {}
    found: dict[str, list[str]] = {}
    for name, command in items:
        for target in re.findall(r"(?<![\w./-])(?:\./)?([\w.-]+(?:/[\w.-]+)+\.[cm]?[jt]sx?)\b", str(command)):
            names = found.setdefault(target, [])
            if len(names) < 4 and name[:40] not in names:
                names.append(name[:40])
    return found


def core_chunks(root: Path, chunks: Iterable[Any]) -> list[Any]:
    """The first declarations of the entry points, then what the package publicly exports."""
    by_path: dict[str, list[Any]] = {}
    for chunk in sorted(chunks, key=lambda c: (c.path, c.start_line)):
        if "#p" not in chunk.id:
            by_path.setdefault(chunk.path, []).append(chunk)
    entries = entry_points(root, by_path)[:3]
    texts = {path: "\n".join(c.text for c in by_path[path]) for path in by_path}
    picked: dict[str, Any] = {}
    for entry in entries:
        declared = sorted((c for c in by_path[entry] if c.kind != "module"),
                          key=lambda c: not c.text.lstrip().startswith(("export", "@"))) or by_path[entry]
        picked.setdefault(declared[0].id, declared[0])
    for path in request_files(by_path)[:1]:
        chunk = min(by_path[path], key=lambda c: (c.kind == "module", c.start_line))
        picked.setdefault(chunk.id, chunk)
    # A library is used through the methods its README calls.
    calls = readme_calls(root)
    methods = [c for entry in entries for c in by_path[entry] if c.kind == "method" and calls[c.name or ""]]
    named: set[str] = set()
    for chunk in sorted(methods, key=lambda c: (-calls[c.name], c.path, c.start_line)):
        if chunk.name not in named and len(named) < _MAX_METHODS:
            named.add(chunk.name)
            picked.setdefault(chunk.id, chunk)
    exported = 0
    # Under a tight budget, what the README talks about most matters first.
    readme = " ".join(p.read_text(encoding="utf-8", errors="replace")[:100_000]
                      for p in sorted(root.glob("[Rr][Ee][Aa][Dd][Mm][Ee]*")) if p.is_file())
    mentions = Counter(re.findall(r"[A-Za-z_$][\w$]*", readme))
    for path, name in sorted(public_exports(entries, texts), key=lambda pair: -mentions[pair[1] or ""]):
        for chunk in by_path[path]:
            if exported < _MAX_EXPORTS and chunk.kind != "module" and (name is None or chunk.name == name) \
                    and chunk.id not in picked:
                picked[chunk.id] = chunk
                exported += 1
                if name is not None:
                    break
    return list(picked.values())
