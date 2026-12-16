"""Resolve static import specifiers against scanned repository files."""

import posixpath
from pathlib import Path

from importtrail.models import Resolution
from importtrail.scanner import SOURCE_EXTENSIONS

ASSET_EXTENSIONS = frozenset({
    ".css", ".scss", ".sass", ".less", ".json", ".svg", ".png", ".jpg",
    ".jpeg", ".gif", ".webp", ".avif", ".ico", ".woff", ".woff2",
    ".ttf", ".otf", ".wasm", ".txt",
})
"""Local non-code file types recognized without adding graph dependencies."""


def package_name(specifier: str) -> str | None:
    """Return the package root of a bare import, or ``None`` for other forms."""
    if not specifier or specifier.startswith((".", "/", "#")) or ":" in specifier:
        return None
    parts = specifier.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return None
    if specifier.startswith("@"):
        return "/".join(parts[:2]) if len(parts) >= 2 and parts[0] != "@" else None
    return parts[0]


def resolve_import(
    source: str, specifier: str, available: frozenset[str]
) -> tuple[Resolution, str | None, tuple[str, ...]]:
    """Resolve a specifier without consulting files outside the scan inventory.

    Explicit supported extensions require an exact file. Extensionless paths
    consider every supported suffix at the named path and its ``index`` file.
    Multiple matches are ambiguous rather than selecting an arbitrary winner.
    """
    if not specifier.startswith("."):
        package = package_name(specifier)
        if package is not None:
            return "external", package, ()
        return "unresolved", None, ()

    base = posixpath.normpath(posixpath.join(posixpath.dirname(source), specifier))
    if base in (".", "..") or base.startswith("../"):
        return "unresolved", None, ()

    suffix = posixpath.splitext(base)[1].lower()
    if suffix:
        candidates = (base,) if suffix in SOURCE_EXTENSIONS and base in available else ()
    else:
        possible = {
            candidate
            for extension in SOURCE_EXTENSIONS
            for candidate in (base + extension, base + "/index" + extension)
        }
        candidates = tuple(sorted(possible & available))
    if len(candidates) == 1:
        return "local", candidates[0], candidates
    if len(candidates) > 1:
        return "ambiguous", None, candidates
    return "unresolved", None, ()


def resolve_asset_import(root: Path, source: str, specifier: str) -> str | None:
    """Return a verified root-relative asset path, or ``None``.

    Bundler query and fragment suffixes do not change the underlying file.
    Symlinks are resolved and may only lead to a file inside the repository.
    """
    if not specifier.startswith("."):
        return None
    path_part = specifier.split("?", 1)[0].split("#", 1)[0]
    if posixpath.splitext(path_part)[1].lower() not in ASSET_EXTENSIONS:
        return None
    relative = posixpath.normpath(posixpath.join(posixpath.dirname(source), path_part))
    if relative in (".", "..") or relative.startswith("../"):
        return None
    try:
        repository = root.resolve(strict=True)
        asset = (repository / relative).resolve(strict=True)
        if asset.is_file() and asset.is_relative_to(repository):
            return asset.relative_to(repository).as_posix()
    except (OSError, RuntimeError, ValueError):
        return None
    return None
