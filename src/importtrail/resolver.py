"""Resolve static import specifiers against scanned repository files."""

import posixpath

from importtrail.models import Resolution
from importtrail.scanner import SOURCE_EXTENSIONS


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
