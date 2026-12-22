"""Resolve static import specifiers against scanned repository files."""

import posixpath
from pathlib import Path

from importtrail.models import Resolution
from importtrail.scanner import SOURCE_EXTENSIONS
from importtrail.tsconfig import AliasConfig, config_for_source, expand_alias_targets, match_alias_rule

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


def _resolve_local_base(base: str, available: frozenset[str]) -> tuple[Resolution, str | None, tuple[str, ...]]:
    if not base or base in (".", "..") or base.startswith("../") or base.startswith("/"):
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


def resolve_import(
    source: str,
    specifier: str,
    available: frozenset[str],
    aliases: tuple[AliasConfig, ...] = (),
) -> tuple[Resolution, str | None, tuple[str, ...]]:
    """Resolve a specifier without consulting files outside the scan inventory.

    Relative imports resolve against ``source``. Non-relative imports consult
    the nearest ``tsconfig.json``/``jsconfig.json`` ``paths`` and ``baseUrl``
    rules when supplied before falling back to external package resolution.
    """
    if specifier.startswith("."):
        base = posixpath.normpath(posixpath.join(posixpath.dirname(source), specifier))
        return _resolve_local_base(base, available)

    cfg = config_for_source(source, aliases) if aliases else None
    matched_alias = False
    if cfg is not None:
        hit = match_alias_rule(specifier, cfg)
        if hit is not None:
            matched_alias = True
            rule, captured = hit
            for candidate_base in expand_alias_targets(rule, captured):
                status, target, candidates = _resolve_local_base(candidate_base, available)
                if status in ("local", "ambiguous"):
                    return status, target, candidates
        if cfg.base_url is not None and not specifier.startswith("/") and ":" not in specifier:
            base_joined = posixpath.normpath(
                posixpath.join(cfg.base_url, specifier) if cfg.base_url else specifier
            )
            status, target, candidates = _resolve_local_base(base_joined, available)
            if status in ("local", "ambiguous"):
                return status, target, candidates

    if matched_alias:
        # Matched an explicit tsconfig/jsconfig alias rule, so do not misclassify as npm package.
        return "unresolved", None, ()

    package = package_name(specifier)
    if package is not None:
        return "external", package, ()
    return "unresolved", None, ()


def _verify_asset(root: Path, relative: str) -> str | None:
    if not relative or relative in (".", "..") or relative.startswith("../") or relative.startswith("/"):
        return None
    try:
        repository = root.resolve(strict=True)
        asset = (repository / relative).resolve(strict=True)
        if asset.is_file() and asset.is_relative_to(repository):
            return asset.relative_to(repository).as_posix()
    except (OSError, RuntimeError, ValueError):
        return None
    return None


def resolve_asset_import(
    root: Path,
    source: str,
    specifier: str,
    aliases: tuple[AliasConfig, ...] = (),
) -> str | None:
    """Return a verified root-relative asset path, or ``None``.

    Supports both relative paths and configured tsconfig/jsconfig aliases.
    Bundler query and fragment suffixes do not change the underlying file.
    Symlinks are resolved and may only lead to a file inside the repository.
    """
    path_part = specifier.split("?", 1)[0].split("#", 1)[0]
    if posixpath.splitext(path_part)[1].lower() not in ASSET_EXTENSIONS:
        return None
    if path_part.startswith("."):
        relative = posixpath.normpath(posixpath.join(posixpath.dirname(source), path_part))
        return _verify_asset(root, relative)

    cfg = config_for_source(source, aliases) if aliases else None
    if cfg is not None:
        hit = match_alias_rule(path_part, cfg)
        if hit is not None:
            rule, captured = hit
            for candidate in expand_alias_targets(rule, captured):
                found = _verify_asset(root, candidate)
                if found is not None:
                    return found
        if cfg.base_url is not None and not path_part.startswith("/") and ":" not in path_part:
            joined = posixpath.normpath(
                posixpath.join(cfg.base_url, path_part) if cfg.base_url else path_part
            )
            return _verify_asset(root, joined)
    return None
