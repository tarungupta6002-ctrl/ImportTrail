"""Find JavaScript and TypeScript source files in a repository."""

from collections.abc import Iterable
from fnmatch import fnmatchcase
import os
from pathlib import Path

SOURCE_EXTENSIONS = frozenset({".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts"})
"""Supported JavaScript and TypeScript source suffixes."""

DEFAULT_EXCLUDED_DIRS = frozenset(
    {
        ".git", ".venv", "node_modules", "dist", "build", "coverage",
        ".next", ".nuxt", ".pytest_cache", "__pycache__", ".mypy_cache", ".ruff_cache",
        ".agent", ".agents", ".gemini", ".claude", ".cursor", ".windsurf",
        ".vscode", ".idea", "out", ".turbo", ".vercel",
    }
)
"""Directory names skipped at every depth by default."""


def _matches_exclusion(relative_path: str, patterns: tuple[str, ...]) -> bool:
    """Match a POSIX relative path against user supplied glob patterns."""
    return any(
        fnmatchcase(relative_path, pattern)
        or fnmatchcase(relative_path.rsplit("/", 1)[-1], pattern)
        for pattern in patterns
    )


def scan_repository(root: Path | str, exclude: Iterable[str] = ()) -> list[Path]:
    """Return sorted source paths relative to *root*.

    The scan skips common generated directories, directory symlinks, file
    symlinks, and user exclusions. Exclusions are glob patterns against either
    the root-relative POSIX path or the final path component. The root must be
    an existing directory. Only filename suffixes are inspected; file contents
    are not read.
    """
    repository = Path(root)
    if not repository.is_dir():
        raise ValueError(f"Repository root is not a directory: {repository}")

    patterns = tuple(exclude)
    matches: list[Path] = []
    for current, directories, files in os.walk(repository, topdown=True, followlinks=False):
        current_path = Path(current)
        directories[:] = sorted(
            directory
            for directory in directories
            if directory not in DEFAULT_EXCLUDED_DIRS
            and not (current_path / directory).is_symlink()
            and not _matches_exclusion(
                (current_path / directory).relative_to(repository).as_posix(), patterns
            )
        )
        for filename in files:
            path = current_path / filename
            if path.is_symlink() or path.suffix.lower() not in SOURCE_EXTENSIONS:
                continue
            relative_path = path.relative_to(repository)
            if not _matches_exclusion(relative_path.as_posix(), patterns):
                matches.append(relative_path)
    return sorted(matches, key=lambda path: path.as_posix())
