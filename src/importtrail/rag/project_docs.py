"""README, package.json and schema files as bounded, line-exact, untrusted evidence.

Used only behind the experimental retrieval flag. Files are read when a question is asked and are
never stored in the index; their text takes the same redaction, citation and consent path as code.
Schema files contribute declarations only, never inserted rows or connection settings.
"""

from __future__ import annotations

from collections.abc import Iterator
import os
from pathlib import Path, PurePosixPath
import re

from importtrail.ml.models import Chunk
from importtrail.scanner import DEFAULT_EXCLUDED_DIRS

MAX_DOCUMENT_BYTES = 200_000
MAX_DOCUMENTS = 40
MAX_HOSTED_DOCUMENTS = 16  # each one costs a GitHub API request
MAX_TOTAL_BYTES = 1_000_000
_SCHEMA_SUFFIXES = (".prisma", ".graphql", ".gql", ".sql")
_SECTION_LINES = 60
_MANIFEST_LINES = 80
_MAX_SECTIONS = 400
_SCHEMA_START = {
    ".prisma": re.compile(r"^\s*(?:model|enum|type|view)\s+(\w+)\s*\{"),
    ".graphql": re.compile(r"^\s*(?:extend\s+)?(?:type|input|enum|interface|union|scalar)\s+(\w+)"),
    ".sql": re.compile(r"^\s*CREATE\s+(?:TABLE|TYPE|VIEW|MATERIALIZED\s+VIEW)\s+(?:IF\s+NOT\s+EXISTS\s+)?"
                       r"[\"`\[]?([\w.]+)", re.I),
}
# Setup instructions often show credentials that the shared token patterns do not recognize.
_CREDENTIALS = (
    (re.compile(r"(\b[a-z][a-z0-9+.-]*://)[^\s/@:]*:[^\s/@]+@", re.I), r"\1[REDACTED]@"),
    (re.compile(r"(\b\w*(?:secret|token|passw(?:or)?d|api_?key|private_?key|credential)\w*[\"']?\s*[=:]\s*[\"']?)"
                r"(?!\[REDACTED\])[^\s\"',;]{6,}", re.I), r"\1[REDACTED]"),
)
_SCHEMA_START[".gql"] = _SCHEMA_START[".graphql"]


def is_document_path(path: str) -> bool:
    """Whether a repository path is a README, a package manifest or a current schema file."""
    parts = PurePosixPath(path.lower()).parts
    if not parts or any(part in DEFAULT_EXCLUDED_DIRS or part.startswith(".") for part in parts):
        return False
    if parts[-1] in ("readme.md", "readme", "readme.markdown", "package.json"):
        return True
    # Old migrations describe tables as they once were, not as they are.
    return parts[-1].endswith(_SCHEMA_SUFFIXES) and not any("migration" in part for part in parts[:-1])


def document_order(path: str) -> tuple[int, int, str]:
    """Root files first, README before package.json before schemas."""
    name = path.lower().rsplit("/", 1)[-1]
    rank = 0 if name.startswith("readme") else 1 if name == "package.json" else 2
    return (path.count("/") if rank < 2 else 1, rank, path)


def _read(root: Path, path: Path) -> str | None:
    """Read a small regular file that really lives inside the repository."""
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_DOCUMENT_BYTES:
            return None
        if not path.resolve().is_relative_to(root):
            return None
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for pattern, replacement in _CREDENTIALS:  # line count is unchanged, so citations stay exact
        text = pattern.sub(replacement, text)
    return text


def load_documents(root: Path) -> list[tuple[str, str]]:
    """Return ``(relative path, text)`` for the allowed files, plus Markdown under ``docs/``."""
    root = root.resolve()
    found: list[str] = []
    for folder, directories, names in os.walk(root):
        directories[:] = sorted(d for d in directories
                                if d not in DEFAULT_EXCLUDED_DIRS and not d.startswith("."))
        base = Path(folder).relative_to(root).as_posix()
        for name in names:
            path = name if base == "." else f"{base}/{name}"
            if is_document_path(path) or (path.startswith("docs/") and path.lower().endswith(".md")):
                found.append(path)
    documents, total = [], 0
    for path in sorted(found, key=document_order)[:MAX_DOCUMENTS]:
        text = _read(root, root / path)
        if text and total + len(text) <= MAX_TOTAL_BYTES:
            documents.append((path, text))
            total += len(text)
    return documents


def _spans(path: str, lines: list[str]) -> Iterator[tuple[str | None, int, int]]:
    """Yield ``(title, first, last)`` zero-based half-open line spans worth showing."""
    suffix = PurePosixPath(path.lower()).suffix
    if path.lower().endswith("package.json"):
        yield "package.json", 0, min(len(lines), _MANIFEST_LINES)
        return
    if suffix in _SCHEMA_START:
        for start, line in enumerate(lines):
            match = _SCHEMA_START[suffix].match(line)
            if not match:
                continue
            closing = ";" if suffix == ".sql" else "}"
            opened = suffix == ".sql" or "{" in line
            end = start + 1
            while opened and closing not in lines[end - 1] and end < len(lines) and end - start < _SECTION_LINES:
                end += 1
            yield match.group(1), start, end
        return
    title: str | None = None
    start, fenced = 0, False
    for number, line in enumerate([*lines, "# end"]):
        fenced ^= line.lstrip().startswith("```") and number < len(lines)
        heading = number == len(lines) or (not fenced and re.match(r"#{1,4}\s+\S", line))
        if heading or number - start >= _SECTION_LINES:
            if any(text.strip() for text in lines[start:number]):
                yield title, start, number
            start = number
            if heading:
                title = line.lstrip("#").strip()[:80]


def document_chunks(documents: list[tuple[str, str]]) -> list[Chunk]:
    """Cut documents into sections that keep their exact source lines."""
    chunks: list[Chunk] = []
    for path, text in documents:
        lines = text.split("\n")
        for title, start, end in _spans(path, lines):
            while end > start + 1 and not lines[end - 1].strip():
                end -= 1
            chunks.append(Chunk(f"doc:{path}:{start + 1}", path, "module", title, start + 1, end,
                                "\n".join(lines[start:end])))
            if len(chunks) >= _MAX_SECTIONS:
                return chunks
    return chunks
