"""Tree-sitter chunk extraction over the existing deterministic scan inventory."""

from collections.abc import Iterable
from pathlib import Path

from tree_sitter import Node, Parser

from importtrail.ml.models import Chunk, ChunkReport, MLDiagnostic
from importtrail.parser import _language
from importtrail.scanner import SOURCE_EXTENSIONS, scan_repository

_KINDS = {
    "function_declaration": "function",
    "generator_function_declaration": "function",
    "class_declaration": "class",
    "method_definition": "method",
    "abstract_method_signature": "method",
}


def _chunk(path: str, kind: str, name: str | None, node: Node, source: bytes) -> Chunk:
    """Build a stable source span from Tree-sitter byte positions."""
    first = node.start_point.row + 1
    last = node.end_point.row + (1 if node.end_point.column else 0)
    return Chunk(
        id=f"{path}:{node.start_byte}-{node.end_byte}:{kind}", path=path,
        kind=kind, name=name, start_line=first, end_line=max(first, last),
        text=source[node.start_byte:node.end_byte].decode("utf-8", errors="replace"),
    )


def chunk_repository(root: Path | str, exclude: Iterable[str] = ()) -> ChunkReport:
    """Extract module and named declaration spans from scanned JS/TS files.

    Each nonempty file gets a module chunk covering the full file. Named nested
    functions and methods also get their own spans, so chunks can overlap.
    Syntax errors are reported while valid spans are retained.
    """
    repository = Path(root)
    return _chunk_scanned(repository, scan_repository(repository, exclude))


def _chunk_scanned(repository: Path, paths: list[Path]) -> ChunkReport:
    """Chunk one already scanned inventory without walking the root again."""
    chunks: list[Chunk] = []
    diagnostics: list[MLDiagnostic] = []
    for relative in paths:
        path = relative.as_posix()
        if relative.suffix.lower() not in SOURCE_EXTENSIONS:
            diagnostics.append(MLDiagnostic(path, "unsupported_language", "No parser for this language"))
            continue
        try:
            source = (repository / relative).read_bytes()
        except OSError as error:
            diagnostics.append(MLDiagnostic(path, "read_error", str(error)))
            continue
        if not source.strip():
            continue
        tree = Parser(_language(path)).parse(source)
        root_node = tree.root_node
        chunks.append(_chunk(path, "module", None, root_node, source))
        if root_node.has_error:
            diagnostics.append(MLDiagnostic(path, "syntax_error", "AST contains syntax errors"))

        stack: list[Node] = [root_node]
        while stack:
            node = stack.pop()
            kind = _KINDS.get(node.type)
            if kind is not None and not node.has_error and not node.is_missing:
                name_node = node.child_by_field_name("name")
                name = name_node.text.decode("utf-8", errors="replace") if name_node and name_node.text else None
                chunks.append(_chunk(path, kind, name, node, source))
            stack.extend(reversed(node.named_children))
    chunks.sort(key=lambda item: (item.path, 0 if item.kind == "module" else 1,
                                  item.start_line, item.id))
    diagnostics.sort(key=lambda item: (item.path, item.code, item.message))
    return ChunkReport(tuple(chunks), tuple(diagnostics))
