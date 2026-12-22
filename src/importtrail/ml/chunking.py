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
_MAX_CHUNK_CHARS = 3_200
_MAX_CHUNK_LINES = 100
_WINDOW_LINES = 90
_WINDOW_STRIDE = 75
_MAX_SLICES_PER_NODE = 12


def _chunk(path: str, kind: str, name: str | None, node: Node, source: bytes) -> Chunk:
    """Build a stable source span from Tree-sitter byte positions."""
    first = node.start_point.row + 1
    last = node.end_point.row + (1 if node.end_point.column else 0)
    return Chunk(
        id=f"{path}:{node.start_byte}-{node.end_byte}:{kind}", path=path,
        kind=kind, name=name, start_line=first, end_line=max(first, last),
        text=source[node.start_byte:node.end_byte].decode("utf-8", errors="replace"),
    )


def _split_oversized(chunk: Chunk) -> list[Chunk]:
    """Split oversized chunks into bounded overlapping line windows."""
    if len(chunk.text) <= _MAX_CHUNK_CHARS:
        lines = chunk.text.splitlines()
        if len(lines) <= _MAX_CHUNK_LINES:
            return [chunk]
    else:
        lines = chunk.text.splitlines()
    if len(lines) <= _WINDOW_LINES:
        # Single very long line / minified line: cap safely without dropping chunk.
        return [chunk]
    slices: list[Chunk] = []
    start = 0
    part = 0
    total = len(lines)
    while start < total and part < _MAX_SLICES_PER_NODE:
        end = min(total, start + _WINDOW_LINES)
        text = "\n".join(lines[start:end])
        if len(text) > _MAX_CHUNK_CHARS * 2:
            text = text[: _MAX_CHUNK_CHARS * 2]
        if text.strip():
            s_line = chunk.start_line + start
            e_line = chunk.start_line + end - 1
            slices.append(Chunk(
                id=f"{chunk.id}#p{part}",
                path=chunk.path,
                kind=chunk.kind,
                name=chunk.name,
                start_line=s_line,
                end_line=max(s_line, e_line),
                text=text,
            ))
            part += 1
        if end >= total:
            break
        start += _WINDOW_STRIDE
    return slices or [chunk]


def _arrow_decl_name(node: Node) -> tuple[str | None, str | None]:
    """Detect named arrow/function expressions including React hook wrappers."""
    if node.type != "variable_declarator":
        return None, None
    name_node = node.child_by_field_name("name")
    value_node = node.child_by_field_name("value")
    if name_node is None or value_node is None or name_node.type != "identifier":
        return None, None
    name = name_node.text.decode("utf-8", errors="replace") if name_node.text else None
    if not name or len(name) < 2:
        return None, None
    if value_node.type in ("arrow_function", "function_expression"):
        return "function", name
    if value_node.type == "call_expression":
        fn = value_node.child_by_field_name("function")
        args = value_node.child_by_field_name("arguments")
        if fn and fn.text in (b"useCallback", b"useMemo", b"memo", b"forwardRef") and args:
            for child in args.named_children[:1]:
                if child.type in ("arrow_function", "function_expression"):
                    return "function", name
    return None, None


def _chunk_bytes(path: str, source: bytes) -> tuple[list[Chunk], list[MLDiagnostic]]:
    """Extract deterministic AST chunks from one already-read JS/TS source buffer."""
    chunks: list[Chunk] = []
    diagnostics: list[MLDiagnostic] = []
    if not source.strip():
        return chunks, diagnostics
    tree = Parser(_language(path)).parse(source)
    root_node = tree.root_node
    module_chunk = _chunk(path, "module", None, root_node, source)
    if root_node.has_error:
        diagnostics.append(MLDiagnostic(path, "syntax_error", "AST contains syntax errors"))

    decl_chunks: list[Chunk] = []
    stack: list[Node] = [root_node]
    while stack:
        node = stack.pop()
        kind = _KINDS.get(node.type)
        if kind is not None and not node.has_error and not node.is_missing:
            name_node = node.child_by_field_name("name")
            name = name_node.text.decode("utf-8", errors="replace") if name_node and name_node.text else None
            decl_chunks.append(_chunk(path, kind, name, node, source))
        elif node.type == "variable_declarator" and not node.has_error and not node.is_missing:
            v_kind, v_name = _arrow_decl_name(node)
            if v_kind is not None and v_name is not None:
                # Ignore trivial single-expression arrow constants inside huge JSX props.
                if (node.end_byte - node.start_byte) >= 24:
                    candidate = _chunk(path, v_kind, v_name, node, source)
                    decl_chunks.append(candidate)
        stack.extend(reversed(node.named_children))

    # Avoid emitting a duplicate declaration chunk for a tiny 1-declaration arrow module.
    if len(decl_chunks) == 1 and decl_chunks[0].kind == "function":
        decl_lines = decl_chunks[0].end_line - decl_chunks[0].start_line
        mod_lines = module_chunk.end_line - module_chunk.start_line
        if (decl_lines < 2 and mod_lines <= 6) and "function " not in decl_chunks[0].text:
            decl_chunks.clear()

    # Retain the module chunk so imports/exports/module-only files remain searchable.
    # Split oversized declarations (and oversized module-only files) into bounded windows.
    if decl_chunks:
        chunks.append(module_chunk)
        for decl in decl_chunks:
            chunks.extend(_split_oversized(decl))
    else:
        chunks.extend(_split_oversized(module_chunk))

    chunks.sort(key=lambda item: (item.path, 0 if item.kind == "module" else 1,
                                  item.start_line, item.id))
    diagnostics.sort(key=lambda item: (item.path, item.code, item.message))
    return chunks, diagnostics


def chunk_repository(root: Path | str, exclude: Iterable[str] = ()) -> ChunkReport:
    """Extract module and named declaration spans from scanned JS/TS files.

    Each nonempty file gets a module chunk covering the full file (or bounded
    overlapping windows when module-only and oversized). Named functions,
    classes, methods, and named arrow/function expressions also get their own
    spans (split into bounded windows when oversized).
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
        file_chunks, file_diags = _chunk_bytes(path, source)
        chunks.extend(file_chunks)
        diagnostics.extend(file_diags)
    chunks.sort(key=lambda item: (item.path, 0 if item.kind == "module" else 1,
                                  item.start_line, item.id))
    diagnostics.sort(key=lambda item: (item.path, item.code, item.message))
    return ChunkReport(tuple(chunks), tuple(diagnostics))
