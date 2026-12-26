"""Tree-sitter chunk extraction over the existing deterministic scan inventory."""

from collections.abc import Iterable
from pathlib import Path

from tree_sitter import Node, Parser, Tree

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


def _chunk(path: str, kind: str, name: str | None, node: Node, source: bytes,
           *, start_byte: int | None = None, start_row: int | None = None) -> Chunk:
    """Build a stable source span from Tree-sitter byte positions."""
    s_byte = node.start_byte if start_byte is None else start_byte
    first = (node.start_point.row if start_row is None else start_row) + 1
    last = node.end_point.row + (1 if node.end_point.column else 0)
    return Chunk(
        id=f"{path}:{s_byte}-{node.end_byte}:{kind}", path=path,
        kind=kind, name=name, start_line=first, end_line=max(first, last),
        text=source[s_byte:node.end_byte].decode("utf-8", errors="replace"),
    )


def _leading_jsdoc_start(node: Node, source: bytes) -> tuple[int, int] | None:
    """Return ``(start_byte, start_row)`` of an immediately preceding JSDoc comment."""
    anchor = node
    # Climb export/declaration wrappers so JSDoc placed above `export const x = ...` attaches.
    for _ in range(3):
        parent = anchor.parent
        if parent is None:
            break
        if parent.type in ("variable_declarator", "lexical_declaration", "variable_declaration", "export_statement"):
            if parent.type == "variable_declarator" and parent.prev_named_sibling is not None:
                break
            if parent.type in ("lexical_declaration", "variable_declaration", "export_statement"):
                # Only climb when the declaration holds a single declarator or export.
                anchor = parent
                continue
            anchor = parent
            continue
        if parent.type == "expression_statement":
            anchor = parent
            continue
        break
    prev = anchor.prev_named_sibling
    if prev is None or prev.type != "comment":
        return None
    between = source[prev.end_byte:anchor.start_byte]
    if between.strip():
        return None
    # Allow at most one blank line between the JSDoc block and the declaration.
    if between.count(b"\n") > 2:
        return None
    comment_bytes = source[prev.start_byte:prev.end_byte].lstrip()
    if not comment_bytes.startswith(b"/**"):
        return None
    # Bound attached JSDoc size so huge license headers never inflate chunks.
    if (prev.end_byte - prev.start_byte) > 1_200:
        return None
    return prev.start_byte, prev.start_point.row


def _member_assignment_decl(node: Node) -> tuple[str | None, str | None]:
    """Detect prototype methods and object-assigned functions/arrows.

    Handles patterns such as ``c.prototype.isBetween = function (...) {}``,
    ``proto.isLeapYear = function () {}``, ``exports.parse = () => {}``, and
    ``module.exports.run = function () {}``.
    """
    if node.type != "assignment_expression":
        return None, None
    left = node.child_by_field_name("left")
    right = node.child_by_field_name("right")
    if left is None or right is None or left.type != "member_expression":
        return None, None
    if right.type not in ("function_expression", "arrow_function", "generator_function"):
        return None, None
    prop = left.child_by_field_name("property")
    obj = left.child_by_field_name("object")
    if prop is None or not prop.text or prop.type not in ("property_identifier", "identifier"):
        return None, None
    name = prop.text.decode("utf-8", errors="replace")
    if len(name) < 2:
        return None, None
    obj_text = obj.text.decode("utf-8", errors="replace") if (obj and obj.text) else ""
    is_proto = (
        obj_text == "proto"
        or obj_text.endswith(".prototype")
        or obj_text == "prototype"
    )
    return ("method" if is_proto else "function"), name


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


def _chunk_bytes(path: str, source: bytes, *, tree: Tree | None = None) -> tuple[list[Chunk], list[MLDiagnostic]]:
    """Extract deterministic AST chunks from one already-read JS/TS source buffer."""
    chunks: list[Chunk] = []
    diagnostics: list[MLDiagnostic] = []
    if not source.strip():
        return chunks, diagnostics
    parsed = Parser(_language(path)).parse(source) if tree is None else tree
    root_node = parsed.root_node
    module_chunk = _chunk(path, "module", None, root_node, source)
    if root_node.has_error:
        diagnostics.append(MLDiagnostic(path, "syntax_error", "AST contains syntax errors"))

    decl_chunks: list[Chunk] = []
    seen_spans: set[tuple[str, str | None, int, int]] = set()
    stack: list[Node] = [root_node]
    while stack:
        node = stack.pop()
        kind = _KINDS.get(node.type)
        name: str | None = None
        if kind is not None and not node.has_error and not node.is_missing:
            name_node = node.child_by_field_name("name")
            name = name_node.text.decode("utf-8", errors="replace") if name_node and name_node.text else None
        elif node.type == "variable_declarator" and not node.has_error and not node.is_missing:
            v_kind, v_name = _arrow_decl_name(node)
            if v_kind is not None and v_name is not None and (node.end_byte - node.start_byte) >= 24:
                kind, name = v_kind, v_name
        elif node.type == "assignment_expression" and not node.has_error and not node.is_missing:
            m_kind, m_name = _member_assignment_decl(node)
            if m_kind is not None and m_name is not None and (node.end_byte - node.start_byte) >= 24:
                kind, name = m_kind, m_name
        if kind is not None:
            jsdoc = _leading_jsdoc_start(node, source) if kind in ("function", "method", "class") else None
            s_byte, s_row = jsdoc if jsdoc is not None else (node.start_byte, node.start_point.row)
            span_key = (kind, name, s_byte, node.end_byte)
            if span_key not in seen_spans:
                seen_spans.add(span_key)
                decl_chunks.append(_chunk(path, kind, name, node, source, start_byte=s_byte, start_row=s_row))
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
