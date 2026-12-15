"""Extract static imports and exports from Tree-sitter syntax trees."""

from dataclasses import dataclass
from pathlib import Path

from tree_sitter import Language, Node, Parser
import tree_sitter_javascript
import tree_sitter_typescript

from importtrail.models import Diagnostic, ExportRecord, ImportKind

_JAVASCRIPT = Language(tree_sitter_javascript.language())
_TYPESCRIPT = Language(tree_sitter_typescript.language_typescript())
_TSX = Language(tree_sitter_typescript.language_tsx())


@dataclass(frozen=True, slots=True)
class RawImport:
    """An import occurrence before repository resolution."""

    line: int
    specifier: str
    kind: ImportKind


def _language(path: str) -> Language:
    """Select the grammar associated with a scanner-supported suffix."""
    extension = Path(path).suffix.lower()
    if extension == ".tsx":
        return _TSX
    if extension in {".ts", ".mts", ".cts"}:
        return _TYPESCRIPT
    return _JAVASCRIPT


def _string_value(node: Node) -> str | None:
    """Return an unescaped static string value, rejecting escapes and templates."""
    if node.type != "string" or node.text is None:
        return None
    raw = node.text.decode("utf-8")
    if len(raw) < 2 or raw[0] not in ("'", '"') or raw[-1] != raw[0]:
        return None
    value = raw[1:-1]
    return None if "\\" in value else value


def _export_names(node: Node) -> tuple[str, ...]:
    """Read declared or aliased names from a Tree-sitter export statement."""
    clause = next((child for child in node.named_children if child.type == "export_clause"), None)
    if clause is not None:
        names = []
        for child in clause.named_children:
            selected = child.child_by_field_name("alias") or child.child_by_field_name("name")
            if selected is not None and selected.text is not None:
                names.append(selected.text.decode("utf-8"))
        return tuple(names)
    declaration = node.child_by_field_name("declaration")
    if declaration is not None:
        if declaration.type in {"lexical_declaration", "variable_declaration"}:
            names = []
            for child in declaration.named_children:
                if child.type == "variable_declarator":
                    name = child.child_by_field_name("name")
                    if name is not None and name.text is not None:
                        names.append(name.text.decode("utf-8"))
            return tuple(names)
        name = declaration.child_by_field_name("name")
        if name is not None and name.text is not None:
            return (name.text.decode("utf-8"),)
    raw = node.text or b""
    if raw.startswith(b"export default"):
        return ("default",)
    if raw.startswith(b"export *"):
        return ("*",)
    return ()


def extract_source(
    path: str, source: bytes
) -> tuple[tuple[RawImport, ...], tuple[ExportRecord, ...], tuple[Diagnostic, ...]]:
    """Parse one file and return static syntax occurrences and diagnostics."""
    root = Parser(_language(path)).parse(source).root_node
    imports: list[RawImport] = []
    exports: list[ExportRecord] = []
    diagnostics: list[Diagnostic] = []

    def visit(node: Node) -> None:
        line = node.start_point.row + 1
        if node.type == "ERROR" or node.is_missing:
            diagnostics.append(Diagnostic(path, line, "syntax_error", "Invalid syntax"))
            return
        if node.type in {"import_statement", "export_statement", "call_expression"} and node.has_error:
            diagnostics.append(Diagnostic(path, line, "syntax_error", "Invalid syntax in statement"))
            return
        if node.type == "import_statement":
            value = node.child_by_field_name("source")
            specifier = _string_value(value) if value is not None else None
            if specifier is None:
                diagnostics.append(Diagnostic(path, line, "dynamic_specifier", "Import has no static string target"))
            else:
                imports.append(RawImport(line, specifier, "import"))
            return
        if node.type == "export_statement":
            value = node.child_by_field_name("source")
            specifier = _string_value(value) if value is not None else None
            if value is not None and specifier is None:
                diagnostics.append(Diagnostic(path, line, "dynamic_specifier", "Re-export has no static string target"))
            if specifier is not None:
                imports.append(RawImport(line, specifier, "reexport"))
            raw = node.text or b""
            kind = "reexport" if value is not None else "default" if raw.startswith(b"export default") else "declaration"
            exports.append(ExportRecord(path, line, kind, _export_names(node), specifier))
            for child in node.named_children:
                if child is not value:
                    visit(child)
            return
        if node.type == "call_expression":
            function = node.child_by_field_name("function")
            if function is not None and function.text in (b"require", b"import"):
                arguments = node.child_by_field_name("arguments")
                values = arguments.named_children if arguments is not None else []
                specifier = _string_value(values[0]) if len(values) == 1 else None
                if specifier is None:
                    diagnostics.append(Diagnostic(path, line, "dynamic_specifier", "Call has no single static string target"))
                elif function.text == b"require":
                    imports.append(RawImport(line, specifier, "require"))
                else:
                    diagnostics.append(Diagnostic(path, line, "dynamic_import", "Dynamic import is not analyzed", specifier))
                return
        for child in node.named_children:
            visit(child)

    visit(root)
    return tuple(imports), tuple(exports), tuple(diagnostics)
