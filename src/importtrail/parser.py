"""Extract static imports and exports from Tree-sitter syntax trees."""

from dataclasses import dataclass
from pathlib import Path

from tree_sitter import Language, Node, Parser, Tree
import tree_sitter_javascript
import tree_sitter_typescript

from importtrail.models import Diagnostic, ExportRecord, ImportKind, ImportedSymbol

_JAVASCRIPT = Language(tree_sitter_javascript.language())
_TYPESCRIPT = Language(tree_sitter_typescript.language_typescript())
_TSX = Language(tree_sitter_typescript.language_tsx())


@dataclass(frozen=True, slots=True)
class RawImport:
    """An import occurrence before repository resolution."""

    line: int
    specifier: str
    kind: ImportKind
    type_only: bool = False
    dynamic: bool = False


def _language(path: str) -> Language:
    """Select the grammar associated with a scanner-supported suffix."""
    extension = Path(path).suffix.lower()
    if extension == ".tsx":
        return _TSX
    if extension in {".ts", ".mts", ".cts"}:
        return _TYPESCRIPT
    return _JAVASCRIPT


def _string_value(node: Node) -> str | None:
    """Return an unescaped static string or expressionless template literal."""
    if node.text is None:
        return None
    if node.type == "string":
        raw = node.text.decode("utf-8")
        if len(raw) < 2 or raw[0] not in ("'", '"') or raw[-1] != raw[0]:
            return None
        value = raw[1:-1]
        return None if "\\" in value else value
    if node.type == "template_string":
        if any(child.type == "template_substitution" for child in node.named_children):
            return None
        raw = node.text.decode("utf-8")
        if len(raw) < 2 or raw[0] != "`" or raw[-1] != "`":
            return None
        value = raw[1:-1]
        return None if ("\\" in value or "${" in value) else value
    return None


def _is_type_only_import(node: Node) -> bool:
    """Detect TS ``import type ...`` and all-type named specifier lists."""
    # Check direct 'type' keyword child (import type Foo / import type { A }).
    for child in node.children:
        if child.type == "type":
            return True
    clause = next((c for c in node.named_children if c.type == "import_clause"), None)
    if clause is None:
        return False
    # If clause contains a default identifier or namespace import, it is runtime.
    for child in clause.named_children:
        if child.type in ("identifier", "namespace_import"):
            return False
    named = next((c for c in clause.named_children if c.type == "named_imports"), None)
    if named is None:
        return False
    specifiers = [c for c in named.named_children if c.type == "import_specifier"]
    if not specifiers:
        return False
    return all(any(sub.type == "type" for sub in spec.children) for spec in specifiers)


def _is_type_only_export(node: Node) -> bool:
    """Detect TS ``export type ...`` and all-type re-export specifier lists."""
    for child in node.children:
        if child.type == "type":
            return True
    clause = next((c for c in node.named_children if c.type == "export_clause"), None)
    if clause is None:
        return False
    specifiers = [c for c in clause.named_children if c.type == "export_specifier"]
    if not specifiers:
        return False
    return all(any(sub.type == "type" for sub in spec.children) for spec in specifiers)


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


def _imported_symbols_from_import(path: str, line: int, specifier: str, node: Node) -> list[ImportedSymbol]:
    """Extract default, namespace, and named symbol bindings from an import statement."""
    stmt_type_only = any(child.type == "type" for child in node.children)
    clause = next((c for c in node.named_children if c.type == "import_clause"), None)
    if clause is None:
        return []
    bindings: list[ImportedSymbol] = []
    for child in clause.named_children:
        if child.type == "identifier" and child.text:
            local = child.text.decode("utf-8")
            bindings.append(ImportedSymbol(path, line, specifier, "default", local, stmt_type_only))
        elif child.type == "namespace_import":
            ident = next((sub for sub in child.named_children if sub.type == "identifier"), None)
            if ident is not None and ident.text:
                bindings.append(ImportedSymbol(path, line, specifier, "*", ident.text.decode("utf-8"), stmt_type_only))
        elif child.type == "named_imports":
            for spec in child.named_children:
                if spec.type != "import_specifier":
                    continue
                name_node = spec.child_by_field_name("name")
                alias_node = spec.child_by_field_name("alias")
                if name_node is None or not name_node.text:
                    continue
                imported_name = name_node.text.decode("utf-8")
                local_name = alias_node.text.decode("utf-8") if alias_node and alias_node.text else imported_name
                is_type = stmt_type_only or any(sub.type == "type" for sub in spec.children)
                bindings.append(ImportedSymbol(path, line, specifier, imported_name, local_name, is_type))
    return bindings


def _imported_symbols_from_reexport(path: str, line: int, specifier: str, node: Node) -> list[ImportedSymbol]:
    """Extract symbol bindings re-exported from another module specifier."""
    stmt_type_only = any(child.type == "type" for child in node.children)
    clause = next((c for c in node.named_children if c.type == "export_clause"), None)
    if clause is None:
        raw = node.text or b""
        if raw.startswith(b"export *"):
            alias = node.child_by_field_name("alias")
            local = alias.text.decode("utf-8") if alias and alias.text else "*"
            return [ImportedSymbol(path, line, specifier, "*", local, stmt_type_only)]
        return []
    bindings: list[ImportedSymbol] = []
    for spec in clause.named_children:
        if spec.type != "export_specifier":
            continue
        name_node = spec.child_by_field_name("name")
        alias_node = spec.child_by_field_name("alias")
        if name_node is None or not name_node.text:
            continue
        imported_name = name_node.text.decode("utf-8")
        local_name = alias_node.text.decode("utf-8") if alias_node and alias_node.text else imported_name
        is_type = stmt_type_only or any(sub.type == "type" for sub in spec.children)
        bindings.append(ImportedSymbol(path, line, specifier, imported_name, local_name, is_type))
    return bindings


def parse_source_tree(path: str, source: bytes) -> Tree:
    """Parse JS/TS source bytes once with the matching Tree-sitter grammar."""
    return Parser(_language(path)).parse(source)


def extract_source_with_symbols(
    path: str, source: bytes, *, tree: Tree | None = None
) -> tuple[tuple[RawImport, ...], tuple[ExportRecord, ...], tuple[ImportedSymbol, ...], tuple[Diagnostic, ...]]:
    """Parse one file (or reuse ``tree``) and return imports, exports, imported symbol bindings, and diagnostics."""
    parsed = parse_source_tree(path, source) if tree is None else tree
    root = parsed.root_node
    imports: list[RawImport] = []
    exports: list[ExportRecord] = []
    imported_symbols: list[ImportedSymbol] = []
    diagnostics: list[Diagnostic] = []

    def visit(node: Node) -> None:
        line = node.start_point.row + 1
        if node.type == "ERROR" or node.is_missing:
            diagnostics.append(Diagnostic(
                path, line, "syntax_error", "Invalid syntax",
                severity="error",
                suggestion="Check this line for syntax issues or unsupported language features.",
            ))
            return
        if node.type in {"import_statement", "export_statement", "call_expression"} and node.has_error:
            diagnostics.append(Diagnostic(
                path, line, "syntax_error", "Invalid syntax in statement",
                severity="error",
                suggestion="Verify this statement's syntax; partial imports inside it may be skipped.",
            ))
            return
        if node.type == "import_statement":
            value = node.child_by_field_name("source")
            specifier = _string_value(value) if value is not None else None
            if specifier is None:
                diagnostics.append(Diagnostic(
                    path, line, "dynamic_specifier", "Import has no static string target",
                    severity="info",
                    suggestion="Use a static string literal so static analysis can trace this dependency.",
                ))
            else:
                imports.append(RawImport(line, specifier, "import", type_only=_is_type_only_import(node)))
                imported_symbols.extend(_imported_symbols_from_import(path, line, specifier, node))
            return
        if node.type == "export_statement":
            value = node.child_by_field_name("source")
            specifier = _string_value(value) if value is not None else None
            type_only = _is_type_only_export(node)
            if value is not None and specifier is None:
                diagnostics.append(Diagnostic(
                    path, line, "dynamic_specifier", "Re-export has no static string target",
                    severity="info",
                    suggestion="Use a static string literal for re-export targets.",
                ))
            if specifier is not None:
                imports.append(RawImport(line, specifier, "reexport", type_only=type_only))
                imported_symbols.extend(_imported_symbols_from_reexport(path, line, specifier, node))
            raw = node.text or b""
            kind = "reexport" if value is not None else "default" if raw.startswith(b"export default") else "declaration"
            exports.append(ExportRecord(path, line, kind, _export_names(node), specifier, type_only=type_only))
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
                    diagnostics.append(Diagnostic(
                        path, line, "dynamic_specifier",
                        "Runtime-dependent import/require cannot be resolved statically",
                        severity="info",
                        suggestion="Replace computed expressions with a static literal if static tracing is required.",
                    ))
                elif function.text == b"require":
                    imports.append(RawImport(line, specifier, "require"))
                else:
                    imports.append(RawImport(line, specifier, "dynamic_import", dynamic=True))
                return
        for child in node.named_children:
            visit(child)

    visit(root)
    return tuple(imports), tuple(exports), tuple(imported_symbols), tuple(diagnostics)


def extract_source(
    path: str, source: bytes, *, tree: Tree | None = None
) -> tuple[tuple[RawImport, ...], tuple[ExportRecord, ...], tuple[Diagnostic, ...]]:
    """Parse one file (or reuse ``tree``) and return static syntax occurrences and diagnostics."""
    imports, exports, _symbols, diagnostics = extract_source_with_symbols(path, source, tree=tree)
    return imports, exports, diagnostics
