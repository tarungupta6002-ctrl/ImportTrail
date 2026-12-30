"""Deterministic, bounded SQLite v3 graph relationship materializer (Milestone 3.2b).

Extracts four verifiable relationship layers without any repository-specific rules:
1. Declaration-to-implementation (``.d.ts``/``.d.mts``/``.d.cts`` -> sibling runtime file & JSDoc).
2. Test-to-implementation (resolved non-type-only imports, skipping fixtures/mocks/helpers).
3. Barrel/re-export resolution (named, default, wildcard, and CommonJS with cycle/ambiguity guards).
4. Scope-aware function-level call graph (local calls, imported aliases, namespace,
   default-exported objects, CommonJS ``require``/``exports``, and ``this`` method calls).

Reuses file-level Tree-sitter ASTs from indexing (one parse per file, never per chunk)
so split chunks preserve enclosing lexical scope, exact 1-indexed line numbers, and
fast incremental updates when only a few files change.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
import re

from tree_sitter import Node, Tree

from importtrail.rag.config import experimental_retrieval_enabled
from importtrail.ml.models import Chunk
from importtrail.models import ExportRecord, ImportRecord
from importtrail.parser import parse_source_tree
from importtrail.rag.storage import SQLiteIndex

MAX_FILE_LINKS_PER_FILE = 25
MAX_SYMBOL_DOCS_PER_FILE = 20
MAX_DOC_CHARS = 400
MAX_BARREL_DEPTH = 3
MAX_CALLS_PER_CHUNK = 40
MAX_TOTAL_CHUNK_CALLS = 25_000

_NOISE_GLOBALS = frozenset({
    "Array", "Boolean", "Buffer", "Date", "Error", "Function", "Intl", "JSON",
    "Map", "Math", "Number", "Object", "Promise", "Proxy", "RangeError", "Reflect",
    "RegExp", "Set", "String", "Symbol", "SyntaxError", "TypeError", "URL",
    "URLSearchParams", "WeakMap", "WeakSet", "clearImmediate", "clearInterval",
    "clearTimeout", "console", "decodeURI", "decodeURIComponent", "document",
    "encodeURI", "encodeURIComponent", "eval", "fetch", "globalThis", "import",
    "isFinite", "isNaN", "parseFloat", "parseInt", "process", "queueMicrotask",
    "require", "setImmediate", "setInterval", "setTimeout", "structuredClone",
    "window",
})

_TEST_PATH_RE = re.compile(
    r"(?:^|/)(?:test|tests|__tests__)/|\.(?:test|spec)\.[cm]?[jt]sx?$",
    re.IGNORECASE,
)
_FIXTURE_MOCK_RE = re.compile(
    r"(?:^|/)(?:fixtures?|__mocks__|mocks?)/|\.(?:mock|fixture)\.[cm]?[jt]sx?$",
    re.IGNORECASE,
)
_HELPER_OR_FIXTURE_RE = re.compile(
    r"(?:^|/)(?:fixtures?|__mocks__|mocks?|helpers?|test-utils|testing)/|\.(?:mock|fixture|stub)\.[cm]?[jt]sx?$",
    re.IGNORECASE,
)
_JSDOC_PREFIX_RE = re.compile(r"^\s*/\*\*|\*/\s*$")
_JSDOC_LINE_RE = re.compile(r"^\s*\*\s?")
_DTS_CANDIDATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (".d.mts", (".mjs", ".mts", ".js", ".ts")),
    (".d.cts", (".cjs", ".cts", ".js", ".ts")),
    (".d.ts", (".js", ".mjs", ".cjs", ".ts", ".tsx")),
)
_CJS_REQ_RE = re.compile(r"require\(\s*['\"]([^'\"]+)['\"]\s*\)")
_CJS_MODULE_EXPORTS_RE = re.compile(r"\bmodule\.exports\s*=")
_CJS_DIRECT_REEXPORT_RE = re.compile(
    r"^\s*module\.exports\s*=\s*require\(\s*['\"]([^'\"]+)['\"]\s*\)\s*;?\s*$",
    re.MULTILINE,
)


@dataclass(frozen=True, slots=True)
class RawCallSite:
    """One unresolved call site extracted from a file-level AST."""

    caller_chunk_id: str
    object_name: str | None
    callee_name: str
    line: int
    class_span: tuple[int, int] | None = None
    reference: bool = False  # passed as a value (route handler, callback), not called


@dataclass(frozen=True, slots=True)
class FileGraphFacts:
    """Single-pass AST graph facts extracted from one file."""

    path: str
    calls: tuple[RawCallSite, ...]
    dts_docs: tuple[tuple[str, int, str], ...]
    default_export: str | None
    default_obj: tuple[tuple[str, str], ...]
    static_members: tuple[tuple[str, str], ...]  # ("obj.prop" or "exports.prop", target_name)
    local_aliases: tuple[tuple[str, str], ...]  # (local_alias, original_ident)
    export_lines: tuple[tuple[str, int], ...] = ()  # (exported name, line), experimental only


@dataclass(frozen=True, slots=True)
class GraphMaterializationReport:
    """Counts and diagnostics for one deterministic graph materialization pass."""

    file_links: int
    symbol_docs: int
    chunk_calls: int
    unresolved_calls: int
    capped: bool
    incremental: bool = False
    files_parsed: int = 0


def _is_test_file(path: str) -> bool:
    return bool(_TEST_PATH_RE.search(path))


def _is_fixture_or_helper(path: str) -> bool:
    return _is_test_file(path) or bool(_HELPER_OR_FIXTURE_RE.search(path))


def _is_dts_file(path: str) -> bool:
    low = path.lower()
    return low.endswith((".d.ts", ".d.mts", ".d.cts"))


def _clean_jsdoc(raw: str) -> str:
    body = _JSDOC_PREFIX_RE.sub("", raw)
    lines = [_JSDOC_LINE_RE.sub("", line).strip() for line in body.splitlines()]
    summary: list[str] = []
    for line in lines:
        if not line:
            if summary:
                break
            continue
        if line.startswith("@"):
            if summary:
                break
            continue
        summary.append(line)
    text = " ".join(summary if summary else [ln for ln in lines if ln])
    text = re.sub(r"\s+", " ", text).strip()
    return text[:MAX_DOC_CHARS]


def _resolve_sibling_runtime(dts_path: str, file_set: set[str]) -> str | None:
    low = dts_path.lower()
    for suffix, replacements in _DTS_CANDIDATES:
        if low.endswith(suffix):
            stem = dts_path[: -len(suffix)]
            for ext in replacements:
                candidate = stem + ext
                if candidate in file_set:
                    return candidate
            return None
    return None


def _declared_export_names(node: Node) -> list[str]:
    names: list[str] = []
    stack = [node]
    while stack:
        cur = stack.pop()
        if cur.type in (
            "function_signature",
            "function_declaration",
            "class_declaration",
            "abstract_class_declaration",
            "interface_declaration",
            "type_alias_declaration",
            "enum_declaration",
            "variable_declarator",
        ):
            name_node = cur.child_by_field_name("name")
            if name_node is not None and name_node.text:
                names.append(name_node.text.decode("utf-8", errors="replace"))
            continue
        stack.extend(reversed(cur.named_children))
    return names


def _extract_dts_symbol_docs_from_tree(
    source: bytes, tree: Tree
) -> tuple[tuple[str, int, str], ...]:
    """Extract ``(symbol_name, doc_line, cleaned_jsdoc)`` from an already-parsed ``.d.ts`` tree."""
    results: list[tuple[str, int, str]] = []
    seen: set[tuple[str, int]] = set()
    for stmt in tree.root_node.named_children:
        if stmt.type not in ("export_statement", "ambient_declaration"):
            continue
        prev = stmt.prev_named_sibling
        if prev is None or prev.type != "comment":
            continue
        between = source[prev.end_byte:stmt.start_byte]
        if between.strip() or between.count(b"\n") > 2:
            continue
        raw_comment = source[prev.start_byte:prev.end_byte].decode("utf-8", errors="replace")
        if not raw_comment.lstrip().startswith("/**"):
            continue
        cleaned = _clean_jsdoc(raw_comment)
        if not cleaned:
            continue
        names = _declared_export_names(stmt)
        doc_line = prev.start_point.row + 1
        for name in names:
            key = (name, doc_line)
            if name and key not in seen:
                seen.add(key)
                results.append((name, doc_line, cleaned))
                if len(results) >= MAX_SYMBOL_DOCS_PER_FILE:
                    return tuple(results)
    return tuple(results)


def _collect_pattern_bindings(node: Node, out: set[str]) -> None:
    if node.type == "identifier" and node.text:
        out.add(node.text.decode("utf-8", errors="replace"))
        return
    if node.type == "pair_pattern":
        value = node.child_by_field_name("value")
        if value is not None:
            _collect_pattern_bindings(value, out)
        return
    if node.type == "assignment_pattern":
        left = node.child_by_field_name("left")
        if left is not None:
            _collect_pattern_bindings(left, out)
        return
    if node.type == "shorthand_property_identifier_pattern" and node.text:
        out.add(node.text.decode("utf-8", errors="replace"))
        return
    for child in node.named_children:
        _collect_pattern_bindings(child, out)


def _collect_block_decls(block_node: Node, out: set[str]) -> None:
    for child in block_node.named_children:
        if child.type in ("lexical_declaration", "variable_declaration"):
            for decl in child.named_children:
                if decl.type == "variable_declarator":
                    name_n = decl.child_by_field_name("name")
                    if name_n is not None:
                        _collect_pattern_bindings(name_n, out)
        elif child.type in ("function_declaration", "class_declaration"):
            name_n = child.child_by_field_name("name")
            if name_n is not None and name_n.text:
                out.add(name_n.text.decode("utf-8", errors="replace"))


def _object_literal_map(obj_node: Node) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for child in obj_node.named_children:
        if child.type == "shorthand_property_identifier" and child.text:
            name = child.text.decode("utf-8", errors="replace")
            pairs.append((name, name))
        elif child.type == "pair":
            key = child.child_by_field_name("key")
            val = child.child_by_field_name("value")
            if key is not None and key.text and val is not None and val.type == "identifier" and val.text:
                pairs.append((
                    key.text.decode("utf-8", errors="replace").strip("'\""),
                    val.text.decode("utf-8", errors="replace"),
                ))
    return pairs


def _tightest_enclosing_chunk(
    line: int, fn_chunks: list[Chunk]
) -> Chunk | None:
    """Return the tightest function/method chunk covering ``line`` deterministically."""
    best: Chunk | None = None
    best_key: tuple[int, int, str] | None = None
    for ch in fn_chunks:
        if ch.start_line <= line <= ch.end_line:
            key = (ch.end_line - ch.start_line, ch.start_line, ch.id)
            if best_key is None or key < best_key:
                best = ch
                best_key = key
    return best


def _extract_module_exports_and_aliases(
    root: Node,
) -> tuple[str | None, list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    """Extract default export name, default object pairs, static member pairs, and local aliases."""
    default_export: str | None = None
    default_obj: list[tuple[str, str]] = []
    static_members: list[tuple[str, str]] = []
    local_aliases: list[tuple[str, str]] = []

    for stmt in root.named_children:
        if stmt.type == "export_statement":
            raw = stmt.text or b""
            if raw.startswith(b"export default"):
                val = stmt.child_by_field_name("value")
                decl = stmt.child_by_field_name("declaration")
                target = val or decl
                if target is not None:
                    if target.type == "identifier" and target.text:
                        default_export = target.text.decode("utf-8", errors="replace")
                    elif target.type == "object":
                        default_obj.extend(_object_literal_map(target))
                    elif target.type in ("function_declaration", "class_declaration"):
                        name_n = target.child_by_field_name("name")
                        if name_n is not None and name_n.text:
                            default_export = name_n.text.decode("utf-8", errors="replace")
            continue

        if stmt.type in ("lexical_declaration", "variable_declaration"):
            for decl in stmt.named_children:
                if decl.type != "variable_declarator":
                    continue
                name_n = decl.child_by_field_name("name")
                val_n = decl.child_by_field_name("value")
                if (
                    name_n is not None
                    and name_n.type == "identifier"
                    and name_n.text
                    and val_n is not None
                    and val_n.type == "identifier"
                    and val_n.text
                ):
                    lhs = name_n.text.decode("utf-8", errors="replace")
                    rhs = val_n.text.decode("utf-8", errors="replace")
                    if lhs != rhs:
                        local_aliases.append((lhs, rhs))
            continue

        if stmt.type == "expression_statement":
            for expr in stmt.named_children:
                if expr.type != "assignment_expression":
                    continue
                left = expr.child_by_field_name("left")
                right = expr.child_by_field_name("right")
                if left is None or right is None or left.type != "member_expression":
                    continue
                obj = left.child_by_field_name("object")
                prop = left.child_by_field_name("property")
                if obj is None or prop is None or not obj.text or not prop.text:
                    continue
                obj_t = obj.text.decode("utf-8", errors="replace")
                prop_t = prop.text.decode("utf-8", errors="replace")
                if obj_t == "module" and prop_t == "exports":
                    if right.type == "identifier" and right.text:
                        default_export = right.text.decode("utf-8", errors="replace")
                    elif right.type == "object":
                        default_obj.extend(_object_literal_map(right))
                elif obj_t in ("exports", "module.exports"):
                    if right.type == "identifier" and right.text:
                        static_members.append((f"{obj_t}.{prop_t}", right.text.decode("utf-8", errors="replace")))
                    elif right.type in ("arrow_function", "function_expression"):
                        static_members.append((f"{obj_t}.{prop_t}", prop_t))
                elif obj.type == "identifier":
                    if right.type in ("arrow_function", "function_expression"):
                        static_members.append((f"{obj_t}.{prop_t}", prop_t))
                    elif right.type == "identifier" and right.text:
                        static_members.append((f"{obj_t}.{prop_t}", right.text.decode("utf-8", errors="replace")))

    return default_export, default_obj, static_members, local_aliases


def _member_types(class_body: Node) -> dict[str, str]:
    """Declared types of constructor-injected and ``new``-initialised class members."""
    found: dict[str, str] = {}

    def text(node: Node | None) -> str:
        return node.text.decode("utf-8", errors="replace") if node is not None and node.text else ""

    for member in class_body.named_children:
        if member.type in ("public_field_definition", "field_definition"):
            value = member.child_by_field_name("value")
            if value is not None and value.type == "new_expression":
                name = member.child_by_field_name("name") or member.child_by_field_name("property")
                found[text(name)] = text(value.child_by_field_name("constructor"))
        if member.type != "method_definition" or text(member.child_by_field_name("name")) != "constructor":
            continue
        params = member.child_by_field_name("parameters")
        for param in params.named_children if params is not None else ():
            annotation = param.child_by_field_name("type")
            pattern = param.child_by_field_name("pattern")
            if annotation is None or pattern is None or not annotation.named_children:
                continue
            if any(child.type == "accessibility_modifier" for child in param.children):
                found[text(pattern)] = text(annotation.named_children[0])
    return {name: kind for name, kind in found.items() if name and kind.isidentifier()}


def _export_lines(root: Node) -> tuple[tuple[str, int], ...]:
    """Lines of ``exports.name = ...`` so array and wrapped handlers stay reachable."""
    found: list[tuple[str, int]] = []
    for stmt in root.named_children:
        if stmt.type != "expression_statement" or not stmt.named_children:
            continue
        node = stmt.named_children[0]
        left = node.child_by_field_name("left") if node.type == "assignment_expression" else None
        if left is None or left.type != "member_expression":
            continue
        obj, prop = left.child_by_field_name("object"), left.child_by_field_name("property")
        if obj is not None and prop is not None and obj.text in (b"exports", b"module.exports") and prop.text:
            found.append((prop.text.decode("utf-8", errors="replace"), stmt.start_point.row + 1))
    return tuple(found)


def extract_file_graph_facts(
    path: str,
    source: bytes,
    tree: Tree,
    file_chunks: list[Chunk] | tuple[Chunk, ...],
    *,
    experimental: bool | None = None,
) -> FileGraphFacts:
    """Extract all graph facts for one file from its single file-level Tree-sitter AST."""
    experimental = experimental_retrieval_enabled() if experimental is None else experimental
    if _is_dts_file(path):
        return FileGraphFacts(
            path=path,
            calls=(),
            dts_docs=_extract_dts_symbol_docs_from_tree(source, tree),
            default_export=None,
            default_obj=(),
            static_members=(),
            local_aliases=(),
        )

    default_export, default_obj, static_members, local_aliases = _extract_module_exports_and_aliases(
        tree.root_node
    )
    fn_chunks = [c for c in file_chunks if c.kind in ("function", "method")]
    calls: list[RawCallSite] = []
    module_chunks = [c for c in file_chunks if c.kind == "module"] if experimental else []
    member_types: dict[tuple[int, int], dict[str, str]] = {}
    export_lines = _export_lines(tree.root_node) if experimental else ()
    if not fn_chunks and not module_chunks:
        return FileGraphFacts(
            path=path,
            calls=(),
            dts_docs=(),
            default_export=default_export,
            default_obj=tuple(default_obj),
            static_members=tuple(static_members),
            local_aliases=tuple(local_aliases),
            export_lines=export_lines,
        )

    calls_per_chunk: dict[str, int] = defaultdict(int)
    chunk_cache: dict[int, Chunk | None] = {}

    def _chunk_for_line(line: int) -> Chunk | None:
        if line not in chunk_cache:
            chunk_cache[line] = (_tightest_enclosing_chunk(line, fn_chunks)
                                 or _tightest_enclosing_chunk(line, module_chunks))
        return chunk_cache[line]

    def _fn_params(fn_node: Node) -> set[str]:
        bound: set[str] = set()
        params = fn_node.child_by_field_name("parameters")
        if params is not None:
            _collect_pattern_bindings(params, bound)
        single = fn_node.child_by_field_name("parameter")
        if single is not None:
            _collect_pattern_bindings(single, bound)
        return bound

    def _references(args: Node, scopes: list[set[str]]) -> None:
        """Handlers passed by name, such as ``router.post(path, Controller.register)``."""
        shadowed = set().union(*scopes) if scopes else set()
        for arg in args.named_children:
            line = arg.start_point.row + 1
            caller = _chunk_for_line(line)
            if caller is None or calls_per_chunk[caller.id] >= MAX_CALLS_PER_CHUNK * 2:
                continue
            obj = arg.child_by_field_name("object") if arg.type == "member_expression" else None
            prop = arg.child_by_field_name("property") if obj is not None else arg
            if prop is None or not prop.text or (obj is None and arg.type != "identifier"):
                continue
            if obj is not None and (obj.type != "identifier" or not obj.text):
                continue
            owner = obj.text.decode("utf-8", errors="replace") if obj is not None else None
            name = prop.text.decode("utf-8", errors="replace")
            if (owner or name) in shadowed or (owner or name) in _NOISE_GLOBALS:
                continue
            calls.append(RawCallSite(caller.id, owner, name, line, reference=True))
            calls_per_chunk[caller.id] += 1

    def _visit(
        node: Node,
        scopes: list[set[str]],
        class_stack: list[tuple[int, int]],
    ) -> None:
        ntype = node.type
        if ntype in ("class_declaration", "class", "abstract_class_declaration"):
            span = (node.start_point.row + 1, node.end_point.row + 1)
            body = node.child_by_field_name("body")
            if body is not None:
                if experimental:
                    member_types[span] = _member_types(body)
                _visit(body, scopes, [*class_stack, span])
            return

        if ntype in (
            "function_declaration",
            "function_expression",
            "arrow_function",
            "method_definition",
            "generator_function",
            "generator_function_declaration",
        ):
            new_scope = _fn_params(node)
            body = node.child_by_field_name("body")
            if body is not None:
                if body.type == "statement_block":
                    _collect_block_decls(body, new_scope)
                _visit(body, [*scopes, new_scope], class_stack)
            return

        if ntype == "catch_clause":
            extra: set[str] = set()
            param = node.child_by_field_name("parameter")
            if param is not None:
                _collect_pattern_bindings(param, extra)
            body = node.child_by_field_name("body")
            if body is not None:
                _visit(body, [*scopes, extra] if extra else scopes, class_stack)
            return

        if ntype == "for_in_statement":
            loop_scope: set[str] = set()
            left = node.child_by_field_name("left")
            if left is not None:
                if left.type in ("lexical_declaration", "variable_declaration"):
                    for decl in left.named_children:
                        if decl.type == "variable_declarator":
                            name_n = decl.child_by_field_name("name")
                            if name_n is not None:
                                _collect_pattern_bindings(name_n, loop_scope)
                else:
                    _collect_pattern_bindings(left, loop_scope)
            right = node.child_by_field_name("right")
            if right is not None:
                _visit(right, scopes, class_stack)
            body = node.child_by_field_name("body")
            if body is not None:
                _visit(body, [*scopes, loop_scope] if loop_scope else scopes, class_stack)
            return

        if ntype == "for_statement":
            loop_scope = set()
            init = node.child_by_field_name("initializer")
            if init is not None and init.type in ("lexical_declaration", "variable_declaration"):
                for decl in init.named_children:
                    if decl.type == "variable_declarator":
                        name_n = decl.child_by_field_name("name")
                        if name_n is not None:
                            _collect_pattern_bindings(name_n, loop_scope)
            next_scopes = [*scopes, loop_scope] if loop_scope else scopes
            for child in node.named_children:
                if child is not init:
                    _visit(child, next_scopes, class_stack)
            return

        if ntype == "statement_block":
            block_scope: set[str] = set()
            _collect_block_decls(node, block_scope)
            next_scopes = [*scopes, block_scope] if block_scope else scopes
            for child in node.named_children:
                _visit(child, next_scopes, class_stack)
            return

        if ntype == "call_expression":
            fn = node.child_by_field_name("function")
            if fn is not None:
                line = node.start_point.row + 1
                caller = _chunk_for_line(line)
                if caller is not None and calls_per_chunk[caller.id] < MAX_CALLS_PER_CHUNK * 2:
                    shadowed = set().union(*scopes) if scopes else set()
                    if fn.type == "identifier" and fn.text:
                        callee = fn.text.decode("utf-8", errors="replace")
                        if callee not in _NOISE_GLOBALS and callee not in shadowed and len(callee) >= 2:
                            calls.append(RawCallSite(caller.id, None, callee, line))
                            calls_per_chunk[caller.id] += 1
                    elif fn.type == "member_expression":
                        obj = fn.child_by_field_name("object")
                        prop = fn.child_by_field_name("property")
                        if (
                            obj is not None
                            and prop is not None
                            and prop.text
                            and prop.type in ("property_identifier", "identifier")
                        ):
                            prop_name = prop.text.decode("utf-8", errors="replace")
                            if obj.type == "this" and class_stack and len(prop_name) >= 1:
                                calls.append(RawCallSite(caller.id, "this", prop_name, line, class_stack[-1]))
                                calls_per_chunk[caller.id] += 1
                            elif obj.type == "identifier" and obj.text:
                                obj_name = obj.text.decode("utf-8", errors="replace")
                                if (
                                    obj_name not in _NOISE_GLOBALS
                                    and obj_name not in shadowed
                                    and len(prop_name) >= 1
                                ):
                                    calls.append(RawCallSite(caller.id, obj_name, prop_name, line))
                                    calls_per_chunk[caller.id] += 1
                            elif experimental and class_stack and obj.type == "member_expression":
                                owner = obj.child_by_field_name("object")
                                member = obj.child_by_field_name("property")
                                if owner is not None and owner.type == "this" and member is not None and member.text:
                                    kind = member_types.get(class_stack[-1], {}).get(
                                        member.text.decode("utf-8", errors="replace"))
                                    if kind:
                                        calls.append(RawCallSite(caller.id, f"type:{kind}", prop_name, line))
                                        calls_per_chunk[caller.id] += 1
                # Recurse into curried call `f(a)(b)` and chained receiver `a().b()`.
                if fn.type == "call_expression":
                    _visit(fn, scopes, class_stack)
                elif fn.type == "member_expression":
                    obj = fn.child_by_field_name("object")
                    if obj is not None and obj.type == "call_expression":
                        _visit(obj, scopes, class_stack)
            args = node.child_by_field_name("arguments")
            if args is not None:
                if experimental:
                    _references(args, scopes)
                _visit(args, scopes, class_stack)
            return

        for child in node.named_children:
            _visit(child, scopes, class_stack)

    # Walk top-level statements with an empty scope so top-level declarations
    # (e.g. `const picomatch = ...`) remain resolvable from sibling functions.
    _visit(tree.root_node, [], [])
    return FileGraphFacts(
        export_lines=export_lines,
        path=path,
        calls=tuple(calls),
        dts_docs=(),
        default_export=default_export,
        default_obj=tuple(default_obj),
        static_members=tuple(static_members),
        local_aliases=tuple(local_aliases),
    )


def _is_split_same_symbol(chunks: list[Chunk]) -> bool:
    """True when multiple chunks with the same ``(path, name)`` are overlapping/contiguous splits."""
    if len(chunks) <= 1:
        return True
    ordered = sorted(chunks, key=lambda c: (c.start_line, c.end_line))
    if len({c.kind for c in ordered}) > 1:
        return False
    prev_end = ordered[0].end_line
    for ch in ordered[1:]:
        if ch.start_line > prev_end + 1:
            return False
        prev_end = max(prev_end, ch.end_line)
    return True


def _build_reexport_map(
    imports_by_file: dict[str, tuple[ImportRecord, ...]],
    symbols_by_file: dict[str, tuple[dict[str, object], ...]],
    module_texts: dict[str, str],
) -> tuple[
    dict[str, dict[str, tuple[str, str]]],
    dict[str, list[tuple[str, int]]],
    list[tuple[str, str, str, int, int]],
]:
    """Build exact re-export maps, wildcard lists, and ``reexport_of`` file links."""
    named_reexports: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
    wildcard_reexports: dict[str, list[tuple[str, int]]] = defaultdict(list)
    links: list[tuple[str, str, str, int, int]] = []
    seen_links: set[tuple[str, str]] = set()

    for path, recs in imports_by_file.items():
        if _is_dts_file(path):
            continue
        syms = symbols_by_file.get(path, ())
        sym_by_key: dict[tuple[int, str], list[dict[str, object]]] = defaultdict(list)
        for sym in syms:
            sym_by_key[(int(sym["line"]), str(sym["specifier"]))].append(sym)
        for rec in recs:
            if rec.resolution != "local" or not rec.target or rec.type_only:
                continue
            if rec.kind != "reexport":
                continue
            link_key = (path, rec.target)
            if link_key not in seen_links:
                seen_links.add(link_key)
                links.append((path, rec.target, "reexport_of", 1, rec.line))
            for sym in sym_by_key.get((rec.line, rec.specifier), ()):
                imp_name = str(sym["imported_name"])
                loc_name = str(sym["local_name"])
                if imp_name == "*":
                    if loc_name == "*":
                        wildcard_reexports[path].append((rec.target, rec.line))
                    else:
                        named_reexports[path][loc_name] = (rec.target, "*")
                else:
                    named_reexports[path][loc_name] = (rec.target, imp_name)

        # CommonJS direct shim: `module.exports = require('./lib/foo')`
        mod_text = module_texts.get(path, "")
        if mod_text and _CJS_MODULE_EXPORTS_RE.search(mod_text):
            non_empty = [
                ln for ln in mod_text.splitlines()
                if ln.strip() and not ln.strip().startswith(("//", "/*", "*", "'use strict'", '"use strict"'))
            ]
            if len(non_empty) <= 5:
                req_targets = {
                    rec.specifier: (rec.target, rec.line)
                    for rec in recs
                    if rec.kind == "require" and rec.resolution == "local" and rec.target
                }
                direct = _CJS_DIRECT_REEXPORT_RE.search(mod_text)
                if direct and direct.group(1) in req_targets:
                    target, line = req_targets[direct.group(1)]
                    if (path, target) not in seen_links:
                        seen_links.add((path, target))
                        links.append((path, target, "reexport_of", 1, line))
                    named_reexports[path]["default"] = (target, "default")
                    wildcard_reexports[path].append((target, line))
                else:
                    for match in _CJS_REQ_RE.finditer(mod_text):
                        spec = match.group(1)
                        if spec in req_targets and (path, req_targets[spec][0]) not in seen_links:
                            target, line = req_targets[spec]
                            seen_links.add((path, target))
                            links.append((path, target, "reexport_of", 1, line))

    return named_reexports, wildcard_reexports, links


def resolve_symbol_target(
    file_path: str,
    symbol_name: str,
    named_reexports: dict[str, dict[str, tuple[str, str]]],
    wildcard_reexports: dict[str, list[tuple[str, int]]],
    chunks_by_file_and_name: dict[tuple[str, str], list[Chunk]],
    *,
    max_depth: int = MAX_BARREL_DEPTH,
    chunk_by_id: dict[str, Chunk] | None = None,
    default_exports: dict[str, str] | None = None,
    default_objects: dict[str, dict[str, str]] | None = None,
) -> tuple[Chunk | None, int]:
    """Follow direct, split-chunk, default, CJS/ESM object, named, and wildcard re-exports safely."""

    def _pick_direct(fp: str, sym: str) -> Chunk | None:
        direct = chunks_by_file_and_name.get((fp, sym), [])
        if len(direct) == 1:
            return direct[0]
        if len(direct) > 1 and _is_split_same_symbol(direct):
            return min(direct, key=lambda c: (c.start_line, c.end_line, c.id))
        if sym == "default" and default_exports is not None:
            mapped = default_exports.get(fp)
            if mapped and mapped != "default":
                return _pick_direct(fp, mapped)
        if default_objects is not None:
            obj_map = default_objects.get(fp)
            if obj_map and sym in obj_map:
                mapped = obj_map[sym]
                if mapped != sym:
                    return _pick_direct(fp, mapped)
        return None

    picked = _pick_direct(file_path, symbol_name)
    if picked is not None:
        return picked, 0

    visited: set[tuple[str, str]] = set()

    def _walk(cur_file: str, cur_sym: str, depth: int) -> set[str]:
        if depth > max_depth or (cur_file, cur_sym) in visited:
            return set()
        visited.add((cur_file, cur_sym))
        here = chunks_by_file_and_name.get((cur_file, cur_sym), [])
        if here:
            if len(here) == 1:
                return {here[0].id}
            if _is_split_same_symbol(here):
                return {min(here, key=lambda c: (c.start_line, c.end_line, c.id)).id}
            return {c.id for c in here}
        if cur_sym == "default" and default_exports is not None:
            mapped = default_exports.get(cur_file)
            if mapped and mapped != "default":
                found_def = _walk(cur_file, mapped, depth)
                if found_def:
                    return found_def
        if default_objects is not None:
            obj_map = default_objects.get(cur_file)
            if obj_map and cur_sym in obj_map:
                mapped = obj_map[cur_sym]
                found_obj = _walk(cur_file, mapped, depth)
                if found_obj:
                    return found_obj
        found: set[str] = set()
        reexp = named_reexports.get(cur_file, {}).get(cur_sym)
        if reexp is not None:
            found.update(_walk(reexp[0], reexp[1], depth + 1))
        if not found:
            for target_file, _line in wildcard_reexports.get(cur_file, ()):
                found.update(_walk(target_file, cur_sym, depth + 1))
        return found

    matches = _walk(file_path, symbol_name, 0)
    if len(matches) != 1:
        return None, 0
    target_id = next(iter(matches))
    if chunk_by_id is None:
        chunk_by_id = {
            ch.id: ch
            for bucket in chunks_by_file_and_name.values()
            for ch in bucket
        }
    return chunk_by_id[target_id], 1


def _compute_affected_files(
    changed_paths: list[str],
    file_set: set[str],
    imports_by_file: dict[str, tuple[ImportRecord, ...]],
    reexport_links: list[tuple[str, str, str, int, int]],
) -> set[str]:
    """Compute minimal affected files whose graph edges could change when ``changed_paths`` change."""
    affected = {p for p in changed_paths if p in file_set}
    # Reverse importers (file -> files that import it).
    rev_imports: dict[str, set[str]] = defaultdict(set)
    for src, recs in imports_by_file.items():
        if src not in file_set:
            continue
        for rec in recs:
            if rec.resolution == "local" and rec.target and rec.target in file_set:
                rev_imports[rec.target].add(src)
    rev_reexports: dict[str, set[str]] = defaultdict(set)
    for src, tgt, _k, _d, _ln in reexport_links:
        rev_reexports[tgt].add(src)

    # First propagate reverse re-export barrels up to MAX_BARREL_DEPTH.
    q: deque[tuple[str, int]] = deque((p, 0) for p in list(affected))
    barrels = set(affected)
    while q:
        cur, depth = q.popleft()
        if depth >= MAX_BARREL_DEPTH:
            continue
        for parent in rev_reexports.get(cur, ()):
            if parent not in barrels:
                barrels.add(parent)
                affected.add(parent)
                q.append((parent, depth + 1))

    # Any file importing a changed file or affected barrel must re-resolve its edges.
    for target in list(barrels):
        affected.update(rev_imports.get(target, ()))

    # Include sibling .d.ts / runtime pairs.
    for fp in list(affected):
        if _is_dts_file(fp):
            rt = _resolve_sibling_runtime(fp, file_set)
            if rt is not None:
                affected.add(rt)
        else:
            stem = str(Path(fp).with_suffix("")).replace("\\", "/")
            for ext in (".d.ts", ".d.mts", ".d.cts"):
                cand = stem + ext
                if cand in file_set:
                    affected.add(cand)
    return affected


def materialize_graph_index(
    index: SQLiteIndex,
    root: Path,
    *,
    changed_paths: list[str] | tuple[str, ...] | None = None,
    deleted_paths: list[str] | tuple[str, ...] | None = None,
    inventory_changed: bool = True,
    file_facts: dict[str, FileGraphFacts] | None = None,
) -> GraphMaterializationReport:
    """Deterministically materialize schema v3 graph tables inside the caller's transaction.

    Reuses pre-extracted ``file_facts`` when provided (zero extra AST parses during
    cold indexing) and performs an incremental affected-file update when only a small
    subset of files changed without inventory additions or deletions.
    """
    files = index.list_files()
    file_set = {f.path for f in files}
    chunks = index.list_chunks()
    imports_by_file = index.list_all_imports()
    exports_by_file = index.list_all_exports()
    symbols_by_file = index.list_all_imported_symbols()

    chunks_by_file: dict[str, list[Chunk]] = defaultdict(list)
    chunks_by_file_and_name: dict[tuple[str, str], list[Chunk]] = defaultdict(list)
    chunk_by_id: dict[str, Chunk] = {}
    module_texts: dict[str, str] = {}

    for ch in chunks:
        chunk_by_id[ch.id] = ch
        chunks_by_file[ch.path].append(ch)
        if ch.name:
            chunks_by_file_and_name[(ch.path, ch.name)].append(ch)
        if ch.kind == "module" and ch.path not in module_texts:
            module_texts[ch.path] = ch.text

    # 3. Barrel and re-export map (computed from SQLite rows, no AST parse).
    named_reexports, wildcard_reexports, all_reexport_links = _build_reexport_map(
        imports_by_file, symbols_by_file, module_texts
    )

    incremental = False
    scope_files = file_set
    if (
        not inventory_changed
        and not deleted_paths
        and changed_paths
        and len(file_set) > 10
    ):
        affected = _compute_affected_files(list(changed_paths), file_set, imports_by_file, all_reexport_links)
        if affected and len(affected) <= max(1, len(file_set) // 2):
            incremental = True
            scope_files = affected

    # Lazy, memoized single-pass AST facts loader (reuses caller-supplied facts first).
    facts_cache: dict[str, FileGraphFacts] = dict(file_facts) if file_facts else {}
    files_parsed = 0
    experimental = experimental_retrieval_enabled()

    def _facts(fp: str) -> FileGraphFacts:
        nonlocal files_parsed
        hit = facts_cache.get(fp)
        if hit is not None:
            return hit
        abs_path = root / Path(fp)
        if abs_path.is_file():
            raw = abs_path.read_bytes()
        else:
            raw = module_texts.get(fp, "").encode("utf-8", errors="replace")
        if not raw:
            val = FileGraphFacts(fp, (), (), None, (), (), ())
        else:
            tree = parse_source_tree(fp, raw)
            files_parsed += 1
            val = extract_file_graph_facts(fp, raw, tree, chunks_by_file.get(fp, ()))
        facts_cache[fp] = val
        return val

    # Export/default/object metadata map loaded on demand per target file.
    def _default_export_for(fp: str) -> str | None:
        return _facts(fp).default_export

    def _default_obj_for(fp: str) -> dict[str, str]:
        return dict(_facts(fp).default_obj)

    def _static_members_for(fp: str) -> dict[str, str]:
        return dict(_facts(fp).static_members)

    class _LazyDefaultExports(dict[str, str]):
        def get(self, key: str, default=None):  # type: ignore[override]
            val = _default_export_for(key) if key in file_set else None
            return val if val is not None else default

    class _LazyDefaultObjects(dict[str, dict[str, str]]):
        def get(self, key: str, default=None):  # type: ignore[override]
            return _default_obj_for(key) if key in file_set else (default if default is not None else {})

        def __contains__(self, key: object) -> bool:
            return isinstance(key, str) and key in file_set

    lazy_default_exports = _LazyDefaultExports()
    lazy_default_objects = _LazyDefaultObjects()
    resolve_cache: dict[tuple[str, str], tuple[Chunk | None, int]] = {}

    def _resolve_cached(fp: str, sym: str) -> tuple[Chunk | None, int]:
        key = (fp, sym)
        hit = resolve_cache.get(key)
        if hit is not None:
            return hit
        val = resolve_symbol_target(
            fp,
            sym,
            named_reexports,
            wildcard_reexports,
            chunks_by_file_and_name,
            chunk_by_id=chunk_by_id,
            default_exports=lazy_default_exports,
            default_objects=lazy_default_objects,
        )
        resolve_cache[key] = val
        return val

    file_links: list[tuple[str, str, str, int, int]] = [
        lnk for lnk in all_reexport_links if lnk[0] in scope_files
    ]
    file_link_counts: dict[str, int] = defaultdict(int)
    for src, _tgt, _k, _d, _ln in file_links:
        file_link_counts[src] += 1

    # 1. Declaration-to-implementation linking (.d.ts / .d.mts / .d.cts).
    symbol_docs: list[tuple[str, str, str, int, str]] = []
    for f in files:
        if not _is_dts_file(f.path):
            continue
        runtime_path = _resolve_sibling_runtime(f.path, file_set)
        if runtime_path is None:
            continue
        if f.path not in scope_files and runtime_path not in scope_files:
            continue
        if f.path in scope_files and file_link_counts[f.path] < MAX_FILE_LINKS_PER_FILE:
            file_links.append((f.path, runtime_path, "dts_doc_of", 1, 1))
            file_link_counts[f.path] += 1
        runtime_exported = {
            name for exp in exports_by_file.get(runtime_path, ()) for name in exp.names if name
        }
        runtime_named = {ch.name for ch in chunks_by_file.get(runtime_path, ()) if ch.name}
        valid_runtime_symbols = runtime_exported | runtime_named
        if not valid_runtime_symbols:
            continue
        for sym_name, doc_line, doc_text in _facts(f.path).dts_docs:
            if sym_name in valid_runtime_symbols:
                symbol_docs.append((runtime_path, sym_name, f.path, doc_line, doc_text))

    # 2. Test-to-implementation linking (skip fixtures/mocks/helpers).
    for f in files:
        if f.path not in scope_files or not _is_test_file(f.path):
            continue
        if _FIXTURE_MOCK_RE.search(f.path):
            continue
        linked_targets: set[str] = set()
        syms = symbols_by_file.get(f.path, ())
        for sym in syms:
            if sym["type_only"] or not sym["target"]:
                continue
            target = str(sym["target"])
            if target not in file_set or _is_fixture_or_helper(target) or _is_dts_file(target):
                continue
            resolved_chunk, hops = _resolve_cached(target, str(sym["imported_name"]))
            final_target = resolved_chunk.path if resolved_chunk is not None else target
            if _is_fixture_or_helper(final_target) or _is_dts_file(final_target):
                continue
            if final_target not in linked_targets and file_link_counts[f.path] < MAX_FILE_LINKS_PER_FILE:
                linked_targets.add(final_target)
                file_links.append((f.path, final_target, "test_of", 1 + hops, int(sym["line"])))
                file_link_counts[f.path] += 1
        for rec in imports_by_file.get(f.path, ()):
            if rec.resolution != "local" or not rec.target or rec.type_only:
                continue
            if _is_fixture_or_helper(rec.target) or _is_dts_file(rec.target):
                continue
            if rec.target not in linked_targets and file_link_counts[f.path] < MAX_FILE_LINKS_PER_FILE:
                linked_targets.add(rec.target)
                file_links.append((f.path, rec.target, "test_of", 1, rec.line))
                file_link_counts[f.path] += 1

    # 4. Scope-aware function-level dependency graph (chunk_calls).
    chunk_calls: list[tuple[str, str, int, str, str]] = []
    seen_calls: set[tuple[str, str, int, str]] = set()
    unresolved_calls = 0
    capped = False

    file_alias_map: dict[str, dict[str, tuple[str, str]]] = {}
    file_ns_map: dict[str, dict[str, str]] = {}
    for fp in scope_files:
        syms = symbols_by_file.get(fp, ())
        amap: dict[str, tuple[str, str]] = {}
        nmap: dict[str, str] = {}
        for sym in syms:
            if sym["type_only"] or not sym["target"]:
                continue
            imp_name = str(sym["imported_name"])
            loc_name = str(sym["local_name"])
            tgt = str(sym["target"])
            if tgt not in file_set:
                continue
            if imp_name == "*":
                nmap[loc_name] = tgt
            else:
                amap[loc_name] = (tgt, imp_name)
        file_alias_map[fp] = amap
        file_ns_map[fp] = nmap

    for fp in sorted(scope_files):
        if _is_dts_file(fp):
            continue
        if len(chunk_calls) >= MAX_TOTAL_CHUNK_CALLS:
            capped = True
            break
        facts = _facts(fp)
        if not facts.calls:
            continue
        amap = file_alias_map.get(fp, {})
        nmap = file_ns_map.get(fp, {})
        local_alias_dict = dict(facts.local_aliases)
        local_static = dict(facts.static_members)
        per_chunk_count: dict[str, int] = defaultdict(int)

        def _follow_local_alias(name: str) -> str:
            cur = name
            seen: set[str] = set()
            while cur in local_alias_dict and cur not in seen:
                seen.add(cur)
                cur = local_alias_dict[cur]
            return cur

        def _exported_block(target_file: str, name: str) -> Chunk | None:
            """The module chunk holding ``exports.name`` when no declaration chunk exists."""
            line = dict(_facts(target_file).export_lines).get(name) if experimental else None
            if line is None:
                return None
            return _tightest_enclosing_chunk(
                line, [c for c in chunks_by_file.get(target_file, ()) if c.kind == "module"])

        def _resolve_local_fn(name: str, exclude_id: str) -> Chunk | None:
            matches = [
                c for c in chunks_by_file_and_name.get((fp, name), ())
                if c.id != exclude_id and c.kind in ("function", "method")
            ]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1 and _is_split_same_symbol(matches):
                picked = min(matches, key=lambda c: (c.start_line, c.end_line, c.id))
                return picked if picked.id != exclude_id else None
            return None

        for site in facts.calls:
            if per_chunk_count[site.caller_chunk_id] >= MAX_CALLS_PER_CHUNK:
                capped = True
                continue
            if len(chunk_calls) >= MAX_TOTAL_CHUNK_CALLS:
                capped = True
                break
            callee_chunk: Chunk | None = None
            resolution = ""
            via = ""
            obj_name = site.object_name
            callee_name = site.callee_name

            if obj_name == "this" and site.class_span is not None:
                c_start, c_end = site.class_span
                matches = [
                    m for m in chunks_by_file.get(fp, ())
                    if m.kind == "method"
                    and m.name == callee_name
                    and m.id != site.caller_chunk_id
                    and c_start <= m.start_line
                    and m.end_line <= c_end
                ]
                if len(matches) == 1:
                    callee_chunk, resolution, via = matches[0], "local", callee_name
                elif len(matches) > 1 and _is_split_same_symbol(matches):
                    picked = min(matches, key=lambda c: (c.start_line, c.end_line, c.id))
                    if picked.id != site.caller_chunk_id:
                        callee_chunk, resolution, via = picked, "local", callee_name
            elif obj_name is not None and obj_name.startswith("type:"):
                type_name = obj_name[5:]
                target_file = amap[type_name][0] if type_name in amap else fp
                matches = [m for m in chunks_by_file_and_name.get((target_file, callee_name), ())
                           if m.kind == "method" and m.id != site.caller_chunk_id]
                if len(matches) == 1:
                    callee_chunk, via = matches[0], f"{type_name}.{callee_name}"
                    resolution = "local" if target_file == fp else "imported"
            elif obj_name is not None:
                resolved_obj = _follow_local_alias(obj_name)
                if resolved_obj in nmap:
                    ns_target = nmap[resolved_obj]
                    resolved, hops = _resolve_cached(ns_target, callee_name)
                    if resolved is not None and resolved.id != site.caller_chunk_id:
                        callee_chunk = resolved
                        resolution = "barrel" if hops > 0 else "imported"
                        via = f"{obj_name}.{callee_name}"
                elif resolved_obj in amap and amap[resolved_obj][1] == "default":
                    imp_file = amap[resolved_obj][0]
                    # Check named export / default object property / attached static member.
                    resolved, hops = _resolve_cached(imp_file, callee_name)
                    if resolved is None:
                        target_static = _static_members_for(imp_file)
                        for key_cand in (
                            f"{_default_export_for(imp_file)}.{callee_name}",
                            f"exports.{callee_name}",
                            f"module.exports.{callee_name}",
                        ):
                            mapped = target_static.get(key_cand)
                            if mapped:
                                resolved, hops = _resolve_cached(imp_file, mapped)
                                if resolved is not None:
                                    break
                    if resolved is None:
                        resolved, hops = _exported_block(imp_file, callee_name), 0
                    if resolved is not None and resolved.id != site.caller_chunk_id:
                        callee_chunk = resolved
                        resolution = "barrel" if hops > 0 else "imported"
                        via = f"{obj_name}.{callee_name}"
                    else:
                        unresolved_calls += 1
                elif f"{resolved_obj}.{callee_name}" in local_static:
                    target_sym = local_static[f"{resolved_obj}.{callee_name}"]
                    found = _resolve_local_fn(target_sym, site.caller_chunk_id)
                    if found is not None:
                        callee_chunk = found
                        resolution = "local"
                        via = f"{obj_name}.{callee_name}"
                    else:
                        unresolved_calls += 1
                else:
                    unresolved_calls += 1
                    continue
            else:
                resolved_callee = _follow_local_alias(callee_name)
                if resolved_callee in amap:
                    imp_file, imp_sym = amap[resolved_callee]
                    resolved, hops = _resolve_cached(imp_file, imp_sym)
                    if resolved is not None and resolved.id != site.caller_chunk_id:
                        callee_chunk = resolved
                        resolution = "barrel" if hops > 0 else "imported"
                        via = callee_name
                    else:
                        unresolved_calls += 1
                else:
                    found = _resolve_local_fn(resolved_callee, site.caller_chunk_id)
                    if found is not None:
                        callee_chunk = found
                        resolution = "local"
                        via = callee_name
                    else:
                        unresolved_calls += 1

            if callee_chunk is None:
                continue
            edge_key = (site.caller_chunk_id, callee_chunk.id, max(1, site.line), via)
            if edge_key not in seen_calls:
                seen_calls.add(edge_key)
                chunk_calls.append((site.caller_chunk_id, callee_chunk.id, max(1, site.line), via, resolution))
                per_chunk_count[site.caller_chunk_id] += 1

    if incremental:
        index.replace_graph_edges_for_files(scope_files, file_links, symbol_docs, chunk_calls)
    else:
        index.replace_graph_edges(file_links, symbol_docs, chunk_calls)
    return GraphMaterializationReport(
        file_links=len(file_links),
        symbol_docs=len(symbol_docs),
        chunk_calls=len(chunk_calls),
        unresolved_calls=unresolved_calls,
        capped=capped,
        incremental=incremental,
        files_parsed=files_parsed,
    )
