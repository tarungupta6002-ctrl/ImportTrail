"""Deterministic, bounded SQLite v3 graph relationship materializer (Milestone 3.2b).

Extracts four verifiable relationship layers without any repository-specific rules:
1. Declaration-to-implementation (``.d.ts``/``.d.mts``/``.d.cts`` -> sibling runtime file & JSDoc).
2. Test-to-implementation (resolved non-type-only imports, skipping fixtures/mocks/helpers).
3. Barrel/re-export resolution (named, default, wildcard, and CommonJS with cycle/ambiguity guards).
4. Scope-aware function-level call graph (local calls, imported aliases, namespace & ``this`` calls).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re

from tree_sitter import Node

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
class GraphMaterializationReport:
    """Counts and diagnostics for one deterministic graph materialization pass."""

    file_links: int
    symbol_docs: int
    chunk_calls: int
    unresolved_calls: int
    capped: bool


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
    # Keep summary prose before @param/@returns/@example tags unless no summary exists.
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


def _extract_dts_symbol_docs(
    dts_path: str, source: bytes
) -> list[tuple[str, int, str]]:
    """Extract ``(symbol_name, doc_line, cleaned_jsdoc)`` from exported declarations."""
    tree = parse_source_tree(dts_path, source)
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
                    return results
    return results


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


def _build_reexport_map(
    imports_by_file: dict[str, tuple[ImportRecord, ...]],
    exports_by_file: dict[str, tuple[ExportRecord, ...]],
    symbols_by_file: dict[str, tuple[dict[str, object], ...]],
    module_texts: dict[str, str],
) -> tuple[
    dict[str, dict[str, tuple[str, str]]],
    dict[str, list[tuple[str, int]]],
    list[tuple[str, str, str, int, int]],
]:
    """Build exact re-export maps, wildcard lists, and ``reexport_of`` file links."""
    # file -> exported_name -> (target_file, target_symbol_name)
    named_reexports: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
    # file -> [(target_file, line), ...]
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
) -> tuple[Chunk | None, int]:
    """Follow named, default, wildcard, and CommonJS re-exports safely.

    Returns ``(chunk, hops)`` or ``(None, 0)`` on cycles or ambiguity.
    """
    direct = chunks_by_file_and_name.get((file_path, symbol_name), [])
    if len(direct) == 1:
        return direct[0], 0
    if len(direct) > 1:
        return None, 0

    visited: set[tuple[str, str]] = set()

    def _walk(cur_file: str, cur_sym: str, depth: int) -> set[str]:
        if depth > max_depth or (cur_file, cur_sym) in visited:
            return set()
        visited.add((cur_file, cur_sym))
        here = chunks_by_file_and_name.get((cur_file, cur_sym), [])
        if here:
            return {c.id for c in here}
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
    if node.type in ("rest_pattern", "shorthand_property_identifier_pattern"):
        if node.type == "shorthand_property_identifier_pattern" and node.text:
            out.add(node.text.decode("utf-8", errors="replace"))
            return
    for child in node.named_children:
        _collect_pattern_bindings(child, out)


def _extract_scope_aware_calls(
    chunk: Chunk,
    *,
    is_enclosing_method: bool = False,
) -> list[tuple[str | None, str, int]]:
    """Walk a chunk AST tracking nested lexical scopes and return ``(object_name, callee_name, line)``."""
    source = chunk.text.encode("utf-8", errors="replace")
    tree = parse_source_tree(chunk.path, source)
    calls: list[tuple[str | None, str, int]] = []
    base_line = chunk.start_line - 1

    # Scope stack stores locally declared/parameter names shadowing outer bindings.
    def _declared_in_params(fn_node: Node) -> set[str]:
        bound: set[str] = set()
        params = fn_node.child_by_field_name("parameters")
        if params is not None:
            _collect_pattern_bindings(params, bound)
        single = fn_node.child_by_field_name("parameter")
        if single is not None:
            _collect_pattern_bindings(single, bound)
        return bound

    def _visit(node: Node, scopes: list[set[str]], skip_own_name: bool = False) -> None:
        if len(calls) >= MAX_CALLS_PER_CHUNK * 2:
            return
        if node.type in ("function_declaration", "function_expression", "arrow_function", "method_definition", "generator_function", "generator_function_declaration"):
            new_scope = _declared_in_params(node)
            body = node.child_by_field_name("body")
            if body is not None:
                # Pre-collect block-level declarations inside this function scope.
                for child in body.named_children:
                    if child.type in ("lexical_declaration", "variable_declaration"):
                        for decl in child.named_children:
                            if decl.type == "variable_declarator":
                                name_n = decl.child_by_field_name("name")
                                if name_n is not None:
                                    _collect_pattern_bindings(name_n, new_scope)
                    elif child.type in ("function_declaration", "class_declaration"):
                        name_n = child.child_by_field_name("name")
                        if name_n is not None and name_n.text and not skip_own_name:
                            new_scope.add(name_n.text.decode("utf-8", errors="replace"))
                _visit(body, [*scopes, new_scope])
            return

        if node.type == "catch_clause":
            param = node.child_by_field_name("parameter")
            extra: set[str] = set()
            if param is not None:
                _collect_pattern_bindings(param, extra)
            body = node.child_by_field_name("body")
            if body is not None:
                _visit(body, [*scopes, extra])
            return

        if node.type == "statement_block":
            block_scope: set[str] = set()
            for child in node.named_children:
                if child.type == "lexical_declaration":
                    for decl in child.named_children:
                        if decl.type == "variable_declarator":
                            name_n = decl.child_by_field_name("name")
                            if name_n is not None:
                                _collect_pattern_bindings(name_n, block_scope)
            next_scopes = [*scopes, block_scope] if block_scope else scopes
            for child in node.named_children:
                _visit(child, next_scopes)
            return

        if node.type == "call_expression":
            fn = node.child_by_field_name("function")
            if fn is not None:
                line = base_line + node.start_point.row + 1
                shadowed = set().union(*scopes) if scopes else set()
                if fn.type == "identifier" and fn.text:
                    callee = fn.text.decode("utf-8", errors="replace")
                    if callee not in _NOISE_GLOBALS and callee not in shadowed and len(callee) >= 2:
                        calls.append((None, callee, line))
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
                        if obj.type == "this" and is_enclosing_method and len(prop_name) >= 2:
                            calls.append(("this", prop_name, line))
                        elif obj.type == "identifier" and obj.text:
                            obj_name = obj.text.decode("utf-8", errors="replace")
                            if (
                                obj_name not in _NOISE_GLOBALS
                                and obj_name not in shadowed
                                and len(prop_name) >= 2
                            ):
                                calls.append((obj_name, prop_name, line))
            args = node.child_by_field_name("arguments")
            if args is not None:
                _visit(args, scopes)
            # Also visit chained call receivers (e.g. a().b()).
            if fn is not None and fn.type == "member_expression":
                obj = fn.child_by_field_name("object")
                if obj is not None and obj.type == "call_expression":
                    _visit(obj, scopes)
            return

        for child in node.named_children:
            _visit(child, scopes)

    # Top-level chunk scope excludes the chunk's own declared function name so inner body runs cleanly.
    root_children = tree.root_node.named_children
    if len(root_children) == 1 and root_children[0].type in ("function_declaration", "method_definition", "generator_function_declaration"):
        _visit(root_children[0], [], skip_own_name=True)
    elif len(root_children) == 1 and root_children[0].type == "export_statement":
        _visit(root_children[0], [], skip_own_name=True)
    else:
        _visit(tree.root_node, [])
    return calls


def materialize_graph_index(index: SQLiteIndex, root: Path) -> GraphMaterializationReport:
    """Deterministically rebuild all schema v3 graph tables from persisted index rows.

    Reads ``files``, ``chunks``, ``imports``, ``imported_symbols``, and ``exports``
    inside the caller's active transaction so incremental updates match a clean
    rebuild identically — including when only a target file changes or is deleted.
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
    class_methods: dict[tuple[str, int], list[Chunk]] = defaultdict(list)

    for ch in chunks:
        chunk_by_id[ch.id] = ch
        chunks_by_file[ch.path].append(ch)
        if ch.name:
            chunks_by_file_and_name[(ch.path, ch.name)].append(ch)
        if ch.kind == "module" and ch.path not in module_texts:
            module_texts[ch.path] = ch.text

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
        )
        resolve_cache[key] = val
        return val

    # Map each method chunk to its enclosing class (by line span containment).
    method_owner_class: dict[str, tuple[str, int]] = {}
    for fp, fchunks in chunks_by_file.items():
        classes = [c for c in fchunks if c.kind == "class"]
        for m in fchunks:
            if m.kind != "method":
                continue
            owners = [c for c in classes if c.start_line <= m.start_line and m.end_line <= c.end_line]
            if len(owners) == 1:
                owner_key = (fp, owners[0].start_line)
                method_owner_class[m.id] = owner_key
                class_methods[owner_key].append(m)

    # 3. Barrel and re-export resolution.
    named_reexports, wildcard_reexports, reexport_links = _build_reexport_map(
        imports_by_file, exports_by_file, symbols_by_file, module_texts
    )

    file_links: list[tuple[str, str, str, int, int]] = list(reexport_links)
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
        if file_link_counts[f.path] < MAX_FILE_LINKS_PER_FILE:
            file_links.append((f.path, runtime_path, "dts_doc_of", 1, 1))
            file_link_counts[f.path] += 1
        runtime_exported = {
            name for exp in exports_by_file.get(runtime_path, ()) for name in exp.names if name
        }
        runtime_named = {ch.name for ch in chunks_by_file.get(runtime_path, ()) if ch.name}
        valid_runtime_symbols = runtime_exported | runtime_named
        if not valid_runtime_symbols:
            continue
        dts_abs = root / Path(f.path)
        if dts_abs.is_file():
            dts_bytes = dts_abs.read_bytes()
        else:
            # Fallback to stored module chunk text if file unavailable on disk.
            dts_bytes = module_texts.get(f.path, "").encode("utf-8", errors="replace")
        if not dts_bytes:
            continue
        for sym_name, doc_line, doc_text in _extract_dts_symbol_docs(f.path, dts_bytes):
            if sym_name in valid_runtime_symbols:
                symbol_docs.append((runtime_path, sym_name, f.path, doc_line, doc_text))

    # 2. Test-to-implementation linking (skip fixtures/mocks/helpers).
    for f in files:
        if not _is_test_file(f.path):
            continue
        if re.search(r"(?:^|/)(?:fixtures?|__mocks__|mocks?)/|\.(?:mock|fixture)\.[cm]?[jt]sx?$", f.path, re.IGNORECASE):
            continue
        linked_targets: set[str] = set()
        syms = symbols_by_file.get(f.path, ())
        # Resolve imported symbols through barrels when unambiguous.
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
        # Also cover bare side-effect/require imports in tests.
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

    # Build per-file local-alias lookup tables from imported_symbols.
    file_alias_map: dict[str, dict[str, tuple[str, str]]] = {}
    file_ns_map: dict[str, dict[str, str]] = {}
    for fp, syms in symbols_by_file.items():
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

    for ch in chunks:
        if ch.kind not in ("function", "method") or _is_dts_file(ch.path):
            continue
        if len(chunk_calls) >= MAX_TOTAL_CHUNK_CALLS:
            capped = True
            break
        amap = file_alias_map.get(ch.path, {})
        nmap = file_ns_map.get(ch.path, {})
        owner_key = method_owner_class.get(ch.id)
        per_chunk_count = 0

        for obj_name, callee_name, line in _extract_scope_aware_calls(
            ch, is_enclosing_method=(ch.kind == "method" and owner_key is not None)
        ):
            if per_chunk_count >= MAX_CALLS_PER_CHUNK:
                capped = True
                break
            if len(chunk_calls) >= MAX_TOTAL_CHUNK_CALLS:
                capped = True
                break
            callee_chunk: Chunk | None = None
            resolution = ""
            via = ""

            if obj_name == "this" and owner_key is not None:
                matches = [m for m in class_methods.get(owner_key, ()) if m.name == callee_name and m.id != ch.id]
                if len(matches) == 1:
                    callee_chunk, resolution, via = matches[0], "local", callee_name
            elif obj_name is not None:
                ns_target = nmap.get(obj_name)
                if ns_target is not None:
                    resolved, hops = _resolve_cached(ns_target, callee_name)
                    if resolved is not None and resolved.id != ch.id:
                        callee_chunk = resolved
                        resolution = "barrel" if hops > 0 else "imported"
                        via = f"{obj_name}.{callee_name}"
                else:
                    unresolved_calls += 1
                    continue
            else:
                # 1) Prefer imported alias binding over same-file guess.
                if callee_name in amap:
                    imp_file, imp_sym = amap[callee_name]
                    resolved, hops = _resolve_cached(imp_file, imp_sym)
                    if resolved is not None and resolved.id != ch.id:
                        callee_chunk = resolved
                        resolution = "barrel" if hops > 0 else "imported"
                        via = callee_name
                    else:
                        unresolved_calls += 1
                else:
                    # 2) Same-file unique function/method match.
                    local_matches = [
                        c for c in chunks_by_file_and_name.get((ch.path, callee_name), ())
                        if c.id != ch.id and c.kind in ("function", "method")
                    ]
                    if len(local_matches) == 1:
                        callee_chunk = local_matches[0]
                        resolution = "local"
                        via = callee_name
                    else:
                        unresolved_calls += 1

            if callee_chunk is None:
                continue
            edge_key = (ch.id, callee_chunk.id, max(1, line), via)
            if edge_key not in seen_calls:
                seen_calls.add(edge_key)
                chunk_calls.append((ch.id, callee_chunk.id, max(1, line), via, resolution))
                per_chunk_count += 1

    index.replace_graph_edges(file_links, symbol_docs, chunk_calls)
    return GraphMaterializationReport(
        file_links=len(file_links),
        symbol_docs=len(symbol_docs),
        chunk_calls=len(chunk_calls),
        unresolved_calls=unresolved_calls,
        capped=capped,
    )
