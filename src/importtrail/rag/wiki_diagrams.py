"""Source-grounded, repository-agnostic diagram IR generation & validation (Phase DW-3/DW-4).

Implements all 8 planned diagram types with automatic evidence-based selection:
1. ``dependency``   - module imports, routes & verified calls (static_verified / partial_verified)
2. ``architecture`` - layered responsibilities with top module names (static_verified)
3. ``er``           - Prisma / SQL / GraphQL / Drizzle / Knex entities with exact
                      pk / fk / relation / enum / scalar classification (static_verified)
4. ``flowchart``    - entry-point execution flow with human-readable action labels,
                      success/failure branches (partial_verified)
5. ``sequence``     - single entry-point reachable call chain via directed BFS
                      (NEVER combines unrelated calls/files!) (partial_verified)
6. ``decision``     - guard/validation/branch conditions & outcomes (partial_verified)
7. ``dataflow``     - input -> transform -> store/output pipeline (partial_verified)
8. ``state``        - explicit finite state/status literals & transitions (partial_verified)

Strict grounding & anti-fabrication invariants:
- Zero repository-, domain-, or filename-specific rules.
- Honest grounding levels: ``static_verified`` (static refs/schemas), ``partial_verified``
  (verified edges + heuristic ordering/branches), ``inferred_flow`` (AI-structured/conceptual).
  Never stamps an entire diagram as fully runtime/AST-verified when only individual links are.
- Every edge carries ``verified: bool``, ``relation``, ``outcome``, and exact ``citation_id``.
- Skips trivial diagrams (e.g., 1-edge dependency or ``Enter -> Return void``).
- Feature pages show filtered, feature-relevant ER entities; full ER sits once on Data Layer.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any, Literal

from importtrail.ml.models import Chunk
from importtrail.rag.qa import _clean_for_llm
from importtrail.rag.storage import SQLiteIndex
from importtrail.rag.wiki_discover import CrossLayerEdge, DiscoveryReport, FeatureNode
from importtrail.rag.wiki_sections import SectionPlan, extract_symbol_edges

GroundingKind = Literal["static_verified", "partial_verified", "inferred_flow"]
RelationKind = Literal[
    "import",
    "call",
    "reference",
    "http_route",
    "schema_ref",
    "fk",
    "branch",
    "transition",
    "data_read",
    "data_write",
    "inferred_step",
]
OutcomeKind = Literal["normal", "success", "failure", "branch"]
FieldKind = Literal["pk", "fk", "relation", "enum", "scalar"]
NodeKind = Literal[
    "actor",
    "fn",
    "service",
    "store",
    "decision",
    "error",
    "entity",
    "state",
    "layer",
    "route",
    "module",
]

_VALID_DIAGRAM_TYPES = frozenset(
    {"dependency", "architecture", "er", "flowchart", "sequence", "decision", "dataflow", "state"}
)
_VALID_GROUNDING = frozenset({"static_verified", "partial_verified", "inferred_flow", "ast_verified"})
_VALID_RELATIONS = frozenset(
    {
        "import", "call", "reference", "http_route", "schema_ref", "fk",
        "branch", "transition", "data_read", "data_write", "inferred_step",
    }
)
_VALID_OUTCOMES = frozenset({"normal", "success", "failure", "branch"})
_LAYER_ORDER: dict[str, int] = {"ui": 0, "cli": 0, "http": 1, "logic": 2, "data": 3, "infra": 4}
_LAYER_TITLES: dict[str, str] = {
    "ui": "User Interface",
    "cli": "CLI Entry",
    "http": "HTTP / API Layer",
    "logic": "Core Logic",
    "data": "Data & Schema",
    "infra": "Infrastructure",
}
_LAYER_RESPONSIBILITIES: dict[str, str] = {
    "ui": "Renders interactive views & dispatches user actions",
    "cli": "Parses commands, flags & runs CLI workflows",
    "http": "Handles HTTP requests, guards & response status",
    "logic": "Implements core rules, transforms & orchestration",
    "data": "Declares schemas, queries & persistent state",
    "infra": "Provides config, middleware & shared adapters",
}
_MAX_DIAGRAM_NODES = 14
_MAX_DIAGRAM_EDGES = 24
_MAX_FLOW_STEPS = 10
_MAX_SOURCE_CHARS = 120_000

# --- Generic JS/TS/Python patterns -------------------------------------------------------------

_IF_RE = re.compile(r"^\s*(?:else\s+)?if\s*\(([^)]{2,120})\)\s*(.*)$")
_PY_IF_RE = re.compile(r"^\s*(?:elif|if)\s+([^:]{2,120}):\s*(.*)$")
_CATCH_RE = re.compile(r"^\s*(?:\}\s*)?catch\s*(?:\(([^)]*)\))?\s*\{|^\s*except\b([^:]*):")
_THROW_RE = re.compile(
    r"\b(?:throw\s+new\s+(\w+)|raise\s+(\w+)|status\(\s*([45]\d\d)|NextResponse\.json\([^)]*status:\s*([45]\d\d))"
)
_RETURN_RE = re.compile(r"^\s*return\b\s*(.{0,80})")
_CALL_EXPR_RE = re.compile(r"(?<![.\w$])([A-Za-z_][A-Za-z0-9_]{1,40})\s*\(")
_NON_CALL_KEYWORDS = frozenset(
    {
        "if", "for", "while", "switch", "catch", "function", "return", "typeof", "sizeof",
        "await", "async", "new", "import", "export", "from", "class", "super", "try",
        "elif", "except", "with", "assert", "print", "require", "console", "JSON", "Object",
        "Array", "String", "Number", "Boolean", "Promise", "Map", "Set", "Error", "Date",
        "Math", "RegExp", "parseInt", "parseFloat", "len", "str", "int", "dict", "list",
        "set", "tuple", "range", "isinstance", "getattr", "hasattr", "enumerate", "zip",
    }
)
_READ_RE = re.compile(
    r"\b(?:findMany|findUnique|findFirst|findById|SELECT\s+.+\s+FROM|readFile|read_text|"
    r"localStorage\.getItem|cookies\(\)|req\.body|req\.params|req\.query|searchParams\.get|"
    r"fetch\(|useState\(|useReducer\(|createStore\()",
    re.I,
)
_WRITE_RE = re.compile(
    r"\b(?:INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|createMany|upsert|\.create\(|\.update\(|"
    r"\.delete\(|save\w*\(|persist\w*\(|setState\(|dispatch\(|emit\(|writeFile|write_text|"
    r"localStorage\.setItem|\.set\()",
    re.I,
)
_TRANSFORM_RE = re.compile(
    r"\b(?:map|filter|reduce|sort|parse|format|normalize|transform|serialize|deserialize|"
    r"validate|sanitize|encode|decode|hash|encrypt|decrypt|compile|merge|compute|calculate)\w*\s*\(",
    re.I,
)
_RETRY_OR_LOOP_RE = re.compile(r"\b(?:while|for|retry|recurse|recursive)\b", re.I)

_ACTION_VERBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(?:validate|verify|check|assert|ensure|guard)", re.I), "Validate"),
    (re.compile(r"^(?:find|get|fetch|load|read|list|query|lookup|select)", re.I), "Load / query"),
    (re.compile(r"^(?:create|insert|add|register|build|generate|make|init)", re.I), "Create"),
    (re.compile(r"^(?:update|patch|modify|edit|set|save|persist|upsert|store|write)", re.I), "Update / save"),
    (re.compile(r"^(?:delete|remove|purge|clear|destroy|drop|revoke)", re.I), "Delete / clear"),
    (re.compile(r"^(?:parse|decode|deserialize|extract|read)", re.I), "Parse"),
    (re.compile(r"^(?:format|encode|serialize|render|convert|transform|normalize)", re.I), "Transform"),
    (re.compile(r"^(?:send|emit|publish|notify|dispatch|post|trigger)", re.I), "Dispatch / send"),
    (re.compile(r"^(?:compute|calc|calculate|hash|encrypt|decrypt|sign|merge)", re.I), "Compute"),
)

# Finite state/status extractors.
_TS_UNION_STATE_RE = re.compile(
    r"\b(?:type|export\s+type)\s+(\w*(?:State|Status|Stage|Phase|Mode|Step))\s*=\s*(['\"][a-zA-Z0-9_-]+['\"](?:\s*\|\s*['\"][a-zA-Z0-9_-]+['\"]){1,10})",
)
_TS_ENUM_STATE_RE = re.compile(
    r"\b(?:export\s+)?enum\s+(\w*(?:State|Status|Stage|Phase|Mode|Step))\s*\{([^}]{4,600})\}",
)
_STATE_ASSIGN_RE = re.compile(
    r"\b(?:state|status|phase|stage|setState|setStatus|setPhase|setStage|transitionTo)\s*(?:=|\()\s*['\"]([a-zA-Z0-9_-]{2,28})['\"]",
)
_STATE_CASE_RE = re.compile(r"\bcase\s+['\"]([a-zA-Z0-9_-]{2,28})['\"]\s*:")

# --- Schema ER extractors: Prisma, SQL, GraphQL, Drizzle, Knex ---------------------------------

_PRISMA_ENUM_RE = re.compile(r"^\s*enum\s+(\w+)\s*\{([\s\S]*?)^\s*\}", re.M)
_PRISMA_MODEL_RE = re.compile(r"^\s*model\s+(\w+)\s*\{([\s\S]*?)^\s*\}", re.M)
_PRISMA_FIELD_RE = re.compile(r"^\s*(\w+)\s+(\w+)(\[\]|\?)?\s*(.*)$")
_PRISMA_REL_FIELDS_RE = re.compile(r"fields\s*:\s*\[([^\]]+)\]")
_PRISMA_REL_REFS_RE = re.compile(r"references\s*:\s*\[([^\]]+)\]")
_PRISMA_SCALARS = frozenset(
    {"String", "Int", "Float", "Boolean", "DateTime", "Json", "Bytes", "BigInt", "Decimal"}
)

_SQL_ENUM_RE = re.compile(r"CREATE\s+TYPE\s+[\"`\[]?(\w+)[\"`\]]?\s+AS\s+ENUM\b", re.I)
_SQL_TABLE_RE = re.compile(
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[\"`\[]?(\w+)[\"`\]]?\s*\(([\s\S]*?)\);",
    re.I,
)
_SQL_FK_RE = re.compile(
    r"FOREIGN\s+KEY\s*\([\"`\[]?(\w+)[\"`\]]?\)\s*REFERENCES\s+[\"`\[]?(\w+)[\"`\]]?\s*\([\"`\[]?(\w+)[\"`\]]?\)",
    re.I,
)
_SQL_INLINE_FK_RE = re.compile(
    r"^\s*[\"`\[]?(\w+)[\"`\]]?\s+(\w+)[^,]*\bREFERENCES\s+[\"`\[]?(\w+)[\"`\]]?",
    re.I,
)

_GQL_ENUM_RE = re.compile(r"^\s*enum\s+(\w+)\s*\{", re.M)
_GQL_TYPE_RE = re.compile(r"^\s*type\s+(\w+)\s*(?:implements\s+[\w\s,&]+)?\{([\s\S]*?)^\s*\}", re.M)

_DRIZZLE_VAR_TABLE_RE = re.compile(
    r"\b(?:export\s+)?const\s+(\w+)\s*=\s*(?:pgTable|sqliteTable|mysqlTable)\s*\(\s*['\"`]([\w-]+)['\"`]\s*,\s*\{",
)
_DRIZZLE_ENUM_RE = re.compile(
    r"\b(?:export\s+)?const\s+(\w+)\s*=\s*pgEnum\s*\(\s*['\"`]([\w-]+)['\"`]",
)
_DRIZZLE_COL_RE = re.compile(r"^\s*(\w+)\s*:\s*(\w+)\s*\(([^)]*)\)(.*)$")
_DRIZZLE_REF_RE = re.compile(r"\.references\s*\(\s*\(\)\s*=>\s*(\w+)\.(\w+)")

_KNEX_CREATE_RE = re.compile(
    r"\.createTable\s*\(\s*['\"`]([\w-]+)['\"`]\s*,\s*(?:async\s+)?(?:\([^)]*\)|\w+)\s*=>\s*\{",
)
_KNEX_COL_RE = re.compile(r"\.\s*(increments|bigIncrements|uuid|string|text|integer|bigInteger|float|decimal|boolean|date|datetime|timestamp|json|jsonb|enu|enum)\s*\(\s*['\"`]([\w-]+)['\"`]")
_MONGOOSE_MODEL_DEF_RE = re.compile(
    r"\bmongoose\.model\s*\(\s*['\"`]([A-Za-z_]\w*)['\"`]\s*,\s*([A-Za-z_]\w*)"
)
_MONGOOSE_SCHEMA_DEF_RE = re.compile(
    r"(?:const|let|var)\s+([A-Za-z_]\w*)\s*=\s*(?:new\s+)?(?:mongoose\.)?Schema\s*(?:<[^>]*>)?\s*\(\s*\{"
)
_MONGOOSE_FIELD_RE = re.compile(r"(?m)^\s*([A-Za-z_]\w*)\s*:\s*(\[?\{|\[|[A-Za-z_][\w.]*)")
_MONGOOSE_REF_RE = re.compile(r"\bref\s*:\s*['\"`]([A-Za-z_]\w*)['\"`]")
_MONGOOSE_ENUM_RE = re.compile(r"\benum\s*:\s*(?:\[|Object\.values\(|[A-Za-z_]\w*)")
_KNEX_FK_CHAIN_RE = re.compile(
    r"(?:foreign\s*\(\s*['\"`]([\w-]+)['\"`]\s*\)|(?:integer|uuid|string|bigInteger)\s*\(\s*['\"`]([\w-]+)['\"`]\s*\)[^;\n]*)"
    r"[^;\n]*?\.references\s*\(\s*['\"`]([\w.-]+)['\"`]\s*\)(?:\s*\.inTable\s*\(\s*['\"`]([\w-]+)['\"`]\s*\))?",
)


def _diag_id(feature_id: str, dtype: str, suffix: str = "") -> str:
    seed = f"{feature_id}:{dtype}:{suffix}"
    return f"diag-{dtype}-{sha256(seed.encode('utf-8')).hexdigest()[:8]}"


def _short_label(path: str, *, include_parent: bool = True) -> str:
    p = PurePosixPath(path.replace("\\", "/"))
    if include_parent and len(p.parts) >= 2:
        return f"{p.parts[-2]}/{p.name}"
    return p.name


def _clip(text: str, limit: int = 52) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


def _human_action(symbol: str) -> str:
    """Turn a raw identifier into a readable action + identifier pair."""
    clean = symbol.strip().rstrip("()")
    for pattern, verb in _ACTION_VERBS:
        if pattern.search(clean):
            return f"{verb} ({clean}())"
    return f"Call {clean}()"


def _extract_balanced_block(text: str, open_idx: int) -> str:
    """Extract content inside balanced ``{ ... }`` starting at ``open_idx``."""
    depth = 0
    for i in range(open_idx, min(len(text), open_idx + 20_000)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i]
    return ""


def _make_citation(
    ev_list: list[dict[str, Any]],
    ev_map: dict[tuple[str, int, int, str], str],
    *,
    path: str,
    start_line: int,
    end_line: int,
    symbol: str | None,
    code: str,
) -> str:
    clean_path = _clean_for_llm(path.replace("\\", "/"))
    s_line = max(1, int(start_line))
    e_line = max(s_line, int(end_line))
    clean_sym = _clean_for_llm(symbol) if symbol else ""
    key = (clean_path, s_line, e_line, clean_sym)
    if key in ev_map:
        return ev_map[key]
    cid = f"E{len(ev_list) + 1}"
    ev_map[key] = cid
    ev_list.append(
        {
            "id": cid,
            "path": clean_path,
            "symbol_name": clean_sym or None,
            "start_line": s_line,
            "end_line": e_line,
            "excerpt_ranges": [[s_line, e_line]],
            "code": _clean_for_llm(code, multiline=True)[:2000],
        }
    )
    return cid


def _read_source_lines(root: Path, rel_path: str) -> list[str]:
    try:
        target = (root / rel_path).resolve()
        if target.is_relative_to(root.resolve()) and target.is_file():
            return target.read_text(encoding="utf-8", errors="replace")[:_MAX_SOURCE_CHARS].splitlines()
    except OSError:
        pass
    return []


def _slice_code(lines: list[str], start_line: int, end_line: int) -> str:
    if not lines:
        return ""
    s = max(1, start_line)
    e = min(len(lines), max(s, end_line))
    return "\n".join(lines[s - 1 : e])


# --- 1. Dependency diagram (static_verified / partial_verified) --------------------------------


def build_dependency_diagram(
    report: DiscoveryReport,
    node: FeatureNode,
    root: Path,
    *,
    section_id: str = "",
) -> dict[str, Any] | None:
    """Build a static module dependency diagram (skip trivial 1-edge graphs)."""
    member_set = set(node.files)
    include_set = member_set | set(node.shared_files)
    edges_in = [
        e for e in report.cross_layer_edges if e.source in include_set and e.target in include_set
    ]
    kind_rank = {"call": 0, "http_route": 1, "schema_ref": 2, "reexport": 3, "middleware": 4, "import": 5}
    best_by_pair: dict[tuple[str, str], CrossLayerEdge] = {}
    for e in sorted(edges_in, key=lambda x: (kind_rank.get(x.kind, 9), x.source, x.target)):
        best_by_pair.setdefault((e.source, e.target), e)
    chosen = list(best_by_pair.values())[:_MAX_DIAGRAM_EDGES]
    # Skip trivial 1-edge dependency diagrams; prose is clearer.
    if len(chosen) < 2:
        return None

    degree: dict[str, int] = defaultdict(int)
    for e in chosen:
        degree[e.source] += 1
        degree[e.target] += 1
    ranked_files = sorted(degree, key=lambda p: (p not in member_set, -degree[p], p))[:_MAX_DIAGRAM_NODES]
    kept = set(ranked_files)
    chosen = [e for e in chosen if e.source in kept and e.target in kept]
    if len(chosen) < 2:
        return None

    ev_list: list[dict[str, Any]] = []
    ev_map: dict[tuple[str, int, int, str], str] = {}
    nodes: list[dict[str, Any]] = []
    node_id_by_path: dict[str, str] = {}
    for idx, path in enumerate(ranked_files, start=1):
        nid = f"m{idx}"
        node_id_by_path[path] = nid
        lines = _read_source_lines(root, path)
        cid = _make_citation(
            ev_list, ev_map, path=path, start_line=1, end_line=min(max(len(lines), 1), 12), symbol=None, code=_slice_code(lines, 1, 12)
        )
        layer = report.file_layers.get(path, "logic")
        nkind: NodeKind = "route" if layer == "http" else ("store" if layer == "data" else "module")
        nodes.append(
            {
                "id": nid,
                "label": _short_label(path),
                "kind": nkind,
                "path": path,
                "line": 1,
                "layer": layer,
                "own": path in member_set,
                "citation_id": cid,
            }
        )

    edges: list[dict[str, Any]] = []
    for idx, e in enumerate(chosen, start=1):
        src_lines = _read_source_lines(root, e.source)
        ln = e.line or 1
        snippet = _slice_code(src_lines, max(1, ln - 1), min(max(len(src_lines), 1), ln + 1))
        cid = _make_citation(
            ev_list, ev_map, path=e.source, start_line=max(1, ln - 1), end_line=min(max(len(src_lines), 1), ln + 1),
            symbol=e.detail if e.kind == "call" and e.detail else None, code=snippet or f"{e.source} -> {e.target}",
        )
        label = (
            _human_action(e.detail) if e.kind == "call" and e.detail
            else (e.detail if e.kind == "http_route" and e.detail else e.kind.replace("_", " "))
        )
        edges.append(
            {
                "id": f"e{idx}",
                "from": node_id_by_path[e.source],
                "to": node_id_by_path[e.target],
                "label": _clip(label, 38),
                "relation": e.kind if e.kind in _VALID_RELATIONS else "import",
                "outcome": "normal",
                "verified": e.kind in ("import", "call", "http_route", "schema_ref"),
                "line": ln,
                "citation_id": cid,
            }
        )

    return {
        "id": _diag_id(node.id, "dependency", section_id),
        "type": "dependency",
        "title": f"{node.title} — Module Dependencies",
        "purpose": f"Shows how {node.title} modules connect via static imports, routes, schemas, and calls.",
        "explanation": "Solid lines mark verified calls or HTTP routes; dashed lines mark static imports or schema references.",
        "section_id": section_id,
        "grounding_kind": "static_verified",
        "source_mode": "deterministic",
        "nodes": nodes,
        "edges": edges,
        "citations": ev_list,
        "summary_note": "Derived directly from static imports, route matches, schema references, and indexed call edges.",
    }


# --- 2. Architecture diagram (meaningful components + responsibilities!) -----------------------


def build_architecture_diagram(
    report: DiscoveryReport,
    node: FeatureNode | None,
    root: Path,
    *,
    section_id: str = "",
) -> dict[str, Any] | None:
    """Build a meaningful layered architecture diagram naming responsibilities & key modules."""
    if node is not None:
        scope = set(node.files) | set(node.shared_files)
        edges_in = [e for e in report.cross_layer_edges if e.source in scope and e.target in scope]
        title = f"{node.title} — Component Architecture"
        purpose = f"Maps architectural responsibilities across {node.title}'s active layers."
        seed = node.id
    else:
        edges_in = list(report.cross_layer_edges)
        title = "Repository Component Architecture"
        purpose = "High-level map of repository layers, key modules, and cross-layer interactions."
        seed = "repo"

    active_layers = sorted(
        {e.source_layer for e in edges_in} | {e.target_layer for e in edges_in},
        key=lambda l: (_LAYER_ORDER.get(l, 9), l),
    )
    if len(active_layers) < 2:
        return None

    by_layer_pair: dict[tuple[str, str], list[CrossLayerEdge]] = defaultdict(list)
    files_per_layer: dict[str, list[str]] = defaultdict(list)
    seen_layer_file: dict[str, set[str]] = defaultdict(set)
    for e in edges_in:
        if e.source not in seen_layer_file[e.source_layer]:
            seen_layer_file[e.source_layer].add(e.source)
            files_per_layer[e.source_layer].append(e.source)
        if e.target not in seen_layer_file[e.target_layer]:
            seen_layer_file[e.target_layer].add(e.target)
            files_per_layer[e.target_layer].append(e.target)
        if e.source_layer != e.target_layer:
            by_layer_pair[(e.source_layer, e.target_layer)].append(e)
    if not by_layer_pair:
        return None

    ev_list: list[dict[str, Any]] = []
    ev_map: dict[tuple[str, int, int, str], str] = {}
    nodes: list[dict[str, Any]] = []
    layer_nid: dict[str, str] = {}
    for layer in active_layers:
        layer_files = sorted(files_per_layer[layer])
        rep = layer_files[0]
        lines = _read_source_lines(root, rep)
        cid = _make_citation(
            ev_list, ev_map, path=rep, start_line=1, end_line=min(max(len(lines), 1), 6), symbol=None, code=_slice_code(lines, 1, 6)
        )
        nid = f"layer-{layer}"
        layer_nid[layer] = nid
        sample_names = ", ".join(_short_label(p) for p in layer_files[:2])
        nodes.append(
            {
                "id": nid,
                "label": f"{_LAYER_TITLES.get(layer, layer.title())} ({len(layer_files)} files)",
                "subtitle": _LAYER_RESPONSIBILITIES.get(layer, ""),
                "modules": [_short_label(p) for p in layer_files[:3]],
                "kind": "layer",
                "layer": layer,
                "path": rep,
                "line": 1,
                "citation_id": cid,
                "tooltip": f"{_LAYER_RESPONSIBILITIES.get(layer, '')} — e.g. {sample_names}",
            }
        )

    edges: list[dict[str, Any]] = []
    for idx, ((sl, tl), group) in enumerate(sorted(by_layer_pair.items()), start=1):
        sample = group[0]
        src_lines = _read_source_lines(root, sample.source)
        ln = sample.line or 1
        cid = _make_citation(
            ev_list, ev_map, path=sample.source, start_line=max(1, ln - 1), end_line=min(max(len(src_lines), 1), ln + 1),
            symbol=sample.detail if sample.kind == "call" and sample.detail else None,
            code=_slice_code(src_lines, max(1, ln - 1), min(max(len(src_lines), 1), ln + 1)),
        )
        kinds = sorted({g.kind for g in group})
        dominant = "http_route" if "http_route" in kinds else ("call" if "call" in kinds else ("schema_ref" if "schema_ref" in kinds else "import"))
        noun = {"http_route": "route link", "call": "call", "schema_ref": "schema ref", "import": "import"}[dominant]
        edges.append(
            {
                "id": f"ae{idx}",
                "from": layer_nid[sl],
                "to": layer_nid[tl],
                "label": f"{len(group)} {noun}" + ("s" if len(group) > 1 else ""),
                "relation": dominant,
                "outcome": "normal",
                "verified": True,
                "line": ln,
                "citation_id": cid,
            }
        )

    return {
        "id": _diag_id(seed, "architecture", section_id),
        "type": "architecture",
        "title": title,
        "purpose": purpose,
        "explanation": "Each box groups files by architectural role with representative modules; edges count verified cross-layer links.",
        "section_id": section_id,
        "grounding_kind": "static_verified",
        "source_mode": "deterministic",
        "nodes": nodes,
        "edges": edges,
        "citations": ev_list,
        "summary_note": "Aggregated from verified file layers, imports, calls, HTTP routes, and schema references.",
    }


# --- 3. ER diagram (Prisma / SQL / GraphQL / Drizzle / Knex — TRUE field classification!) ------


def parse_schema_entities_and_fks(
    schema_paths: Iterable[str],
    root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse models/tables/types with EXACT field classification: pk | fk | relation | enum | scalar."""
    entities: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []
    known_enums: set[str] = set()
    known_entities: set[str] = set()
    var_to_table: dict[str, str] = {}
    pending_rels: list[tuple[str, str, str, str, int, str]] = []

    # Pass 1: discover ALL enum & entity names first so field classification is exact!
    cached_texts: dict[str, str] = {}
    for rel_path in sorted(schema_paths):
        lines = _read_source_lines(root, rel_path)
        text = "\n".join(lines)
        cached_texts[rel_path] = text
        suffix = PurePosixPath(rel_path.lower()).suffix
        if suffix == ".prisma":
            known_enums.update(m.group(1) for m in _PRISMA_ENUM_RE.finditer(text))
            known_entities.update(m.group(1) for m in _PRISMA_MODEL_RE.finditer(text))
        elif suffix == ".sql":
            known_enums.update(m.group(1) for m in _SQL_ENUM_RE.finditer(text))
            known_entities.update(m.group(1) for m in _SQL_TABLE_RE.finditer(text))
        elif suffix in (".graphql", ".gql"):
            known_enums.update(m.group(1) for m in _GQL_ENUM_RE.finditer(text))
            known_entities.update(m.group(1) for m in _GQL_TYPE_RE.finditer(text) if m.group(1) not in ("Query", "Mutation", "Subscription"))
        elif suffix in (".ts", ".js", ".mts", ".cts", ".mjs", ".cjs"):
            known_enums.update(m.group(1) for m in _DRIZZLE_ENUM_RE.finditer(text))
            for m in _DRIZZLE_VAR_TABLE_RE.finditer(text):
                var_to_table[m.group(1)] = m.group(2)
                known_entities.add(m.group(2))
            for m in _KNEX_CREATE_RE.finditer(text):
                known_entities.add(m.group(1))

    # Pass 2: parse fields & explicit foreign keys / relations.
    for rel_path, text in sorted(cached_texts.items()):
        suffix = PurePosixPath(rel_path.lower()).suffix

        if suffix == ".prisma":
            for m in _PRISMA_MODEL_RE.finditer(text):
                name, body = m.group(1), m.group(2)
                start_line = text[: m.start()].count("\n") + 1
                # Identify TRUE scalar foreign key columns & composite @@id([...]) primary keys.
                fk_columns: set[str] = set()
                pk_columns: set[str] = set()
                for raw_line in body.splitlines():
                    rf = _PRISMA_REL_FIELDS_RE.search(raw_line)
                    if rf:
                        fk_columns.update(col.strip() for col in rf.group(1).split(",") if col.strip())
                    cid_m = re.search(r"@@id\s*\(\s*\[([^\]]+)\]", raw_line)
                    if cid_m:
                        pk_columns.update(col.strip() for col in cid_m.group(1).split(",") if col.strip())

                attrs: list[dict[str, Any]] = []
                for offset, raw_line in enumerate(body.splitlines(), start=1):
                    stripped = raw_line.strip()
                    if not stripped or stripped.startswith("//") or stripped.startswith("@@"):
                        continue
                    fm = _PRISMA_FIELD_RE.match(raw_line)
                    if not fm:
                        continue
                    fname, ftype, mod, rest = fm.groups()
                    is_pk = "@id" in rest or fname in pk_columns
                    is_enum = ftype in known_enums
                    is_relation = (not is_enum) and (ftype in known_entities or "@relation" in rest)
                    is_fk = fname in fk_columns
                    if is_pk:
                        fkind: FieldKind = "pk"
                    elif is_fk:
                        fkind = "fk"
                    elif is_relation:
                        fkind = "relation"
                    elif is_enum:
                        fkind = "enum"
                    else:
                        fkind = "scalar"
                    attrs.append({"name": fname, "type": f"{ftype}{mod or ''}", "field_kind": fkind, "pk": is_pk, "fk": is_fk})

                    # Only emit relationship edges from explicit @relation (avoid duplicate back-refs!).
                    if is_relation and ftype in known_entities and ftype != name:
                        rf = _PRISMA_REL_FIELDS_RE.search(rest)
                        rr = _PRISMA_REL_REFS_RE.search(rest)
                        if rf and rr:
                            lbl = f"{rf.group(1).strip()} → {rr.group(1).strip()} (N:1)"
                            pending_rels.append((name, ftype, lbl, rel_path, start_line + offset, stripped))
                        elif mod == "[]":
                            pending_rels.append((name, ftype, f"{fname} (1:N)", rel_path, start_line + offset, stripped))
                entities.append({"name": name, "path": rel_path, "line": start_line, "attributes": attrs[:12], "code": m.group(0)[:1200]})

        elif suffix == ".sql":
            for m in _SQL_TABLE_RE.finditer(text):
                name, body = m.group(1), m.group(2)
                start_line = text[: m.start()].count("\n") + 1
                fk_cols: set[str] = set()
                pk_cols: set[str] = set()
                for raw_line in body.splitlines():
                    fk_m = _SQL_FK_RE.search(raw_line)
                    if fk_m:
                        fk_cols.add(fk_m.group(1))
                        pending_rels.append((name, fk_m.group(2), f"{fk_m.group(1)} → {fk_m.group(3)}", rel_path, start_line, raw_line.strip()))
                    cpk_m = re.search(r"PRIMARY\s+KEY\s*\(([^)]+)\)", raw_line, re.I)
                    if cpk_m:
                        pk_cols.update(c.strip().strip('"`[]') for c in cpk_m.group(1).split(",") if c.strip())
                attrs = []
                for offset, raw_line in enumerate(body.splitlines(), start=1):
                    stripped = raw_line.strip().rstrip(",")
                    if not stripped or stripped.startswith("--"):
                        continue
                    if stripped.upper().startswith(("FOREIGN ", "PRIMARY ", "UNIQUE ", "CHECK ", "CONSTRAINT ", "KEY ", "INDEX ")):
                        continue
                    inline_fk = _SQL_INLINE_FK_RE.match(stripped)
                    if inline_fk:
                        col, ctype, ref_tbl = inline_fk.groups()
                        is_pk = "PRIMARY KEY" in stripped.upper() or col in pk_cols
                        attrs.append({"name": col, "type": ctype, "field_kind": "pk" if is_pk else "fk", "pk": is_pk, "fk": True})
                        pending_rels.append((name, ref_tbl, f"{col} (FK)", rel_path, start_line + offset, stripped))
                        continue
                    parts = stripped.split()
                    if len(parts) >= 2:
                        col = parts[0].strip('"`[]')
                        ctype = parts[1]
                        is_pk = "PRIMARY KEY" in stripped.upper() or col in pk_cols
                        is_fk = col in fk_cols
                        is_enum = ctype in known_enums
                        fkind = "pk" if is_pk else ("fk" if is_fk else ("enum" if is_enum else "scalar"))
                        attrs.append({"name": col, "type": ctype, "field_kind": fkind, "pk": is_pk, "fk": is_fk})
                entities.append({"name": name, "path": rel_path, "line": start_line, "attributes": attrs[:12], "code": m.group(0)[:1200]})

        elif suffix in (".graphql", ".gql"):
            for m in _GQL_TYPE_RE.finditer(text):
                name, body = m.group(1), m.group(2)
                if name in ("Query", "Mutation", "Subscription"):
                    continue
                start_line = text[: m.start()].count("\n") + 1
                attrs = []
                for offset, raw_line in enumerate(body.splitlines(), start=1):
                    stripped = raw_line.strip()
                    if not stripped or stripped.startswith("#") or ":" not in stripped:
                        continue
                    fname, ftype = [p.strip() for p in stripped.split(":", 1)]
                    base = re.sub(r"[\[\]!]", "", ftype).strip()
                    is_pk = fname.lower() == "id"
                    is_enum = base in known_enums
                    is_rel = (not is_enum) and base in known_entities
                    fkind = "pk" if is_pk else ("relation" if is_rel else ("enum" if is_enum else "scalar"))
                    attrs.append({"name": fname, "type": ftype, "field_kind": fkind, "pk": is_pk, "fk": False})
                    if is_rel and base != name:
                        pending_rels.append((name, base, fname, rel_path, start_line + offset, stripped))
                entities.append({"name": name, "path": rel_path, "line": start_line, "attributes": attrs[:12], "code": m.group(0)[:1200]})

        elif suffix in (".ts", ".js", ".mts", ".cts", ".mjs", ".cjs"):
            # Drizzle pgTable / sqliteTable / mysqlTable (supports multi-line chained columns!)
            for m in _DRIZZLE_VAR_TABLE_RE.finditer(text):
                _var_name, table_name = m.group(1), m.group(2)
                start_line = text[: m.start()].count("\n") + 1
                brace_idx = m.end() - 1
                body = _extract_balanced_block(text, brace_idx)
                # Split table body into top-level column segments (respecting nested parens/braces).
                col_chunks: list[tuple[int, str]] = []
                buf: list[str] = []
                depth = 0
                seg_start = 1
                for offset, ch in enumerate(body):
                    if ch in "([{":
                        depth += 1
                    elif ch in ")]}":
                        depth = max(0, depth - 1)
                    if ch == "," and depth == 0:
                        seg = "".join(buf).strip()
                        if seg:
                            col_chunks.append((seg_start, seg))
                        buf = []
                        seg_start = 1 + body[: offset + 1].count("\n")
                    else:
                        buf.append(ch)
                tail_seg = "".join(buf).strip()
                if tail_seg:
                    col_chunks.append((seg_start, tail_seg))

                # Inspect optional Drizzle 3rd-arg table constraint callback for composite PK & FK!
                close_brace = brace_idx + len(body) + 1
                tail_after = text[close_brace : min(len(text), close_brace + 900)]
                extra_pk_cols: set[str] = set()
                extra_fk_cols: set[str] = set()
                # Stop at closing ");" of pgTable(...) call so constraints never leak across tables!
                call_end = tail_after.find(");")
                constraint_zone = tail_after[:call_end] if call_end != -1 else tail_after
                for pk_m in re.finditer(r"primaryKey\s*\(\s*\{[^}]*columns\s*:\s*\[([^\]]+)\]", constraint_zone):
                    for col_ref in re.findall(r"\.\s*(\w+)", pk_m.group(1)):
                        extra_pk_cols.add(col_ref)
                for fk_m in re.finditer(
                    r"foreignKey\s*\(\s*\{([\s\S]*?)\}\s*\)", constraint_zone
                ):
                    fk_body = fk_m.group(1)
                    cols_m = re.search(r"columns\s*:\s*\[([^\]]+)\]", fk_body)
                    refs_m = re.search(r"foreignColumns\s*:\s*\[([^\]]+)\]", fk_body)
                    if cols_m and refs_m:
                        local_cols = re.findall(r"\.\s*(\w+)", cols_m.group(1))
                        remote_pairs = re.findall(r"(\w+)\s*\.\s*(\w+)", refs_m.group(1))
                        extra_fk_cols.update(local_cols)
                        if remote_pairs:
                            ref_var, ref_col = remote_pairs[0]
                            ref_tbl = var_to_table.get(ref_var, ref_var)
                            lbl = f"{', '.join(local_cols)} → {ref_col}"
                            ln = start_line + text[m.start() : close_brace + fk_m.start()].count("\n")
                            pending_rels.append((table_name, ref_tbl, lbl, rel_path, ln, re.sub(r"\s+", " ", fk_m.group(0))[:120]))

                attrs = []
                for rel_ln, seg in col_chunks:
                    if seg.startswith("//"):
                        continue
                    cm = re.match(r"^(\w+)\s*:\s*(\w+)\s*\(([^)]*)\)([\s\S]*)$", seg)
                    if not cm:
                        continue
                    col_name, col_fn, _args, rest = cm.groups()
                    is_pk = ".primaryKey(" in rest or col_name in extra_pk_cols
                    is_enum = col_fn in known_enums or "enum:" in _args
                    ref_m = _DRIZZLE_REF_RE.search(rest)
                    is_fk = bool(ref_m) or col_name in extra_fk_cols
                    fkind = "pk" if is_pk else ("fk" if is_fk else ("enum" if is_enum else "scalar"))
                    attrs.append({"name": col_name, "type": col_fn, "field_kind": fkind, "pk": is_pk, "fk": is_fk})
                    if ref_m:
                        ref_var, ref_col = ref_m.groups()
                        ref_tbl = var_to_table.get(ref_var, ref_var)
                        pending_rels.append((table_name, ref_tbl, f"{col_name} → {ref_col}", rel_path, start_line + rel_ln - 1, re.sub(r"\s+", " ", seg)[:120]))
                entities.append({"name": table_name, "path": rel_path, "line": start_line, "attributes": attrs[:12], "code": text[m.start() : min(len(text), brace_idx + len(body) + 2)][:1200]})

            # Knex createTable
            for m in _KNEX_CREATE_RE.finditer(text):
                table_name = m.group(1)
                start_line = text[: m.start()].count("\n") + 1
                brace_idx = m.end() - 1
                body = _extract_balanced_block(text, brace_idx)
                fk_cols: set[str] = set()
                for fm in _KNEX_FK_CHAIN_RE.finditer(body):
                    c1, c2, ref_target, ref_tbl = fm.groups()
                    col = c1 or c2
                    target_table = ref_tbl or (ref_target.split(".", 1)[0] if "." in ref_target else "")
                    if col and target_table:
                        fk_cols.add(col)
                        ln = start_line + body[: fm.start()].count("\n")
                        pending_rels.append((table_name, target_table, f"{col} → {ref_target}", rel_path, ln, fm.group(0).strip()[:100]))
                attrs = []
                for cm in _KNEX_COL_RE.finditer(body):
                    ctype, cname = cm.groups()
                    line_tail = body[cm.end() : body.find("\n", cm.end()) if "\n" in body[cm.end() :] else len(body)]
                    is_pk = ctype in ("increments", "bigIncrements") or ".primary(" in line_tail
                    is_fk = cname in fk_cols or ".references(" in line_tail
                    is_enum = ctype in ("enu", "enum")
                    fkind = "pk" if is_pk else ("fk" if is_fk else ("enum" if is_enum else "scalar"))
                    attrs.append({"name": cname, "type": ctype, "field_kind": fkind, "pk": is_pk, "fk": is_fk})
                if attrs:
                    entities.append({"name": table_name, "path": rel_path, "line": start_line, "attributes": attrs[:12], "code": text[m.start() : min(len(text), brace_idx + len(body) + 2)][:1200]})

            # Mongoose schemas & models (including refs, arrays, enums & embedded objects)
            mg_schemas: dict[str, tuple[int, str, str]] = {}
            for sm in _MONGOOSE_SCHEMA_DEF_RE.finditer(text):
                var_name = sm.group(1)
                brace_idx = sm.end() - 1
                s_body = _extract_balanced_block(text, brace_idx)
                s_line = text[: sm.start()].count("\n") + 1
                mg_schemas[var_name] = (s_line, s_body, text[sm.start() : min(len(text), brace_idx + len(s_body) + 2)][:1200])
            for mm in _MONGOOSE_MODEL_DEF_RE.finditer(text):
                model_name, schema_var = mm.groups()
                if schema_var not in mg_schemas:
                    continue
                s_line, s_body, raw_snippet = mg_schemas[schema_var]
                known_entities.add(model_name)
                attrs = [{"name": "_id", "type": "ObjectId", "field_kind": "pk", "pk": True, "fk": False}]
                count = 0
                for fm in _MONGOOSE_FIELD_RE.finditer(s_body):
                    fname, fhead = fm.groups()
                    if fname in ("type", "required", "default", "unique", "trim", "lowercase", "index", "timestamps", "ref", "enum", "validate", "private"):
                        continue
                    if s_body[: fm.start()].count("{") - s_body[: fm.start()].count("}") != 0:
                        continue
                    f_start = fm.end()
                    if fhead.endswith("{"):
                        f_block = _extract_balanced_block(s_body, f_start - 1)
                        is_arr = fhead.startswith("[")
                        ref_m = _MONGOOSE_REF_RE.search(f_block)
                        is_enum = bool(_MONGOOSE_ENUM_RE.search(f_block))
                        is_embedded = "type:" not in f_block and ":" in f_block
                        if ref_m:
                            target = ref_m.group(1)
                            ftype = f"ObjectId[{target}]" if is_arr else f"ObjectId→{target}"
                            fkind = "ref"
                            ln = s_line + s_body[: fm.start()].count("\n")
                            pending_rels.append((model_name, target, f"{fname} → {target}", rel_path, ln, f"{fname}: {f_block[:80]}"))
                        elif is_enum:
                            ftype = "enum[]" if is_arr else "enum"
                            fkind = "enum"
                        elif is_embedded:
                            ftype = "object[]" if is_arr else "embedded"
                            fkind = "relation"
                        else:
                            tm = re.search(r"\btype\s*:\s*([A-Za-z_][\w.]*)", f_block)
                            base_t = tm.group(1) if tm else "Object"
                            ftype = f"{base_t}[]" if is_arr else base_t
                            fkind = "scalar"
                        attrs.append({"name": fname, "type": ftype, "field_kind": fkind, "pk": False, "fk": fkind in ("fk", "ref")})
                    else:
                        ftype = fhead if fhead != "[" else "array"
                        attrs.append({"name": fname, "type": ftype, "field_kind": "scalar", "pk": False, "fk": False})
                    count += 1
                    if count >= 11:
                        break
                entities.append({"name": model_name, "path": rel_path, "line": s_line, "attributes": attrs, "code": raw_snippet})

    # Deduplicate pair edges (prefer explicit FK columns over inverse 1:N list labels!).
    pair_best: dict[tuple[str, str], dict[str, Any]] = {}
    for src, tgt, lbl, rel_path, ln, code in pending_rels:
        if src not in known_entities or tgt not in known_entities or src == tgt:
            continue
        is_explicit_fk = "→" in lbl or "(FK)" in lbl
        canon_pair = (src, tgt)
        reverse_pair = (tgt, src)
        if not is_explicit_fk and reverse_pair in pair_best:
            continue
        if is_explicit_fk or canon_pair not in pair_best:
            pair_best[canon_pair] = {"from": src, "to": tgt, "label": lbl, "path": rel_path, "line": ln, "code": code}
    relations = list(pair_best.values())
    return entities, relations


def build_er_diagram(
    report: DiscoveryReport,
    node: FeatureNode | None,
    root: Path,
    *,
    section_id: str = "",
    feature_only: bool = True,
) -> dict[str, Any] | None:
    """Build an accurate ER diagram.

    - ``node=None`` or ``feature_only=False``: complete repository ER (for Data Layer page).
    - ``feature_only=True``: ONLY entities directly referenced in the feature's source files
      (+ 1-hop FK neighbors), avoiding repeating the whole repo ER on every feature page!
    """
    if node is None or not feature_only:
        linked_schemas = sorted(report.schema_entities)
        title = "Complete Database Entity Relationships"
        seed = "repo-er"
        purpose = "Complete map of declared entities, primary keys, foreign keys, enums, and explicit relations."
    else:
        member_set = set(node.files) | set(node.shared_files)
        linked_schemas = sorted(
            {p for p in member_set if p in report.schema_entities}
            | {e.target for e in report.cross_layer_edges if e.kind == "schema_ref" and e.source in member_set}
        )
        title = f"{node.title} — Data Entities"
        seed = node.id
        purpose = f"Entities and verified foreign keys directly referenced by {node.title}."

    if not linked_schemas:
        return None
    entities, relations = parse_schema_entities_and_fks(linked_schemas, root)
    if len(entities) < 2:
        return None

    if node is not None and feature_only:
        # Filter strictly to entities actually named in this feature's own non-schema source files.
        own_text = "\n".join(
            "\n".join(_read_source_lines(root, p))
            for p in sorted(node.files)
            if p not in report.schema_entities
        )
        if not own_text:
            return None
        direct = {e["name"] for e in entities if re.search(rf"\b{re.escape(e['name'])}\b", own_text)}
        if len(direct) < 2:
            return None
        entities = [e for e in entities if e["name"] in direct]
        kept_names = {e["name"] for e in entities}
        relations = [r for r in relations if r["from"] in kept_names and r["to"] in kept_names]

    rel_deg: dict[str, int] = defaultdict(int)
    for r in relations:
        rel_deg[r["from"]] += 1
        rel_deg[r["to"]] += 1
    cap = 16 if (node is None or not feature_only) else 10
    ranked = sorted(entities, key=lambda e: (-rel_deg[e["name"]], e["name"]))[:cap]
    kept = {e["name"] for e in ranked}
    kept_rels = [r for r in relations if r["from"] in kept and r["to"] in kept][:_MAX_DIAGRAM_EDGES]

    ev_list: list[dict[str, Any]] = []
    ev_map: dict[tuple[str, int, int, str], str] = {}
    nodes: list[dict[str, Any]] = []
    nid_by_name: dict[str, str] = {}
    for idx, ent in enumerate(ranked, start=1):
        nid = f"ent{idx}"
        nid_by_name[ent["name"]] = nid
        end_line = ent["line"] + max(len(ent["code"].splitlines()) - 1, 1)
        cid = _make_citation(
            ev_list, ev_map, path=ent["path"], start_line=ent["line"], end_line=end_line, symbol=ent["name"], code=ent["code"]
        )
        nodes.append(
            {
                "id": nid,
                "label": ent["name"],
                "symbol": ent["name"],
                "kind": "entity",
                "path": ent["path"],
                "line": ent["line"],
                "attributes": ent["attributes"],
                "citation_id": cid,
            }
        )

    edges: list[dict[str, Any]] = []
    for idx, rel in enumerate(kept_rels, start=1):
        cid = _make_citation(
            ev_list, ev_map, path=rel["path"], start_line=rel["line"], end_line=rel["line"], symbol=rel["from"], code=rel["code"]
        )
        edges.append(
            {
                "id": f"fk{idx}",
                "from": nid_by_name[rel["from"]],
                "to": nid_by_name[rel["to"]],
                "label": _clip(rel["label"], 36),
                "relation": "fk",
                "outcome": "normal",
                "verified": True,
                "line": rel["line"],
                "citation_id": cid,
            }
        )

    return {
        "id": _diag_id(seed, "er", section_id),
        "type": "er",
        "title": title,
        "purpose": purpose,
        "explanation": "Field badges distinguish PK (primary key), FK (foreign-key column), REL (navigation relation), ENUM (declared enum), and plain scalar fields.",
        "section_id": section_id,
        "grounding_kind": "static_verified",
        "source_mode": "deterministic",
        "nodes": nodes,
        "edges": edges,
        "citations": ev_list,
        "summary_note": "Extracted from declared Prisma / SQL / GraphQL / Drizzle / Knex schema definitions only.",
    }


# --- 4. Execution Flowchart (entry-point scoped, human-readable, skip trivial!) ----------------


def _pick_flow_chunk(chunks: Iterable[Chunk], member_set: set[str]) -> Chunk | None:
    candidates = [
        c for c in chunks
        if c.path in member_set and c.kind != "module" and c.name and (c.end_line - c.start_line) >= 7
    ]
    if not candidates:
        return None

    def score(chunk: Chunk) -> tuple[int, int, str]:
        branches = sum(1 for ln in chunk.text.splitlines() if _IF_RE.match(ln) or _PY_IF_RE.match(ln) or _CATCH_RE.match(ln))
        calls = len([c for c in _CALL_EXPR_RE.findall(chunk.text) if c not in _NON_CALL_KEYWORDS])
        throws = len(_THROW_RE.findall(chunk.text))
        return (-(branches * 3 + throws * 3 + min(calls, 8)), -(chunk.end_line - chunk.start_line), chunk.path)

    return sorted(candidates, key=score)[0]


def build_flowchart_diagram(
    node: FeatureNode,
    chunks: Iterable[Chunk],
    *,
    section_id: str = "",
) -> dict[str, Any] | None:
    """Build a meaningful execution flowchart for one entry function (drops trivial diagrams)."""
    chunk = _pick_flow_chunk(chunks, set(node.files))
    if chunk is None:
        return None

    ev_list: list[dict[str, Any]] = []
    ev_map: dict[tuple[str, int, int, str], str] = {}
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    lines = chunk.text.splitlines()

    def add_node(label: str, kind: NodeKind, line_no: int, code_line: str, symbol: str | None = None) -> str:
        nid = f"f{len(nodes) + 1}"
        cid = _make_citation(
            ev_list, ev_map, path=chunk.path, start_line=line_no, end_line=min(chunk.end_line, line_no + 2), symbol=symbol or chunk.name, code=code_line
        )
        nodes.append(
            {
                "id": nid,
                "label": _clip(label, 52),
                "kind": kind,
                "symbol": symbol or chunk.name,
                "path": chunk.path,
                "line": line_no,
                "citation_id": cid,
            }
        )
        return nid

    start_id = add_node(f"Start: {chunk.name or PurePosixPath(chunk.path).name}()", "fn", chunk.start_line, "\n".join(lines[:3]))
    prev_id = start_id
    order = 1
    seen_steps: set[str] = set()
    decision_count = 0
    call_count = 0

    for offset, raw_line in enumerate(lines[1:], start=1):
        if len(nodes) >= _MAX_FLOW_STEPS:
            break
        line_no = chunk.start_line + offset
        stripped = raw_line.strip()
        if not stripped or stripped.startswith(("//", "/*", "*", "#")):
            continue
        window = "\n".join(lines[offset : min(len(lines), offset + 3)])

        if_m = _IF_RE.match(raw_line) or _PY_IF_RE.match(raw_line)
        if if_m:
            cond = _clip(if_m.group(1), 40)
            tail = if_m.group(2).strip()
            key = f"if:{cond}"
            if key in seen_steps:
                continue
            seen_steps.add(key)
            decision_count += 1
            dec_id = add_node(f"If {cond}", "decision", line_no, window)
            edges.append(
                {
                    "id": f"fe{len(edges) + 1}",
                    "from": prev_id,
                    "to": dec_id,
                    "label": "next",
                    "relation": "branch",
                    "outcome": "normal",
                    "verified": False,
                    "order": order,
                    "line": line_no,
                    "citation_id": nodes[-1]["citation_id"],
                }
            )
            order += 1
            throw_m = _THROW_RE.search(window)
            if throw_m:
                err_name = next((g for g in throw_m.groups() if g), "Error")
                err_label = f"Reject with HTTP {err_name}" if err_name.isdigit() else f"Fail: throw {err_name}"
                err_id = add_node(err_label, "error", line_no, window)
                edges.append(
                    {
                        "id": f"fe{len(edges) + 1}",
                        "from": dec_id,
                        "to": err_id,
                        "label": "true",
                        "relation": "branch",
                        "outcome": "failure",
                        "condition": cond,
                        "verified": True,
                        "order": order,
                        "line": line_no,
                        "citation_id": nodes[-1]["citation_id"],
                    }
                )
                order += 1
            elif tail.startswith("return "):
                ret_expr = tail[7:].strip().rstrip(";") or "void"
                ret_id = add_node(f"Return {_clip(ret_expr, 26)}", "service", line_no, window)
                edges.append(
                    {
                        "id": f"fe{len(edges) + 1}",
                        "from": dec_id,
                        "to": ret_id,
                        "label": "true",
                        "relation": "branch",
                        "outcome": "success",
                        "condition": cond,
                        "verified": True,
                        "order": order,
                        "line": line_no,
                        "citation_id": nodes[-1]["citation_id"],
                    }
                )
                order += 1
            prev_id = dec_id
            continue

        catch_m = _CATCH_RE.match(raw_line)
        if catch_m:
            err_id = add_node("Handle error (catch)", "error", line_no, window)
            edges.append(
                {
                    "id": f"fe{len(edges) + 1}",
                    "from": prev_id,
                    "to": err_id,
                    "label": "on error",
                    "relation": "branch",
                    "outcome": "failure",
                    "verified": True,
                    "order": order,
                    "line": line_no,
                    "citation_id": nodes[-1]["citation_id"],
                }
            )
            order += 1
            continue

        calls = [c for c in _CALL_EXPR_RE.findall(stripped) if c not in _NON_CALL_KEYWORDS]
        if calls:
            callee = calls[0]
            key = f"call:{callee}"
            if key not in seen_steps:
                seen_steps.add(key)
                call_count += 1
                step_id = add_node(_human_action(callee), "service", line_no, window)
                edges.append(
                    {
                        "id": f"fe{len(edges) + 1}",
                        "from": prev_id,
                        "to": step_id,
                        "label": f"{callee}()",
                        "relation": "call",
                        "outcome": "normal",
                        "verified": True,
                        "order": order,
                        "line": line_no,
                        "citation_id": nodes[-1]["citation_id"],
                    }
                )
                order += 1
                prev_id = step_id
                continue

        ret_m = _RETURN_RE.match(raw_line)
        if ret_m and len(nodes) >= 3:
            ret_expr = _clip(ret_m.group(1).strip().rstrip(";") or "void", 26)
            ret_id = add_node(f"Return {ret_expr}", "service", line_no, window)
            edges.append(
                {
                    "id": f"fe{len(edges) + 1}",
                    "from": prev_id,
                    "to": ret_id,
                    "label": "success",
                    "relation": "branch",
                    "outcome": "success",
                    "verified": True,
                    "order": order,
                    "line": line_no,
                    "citation_id": nodes[-1]["citation_id"],
                }
            )
            break

    # Skip trivial flowcharts (e.g., Enter -> Check -> Return void with no real branching/calls!).
    if len(nodes) < 4 or (decision_count == 0 and call_count < 2):
        return None

    return {
        "id": _diag_id(node.id, "flowchart", f"{section_id}:{chunk.name}"),
        "type": "flowchart",
        "title": f"{chunk.name or node.title} — Control Flow",
        "purpose": f"Traces guards, calls, success returns, and error paths inside {chunk.name or node.title}().",
        "explanation": "Branch order is inferred from source structure inside a single function (not a runtime trace).",
        "section_id": section_id,
        "grounding_kind": "partial_verified",
        "source_mode": "deterministic",
        "nodes": nodes,
        "edges": edges,
        "citations": ev_list,
        "summary_note": f"Extracted from {chunk.path}:L{chunk.start_line}-L{chunk.end_line}.",
    }


# --- 5. Sequence Diagram (SINGLE entry-point reachable call chain — NO unrelated mixing!) ------


def build_sequence_diagram(
    report: DiscoveryReport,
    node: FeatureNode,
    root: Path,
    *,
    section_id: str = "",
) -> dict[str, Any] | None:
    """Build a reachable call-chain sequence diagram rooted at ONE real entry point via BFS.

    Never combines unrelated functions or disconnected calls into one ordered sequence!
    """
    scope = set(node.files) | set(node.shared_files)
    runtime_edges = [
        e for e in report.cross_layer_edges
        if e.source in scope and e.target in scope and e.kind in ("http_route", "call", "schema_ref")
    ]
    if len(runtime_edges) < 2:
        return None

    outgoing: dict[str, list[CrossLayerEdge]] = defaultdict(list)
    incoming_cnt: dict[str, int] = defaultdict(int)
    for e in runtime_edges:
        outgoing[e.source].append(e)
        incoming_cnt[e.target] += 1

    # Choose the strongest single entry point with TRUE multi-hop depth (>= 2 sequential hops: A -> B -> C!).
    # Flat fan-out (A -> B, A -> C, A -> D) does NOT prove execution order and MUST become
    # an Interaction Map ("dependency"), NOT a fake numbered sequence diagram!
    def _bfs_chain(start: str) -> tuple[list[CrossLayerEdge], int]:
        visited = {start}
        q: deque[tuple[str, int]] = deque([(start, 0)])
        chain: list[CrossLayerEdge] = []
        max_depth = 0
        while q and len(chain) < 10:
            cur, depth = q.popleft()
            if depth >= 4:
                continue
            for edge in sorted(outgoing.get(cur, ()), key=lambda x: (x.kind != "http_route", x.kind != "call", x.line or 0, x.target)):
                if edge.target in visited:
                    continue
                visited.add(edge.target)
                chain.append(edge)
                next_depth = depth + 1
                max_depth = max(max_depth, next_depth)
                q.append((edge.target, next_depth))
                if len(chain) >= 10:
                    break
        return chain, max_depth

    best_entry = ""
    best_chain: list[CrossLayerEdge] = []
    best_depth = 0
    for candidate in sorted(
        outgoing.keys(),
        key=lambda p: (
            _LAYER_ORDER.get(report.file_layers.get(p, "logic"), 9),
            incoming_cnt[p] > 0,
            p not in set(node.files),
            p,
        ),
    ):
        chain, max_depth = _bfs_chain(candidate)
        participants = {candidate} | {e.target for e in chain}
        if len(participants) >= 3 and (max_depth > best_depth or (max_depth == best_depth and len(chain) > len(best_chain))):
            best_entry = candidate
            best_chain = chain
            best_depth = max_depth

    if not best_entry or len(best_chain) < 2:
        return None

    ordered_paths = [best_entry]
    for e in best_chain:
        if e.target not in ordered_paths:
            ordered_paths.append(e.target)
    ordered_paths = ordered_paths[:7]
    kept = set(ordered_paths)
    kept_edges = [e for e in best_chain if e.source in kept and e.target in kept]
    if len(ordered_paths) < 3 or len(kept_edges) < 2:
        return None

    # Only emit a numbered Sequence Diagram when an actual multi-hop chain (depth >= 2) exists!
    is_true_sequence = best_depth >= 2

    ev_list: list[dict[str, Any]] = []
    ev_map: dict[tuple[str, int, int, str], str] = {}
    nodes: list[dict[str, Any]] = []
    nid_by_path: dict[str, str] = {}
    for idx, path in enumerate(ordered_paths, start=1):
        nid = f"p{idx}"
        nid_by_path[path] = nid
        lines = _read_source_lines(root, path)
        cid = _make_citation(
            ev_list, ev_map, path=path, start_line=1, end_line=min(max(len(lines), 1), 8), symbol=None, code=_slice_code(lines, 1, 8)
        )
        layer = report.file_layers.get(path, "logic")
        nkind: NodeKind = "actor" if layer in ("ui", "cli") else ("store" if layer == "data" else ("route" if layer == "http" else "service"))
        nodes.append(
            {
                "id": nid,
                "label": _short_label(path),
                "kind": nkind,
                "layer": layer,
                "path": path,
                "line": 1,
                "citation_id": cid,
            }
        )

    edges: list[dict[str, Any]] = []
    for idx, e in enumerate(kept_edges, start=1):
        src_lines = _read_source_lines(root, e.source)
        ln = e.line or 1
        cid = _make_citation(
            ev_list, ev_map, path=e.source, start_line=max(1, ln - 1), end_line=min(max(len(src_lines), 1), ln + 1),
            symbol=e.detail if e.kind == "call" and e.detail else None,
            code=_slice_code(src_lines, max(1, ln - 1), min(max(len(src_lines), 1), ln + 1)),
        )
        lbl = (
            e.detail if e.kind == "http_route" and e.detail
            else (_human_action(e.detail) if e.kind == "call" and e.detail else "references schema")
        )
        edge_obj: dict[str, Any] = {
            "id": f"s{idx}",
            "from": nid_by_path[e.source],
            "to": nid_by_path[e.target],
            "label": _clip(lbl, 38),
            "relation": e.kind if e.kind in _VALID_RELATIONS else "reference",
            "outcome": "normal",
            "verified": e.kind in ("http_route", "call", "schema_ref"),
            "line": ln,
            "citation_id": cid,
        }
        # Only assign step numbers when a real multi-hop chain supports ordering!
        if is_true_sequence:
            edge_obj["order"] = idx
        edges.append(edge_obj)

    if is_true_sequence:
        return {
            "id": _diag_id(node.id, "sequence", f"{section_id}:{best_entry}"),
            "type": "sequence",
            "title": f"{_short_label(best_entry)} — Multi-Hop Call Chain",
            "purpose": f"Traces verified multi-hop calls, HTTP routes, and schema links starting at {_short_label(best_entry)}.",
            "explanation": "Every step follows a real directed multi-hop chain (A → B → C). Ordering reflects call depth, not a runtime trace.",
            "section_id": section_id,
            "grounding_kind": "partial_verified",
            "source_mode": "deterministic",
            "nodes": nodes,
            "edges": edges,
            "citations": ev_list,
            "summary_note": "Multi-hop static call chain (not a runtime trace).",
        }

    # Flat fan-out -> honest unnumbered Interaction Map (type="dependency")!
    return {
        "id": _diag_id(node.id, "dependency", f"{section_id}:map:{best_entry}"),
        "type": "dependency",
        "title": f"{_short_label(best_entry)} — Interaction Map",
        "purpose": f"Shows independent outgoing actions, routes, and references initiated by {_short_label(best_entry)}.",
        "explanation": "These actions are independent siblings without multi-hop ordering evidence, so no execution sequence is assumed.",
        "section_id": section_id,
        "grounding_kind": "static_verified",
        "source_mode": "deterministic",
        "nodes": nodes,
        "edges": edges,
        "citations": ev_list,
        "summary_note": "Unordered interaction map (independent actions — not a sequential workflow).",
    }


# --- 6. Decision Tree (single-file guards & outcomes) ------------------------------------------


def build_decision_diagram(
    node: FeatureNode,
    chunks: Iterable[Chunk],
    *,
    section_id: str = "",
) -> dict[str, Any] | None:
    """Build a decision tree from real guard clauses inside a single file."""
    member_set = set(node.files)
    by_file: dict[str, list[tuple[Chunk, int, str, str, str, OutcomeKind]]] = defaultdict(list)

    for chunk in sorted(chunks, key=lambda c: (c.path, c.start_line)):
        if chunk.path not in member_set:
            continue
        lines = chunk.text.splitlines()
        for offset, raw_line in enumerate(lines):
            if len(by_file[chunk.path]) >= 6:
                break
            m = _IF_RE.match(raw_line) or _PY_IF_RE.match(raw_line)
            if not m:
                continue
            cond = _clip(m.group(1), 40)
            window = "\n".join(lines[offset : min(len(lines), offset + 4)])
            throw_m = _THROW_RE.search(window)
            if throw_m:
                token = next((g for g in throw_m.groups() if g), "Error")
                outcome_lbl = f"Reject (HTTP {token})" if token.isdigit() else f"Throw {token}"
                by_file[chunk.path].append((chunk, chunk.start_line + offset, cond, outcome_lbl, window, "failure"))
            elif re.search(r"\breturn\s+(?:false|null|None|\{[^}]*error)", window, re.I):
                by_file[chunk.path].append((chunk, chunk.start_line + offset, cond, "Return failure / null", window, "failure"))
            elif m.group(2).strip().startswith("return "):
                ret_expr = m.group(2).strip()[7:].strip().rstrip(";") or "void"
                by_file[chunk.path].append((chunk, chunk.start_line + offset, cond, f"Return {_clip(ret_expr, 24)}", window, "success"))

    rich_files = sorted(
        ((path, list_) for path, list_ in by_file.items() if len(list_) >= 2),
        key=lambda kv: (-len(kv[1]), kv[0]),
    )
    if not rich_files:
        return None

    chosen_path, branches = rich_files[0]
    ev_list: list[dict[str, Any]] = []
    ev_map: dict[tuple[str, int, int, str], str] = {}
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    first_chunk = branches[0][0]
    root_cid = _make_citation(
        ev_list, ev_map, path=first_chunk.path, start_line=first_chunk.start_line, end_line=min(first_chunk.end_line, first_chunk.start_line + 3),
        symbol=first_chunk.name, code="\n".join(first_chunk.text.splitlines()[:4]),
    )
    root_id = "d0"
    nodes.append(
        {"id": root_id, "label": f"Checks in {_short_label(chosen_path)}", "kind": "fn", "path": chosen_path, "line": first_chunk.start_line, "citation_id": root_cid}
    )

    prev_id = root_id
    for idx, (chunk, line_no, cond, out_lbl, window, outcome) in enumerate(branches, start=1):
        cid = _make_citation(
            ev_list, ev_map, path=chunk.path, start_line=line_no, end_line=min(chunk.end_line, line_no + 3), symbol=chunk.name, code=window
        )
        dec_id, res_id = f"d{idx}", f"r{idx}"
        nodes.append({"id": dec_id, "label": cond, "kind": "decision", "symbol": chunk.name, "path": chunk.path, "line": line_no, "citation_id": cid})
        nodes.append({"id": res_id, "label": out_lbl, "kind": "error" if outcome == "failure" else "service", "symbol": chunk.name, "path": chunk.path, "line": line_no, "citation_id": cid})
        edges.append(
            {"id": f"de_next_{idx}", "from": prev_id, "to": dec_id, "label": "check" if idx == 1 else "else", "relation": "branch", "outcome": "normal", "verified": False, "order": idx, "line": line_no, "citation_id": cid}
        )
        edges.append(
            {"id": f"de_out_{idx}", "from": dec_id, "to": res_id, "label": "true", "relation": "branch", "outcome": outcome, "condition": cond, "verified": True, "order": idx, "line": line_no, "citation_id": cid}
        )
        prev_id = dec_id

    nodes.append({"id": "r_ok", "label": "Proceed (guards passed)", "kind": "service", "path": chosen_path, "line": first_chunk.start_line, "citation_id": root_cid})
    edges.append({"id": "de_pass", "from": prev_id, "to": "r_ok", "label": "else", "relation": "branch", "outcome": "success", "verified": False, "order": len(branches) + 1, "line": first_chunk.start_line, "citation_id": root_cid})

    return {
        "id": _diag_id(node.id, "decision", f"{section_id}:{chosen_path}"),
        "type": "decision",
        "title": f"{_short_label(chosen_path)} — Guards & Outcomes",
        "purpose": f"Summarizes conditional checks and failure/early-return branches in {_short_label(chosen_path)}.",
        "explanation": "Condition expressions and outcomes come verbatim from source; sequential guard order may span multiple functions in the file.",
        "section_id": section_id,
        "grounding_kind": "partial_verified",
        "source_mode": "deterministic",
        "nodes": nodes,
        "edges": edges,
        "citations": ev_list,
        "summary_note": f"Extracted from conditional statements in {chosen_path}.",
    }


# --- 7. Data Flow Diagram (directed edge grounded, >= 3 nodes) ---------------------------------


def build_dataflow_diagram(
    node: FeatureNode,
    chunks: Iterable[Chunk],
    *,
    section_id: str = "",
    verified_edges: Iterable[CrossLayerEdge] = (),
) -> dict[str, Any] | None:
    """Build an input -> transform -> store/output pipeline grounded in same-file or verified edges."""
    member_set = set(node.files)
    edge_pairs = {(e.source, e.target) for e in verified_edges}
    reads: list[tuple[Chunk, int, str]] = []
    transforms: list[tuple[Chunk, int, str]] = []
    writes: list[tuple[Chunk, int, str]] = []

    for chunk in sorted(chunks, key=lambda c: (c.path, c.start_line)):
        if chunk.path not in member_set:
            continue
        for offset, line in enumerate(chunk.text.splitlines()):
            ln = chunk.start_line + offset
            stripped = line.strip()
            if not stripped or stripped.startswith(("//", "#", "*")):
                continue
            if len(reads) < 3 and _READ_RE.search(stripped):
                reads.append((chunk, ln, stripped))
            elif len(writes) < 3 and _WRITE_RE.search(stripped):
                writes.append((chunk, ln, stripped))
            elif len(transforms) < 3 and _TRANSFORM_RE.search(stripped):
                transforms.append((chunk, ln, stripped))

    if len([s for s in (reads, transforms, writes) if s]) < 2:
        return None

    ev_list: list[dict[str, Any]] = []
    ev_map: dict[tuple[str, int, int, str], str] = {}
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    def _add_stage(items: list[tuple[Chunk, int, str]], prefix: str, kind: NodeKind, stage_lbl: str) -> list[str]:
        ids: list[str] = []
        for idx, (chunk, ln, text) in enumerate(items, start=1):
            nid = f"{prefix}{idx}"
            cid = _make_citation(ev_list, ev_map, path=chunk.path, start_line=ln, end_line=ln, symbol=chunk.name, code=text)
            label = f"{stage_lbl}: {_clip(chunk.name or PurePosixPath(chunk.path).name, 22)}"
            nodes.append({"id": nid, "label": label, "kind": kind, "symbol": chunk.name, "path": chunk.path, "line": ln, "citation_id": cid, "tooltip": _clip(text, 80)})
            ids.append(nid)
        return ids

    read_ids = _add_stage(reads, "in", "actor", "Read")
    tf_ids = _add_stage(transforms, "tf", "service", "Transform")
    wr_ids = _add_stage(writes, "out", "store", "Write")
    node_by_id = {n["id"]: n for n in nodes}

    def _connect(srcs: list[str], tgts: list[str], rel: RelationKind, label: str) -> None:
        for s in srcs:
            s_node = node_by_id[s]
            for t in tgts:
                t_node = node_by_id[t]
                if s_node["path"] == t_node["path"] or (s_node["path"], t_node["path"]) in edge_pairs:
                    edges.append(
                        {"id": f"df{len(edges) + 1}", "from": s, "to": t, "label": label, "relation": rel, "outcome": "normal", "verified": s_node["path"] != t_node["path"], "line": s_node["line"], "citation_id": s_node["citation_id"]}
                    )
                    break

    if read_ids and tf_ids:
        _connect(read_ids, tf_ids, "data_read", "passes input")
    if tf_ids and wr_ids:
        _connect(tf_ids, wr_ids, "data_write", "persists output")
    if read_ids and wr_ids and not edges:
        _connect(read_ids, wr_ids, "data_write", "persists")
    connected = {e["from"] for e in edges} | {e["to"] for e in edges}
    nodes = [n for n in nodes if n["id"] in connected]
    if len(nodes) < 3 or not edges:
        return None

    return {
        "id": _diag_id(node.id, "dataflow", section_id),
        "type": "dataflow",
        "title": f"{node.title} — Data Flow Pipeline",
        "purpose": f"Shows where {node.title} reads inputs, transforms data, and persists state.",
        "explanation": "Nodes connect only within the same file or along verified directed module edges.",
        "section_id": section_id,
        "grounding_kind": "partial_verified",
        "source_mode": "deterministic",
        "nodes": nodes,
        "edges": edges,
        "citations": ev_list,
        "summary_note": "Derived from detected read, transform, and write/state-mutation expressions.",
    }


# --- 8. State Transition Diagram (explicit unions/enums + transitions ONLY) --------------------


def build_state_diagram(
    node: FeatureNode,
    root: Path,
    *,
    section_id: str = "",
) -> dict[str, Any] | None:
    """Build a finite state transition diagram ONLY when explicit states & transitions exist."""
    declared_states: dict[str, tuple[str, int, str]] = {}
    state_name = ""

    for rel_path in sorted(node.files):
        text = "\n".join(_read_source_lines(root, rel_path))
        for m in _TS_UNION_STATE_RE.finditer(text):
            state_name = state_name or m.group(1)
            ln = text[: m.start()].count("\n") + 1
            for val in re.findall(r"['\"]([a-zA-Z0-9_-]{2,28})['\"]", m.group(2)):
                declared_states.setdefault(val, (rel_path, ln, m.group(0)[:200]))
        for m in _TS_ENUM_STATE_RE.finditer(text):
            state_name = state_name or m.group(1)
            ln = text[: m.start()].count("\n") + 1
            for val in re.findall(r"^\s*([A-Z][A-Z0-9_]{1,28})\b", m.group(2), re.M):
                declared_states.setdefault(val.lower(), (rel_path, ln, m.group(0)[:200]))

    if len(declared_states) < 2:
        return None

    transitions: list[tuple[str, str, str, int, str]] = []
    known = set(declared_states)
    seen_tr: set[tuple[str, str]] = set()
    for rel_path in sorted(node.files):
        lines = _read_source_lines(root, rel_path)
        active_case: str | None = None
        for idx, line in enumerate(lines, start=1):
            cm = _STATE_CASE_RE.search(line)
            if cm and cm.group(1).lower() in known:
                active_case = cm.group(1).lower()
            am = _STATE_ASSIGN_RE.search(line)
            if am:
                tgt = am.group(1).lower()
                if tgt in known and active_case and active_case != tgt and (active_case, tgt) not in seen_tr:
                    seen_tr.add((active_case, tgt))
                    transitions.append((active_case, tgt, rel_path, idx, line.strip()))
        seq = [
            (idx, am.group(1).lower(), line.strip())
            for idx, line in enumerate(lines, start=1)
            for am in [_STATE_ASSIGN_RE.search(line)]
            if am and am.group(1).lower() in known
        ]
        for (l1, s1, _t1), (l2, s2, t2) in zip(seq, seq[1:]):
            if s1 != s2 and l2 - l1 <= 25 and (s1, s2) not in seen_tr:
                seen_tr.add((s1, s2))
                transitions.append((s1, s2, rel_path, l2, t2))

    if not transitions:
        return None

    used_states = sorted({s for tr in transitions for s in (tr[0], tr[1])})[:_MAX_DIAGRAM_NODES]
    ev_list: list[dict[str, Any]] = []
    ev_map: dict[tuple[str, int, int, str], str] = {}
    nodes: list[dict[str, Any]] = []
    nid_by_state: dict[str, str] = {}
    for idx, st in enumerate(used_states, start=1):
        path, ln, code = declared_states[st]
        cid = _make_citation(ev_list, ev_map, path=path, start_line=ln, end_line=ln, symbol=state_name or st, code=code)
        nid = f"st{idx}"
        nid_by_state[st] = nid
        nodes.append(
            {"id": nid, "label": st, "kind": "error" if st in ("error", "failed", "rejected", "cancelled") else "state", "symbol": state_name or None, "path": path, "line": ln, "citation_id": cid}
        )

    edges: list[dict[str, Any]] = []
    for idx, (s1, s2, path, ln, code) in enumerate(transitions[:_MAX_DIAGRAM_EDGES], start=1):
        if s1 not in nid_by_state or s2 not in nid_by_state:
            continue
        cid = _make_citation(ev_list, ev_map, path=path, start_line=ln, end_line=ln, symbol=None, code=code)
        outcome: OutcomeKind = "failure" if s2 in ("error", "failed", "rejected", "cancelled") else "normal"
        edges.append(
            {"id": f"tr{idx}", "from": nid_by_state[s1], "to": nid_by_state[s2], "label": f"transitions to {s2}", "relation": "transition", "outcome": outcome, "verified": True, "line": ln, "citation_id": cid}
        )

    if not edges:
        return None

    return {
        "id": _diag_id(node.id, "state", section_id),
        "type": "state",
        "title": f"{state_name or node.title} — State Lifecycle",
        "purpose": f"Shows declared states of {state_name or node.title} and observed transitions.",
        "explanation": "Only transitions explicitly assigned or handled in switch cases are included.",
        "section_id": section_id,
        "grounding_kind": "partial_verified",
        "source_mode": "deterministic",
        "nodes": nodes,
        "edges": edges,
        "citations": ev_list,
        "summary_note": "Extracted from declared state/status unions/enums and observed assignments.",
    }


# --- Strict validator for ALL 8 diagram types & mocked/AI specs --------------------------------


def _condition_grounded(condition: str, code: str) -> bool:
    cond_clean = condition.strip()
    if not cond_clean:
        return True
    code_low = code.lower()
    if cond_clean.lower() in code_low:
        return True
    tokens = [t.lower() for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,}|[45]\d\d", cond_clean)]
    if not tokens:
        return True
    return (sum(1 for t in tokens if t in code_low) / len(tokens)) >= 0.6


_MUTATION_NODE_RE = re.compile(
    r"\b(?:save|insert|upsert|update|delete|remove|persist|write|commit|mutate|"
    r"create\s+(?:record|row|document|entry))\b",
    re.I,
)
_CODE_MUTATION_RE = re.compile(
    r"\.(?:save|insert\w*|upsert|update\w*|delete\w*|remove\w*|create|set|put|patch|write\w*|commit|push)\s*\("
    r"|\b(?:INSERT|UPDATE|DELETE|REPLACE|MERGE)\s+(?:INTO|FROM)?\b"
    r"|\b(?:await\s+)?(?:add|remove|update|delete|save|write|persist|upsert|create|set|put|patch|insert)\w*\s*\(",
    re.I,
)
_DECISION_BRANCH_CODE_RE = re.compile(
    r"\bthrow\b|\bcatch\b|\breturn\s+(?:null|false|undefined|['\"`]error|new\s+Response\s*\([^)]*[45]\d\d)"
    r"|status\s*\(\s*[45]\d\d|\bstatus\s*:\s*[45]\d\d",
    re.I,
)
_CONDITIONAL_EDGE_LABEL_RE = re.compile(
    r"\b(?:on\s+success|if\s+valid|when\s+valid|if\s+present|when\s+present|if\s+verified|passed|verified)\b",
    re.I,
)
_EXPLICIT_FN_LABEL_RE = re.compile(r"^\s*([A-Za-z_$][\w$]{2,})\s*\(\s*\)\s*$")


def _validate_ai_conceptual_edges(
    spec: Mapping[str, Any],
    node_by_id: Mapping[str, Mapping[str, Any]],
    ev_by_id: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Generic integrity checks for AI-structured conceptual diagrams (zero repo hardcoding).

    Ensures:
    1. Decision nodes and conditional-success steps backed by throw/catch/early-return/4xx/5xx
       code keep >= 2 outgoing branches (never silently drop failure/alternative paths).
    2. Edges claiming persistence/DB mutations cite code that actually performs a mutation.
    3. Distinct explicit ``fnA() -> fnB()`` call edges do not conflate unrelated operations.
    """
    if str(spec.get("source_mode", "")) != "ai_structured":
        return []
    errors: list[str] = []
    edges = spec.get("edges") or []
    outgoing_by_node: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for edge in edges:
        if isinstance(edge, Mapping):
            outgoing_by_node[str(edge.get("from", ""))].append(edge)

    # 1. Decision nodes AND conditional-success nodes with throw/catch/early-return/4xx-5xx
    #    evidence must preserve alternative/failure branches.
    for nid, node in node_by_id.items():
        outgoing = outgoing_by_node.get(nid, ())
        is_conditional = str(node.get("kind", "")) == "decision" or any(
            str(e.get("outcome", "")) == "success"
            or bool(_CONDITIONAL_EDGE_LABEL_RE.search(str(e.get("label", ""))))
            for e in outgoing
        )
        if not is_conditional:
            continue
        ev = ev_by_id.get(str(node.get("citation_id", "")))
        code = str((ev or {}).get("code", ""))
        if code and _DECISION_BRANCH_CODE_RE.search(code) and len(outgoing) < 2:
            errors.append(f"missing_decision_branch:{nid}")

    # 2 & 3. Mutation honesty and explicit function conflation checks.
    for edge in edges:
        if not isinstance(edge, Mapping):
            continue
        src_id, tgt_id = str(edge.get("from", "")), str(edge.get("to", ""))
        src_node, tgt_node = node_by_id.get(src_id), node_by_id.get(tgt_id)
        if not src_node or not tgt_node:
            continue
        tgt_label = str(tgt_node.get("label", ""))
        tgt_kind = str(tgt_node.get("kind", ""))
        edge_cid = str(edge.get("citation_id", ""))
        tgt_cid = str(tgt_node.get("citation_id", ""))
        src_cid = str(src_node.get("citation_id", ""))
        edge_code = str((ev_by_id.get(edge_cid) or {}).get("code", ""))
        tgt_code = str((ev_by_id.get(tgt_cid) or {}).get("code", ""))
        src_code = str((ev_by_id.get(src_cid) or {}).get("code", ""))

        # Never imply validation/decision success triggers a DB/state mutation unless cited code mutates.
        if tgt_kind != "error" and (
            _MUTATION_NODE_RE.search(tgt_label)
            or (tgt_kind == "store" and str(edge.get("outcome", "")) == "success")
        ):
            combined = f"{edge_code}\n{tgt_code}"
            if combined.strip() and not _CODE_MUTATION_RE.search(combined):
                errors.append(f"unverified_mutation_claim:{src_id}->{tgt_id}")

        # Never claim explicit fnA() calls unrelated fnB() across different excerpts without evidence.
        if str(edge.get("relation", "")) == "call" and src_cid != tgt_cid:
            m_src = _EXPLICIT_FN_LABEL_RE.match(str(src_node.get("label", "")))
            m_tgt = _EXPLICIT_FN_LABEL_RE.match(tgt_label)
            if m_src and m_tgt:
                tgt_fn = m_tgt.group(1)
                if not re.search(rf"(?<![.\w$]){re.escape(tgt_fn)}\s*\(", src_code):
                    errors.append(f"unverified_conflated_operation:{src_id}->{tgt_id}")

    return errors


def validate_diagram_ir(
    spec: Mapping[str, Any],
    *,
    verified_edges: Iterable[CrossLayerEdge] = (),
    verified_symbol_edges: Iterable[tuple[str, str, str]] | None = None,
    verified_cross_symbol_edges: Iterable[tuple[str, str, str, str]] | None = None,
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    dtype = str(spec.get("type", ""))
    if dtype not in _VALID_DIAGRAM_TYPES:
        errors.append(f"unsupported_diagram_type:{dtype}")
    grounding = str(spec.get("grounding_kind", "inferred_flow"))
    if grounding not in _VALID_GROUNDING:
        errors.append(f"unsupported_grounding_kind:{grounding}")
    nodes = spec.get("nodes")
    edges = spec.get("edges")
    citations = spec.get("citations")
    if not isinstance(nodes, list) or not nodes or not isinstance(edges, list) or not isinstance(citations, list):
        return False, [*errors, "malformed_diagram_ir"]

    ev_by_id = {str(c["id"]): c for c in citations if isinstance(c, Mapping) and "id" in c}
    node_by_id: dict[str, Mapping[str, Any]] = {}
    for node in nodes:
        if not isinstance(node, Mapping) or "id" not in node:
            errors.append("malformed_node")
            continue
        nid = str(node["id"])
        cid = str(node.get("citation_id", ""))
        if cid not in ev_by_id:
            errors.append(f"node_missing_valid_citation:{nid}")
            continue
        ev = ev_by_id[cid]
        sym = str(node.get("symbol") or "").strip()
        if sym and sym.lower() not in f"{ev.get('symbol_name') or ''} {ev.get('code', '')}".lower():
            errors.append(f"node_symbol_not_in_citation:{nid}:{sym}")
            continue
        node_by_id[nid] = node

    directed_file_edges = {(e.source, e.target): e.kind for e in verified_edges}
    file_edge_kinds: dict[tuple[str, str], set[str]] = defaultdict(set)
    for e in verified_edges:
        file_edge_kinds[(e.source, e.target)].add(e.kind)
    intra_syms = {(p, s.lower(), t.lower()) for p, s, t in (verified_symbol_edges or ())}
    cross_syms = {(sp, ss.lower(), tp, ts.lower()) for sp, ss, tp, ts in (verified_cross_symbol_edges or ())}
    has_cross_sym = verified_cross_symbol_edges is not None

    seen_orders: set[int] = set()
    for edge in edges:
        if not isinstance(edge, Mapping):
            errors.append("malformed_edge")
            continue
        src_id, tgt_id = str(edge.get("from", "")), str(edge.get("to", ""))
        cid = str(edge.get("citation_id", ""))
        rel = str(edge.get("relation", "reference"))
        outcome = str(edge.get("outcome", "normal"))
        if rel not in _VALID_RELATIONS:
            errors.append(f"unsupported_relation:{rel}")
        if outcome not in _VALID_OUTCOMES:
            errors.append(f"unsupported_outcome:{outcome}")
        if src_id not in node_by_id or tgt_id not in node_by_id:
            errors.append(f"dangling_edge:{src_id}->{tgt_id}")
            continue
        if cid not in ev_by_id:
            errors.append(f"edge_missing_valid_citation:{src_id}->{tgt_id}")
            continue
        edge_code = str(ev_by_id[cid].get("code", ""))

        if src_id == tgt_id and not _RETRY_OR_LOOP_RE.search(edge_code):
            errors.append(f"unsupported_self_loop:{src_id}")

        cond = str(edge.get("condition") or "").strip()
        if cond and not _condition_grounded(cond, edge_code):
            errors.append(f"ungrounded_condition:{src_id}->{tgt_id}:{cond}")

        if dtype == "sequence" and "order" in edge and edge["order"] is not None:
            try:
                ord_val = int(edge["order"])
                if ord_val <= 0 or ord_val in seen_orders:
                    errors.append(f"invalid_sequence_order:{ord_val}")
                seen_orders.add(ord_val)
            except (ValueError, TypeError):
                errors.append(f"invalid_sequence_order:{edge['order']}")

        src_node, tgt_node = node_by_id[src_id], node_by_id[tgt_id]
        src_path = str(src_node.get("path") or ev_by_id[str(src_node["citation_id"])].get("path", ""))
        tgt_path = str(tgt_node.get("path") or ev_by_id[str(tgt_node["citation_id"])].get("path", ""))
        src_sym = str(src_node.get("symbol") or "").strip().lower()
        tgt_sym = str(tgt_node.get("symbol") or "").strip().lower()
        bidir = bool(edge.get("bidirectional", False))

        if src_path != tgt_path and dtype not in ("architecture", "er"):
            direct = (src_path, tgt_path) in directed_file_edges or (bidir and (tgt_path, src_path) in directed_file_edges)
            if not direct:
                errors.append(f"unverified_cross_file_edge:{src_path}->{tgt_path}")
                continue
            if rel == "call":
                kinds = file_edge_kinds.get((src_path, tgt_path), set())
                if "call" not in kinds and not (bidir and "call" in file_edge_kinds.get((tgt_path, src_path), set())):
                    errors.append(f"reference_claimed_as_call:{src_path}->{tgt_path}")
                elif has_cross_sym and src_sym and tgt_sym:
                    if (src_path, src_sym, tgt_path, tgt_sym) not in cross_syms:
                        errors.append(f"unverified_cross_file_call:{src_path}:{src_sym}->{tgt_path}:{tgt_sym}")
        elif src_path == tgt_path and rel == "call" and src_sym and tgt_sym and src_sym != tgt_sym:
            if (src_path, src_sym, tgt_sym) not in intra_syms:
                if not re.search(rf"(?<![.\w$]){re.escape(tgt_sym)}\s*\(", edge_code, re.I):
                    errors.append(f"unverified_intra_file_call:{src_sym}->{tgt_sym}")

    errors.extend(_validate_ai_conceptual_edges(spec, node_by_id, ev_by_id))
    return len(errors) == 0, errors


def parse_and_validate_ai_diagram(
    raw_text: str,
    evidence: Iterable[Mapping[str, Any]],
    *,
    section_id: str = "",
    verified_edges: Iterable[CrossLayerEdge] = (),
    verified_symbol_edges: Iterable[tuple[str, str, str]] | None = None,
    verified_cross_symbol_edges: Iterable[tuple[str, str, str, str]] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    try:
        parsed = json.loads(raw_text)
    except (ValueError, TypeError):
        return None, ["invalid_json"]
    if not isinstance(parsed, Mapping):
        return None, ["diagram_must_be_object"]
    spec = {
        "id": _diag_id(section_id or "ai", str(parsed.get("type", "flowchart")), "inferred"),
        "type": str(parsed.get("type", "")),
        "title": str(parsed.get("title") or "Conceptual Flow"),
        "purpose": str(parsed.get("purpose") or "AI-structured conceptual diagram grounded in cited excerpts."),
        "explanation": str(parsed.get("explanation") or "Inferred from static code excerpts (not a runtime trace)."),
        "section_id": section_id,
        "grounding_kind": "inferred_flow",
        "source_mode": "ai_structured",
        "nodes": parsed.get("nodes", []),
        "edges": parsed.get("edges", []),
        "citations": list(evidence),
        "summary_note": "Structured by AI from static source excerpts (not a runtime trace).",
    }
    ok, errors = validate_diagram_ir(
        spec,
        verified_edges=verified_edges,
        verified_symbol_edges=verified_symbol_edges,
        verified_cross_symbol_edges=verified_cross_symbol_edges,
    )
    return (spec, []) if ok else (None, errors)


def build_feature_diagrams(
    report: DiscoveryReport,
    node: FeatureNode,
    index: SQLiteIndex,
    section_plans: Iterable[SectionPlan],
    *,
    chunks: list[Any] | None = None,
    sym_edges: tuple[set[tuple[str, str, str]], set[tuple[str, str, str, str]]] | None = None,
) -> list[dict[str, Any]]:
    """Automatically generate & validate ALL non-trivial, evidence-backed diagrams for one feature."""
    root = Path(report.repository_root)
    if chunks is None:
        with index.snapshot():
            feat_files = set(node.files)
            feat_chunks = [c for c in index.list_chunks() if c.path in feat_files]
    else:
        feat_files = set(node.files)
        feat_chunks = [c for c in chunks if c.path in feat_files]
    intra_syms, cross_syms = sym_edges if sym_edges is not None else extract_symbol_edges(index)
    sec_by_kind = {s.kind: s.section_id for s in section_plans}

    diagrams: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _keep(diag: dict[str, Any] | None) -> None:
        if diag is None or diag["id"] in seen_ids:
            return
        ok, _errs = validate_diagram_ir(
            diag,
            verified_edges=report.cross_layer_edges,
            verified_symbol_edges=intra_syms,
            verified_cross_symbol_edges=cross_syms if diag["type"] in ("sequence", "dependency") else None,
        )
        if ok:
            seen_ids.add(diag["id"])
            diagrams.append(diag)

    dep_diag = build_dependency_diagram(report, node, root, section_id=sec_by_kind.get("responsibilities", ""))
    _keep(dep_diag)
    # Skip redundant mini-architecture boxes when dependency view already covers a 1-2 layer feature.
    feat_layers = {report.file_layers.get(f, "logic") for f in node.files}
    if dep_diag is None or len(feat_layers) >= 3:
        _keep(build_architecture_diagram(report, node, root, section_id=sec_by_kind.get("architecture") or sec_by_kind.get("responsibilities", "")))
    if "database" in sec_by_kind:
        # Feature pages get filtered entity ER; complete ER lives on Data Layer overview!
        _keep(build_er_diagram(report, node, root, section_id=sec_by_kind["database"], feature_only=True))
    if "workflows" in sec_by_kind:
        _keep(build_sequence_diagram(report, node, root, section_id=sec_by_kind["workflows"]))
    _keep(build_flowchart_diagram(node, feat_chunks, section_id=sec_by_kind.get("workflows") or sec_by_kind.get("responsibilities", "")))
    if "business_rules" in sec_by_kind or "error_handling" in sec_by_kind:
        _keep(build_decision_diagram(node, feat_chunks, section_id=sec_by_kind.get("business_rules") or sec_by_kind["error_handling"]))
    if "data_flow" in sec_by_kind:
        _keep(build_dataflow_diagram(node, feat_chunks, section_id=sec_by_kind["data_flow"], verified_edges=report.cross_layer_edges))
    _keep(build_state_diagram(node, root, section_id=sec_by_kind.get("data_flow") or sec_by_kind.get("workflows", "")))

    return diagrams
