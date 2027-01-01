"""Source-grounded, repository-agnostic diagram IR generation & validation (Phase DW-3).

Supports all 8 planned diagram types with automatic evidence-based selection:
1. ``dependency``   - module imports, re-exports, HTTP route & cross-feature links (static_verified)
2. ``architecture`` - multi-layer swimlane view derived from real file layers (static_verified)
3. ``er``           - entity-relationship graph from .prisma / .sql / .graphql (static_verified)
4. ``flowchart``    - ordered execution path with success/failure/branch paths (ast_verified)
5. ``sequence``     - multi-participant ordered call / HTTP / schema flow (ast_verified)
6. ``decision``     - guard/validation/branch conditions & outcomes (ast_verified)
7. ``dataflow``     - input -> transform -> read/write/state pipeline (ast_verified)
8. ``state``        - finite state/status literals & observed transitions (ast_verified)

Hard invariants:
- Zero repository-, domain-, or filename-specific rules.
- Explicitly distinguishes ``import``, ``call``, ``reference``, ``http_route``, ``schema_ref``,
  ``fk``, ``branch``, ``transition``, ``data_read``, ``data_write``, and ``inferred_step``.
  A ``reference`` or ``import`` alone is NEVER labeled as an execution ``call``.
- Never invents workflows, database relationships, foreign keys, conditions, or sequences.
- Every node & edge carries a valid ``citation_id`` pointing at exact source evidence.
- Strict validator rejects unverified edges, reversed directions, invented conditions,
  reference-as-call promotions, and unsupported self-loops.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any, Literal

from importtrail.ml.models import Chunk
from importtrail.rag.qa import _clean_for_llm
from importtrail.rag.storage import SQLiteIndex
from importtrail.rag.wiki_discover import CrossLayerEdge, DiscoveryReport, FeatureNode, LayerName
from importtrail.rag.wiki_sections import DiagramType, SectionPlan, extract_symbol_edges

GroundingKind = Literal["static_verified", "ast_verified", "inferred_flow"]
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
_VALID_GROUNDING = frozenset({"static_verified", "ast_verified", "inferred_flow"})
_VALID_RELATIONS = frozenset(
    {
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
    }
)
_VALID_OUTCOMES = frozenset({"normal", "success", "failure", "branch"})
_LAYER_ORDER: dict[str, int] = {
    "ui": 0,
    "cli": 0,
    "http": 1,
    "logic": 2,
    "data": 3,
    "infra": 4,
}
_LAYER_TITLES: dict[str, str] = {
    "ui": "User Interface",
    "cli": "CLI Entry",
    "http": "HTTP / API Layer",
    "logic": "Core Logic",
    "data": "Data & Schema",
    "infra": "Infrastructure",
}
_MAX_DIAGRAM_NODES = 14
_MAX_DIAGRAM_EDGES = 24
_MAX_FLOW_STEPS = 10
_MAX_SOURCE_CHARS = 120_000

# --- Generic source-pattern extractors (language-agnostic JS/TS/Python) ------------------------

_IF_RE = re.compile(r"^\s*(?:else\s+)?if\s*\(([^)]{2,120})\)\s*(.*)$")
_PY_IF_RE = re.compile(r"^\s*(?:elif|if)\s+([^:]{2,120}):\s*(.*)$")
_CATCH_RE = re.compile(r"^\s*(?:\}\s*)?catch\s*(?:\(([^)]*)\))?\s*\{|^\s*except\b([^:]*):")
_THROW_RE = re.compile(r"\b(?:throw\s+new\s+(\w+)|raise\s+(\w+)|status\(\s*([45]\d\d)|NextResponse\.json\([^)]*status:\s*([45]\d\d))")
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

# Finite state/status extractors (generic across TS/JS/Python).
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

# Schema ER extractors.
_PRISMA_MODEL_RE = re.compile(r"^\s*model\s+(\w+)\s*\{([\s\S]*?)^\s*\}", re.M)
_PRISMA_FIELD_RE = re.compile(r"^\s*(\w+)\s+(\w+)(\[\]|\?)?\s*(.*)$")
_PRISMA_REL_RE = re.compile(r"@relation\s*\(([^)]*)\)")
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
_GQL_TYPE_RE = re.compile(r"^\s*type\s+(\w+)\s*(?:implements\s+[\w\s,&]+)?\{([\s\S]*?)^\s*\}", re.M)


def _diag_id(feature_id: str, dtype: str, suffix: str = "") -> str:
    seed = f"{feature_id}:{dtype}:{suffix}"
    return f"diag-{dtype}-{sha256(seed.encode('utf-8')).hexdigest()[:8]}"


def _short_label(path: str, *, include_parent: bool = True) -> str:
    p = PurePosixPath(path.replace("\\", "/"))
    if include_parent and len(p.parts) >= 2:
        return f"{p.parts[-2]}/{p.name}"
    return p.name


def _clip(text: str, limit: int = 44) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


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


# --- 1. Dependency diagram (static_verified) ---------------------------------------------------


def build_dependency_diagram(
    report: DiscoveryReport,
    node: FeatureNode,
    root: Path,
    *,
    section_id: str = "",
) -> dict[str, Any] | None:
    """Build a static module dependency diagram distinguishing import/call/http_route/schema_ref."""
    member_set = set(node.files)
    include_set = member_set | set(node.shared_files)
    edges_in = [
        e for e in report.cross_layer_edges if e.source in include_set and e.target in include_set
    ]
    if not edges_in:
        return None

    # Prefer verified call/http_route/schema_ref over plain import when deduplicating same pair.
    kind_rank = {"call": 0, "http_route": 1, "schema_ref": 2, "reexport": 3, "middleware": 4, "import": 5}
    best_by_pair: dict[tuple[str, str], CrossLayerEdge] = {}
    for e in sorted(edges_in, key=lambda x: (kind_rank.get(x.kind, 9), x.source, x.target)):
        best_by_pair.setdefault((e.source, e.target), e)
    chosen = list(best_by_pair.values())[:_MAX_DIAGRAM_EDGES]

    # Bound nodes deterministically by degree while prioritizing feature-owned files.
    degree: dict[str, int] = defaultdict(int)
    for e in chosen:
        degree[e.source] += 1
        degree[e.target] += 1
    ranked_files = sorted(degree, key=lambda p: (p not in member_set, -degree[p], p))[:_MAX_DIAGRAM_NODES]
    kept = set(ranked_files)
    chosen = [e for e in chosen if e.source in kept and e.target in kept]
    if not chosen:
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
            ev_list,
            ev_map,
            path=path,
            start_line=1,
            end_line=min(max(len(lines), 1), 12),
            symbol=None,
            code=_slice_code(lines, 1, 12),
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
            ev_list,
            ev_map,
            path=e.source,
            start_line=max(1, ln - 1),
            end_line=min(max(len(src_lines), 1), ln + 1),
            symbol=e.detail if e.kind == "call" and e.detail else None,
            code=snippet or f"{e.source} -> {e.target}",
        )
        label = (
            f"calls {e.detail}()" if e.kind == "call" and e.detail
            else (e.detail if e.kind == "http_route" and e.detail else e.kind.replace("_", " "))
        )
        edges.append(
            {
                "id": f"e{idx}",
                "from": node_id_by_path[e.source],
                "to": node_id_by_path[e.target],
                "label": _clip(label, 32),
                "relation": e.kind if e.kind in _VALID_RELATIONS else "import",
                "outcome": "normal",
                "line": ln,
                "citation_id": cid,
            }
        )

    has_calls = any(e["relation"] == "call" for e in edges)
    return {
        "id": _diag_id(node.id, "dependency", section_id),
        "type": "dependency",
        "title": f"{node.title} — Dependencies",
        "section_id": section_id,
        "grounding_kind": "ast_verified" if has_calls else "static_verified",
        "source_mode": "deterministic",
        "nodes": nodes,
        "edges": edges,
        "citations": ev_list,
        "summary_note": "Solid arrows indicate verified calls or HTTP routes; dashed arrows indicate static imports or references.",
    }


# --- 2. Architecture diagram (static_verified) -------------------------------------------------


def build_architecture_diagram(
    report: DiscoveryReport,
    node: FeatureNode | None,
    root: Path,
    *,
    section_id: str = "",
) -> dict[str, Any] | None:
    """Build a layered architecture swimlane diagram from verified cross-layer edges."""
    if node is not None:
        scope = set(node.files) | set(node.shared_files)
        edges_in = [e for e in report.cross_layer_edges if e.source in scope and e.target in scope]
        title = f"{node.title} — Layer Architecture"
        seed = node.id
    else:
        edges_in = list(report.cross_layer_edges)
        title = "Repository Layer Architecture"
        seed = "repo"

    active_layers = sorted(
        {e.source_layer for e in edges_in} | {e.target_layer for e in edges_in},
        key=lambda l: (_LAYER_ORDER.get(l, 9), l),
    )
    if len(active_layers) < 2:
        return None

    # Aggregate edges between distinct layers so the overview stays crisp and readable.
    by_layer_pair: dict[tuple[str, str], list[CrossLayerEdge]] = defaultdict(list)
    rep_file_by_layer: dict[str, str] = {}
    for e in edges_in:
        rep_file_by_layer.setdefault(e.source_layer, e.source)
        rep_file_by_layer.setdefault(e.target_layer, e.target)
        if e.source_layer != e.target_layer:
            by_layer_pair[(e.source_layer, e.target_layer)].append(e)
    if not by_layer_pair:
        return None

    # Count files per layer inside scope.
    files_per_layer: dict[str, set[str]] = defaultdict(set)
    for e in edges_in:
        files_per_layer[e.source_layer].add(e.source)
        files_per_layer[e.target_layer].add(e.target)

    ev_list: list[dict[str, Any]] = []
    ev_map: dict[tuple[str, int, int, str], str] = {}
    nodes: list[dict[str, Any]] = []
    layer_nid: dict[str, str] = {}
    for idx, layer in enumerate(active_layers, start=1):
        rep = rep_file_by_layer[layer]
        lines = _read_source_lines(root, rep)
        cid = _make_citation(
            ev_list, ev_map, path=rep, start_line=1, end_line=min(max(len(lines), 1), 6), symbol=None, code=_slice_code(lines, 1, 6)
        )
        nid = f"layer-{layer}"
        layer_nid[layer] = nid
        count = len(files_per_layer[layer])
        nodes.append(
            {
                "id": nid,
                "label": f"{_LAYER_TITLES.get(layer, layer.title())} ({count}f)",
                "kind": "layer",
                "layer": layer,
                "path": rep,
                "line": 1,
                "citation_id": cid,
            }
        )

    edges: list[dict[str, Any]] = []
    for idx, ((sl, tl), group) in enumerate(sorted(by_layer_pair.items()), start=1):
        sample = group[0]
        src_lines = _read_source_lines(root, sample.source)
        ln = sample.line or 1
        cid = _make_citation(
            ev_list,
            ev_map,
            path=sample.source,
            start_line=max(1, ln - 1),
            end_line=min(max(len(src_lines), 1), ln + 1),
            symbol=sample.detail if sample.kind == "call" and sample.detail else None,
            code=_slice_code(src_lines, max(1, ln - 1), min(max(len(src_lines), 1), ln + 1)),
        )
        kinds = sorted({g.kind for g in group})
        dominant = "call" if "call" in kinds else ("http_route" if "http_route" in kinds else ("schema_ref" if "schema_ref" in kinds else "import"))
        edges.append(
            {
                "id": f"ae{idx}",
                "from": layer_nid[sl],
                "to": layer_nid[tl],
                "label": f"{len(group)} {dominant.replace('_', ' ')}" + ("s" if len(group) > 1 else ""),
                "relation": dominant,
                "outcome": "normal",
                "line": ln,
                "citation_id": cid,
            }
        )

    return {
        "id": _diag_id(seed, "architecture", section_id),
        "type": "architecture",
        "title": title,
        "section_id": section_id,
        "grounding_kind": "static_verified",
        "source_mode": "deterministic",
        "nodes": nodes,
        "edges": edges,
        "citations": ev_list,
        "summary_note": "Aggregated from verified file layers, imports, calls, HTTP routes, and schema references.",
    }


# --- 3. Entity-Relationship (ER) diagram (static_verified) -------------------------------------


def _parse_schema_entities_and_fks(
    schema_paths: Iterable[str],
    root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse real models/tables/types and explicit FK/relation references from schema files."""
    entities: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []
    known_names: set[str] = set()
    pending_rels: list[tuple[str, str, str, str, int, str]] = []  # (src, tgt, label, path, line, code)

    for rel_path in sorted(schema_paths):
        lines = _read_source_lines(root, rel_path)
        text = "\n".join(lines)
        suffix = PurePosixPath(rel_path.lower()).suffix

        if suffix == ".prisma":
            for m in _PRISMA_MODEL_RE.finditer(text):
                name = m.group(1)
                body = m.group(2)
                start_line = text[: m.start()].count("\n") + 1
                known_names.add(name)
                attrs: list[dict[str, Any]] = []
                for offset, raw_line in enumerate(body.splitlines(), start=1):
                    stripped = raw_line.strip()
                    if not stripped or stripped.startswith("//") or stripped.startswith("@@"):
                        continue
                    fm = _PRISMA_FIELD_RE.match(raw_line)
                    if not fm:
                        continue
                    fname, ftype, mod, rest = fm.groups()
                    is_pk = "@id" in rest
                    is_fk = "@relation" in rest or (ftype[0].isupper() and ftype not in ("String", "Int", "Float", "Boolean", "DateTime", "Json", "Bytes", "BigInt", "Decimal"))
                    attrs.append({"name": fname, "type": f"{ftype}{mod or ''}", "pk": is_pk, "fk": is_fk})
                    if "@relation" in rest:
                        card = "1:N" if mod == "[]" else ("0..1:1" if mod == "?" else "N:1")
                        pending_rels.append((name, ftype, f"{fname} ({card})", rel_path, start_line + offset, stripped))
                    elif is_fk and ftype != name:
                        card = "1:N" if mod == "[]" else "N:1"
                        pending_rels.append((name, ftype, f"{fname} ({card})", rel_path, start_line + offset, stripped))
                entities.append({"name": name, "path": rel_path, "line": start_line, "attributes": attrs[:10], "code": m.group(0)[:1200]})

        elif suffix == ".sql":
            for m in _SQL_TABLE_RE.finditer(text):
                name = m.group(1)
                body = m.group(2)
                start_line = text[: m.start()].count("\n") + 1
                known_names.add(name)
                attrs = []
                for offset, raw_line in enumerate(body.splitlines(), start=1):
                    stripped = raw_line.strip().rstrip(",")
                    if not stripped or stripped.startswith("--"):
                        continue
                    fk_m = _SQL_FK_RE.search(stripped)
                    if fk_m:
                        col, ref_tbl, ref_col = fk_m.groups()
                        pending_rels.append((name, ref_tbl, f"{col} -> {ref_col}", rel_path, start_line + offset, stripped))
                        continue
                    inline_fk = _SQL_INLINE_FK_RE.match(stripped)
                    if inline_fk:
                        col, ctype, ref_tbl = inline_fk.groups()
                        attrs.append({"name": col, "type": ctype, "pk": "PRIMARY KEY" in stripped.upper(), "fk": True})
                        pending_rels.append((name, ref_tbl, col, rel_path, start_line + offset, stripped))
                        continue
                    if stripped.upper().startswith(("PRIMARY ", "UNIQUE ", "CHECK ", "CONSTRAINT ", "KEY ", "INDEX ")):
                        continue
                    parts = stripped.split()
                    if len(parts) >= 2:
                        col = parts[0].strip('"`[]')
                        attrs.append({"name": col, "type": parts[1], "pk": "PRIMARY KEY" in stripped.upper(), "fk": False})
                entities.append({"name": name, "path": rel_path, "line": start_line, "attributes": attrs[:10], "code": m.group(0)[:1200]})

        elif suffix in (".graphql", ".gql"):
            for m in _GQL_TYPE_RE.finditer(text):
                name = m.group(1)
                body = m.group(2)
                start_line = text[: m.start()].count("\n") + 1
                if name in ("Query", "Mutation", "Subscription"):
                    continue
                known_names.add(name)
                attrs = []
                for offset, raw_line in enumerate(body.splitlines(), start=1):
                    stripped = raw_line.strip()
                    if not stripped or stripped.startswith("#") or ":" not in stripped:
                        continue
                    fname, ftype = [p.strip() for p in stripped.split(":", 1)]
                    base_type = re.sub(r"[\[\]!]", "", ftype).strip()
                    is_pk = fname.lower() == "id"
                    is_ref = base_type and base_type[0].isupper() and base_type not in ("ID", "String", "Int", "Float", "Boolean")
                    attrs.append({"name": fname, "type": ftype, "pk": is_pk, "fk": bool(is_ref)})
                    if is_ref:
                        pending_rels.append((name, base_type, fname, rel_path, start_line + offset, stripped))
                entities.append({"name": name, "path": rel_path, "line": start_line, "attributes": attrs[:10], "code": m.group(0)[:1200]})

    seen_rel: set[tuple[str, str, str]] = set()
    for src, tgt, lbl, rel_path, ln, code in pending_rels:
        if src in known_names and tgt in known_names and src != tgt:
            key = (src, tgt, lbl)
            if key not in seen_rel:
                seen_rel.add(key)
                relations.append({"from": src, "to": tgt, "label": lbl, "path": rel_path, "line": ln, "code": code})

    return entities, relations


def build_er_diagram(
    report: DiscoveryReport,
    node: FeatureNode,
    root: Path,
    *,
    section_id: str = "",
) -> dict[str, Any] | None:
    """Build a static ER diagram from actual .prisma / .sql / .graphql schema files."""
    member_set = set(node.files) | set(node.shared_files)
    linked_schemas = sorted(
        {p for p in member_set if p in report.schema_entities}
        | {e.target for e in report.cross_layer_edges if e.kind == "schema_ref" and e.source in member_set}
    )
    if not linked_schemas:
        return None

    entities, relations = _parse_schema_entities_and_fks(linked_schemas, root)
    if len(entities) < 2:
        return None

    # Keep connected entities first, capped cleanly for readability.
    rel_deg: dict[str, int] = defaultdict(int)
    for r in relations:
        rel_deg[r["from"]] += 1
        rel_deg[r["to"]] += 1
    ranked = sorted(entities, key=lambda e: (-rel_deg[e["name"]], e["name"]))[:_MAX_DIAGRAM_NODES]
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
                "line": rel["line"],
                "citation_id": cid,
            }
        )

    return {
        "id": _diag_id(node.id, "er", section_id),
        "type": "er",
        "title": f"{node.title} — Entity Relationships",
        "section_id": section_id,
        "grounding_kind": "static_verified",
        "source_mode": "deterministic",
        "nodes": nodes,
        "edges": edges,
        "citations": ev_list,
        "summary_note": "Extracted directly from schema declarations and explicit foreign-key / relation definitions.",
    }


# --- 4. Execution Flowchart (ast_verified) -----------------------------------------------------


def _pick_flow_chunk(chunks: Iterable[Chunk], member_set: set[str]) -> Chunk | None:
    """Choose the richest production function/handler chunk for control-flow extraction."""
    candidates = [
        c for c in chunks
        if c.path in member_set and c.kind != "module" and c.name and (c.end_line - c.start_line) >= 5
    ]
    if not candidates:
        candidates = [c for c in chunks if c.path in member_set and (c.end_line - c.start_line) >= 6]
    if not candidates:
        return None

    def score(chunk: Chunk) -> tuple[int, int, str]:
        branches = sum(1 for ln in chunk.text.splitlines() if _IF_RE.match(ln) or _PY_IF_RE.match(ln) or _CATCH_RE.match(ln))
        calls = len(_CALL_EXPR_RE.findall(chunk.text))
        throws = len(_THROW_RE.findall(chunk.text))
        return (-(branches * 3 + throws * 3 + min(calls, 8)), -(chunk.end_line - chunk.start_line), chunk.path)

    return sorted(candidates, key=score)[0]


def build_flowchart_diagram(
    node: FeatureNode,
    chunks: Iterable[Chunk],
    *,
    section_id: str = "",
) -> dict[str, Any] | None:
    """Build an ordered execution flowchart showing real branches, calls, success & failure paths."""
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
                "label": _clip(label, 48),
                "kind": kind,
                "symbol": symbol or chunk.name,
                "path": chunk.path,
                "line": line_no,
                "citation_id": cid,
            }
        )
        return nid

    start_id = add_node(f"Enter {chunk.name or PurePosixPath(chunk.path).name}", "fn", chunk.start_line, "\n".join(lines[:3]))
    prev_id = start_id
    order = 1
    seen_steps: set[str] = set()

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
            cond = _clip(if_m.group(1), 38)
            tail = if_m.group(2).strip()
            key = f"if:{cond}"
            if key in seen_steps:
                continue
            seen_steps.add(key)
            dec_id = add_node(f"Check: {cond}", "decision", line_no, window)
            edges.append(
                {
                    "id": f"fe{len(edges) + 1}",
                    "from": prev_id,
                    "to": dec_id,
                    "label": "next",
                    "relation": "branch",
                    "outcome": "normal",
                    "order": order,
                    "line": line_no,
                    "citation_id": nodes[-1]["citation_id"],
                }
            )
            order += 1
            throw_m = _THROW_RE.search(window)
            if throw_m:
                err_name = next((g for g in throw_m.groups() if g), "Error")
                err_label = f"HTTP {err_name}" if err_name.isdigit() else f"Fail: {err_name}"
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
                    "order": order,
                    "line": line_no,
                    "citation_id": nodes[-1]["citation_id"],
                }
            )
            order += 1
            continue

        # Capture meaningful direct calls.
        calls = [c for c in _CALL_EXPR_RE.findall(stripped) if c not in _NON_CALL_KEYWORDS]
        if calls:
            callee = calls[0]
            key = f"call:{callee}"
            if key not in seen_steps:
                seen_steps.add(key)
                step_id = add_node(f"Call {callee}()", "service", line_no, window)
                edges.append(
                    {
                        "id": f"fe{len(edges) + 1}",
                        "from": prev_id,
                        "to": step_id,
                        "label": f"{callee}()",
                        "relation": "call",
                        "outcome": "normal",
                        "order": order,
                        "line": line_no,
                        "citation_id": nodes[-1]["citation_id"],
                    }
                )
                order += 1
                prev_id = step_id
                continue

        ret_m = _RETURN_RE.match(raw_line)
        if ret_m and len(nodes) >= 2:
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
                    "order": order,
                    "line": line_no,
                    "citation_id": nodes[-1]["citation_id"],
                }
            )
            break

    if len(nodes) < 3 or len(edges) < 2:
        return None

    return {
        "id": _diag_id(node.id, "flowchart", f"{section_id}:{chunk.name}"),
        "type": "flowchart",
        "title": f"{chunk.name or node.title} — Execution Flow",
        "section_id": section_id,
        "grounding_kind": "ast_verified",
        "source_mode": "deterministic",
        "nodes": nodes,
        "edges": edges,
        "citations": ev_list,
        "summary_note": f"Extracted from {chunk.path}:L{chunk.start_line}-L{chunk.end_line} showing observed calls, conditions, success, and failure paths.",
    }


# --- 5. Sequence Diagram (ast_verified) --------------------------------------------------------


def build_sequence_diagram(
    report: DiscoveryReport,
    node: FeatureNode,
    root: Path,
    *,
    section_id: str = "",
) -> dict[str, Any] | None:
    """Build an ordered sequence diagram when >= 3 participants have verified directed edges."""
    scope = set(node.files) | set(node.shared_files)
    # Prioritize true runtime relationships: http_route -> call -> schema_ref.
    priority = {"http_route": 0, "call": 1, "schema_ref": 2, "import": 3}
    relevant = [
        e for e in report.cross_layer_edges
        if e.source in scope and e.target in scope and e.kind in ("http_route", "call", "schema_ref")
    ]
    if len(relevant) < 2:
        return None

    # Order participants left-to-right by architectural layer.
    participants_set = {e.source for e in relevant} | {e.target for e in relevant}
    if len(participants_set) < 3:
        return None

    ordered_paths = sorted(
        participants_set,
        key=lambda p: (_LAYER_ORDER.get(report.file_layers.get(p, "logic"), 9), p not in set(node.files), p),
    )[:8]
    kept = set(ordered_paths)
    ordered_edges = sorted(
        (e for e in relevant if e.source in kept and e.target in kept),
        key=lambda e: (priority.get(e.kind, 9), _LAYER_ORDER.get(e.source_layer, 9), e.line or 0, e.source, e.target),
    )[:12]
    if len(ordered_edges) < 2:
        return None
    # Prune idle participants that are not referenced by any kept message.
    used_participants = {e.source for e in ordered_edges} | {e.target for e in ordered_edges}
    ordered_paths = [p for p in ordered_paths if p in used_participants]
    if len(ordered_paths) < 3:
        return None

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
    for order, e in enumerate(ordered_edges, start=1):
        src_lines = _read_source_lines(root, e.source)
        ln = e.line or 1
        cid = _make_citation(
            ev_list,
            ev_map,
            path=e.source,
            start_line=max(1, ln - 1),
            end_line=min(max(len(src_lines), 1), ln + 1),
            symbol=e.detail if e.kind == "call" and e.detail else None,
            code=_slice_code(src_lines, max(1, ln - 1), min(max(len(src_lines), 1), ln + 1)),
        )
        lbl = (
            e.detail if e.kind == "http_route" and e.detail
            else (f"{e.detail}()" if e.kind == "call" and e.detail else "references schema")
        )
        edges.append(
            {
                "id": f"s{order}",
                "from": nid_by_path[e.source],
                "to": nid_by_path[e.target],
                "label": _clip(lbl, 34),
                "relation": e.kind if e.kind in _VALID_RELATIONS else "reference",
                "outcome": "normal",
                "order": order,
                "line": ln,
                "citation_id": cid,
            }
        )

    return {
        "id": _diag_id(node.id, "sequence", section_id),
        "type": "sequence",
        "title": f"{node.title} — Interaction Sequence",
        "section_id": section_id,
        "grounding_kind": "ast_verified",
        "source_mode": "deterministic",
        "nodes": nodes,
        "edges": edges,
        "citations": ev_list,
        "summary_note": "Ordering reflects architectural layer & source line position across verified calls, HTTP routes, and schema links (not a runtime trace).",
    }


# --- 6. Decision Tree (ast_verified) -----------------------------------------------------------


def build_decision_diagram(
    node: FeatureNode,
    chunks: Iterable[Chunk],
    *,
    section_id: str = "",
) -> dict[str, Any] | None:
    """Build a decision tree from real guard clauses inside a single file (no fake cross-file else chains)."""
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
                by_file[chunk.path].append((chunk, chunk.start_line + offset, cond, f"Return {_clip(m.group(2).strip()[7:], 24)}", window, "success"))

    # Select the file with the richest verified guard/validation branches so every edge is real.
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
        ev_list, ev_map, path=first_chunk.path, start_line=first_chunk.start_line, end_line=min(first_chunk.end_line, first_chunk.start_line + 3), symbol=first_chunk.name, code="\n".join(first_chunk.text.splitlines()[:4])
    )
    root_id = "d0"
    nodes.append(
        {
            "id": root_id,
            "label": f"{_short_label(chosen_path)} Guards",
            "kind": "fn",
            "path": chosen_path,
            "line": first_chunk.start_line,
            "citation_id": root_cid,
        }
    )

    prev_id = root_id
    for idx, (chunk, line_no, cond, out_lbl, window, outcome) in enumerate(branches, start=1):
        cid = _make_citation(
            ev_list, ev_map, path=chunk.path, start_line=line_no, end_line=min(chunk.end_line, line_no + 3), symbol=chunk.name, code=window
        )
        dec_id = f"d{idx}"
        res_id = f"r{idx}"
        nodes.append({"id": dec_id, "label": cond, "kind": "decision", "symbol": chunk.name, "path": chunk.path, "line": line_no, "citation_id": cid})
        nodes.append({"id": res_id, "label": out_lbl, "kind": "error" if outcome == "failure" else "service", "symbol": chunk.name, "path": chunk.path, "line": line_no, "citation_id": cid})
        edges.append(
            {
                "id": f"de_next_{idx}",
                "from": prev_id,
                "to": dec_id,
                "label": "check" if idx == 1 else "else",
                "relation": "branch",
                "outcome": "normal",
                "order": idx,
                "line": line_no,
                "citation_id": cid,
            }
        )
        edges.append(
            {
                "id": f"de_out_{idx}",
                "from": dec_id,
                "to": res_id,
                "label": "true",
                "relation": "branch",
                "outcome": outcome,
                "condition": cond,
                "order": idx,
                "line": line_no,
                "citation_id": cid,
            }
        )
        prev_id = dec_id

    pass_id = "r_ok"
    nodes.append(
        {
            "id": pass_id,
            "label": "All checks passed",
            "kind": "service",
            "path": chosen_path,
            "line": first_chunk.start_line,
            "citation_id": root_cid,
        }
    )
    edges.append(
        {
            "id": "de_pass",
            "from": prev_id,
            "to": pass_id,
            "label": "else",
            "relation": "branch",
            "outcome": "success",
            "order": len(branches) + 1,
            "line": first_chunk.start_line,
            "citation_id": root_cid,
        }
    )

    return {
        "id": _diag_id(node.id, "decision", f"{section_id}:{chosen_path}"),
        "type": "decision",
        "title": f"{_short_label(chosen_path)} — Validation & Decisions",
        "section_id": section_id,
        "grounding_kind": "ast_verified",
        "source_mode": "deterministic",
        "nodes": nodes,
        "edges": edges,
        "citations": ev_list,
        "summary_note": f"Decision conditions and outcomes extracted verbatim from {chosen_path}.",
    }


# --- 7. Data Flow Diagram (ast_verified) -------------------------------------------------------


def build_dataflow_diagram(
    node: FeatureNode,
    chunks: Iterable[Chunk],
    *,
    section_id: str = "",
    verified_edges: Iterable[CrossLayerEdge] = (),
) -> dict[str, Any] | None:
    """Build an input -> transform -> store/output pipeline grounded strictly in real edges."""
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

    stages = [s for s in (reads, transforms, writes) if s]
    if len(stages) < 2:
        return None

    ev_list: list[dict[str, Any]] = []
    ev_map: dict[tuple[str, int, int, str], str] = {}
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    def _add_stage(items: list[tuple[Chunk, int, str]], prefix: str, kind: NodeKind) -> list[str]:
        ids: list[str] = []
        for idx, (chunk, ln, text) in enumerate(items, start=1):
            nid = f"{prefix}{idx}"
            cid = _make_citation(ev_list, ev_map, path=chunk.path, start_line=ln, end_line=ln, symbol=chunk.name, code=text)
            label = f"{chunk.name or PurePosixPath(chunk.path).name}: {_clip(text, 28)}"
            nodes.append({"id": nid, "label": label, "kind": kind, "symbol": chunk.name, "path": chunk.path, "line": ln, "citation_id": cid})
            ids.append(nid)
        return ids

    read_ids = _add_stage(reads, "in", "actor")
    tf_ids = _add_stage(transforms, "tf", "service")
    wr_ids = _add_stage(writes, "out", "store")
    node_by_id = {n["id"]: n for n in nodes}

    def _connect(srcs: list[str], tgts: list[str], rel: RelationKind, label: str) -> None:
        if not srcs or not tgts:
            return
        for s in srcs:
            s_node = node_by_id[s]
            # Connect ONLY within the same file OR along a real directed CrossLayerEdge!
            for t in tgts:
                t_node = node_by_id[t]
                if s_node["path"] == t_node["path"] or (s_node["path"], t_node["path"]) in edge_pairs:
                    edges.append(
                        {
                            "id": f"df{len(edges) + 1}",
                            "from": s,
                            "to": t,
                            "label": label,
                            "relation": rel,
                            "outcome": "normal",
                            "line": s_node["line"],
                            "citation_id": s_node["citation_id"],
                        }
                    )
                    break

    if read_ids and tf_ids:
        _connect(read_ids, tf_ids, "data_read", "reads")
    if tf_ids and wr_ids:
        _connect(tf_ids, wr_ids, "data_write", "writes")
    if read_ids and wr_ids and not edges:
        _connect(read_ids, wr_ids, "data_write", "persists")
    if not edges:
        return None

    # Drop orphan nodes that have no verified incoming/outgoing dataflow edge.
    connected = {e["from"] for e in edges} | {e["to"] for e in edges}
    nodes = [n for n in nodes if n["id"] in connected]

    return {
        "id": _diag_id(node.id, "dataflow", section_id),
        "type": "dataflow",
        "title": f"{node.title} — Data Flow",
        "section_id": section_id,
        "grounding_kind": "ast_verified",
        "source_mode": "deterministic",
        "nodes": nodes,
        "edges": edges,
        "citations": ev_list,
        "summary_note": "Input reads, transforms, and writes connected only within the same file or along verified directed module edges.",
    }


# --- 8. State Transition Diagram (ast_verified) ------------------------------------------------


def build_state_diagram(
    node: FeatureNode,
    root: Path,
    *,
    section_id: str = "",
) -> dict[str, Any] | None:
    """Build a finite state transition diagram ONLY when explicit states & transitions exist."""
    declared_states: dict[str, tuple[str, int, str]] = {}  # state -> (path, line, code)
    state_name = ""

    for rel_path in sorted(node.files):
        lines = _read_source_lines(root, rel_path)
        text = "\n".join(lines)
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

    # Find observed transitions inside the same function/block using declared states ONLY.
    transitions: list[tuple[str, str, str, int, str]] = []  # (from_state, to_state, path, line, code)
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
        # Secondary sequential transition scan inside the same file only for adjacent distinct assignments.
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
            {
                "id": nid,
                "label": st,
                "kind": "error" if st in ("error", "failed", "rejected", "cancelled") else "state",
                "symbol": state_name or None,
                "path": path,
                "line": ln,
                "citation_id": cid,
            }
        )

    edges: list[dict[str, Any]] = []
    for idx, (s1, s2, path, ln, code) in enumerate(transitions[:_MAX_DIAGRAM_EDGES], start=1):
        if s1 not in nid_by_state or s2 not in nid_by_state:
            continue
        cid = _make_citation(ev_list, ev_map, path=path, start_line=ln, end_line=ln, symbol=None, code=code)
        outcome: OutcomeKind = "failure" if s2 in ("error", "failed", "rejected", "cancelled") else "normal"
        edges.append(
            {
                "id": f"tr{idx}",
                "from": nid_by_state[s1],
                "to": nid_by_state[s2],
                "label": f"-> {s2}",
                "relation": "transition",
                "outcome": outcome,
                "line": ln,
                "citation_id": cid,
            }
        )

    if not edges:
        return None

    return {
        "id": _diag_id(node.id, "state", section_id),
        "type": "state",
        "title": f"{state_name or node.title} — State Transitions",
        "section_id": section_id,
        "grounding_kind": "ast_verified",
        "source_mode": "deterministic",
        "nodes": nodes,
        "edges": edges,
        "citations": ev_list,
        "summary_note": "States extracted from declared unions/enums and transitions observed in assignments or switch cases.",
    }


# --- Unified strict validator for ALL 8 diagram types & mocked/AI specs ------------------------


def _condition_grounded(condition: str, code: str) -> bool:
    """Verify key tokens of a claimed edge condition actually appear in the cited code."""
    cond_clean = condition.strip()
    if not cond_clean:
        return True
    code_low = code.lower()
    if cond_clean.lower() in code_low:
        return True
    tokens = [t.lower() for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,}|[45]\d\d", cond_clean)]
    if not tokens:
        return True
    hits = sum(1 for t in tokens if t in code_low)
    return hits / len(tokens) >= 0.6


def validate_diagram_ir(
    spec: Mapping[str, Any],
    *,
    verified_edges: Iterable[CrossLayerEdge] = (),
    verified_symbol_edges: Iterable[tuple[str, str, str]] | None = None,
    verified_cross_symbol_edges: Iterable[tuple[str, str, str, str]] | None = None,
) -> tuple[bool, list[str]]:
    """Strictly validate every node, edge, relation, direction, condition & order in a DiagramIR."""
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
        edge_ev = ev_by_id[cid]
        edge_code = str(edge_ev.get("code", ""))

        # Self-loop check: reject unless cited code shows retry / recursion / loop.
        if src_id == tgt_id and not _RETRY_OR_LOOP_RE.search(edge_code):
            errors.append(f"unsupported_self_loop:{src_id}")

        # Condition grounding check.
        cond = str(edge.get("condition") or "").strip()
        if cond and not _condition_grounded(cond, edge_code):
            errors.append(f"ungrounded_condition:{src_id}->{tgt_id}:{cond}")

        # Ordering validity for sequence diagrams.
        if dtype == "sequence" and "order" in edge and edge["order"] is not None:
            try:
                ord_val = int(edge["order"])
                if ord_val <= 0 or ord_val in seen_orders:
                    errors.append(f"invalid_sequence_order:{ord_val}")
                seen_orders.add(ord_val)
            except (ValueError, TypeError):
                errors.append(f"invalid_sequence_order:{edge['order']}")

        # A plain import or reference must NEVER claim relation == "call"!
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
            # Intra-file call requires AST edge OR real invocation syntax inside caller code.
            if (src_path, src_sym, tgt_sym) not in intra_syms:
                if not re.search(rf"(?<![.\w$]){re.escape(tgt_sym)}\s*\(", edge_code, re.I):
                    errors.append(f"unverified_intra_file_call:{src_sym}->{tgt_sym}")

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
    """Parse an AI-returned JSON diagram spec, stamp it ``inferred_flow``, and validate strictly."""
    try:
        parsed = json.loads(raw_text)
    except (ValueError, TypeError):
        return None, ["invalid_json"]
    if not isinstance(parsed, Mapping):
        return None, ["diagram_must_be_object"]
    spec = {
        "id": _diag_id(section_id or "ai", str(parsed.get("type", "flowchart")), "inferred"),
        "type": str(parsed.get("type", "")),
        "title": str(parsed.get("title") or "Inferred Diagram"),
        "section_id": section_id,
        "grounding_kind": "inferred_flow",  # AI-structured diagrams are ALWAYS honestly labeled inferred.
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


# --- Automatic multi-diagram selection per feature (attached alongside sections!) --------------


def build_feature_diagrams(
    report: DiscoveryReport,
    node: FeatureNode,
    index: SQLiteIndex,
    section_plans: Iterable[SectionPlan],
) -> list[dict[str, Any]]:
    """Automatically generate & validate ALL evidence-backed diagrams for one feature."""
    root = Path(report.repository_root)
    with index.snapshot():
        chunks = [c for c in index.list_chunks() if c.path in set(node.files)]
    intra_syms, cross_syms = extract_symbol_edges(index)
    sec_by_kind = {s.kind: s.section_id for s in section_plans}

    diagrams: list[dict[str, Any]] = []

    def _keep(diag: dict[str, Any] | None) -> None:
        if diag is None:
            return
        ok, _errs = validate_diagram_ir(
            diag,
            verified_edges=report.cross_layer_edges,
            verified_symbol_edges=intra_syms,
            verified_cross_symbol_edges=cross_syms if diag["type"] in ("sequence", "dependency") else None,
        )
        if ok:
            diagrams.append(diag)

    # 1. Dependency diagram (alongside responsibilities)
    _keep(build_dependency_diagram(report, node, root, section_id=sec_by_kind.get("responsibilities", "")))
    # 2. Architecture swimlane diagram (when >= 2 layers interact)
    _keep(build_architecture_diagram(report, node, root, section_id=sec_by_kind.get("architecture") or sec_by_kind.get("responsibilities", "")))
    # 3. ER diagram (only when >= 2 schema entities exist)
    if "database" in sec_by_kind:
        _keep(build_er_diagram(report, node, root, section_id=sec_by_kind["database"]))
    # 4. Sequence diagram (only when >= 3 participants have verified directed edges)
    if "workflows" in sec_by_kind:
        _keep(build_sequence_diagram(report, node, root, section_id=sec_by_kind["workflows"]))
    # 5. Execution flowchart (alongside workflows)
    _keep(build_flowchart_diagram(node, chunks, section_id=sec_by_kind.get("workflows") or sec_by_kind.get("responsibilities", "")))
    # 6. Decision tree (alongside business_rules or error_handling)
    if "business_rules" in sec_by_kind or "error_handling" in sec_by_kind:
        _keep(build_decision_diagram(node, chunks, section_id=sec_by_kind.get("business_rules") or sec_by_kind["error_handling"]))
    # 7. Data flow diagram (alongside data_flow)
    if "data_flow" in sec_by_kind:
        _keep(build_dataflow_diagram(node, chunks, section_id=sec_by_kind["data_flow"], verified_edges=report.cross_layer_edges))
    # 8. State transition diagram (only when explicit states & transitions exist)
    _keep(build_state_diagram(node, root, section_id=sec_by_kind.get("data_flow") or sec_by_kind.get("workflows", "")))

    return diagrams
