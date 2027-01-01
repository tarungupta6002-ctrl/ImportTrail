"""Evidence-adaptive section planning, payload building, and diagram validation (Phase DW-1).

Design invariants:
- No forced identical templates: each feature gets ONLY sections supported by real code evidence.
- Exact pre-consent evidence payloads built deterministically with secret redaction and SHA-256
  digest BEFORE any preview or remote AI call.
- Diagram validation verifies ACTUAL relationships (imports, calls, routes, schema refs, or
  verified same-excerpt direct references), not merely that node names exist in source code.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any, Literal

from importtrail.ml.models import Chunk
from importtrail.rag.qa import _budgeted_tokens, _clean_for_llm, _estimate_tokens, _pack_chunk_excerpts
from importtrail.rag.storage import SQLiteIndex
from importtrail.rag.wiki_discover import CrossLayerEdge, DiscoveryReport, FeatureNode

SectionKind = Literal[
    "overview",
    "architecture",
    "responsibilities",
    "symbols",
    "api_reference",
    "database",
    "workflows",
    "data_flow",
    "business_rules",
    "error_handling",
    "related_topics",
]
DiagramType = Literal[
    "dependency",
    "architecture",
    "er",
    "flowchart",
    "sequence",
    "decision",
    "dataflow",
    "state",
]

_DATA_FLOW_RE = re.compile(
    r"\b(?:useState|useReducer|useContext|createStore|setState|dispatch|emit|onEnd|"
    r"insert\s+into|update\s+\w+\s+set|delete\s+from|save\w*|persist\w*|\.set\()\b",
    re.I,
)
_RULE_RE = re.compile(
    r"\b(?:validat\w*|schema|zod|yup|joi|ajv|assert\w*|guard|policy|limit|threshold|"
    r"if\s*\([^)]{6,}\)|must\b|max\w*|min\w*)\b",
    re.I,
)
_ERROR_RE = re.compile(
    r"\b(?:try\s*\{|catch\s*\(|throw\s+new\s+\w+|finally\s*\{|status\(\s*[45]\d\d|"
    r"Error\(|Exception\b|reject\()\b"
)
_SECTION_BUDGET_TOKENS = 8_000
_SECTION_EXCERPT_CHARS = 2_200
_MAX_SECTION_ITEMS = 14
_VALID_DIAGRAM_TYPES = frozenset(
    {"dependency", "architecture", "er", "flowchart", "sequence", "decision", "dataflow", "state"}
)


@dataclass(frozen=True, slots=True)
class SectionPlan:
    """One evidence-backed section of a Detailed Wiki feature page."""

    section_id: str
    kind: SectionKind
    title: str
    level: int  # 2=section, 3=subsection
    files: tuple[str, ...]
    suggested_diagrams: tuple[DiagramType, ...] = ()
    deterministic_table: dict[str, Any] | None = None
    requires_ai: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "kind": self.kind,
            "title": self.title,
            "level": self.level,
            "files": list(self.files),
            "suggested_diagrams": list(self.suggested_diagrams),
            "has_table": self.deterministic_table is not None,
            "requires_ai": self.requires_ai,
        }


@dataclass(frozen=True, slots=True)
class SectionPayload:
    """Exact redacted evidence payload and digest frozen BEFORE consent preview."""

    section_id: str
    kind: SectionKind
    evidence: tuple[dict[str, Any], ...]
    file_hashes: dict[str, str]
    input_tokens_estimate: int
    max_output_tokens: int
    digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "kind": self.kind,
            "evidence_count": len(self.evidence),
            "evidence": list(self.evidence),
            "input_tokens_estimate": self.input_tokens_estimate,
            "max_output_tokens": self.max_output_tokens,
            "digest": self.digest,
        }


def _relevant_edges(node: FeatureNode, all_edges: Iterable[CrossLayerEdge]) -> list[CrossLayerEdge]:
    member_set = set(node.files) | set(node.shared_files)
    return [e for e in all_edges if e.source in member_set and e.target in member_set]


def _semantic_section_title(
    kind: SectionKind,
    default_title: str,
    node_title: str,
    symbols: list[str],
    routes: Iterable[str],
) -> str:
    """Derive a concise, feature-specific heading from actual source symbols/routes."""
    top_syms = list(dict.fromkeys(s for s in symbols if s and len(s) >= 3))[:2]
    route_list = list(routes)[:1]
    if kind == "responsibilities":
        if top_syms:
            return f"How {node_title} works ({', '.join(top_syms)})"
        return f"How {node_title} is structured"
    if kind == "workflows":
        if route_list:
            return f"Execution flow: {route_list[0]}"
        if top_syms:
            return f"Workflow: {top_syms[0]} & execution steps"
        return default_title
    if kind == "data_flow":
        if top_syms:
            return f"State & data transformations ({top_syms[0]})"
        return default_title
    if kind == "business_rules":
        if top_syms:
            return f"Validation & guards ({top_syms[0]})"
        return default_title
    if kind == "error_handling":
        if top_syms:
            return f"Error paths & recovery ({top_syms[0]})"
        return default_title
    if kind == "database":
        return f"Database interactions in {node_title}"
    return default_title


def plan_feature_sections(
    report: DiscoveryReport,
    node: FeatureNode,
    chunks: Iterable[Chunk],
    *,
    is_overview: bool = False,
) -> tuple[SectionPlan, ...]:
    """Build an adaptive section plan containing ONLY sections backed by real evidence."""
    member_set = set(node.files)
    include_set = member_set | set(node.shared_files)
    node_chunks = [c for c in chunks if c.path in include_set]
    primary_chunks = [c for c in node_chunks if c.path in member_set]
    code_text = "\n".join(c.text for c in primary_chunks[:60])
    internal_edges = _relevant_edges(node, report.cross_layer_edges)
    public_symbols = [
        c.name for c in primary_chunks
        if c.name and c.kind in ("function", "class", "method") and not c.name.startswith("_")
    ]
    plans: list[SectionPlan] = []

    def add(
        kind: SectionKind,
        title: str,
        files: Iterable[str],
        *,
        level: int = 2,
        diagrams: tuple[DiagramType, ...] = (),
        table: dict[str, Any] | None = None,
        requires_ai: bool = True,
    ) -> None:
        ordered_files = tuple(sorted(dict.fromkeys(files)))
        if not ordered_files and table is None:
            return
        sid = f"{node.id}:{kind}"
        display_title = (
            title if is_overview or kind in ("symbols", "api_reference", "related_topics")
            else _semantic_section_title(kind, title, node.title, public_symbols, node.routes)
        )
        plans.append(
            SectionPlan(
                section_id=sid,
                kind=kind,
                title=display_title,
                level=level,
                files=ordered_files,
                suggested_diagrams=diagrams,
                deterministic_table=table,
                requires_ai=requires_ai,
            )
        )

    if is_overview:
        add("overview", "Project overview", node.files, diagrams=("architecture",))
        if len(report.archetypes.active_labels) >= 2 or len(node.layers) >= 2:
            add("architecture", "Architecture overview", node.files, diagrams=("architecture", "dependency"))
        return tuple(plans)

    # 1. Core responsibilities (deterministic file list + optional AI prose).
    add("responsibilities", "Responsibilities & key files", node.files + node.shared_files, diagrams=("dependency",))

    # 2. Functions & classes reference (deterministic table from AST chunks).
    symbol_rows = [
        {
            "symbol": c.name,
            "kind": c.kind,
            "path": c.path,
            "lines": f"L{c.start_line}-L{c.end_line}",
        }
        for c in primary_chunks
        if c.name and c.kind != "module"
    ]
    if symbol_rows:
        add(
            "symbols",
            "Functions & classes",
            {r["path"] for r in symbol_rows},
            level=3,
            table={"columns": ["symbol", "kind", "path", "lines"], "rows": symbol_rows[:40]},
            requires_ai=False,
        )

    # 3. API reference table (only when HTTP routes actually exist for this feature).
    if node.routes:
        route_rows = [
            {
                "method": r.method,
                "url": r.url,
                "declared_in": r.declared_in,
                "handler": r.handler,
            }
            for r in report.routes
            if r.label in set(node.routes) and (r.declared_in in member_set or r.handler in member_set)
        ]
        if route_rows:
            add(
                "api_reference",
                "API reference",
                {r["declared_in"] for r in route_rows} | {r["handler"] for r in route_rows},
                table={"columns": ["method", "url", "declared_in", "handler"], "rows": route_rows},
                requires_ai=False,
            )

    # 4. Database & schema interactions (only when schema entities or schema_ref edges exist).
    linked_schemas = sorted(
        {p for p in include_set if p in report.schema_entities}
        | {e.target for e in internal_edges if e.kind == "schema_ref"}
    )
    if linked_schemas:
        er_rows = [
            {"schema": sp, "entities": list(report.schema_entities.get(sp, ()))}
            for sp in linked_schemas
        ]
        add(
            "database",
            "Database & schema interactions",
            linked_schemas + [e.source for e in internal_edges if e.kind == "schema_ref"],
            diagrams=("er",) if sum(len(r["entities"]) for r in er_rows) >= 2 else (),
            table={"columns": ["schema", "entities"], "rows": er_rows},
        )

    # 5. Step-by-step execution workflows (only when verified multi-file hops exist).
    flow_edges = [e for e in internal_edges if e.kind in ("call", "http_route", "import")]
    if flow_edges or node.routes:
        distinct_layers = {e.source_layer for e in flow_edges} | {e.target_layer for e in flow_edges}
        flow_diagrams: tuple[DiagramType, ...] = (
            ("sequence", "flowchart") if len(distinct_layers) >= 3 or len(flow_edges) >= 3 else ("flowchart",)
        )
        flow_files = sorted({e.source for e in flow_edges} | {e.target for e in flow_edges}) or list(node.files)
        add("workflows", "Execution workflows", flow_files, diagrams=flow_diagrams)

    # 6. Data flow & state changes (only when state/mutation/write patterns appear in source).
    data_files = sorted({c.path for c in primary_chunks if _DATA_FLOW_RE.search(c.text)})
    if data_files:
        add("data_flow", "Data flow & state changes", data_files, level=3, diagrams=("dataflow",))

    # 7. Business rules & validation (only when guards/validators/thresholds appear in source).
    rule_files = sorted({c.path for c in primary_chunks if _RULE_RE.search(c.text)})
    if rule_files:
        add("business_rules", "Business rules & validation", rule_files, level=3, diagrams=("decision",))

    # 8. Error handling & edge cases (only when try/catch/throw/error status patterns appear).
    error_files = sorted({c.path for c in primary_chunks if _ERROR_RE.search(c.text)})
    if error_files:
        add("error_handling", "Error handling & edge cases", error_files, level=3)

    # 9. Cross-links to related topics (100% deterministic).
    if node.related_ids:
        by_id = {f.id: f.title for f in report.all_nodes()}
        rel_rows = [{"id": rid, "title": by_id.get(rid, rid)} for rid in node.related_ids if rid in by_id]
        if rel_rows:
            add(
                "related_topics",
                "Related topics",
                (),
                level=3,
                table={"columns": ["id", "title"], "rows": rel_rows},
                requires_ai=False,
            )

    return tuple(plans)


def build_section_payload(
    section: SectionPlan,
    index: SQLiteIndex,
    *,
    max_input_tokens: int = _SECTION_BUDGET_TOKENS,
    max_output_tokens: int = 1_536,
) -> SectionPayload:
    """Build the EXACT redacted line-exact payload and digest BEFORE consent preview."""
    with index.snapshot():
        files = {f.path: f.content_hash for f in index.list_files()}
        chunks = [c for c in index.list_chunks() if c.path in set(section.files)]

    # Prioritize section-matching chunks deterministically (never silently append extra files).
    def priority(chunk: Chunk) -> tuple[int, int, str, int]:
        if section.kind == "error_handling":
            hit = 0 if _ERROR_RE.search(chunk.text) else 1
        elif section.kind == "business_rules":
            hit = 0 if _RULE_RE.search(chunk.text) else 1
        elif section.kind == "data_flow":
            hit = 0 if _DATA_FLOW_RE.search(chunk.text) else 1
        else:
            hit = 0 if chunk.kind != "module" else 1
        return (hit, 0 if chunk.name else 1, chunk.path, chunk.start_line)

    # Round-robin across unique files so larger features achieve broader file coverage
    # within the exact same _MAX_SECTION_ITEMS and token budget!
    ordered_raw = sorted(chunks, key=priority)
    by_file: dict[str, list[Chunk]] = {}
    for ch in ordered_raw:
        by_file.setdefault(ch.path, []).append(ch)
    ordered: list[Chunk] = []
    depth = 0
    while True:
        added_any = False
        for file_chunks in by_file.values():
            if depth < len(file_chunks):
                ordered.append(file_chunks[depth])
                added_any = True
        if not added_any:
            break
        depth += 1
    evidence: list[dict[str, Any]] = []
    running_chars = 0
    for chunk in ordered:
        if len(evidence) >= _MAX_SECTION_ITEMS:
            break
        piece = _pack_chunk_excerpts(chunk, set(), _SECTION_EXCERPT_CHARS)
        if piece is None:
            continue
        item = {
            "id": f"E{len(evidence) + 1}",
            "path": _clean_for_llm(chunk.path),
            "symbol_name": _clean_for_llm(chunk.name) if chunk.name else None,
            "start_line": piece[1][0][0],
            "end_line": piece[1][-1][1],
            "excerpt_ranges": [list(span) for span in piece[1]],
            "code": _clean_for_llm(piece[0], multiline=True),
        }
        next_tokens = _budgeted_tokens(_estimate_tokens(json.dumps(evidence + [item], ensure_ascii=False)))
        if next_tokens > max_input_tokens:
            continue
        evidence.append(item)
        running_chars += len(item["code"])

    est_tokens = _budgeted_tokens(_estimate_tokens(json.dumps(evidence, ensure_ascii=False)))
    used_hashes = {e["path"]: files.get(e["path"], "") for e in evidence if e["path"] in files}
    digest = sha256(
        json.dumps(
            {
                "section_id": section.section_id,
                "kind": section.kind,
                "evidence": evidence,
                "file_hashes": used_hashes,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:32]
    return SectionPayload(
        section_id=section.section_id,
        kind=section.kind,
        evidence=tuple(evidence),
        file_hashes=used_hashes,
        input_tokens_estimate=est_tokens,
        max_output_tokens=max_output_tokens,
        digest=digest,
    )


def extract_symbol_edges(
    index: SQLiteIndex,
) -> tuple[set[tuple[str, str, str]], set[tuple[str, str, str, str]]]:
    """Extract AST-verified intra-file and cross-file symbol call edges from SQLite.

    Returns ``(intra_file_edges, cross_file_edges)`` where:
    - ``intra_file_edges`` contains ``(path, caller_symbol, callee_symbol)``
    - ``cross_file_edges`` contains ``(src_path, caller_symbol, tgt_path, callee_symbol)``
    """
    with index.snapshot():
        chunks = {c.id: c for c in index.list_chunks()}
        try:
            call_rows = index.list_all_chunk_calls()
        except Exception:
            call_rows = []
    intra: set[tuple[str, str, str]] = set()
    cross: set[tuple[str, str, str, str]] = set()
    for row in call_rows:
        caller = chunks.get(str(row["caller_chunk_id"]))
        callee = chunks.get(str(row["callee_chunk_id"]))
        if not caller or not callee or not caller.name or not callee.name:
            continue
        if caller.path == callee.path:
            intra.add((caller.path, caller.name.lower(), callee.name.lower()))
        else:
            cross.add((caller.path, caller.name.lower(), callee.path, callee.name.lower()))
    return intra, cross


def _strip_own_declaration(code: str, symbol: str) -> str:
    """Remove declaration lines for ``symbol`` so mere definition does not look like a call."""
    escaped = re.escape(symbol)
    decl_re = re.compile(
        rf"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?"
        rf"(?:function\*?|class|def|const|let|var)\s+{escaped}\b",
        re.I,
    )
    return "\n".join(line for line in code.splitlines() if not decl_re.match(line))


def _code_proves_call_or_ref(code: str, src_symbol: str, tgt_symbol: str) -> bool:
    """Check whether ``code`` shows an actual execution/reference from ``src`` to ``tgt``.

    Two unrelated declarations merely sitting in the same file/excerpt MUST return False.
    """
    if not tgt_symbol:
        return False
    # If the caller is explicitly cited, inspect only text outside target's own declaration line.
    body = _strip_own_declaration(code, tgt_symbol)
    # Reject when target symbol only appears as a separate top-level declaration after caller closed.
    escaped = re.escape(tgt_symbol)
    exec_re = re.compile(
        rf"(?:\bnew\s+{escaped}\b|\bawait\s+{escaped}\s*\(|"
        rf"(?:this|self)\s*\.\s*{escaped}\s*\(|\.\s*{escaped}\s*\(|"
        rf"(?<![.\w$]){escaped}\s*\(|"
        rf"\breturn\s+[^;\n]*\b{escaped}\b)",
        re.I,
    )
    if src_symbol:
        src_esc = re.escape(src_symbol)
        # Try to scope search to the caller's own block when both declarations appear in one excerpt.
        src_match = re.search(
            rf"(?:function\*?|class|def|const|let|var)\s+{src_esc}\b[^{{:]*[\{{:]",
            code,
            re.I,
        )
        if src_match:
            start_pos = src_match.end()
            # Slice until the next top-level declaration (if any) in the excerpt.
            next_decl = re.search(
                r"\n(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\*?|class|def)\s+[A-Za-z_$]",
                code[start_pos:],
            )
            scoped = code[start_pos : start_pos + next_decl.start()] if next_decl else code[start_pos:]
            return bool(exec_re.search(_strip_own_declaration(scoped, tgt_symbol)))
    return bool(exec_re.search(body))


def validate_diagram_spec(
    spec: Mapping[str, Any],
    evidence: Iterable[Mapping[str, Any]],
    verified_edges: Iterable[CrossLayerEdge],
    *,
    verified_symbol_edges: Iterable[tuple[str, str, str]] | None = None,
    verified_cross_symbol_edges: Iterable[tuple[str, str, str, str]] | None = None,
) -> tuple[bool, list[str]]:
    """Validate a diagram IR strictly: verify ACTUAL relationships between nodes, not just names.

    Every edge ``(from, to)`` must be backed by:
    1. **Cross-file edge:** a real directed ``CrossLayerEdge`` ``(src_path, tgt_path)`` (reversed
       only when ``edge.get("bidirectional")`` is true). When ``edge.get("kind") == "call"`` and
       ``verified_cross_symbol_edges`` is supplied, the symbol-level call must also exist.
    2. **Same-file edge:** either an AST-verified call tuple ``(path, src_sym, tgt_sym)`` in
       ``verified_symbol_edges``, OR proof inside the caller's own code block (excluding target's
       own declaration line) that it actually invokes/references ``tgt_sym``.
       Two unrelated symbols merely co-occurring in the same file are REJECTED.
    """
    errors: list[str] = []
    dtype = str(spec.get("type", ""))
    if dtype not in _VALID_DIAGRAM_TYPES:
        errors.append(f"unsupported_diagram_type:{dtype}")
    nodes = spec.get("nodes")
    edges = spec.get("edges")
    if not isinstance(nodes, list) or not nodes or not isinstance(edges, list):
        return False, [*errors, "invalid_nodes_or_edges"]

    ev_by_id = {str(item["id"]): item for item in evidence if "id" in item}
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

    # Index directed file-pair relationships.
    edge_pairs: set[tuple[str, str]] = {(e.source, e.target) for e in verified_edges}
    intra_sym_set = {
        (p, s.lower(), t.lower()) for p, s, t in (verified_symbol_edges or ())
    }
    cross_sym_set = {
        (sp, ss.lower(), tp, ts.lower()) for sp, ss, tp, ts in (verified_cross_symbol_edges or ())
    }
    has_cross_sym_index = verified_cross_symbol_edges is not None

    for edge in edges:
        if not isinstance(edge, Mapping):
            errors.append("malformed_edge")
            continue
        src_id, tgt_id = str(edge.get("from", "")), str(edge.get("to", ""))
        cid = str(edge.get("citation_id", ""))
        if src_id not in node_by_id or tgt_id not in node_by_id:
            errors.append(f"dangling_edge:{src_id}->{tgt_id}")
            continue
        if cid not in ev_by_id:
            errors.append(f"edge_missing_valid_citation:{src_id}->{tgt_id}")
            continue
        src_node, tgt_node = node_by_id[src_id], node_by_id[tgt_id]
        src_ev = ev_by_id[str(src_node["citation_id"])]
        tgt_ev = ev_by_id[str(tgt_node["citation_id"])]
        src_path, tgt_path = str(src_ev.get("path", "")), str(tgt_ev.get("path", ""))
        src_sym = str(src_node.get("symbol") or "").strip().lower()
        tgt_sym = str(tgt_node.get("symbol") or "").strip().lower()
        bidirectional = bool(edge.get("bidirectional", False))
        edge_kind = str(edge.get("kind") or "").strip().lower()

        if src_path == tgt_path:
            # Intra-file: require AST call proof OR scoped invocation inside caller's own block.
            if src_sym and tgt_sym and src_sym != tgt_sym:
                ast_proven = (src_path, src_sym, tgt_sym) in intra_sym_set or (
                    bidirectional and (src_path, tgt_sym, src_sym) in intra_sym_set
                )
                if not ast_proven:
                    edge_ev = ev_by_id[cid]
                    src_code = str(src_ev.get("code", ""))
                    edge_code = str(edge_ev.get("code", ""))
                    # Prefer checking the caller's own cited excerpt first, then the edge citation.
                    code_proven = _code_proves_call_or_ref(src_code, src_sym, tgt_sym) or (
                        edge_ev["id"] != src_ev["id"]
                        and _code_proves_call_or_ref(edge_code, src_sym, tgt_sym)
                    )
                    if not code_proven:
                        errors.append(f"unverified_intra_file_edge:{src_id}->{tgt_id}")
            elif not src_sym and not tgt_sym:
                # Non-symbol intra-file step/decision node must share the cited excerpt.
                if str(src_node["citation_id"]) != str(tgt_node["citation_id"]) and str(edge["citation_id"]) != str(src_node["citation_id"]):
                    errors.append(f"unverified_intra_file_edge:{src_id}->{tgt_id}")
        else:
            # Cross-file edge MUST match the actual directed static relationship!
            directed_ok = (src_path, tgt_path) in edge_pairs or (
                bidirectional and (tgt_path, src_path) in edge_pairs
            )
            if not directed_ok:
                errors.append(f"unverified_cross_file_edge:{src_path}->{tgt_path}")
                continue
            if edge_kind == "call" and has_cross_sym_index and src_sym and tgt_sym:
                sym_ok = (src_path, src_sym, tgt_path, tgt_sym) in cross_sym_set or (
                    bidirectional and (tgt_path, tgt_sym, src_path, src_sym) in cross_sym_set
                )
                if not sym_ok:
                    errors.append(f"unverified_cross_file_call:{src_path}:{src_sym}->{tgt_path}:{tgt_sym}")

    return len(errors) == 0, errors
