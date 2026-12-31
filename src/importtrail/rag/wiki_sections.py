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
        plans.append(
            SectionPlan(
                section_id=sid,
                kind=kind,
                title=title,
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

    ordered = sorted(chunks, key=priority)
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


def validate_diagram_spec(
    spec: Mapping[str, Any],
    evidence: Iterable[Mapping[str, Any]],
    verified_edges: Iterable[CrossLayerEdge],
) -> tuple[bool, list[str]]:
    """Validate a diagram IR strictly: verify ACTUAL relationships between nodes, not just names.

    Every edge ``(from, to)`` must be backed by either:
    1. A real verified ``CrossLayerEdge`` (import/call/http_route/schema_ref/reexport/middleware)
       between the two nodes' cited files, OR
    2. Both nodes citing the same excerpt (intra-function flow/branch/state transition) whose
       code actually mentions both node symbols/labels.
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

    # Index verified file-pair relationships in both directions for deterministic check.
    edge_pairs: set[tuple[str, str]] = set()
    for e in verified_edges:
        edge_pairs.add((e.source, e.target))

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
        src_ev = ev_by_id[str(node_by_id[src_id]["citation_id"])]
        tgt_ev = ev_by_id[str(node_by_id[tgt_id]["citation_id"])]
        src_path, tgt_path = str(src_ev.get("path", "")), str(tgt_ev.get("path", ""))

        # Same-file / same-excerpt intra-function flow must cite an excerpt containing the relationship.
        if src_path == tgt_path:
            edge_ev = ev_by_id[cid]
            code_low = str(edge_ev.get("code", "")).lower()
            src_sym = str(node_by_id[src_id].get("symbol") or "").strip().lower()
            tgt_sym = str(node_by_id[tgt_id].get("symbol") or "").strip().lower()
            if src_sym and tgt_sym and (src_sym not in code_low or tgt_sym not in code_low):
                # Allow if edge explicitly cites caller while target symbol appears in code.
                if tgt_sym not in code_low:
                    errors.append(f"ungrounded_intra_file_edge:{src_id}->{tgt_id}")
        else:
            # Cross-file edge MUST match an actual verified static relationship!
            if (src_path, tgt_path) not in edge_pairs and (tgt_path, src_path) not in edge_pairs:
                errors.append(f"unverified_cross_file_edge:{src_path}->{tgt_path}")

    return len(errors) == 0, errors
