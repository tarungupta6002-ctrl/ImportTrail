"""Experimental, explainable AST code metrics and anomaly hints.

Anomaly measurement intentionally operates on intact AST declarations
(never on split retrieval windows such as ``#p0``/``#p1``) so reported line
counts, branching counts, nesting depths, and parameter counts reflect real
source code structure without duplicate slice findings.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tree_sitter import Node, Parser

from importtrail.ml.chunking import _KINDS, _arrow_decl_name
from importtrail.ml.models import Anomaly, AnomalyReport, Chunk
from importtrail.parser import _language

_BRANCHES = frozenset({"if_statement", "switch_statement", "for_statement",
                       "for_in_statement", "while_statement", "do_statement",
                       "catch_clause", "conditional_expression"})
_NESTING = frozenset({"if_statement", "switch_statement", "for_statement",
                      "for_in_statement", "while_statement", "do_statement"})
_FUNC_BOUNDARIES = frozenset({
    "function_declaration", "generator_function_declaration",
    "arrow_function", "function_expression", "method_definition",
    "class_declaration",
})
_DISPLAY_TEXT_LIMIT = 4_000


@dataclass(frozen=True, slots=True)
class MetricThresholds:
    """Positive thresholds that trigger human-review hints."""

    lines: int = 80
    branches: int = 10
    nesting: int = 4
    parameters: int = 8

    def __post_init__(self) -> None:
        if min(self.lines, self.branches, self.nesting, self.parameters) < 1:
            raise ValueError("Metric thresholds must be positive")


def _explain(metric: str, name: str | None, kind: str, value: int, threshold: int) -> tuple[str, str]:
    label = f"{kind} '{name}'" if name else f"Anonymous {kind}"
    if metric == "lines":
        return (
            f"{label} spans {value} lines (threshold {threshold}).",
            "Consider splitting distinct responsibilities into focused helper functions.",
        )
    if metric == "branches":
        return (
            f"{label} has {value} branching constructs (threshold {threshold}).",
            "Consider extracting conditional branches or replacing chains with a lookup map.",
        )
    if metric == "nesting":
        return (
            f"{label} reaches control-flow nesting depth {value} (threshold {threshold}).",
            "Consider guard clauses / early returns or extracting inner blocks.",
        )
    if metric == "parameters":
        return (
            f"{label} accepts {value} parameters (threshold {threshold}).",
            "Consider grouping related parameters into a typed options object.",
        )
    return (
        f"{label} exceeded {metric} ({value} > {threshold}).",
        "Review this declaration for readability and maintainability.",
    )


def _own_parameter_count(node: Node, kind: str) -> int:
    """Count only the declaration's own parameters, never nested callbacks."""
    target: Node | None = node
    if node.type == "variable_declarator":
        value = node.child_by_field_name("value")
        if value is None:
            return 0
        if value.type in ("arrow_function", "function_expression"):
            target = value
        elif value.type == "call_expression":
            args = value.child_by_field_name("arguments")
            target = next(
                (c for c in (args.named_children[:1] if args else ())
                 if c.type in ("arrow_function", "function_expression")),
                None,
            )
    if target is None or kind == "class":
        return 0
    params = target.child_by_field_name("parameters")
    if params is None:
        # Single-parameter unparenthesized arrow function: x => ...
        if target.child_by_field_name("parameter") is not None:
            return 1
        return 0
    return len(params.named_children)


def _measure_body_node(node: Node, kind: str) -> tuple[int, int, int]:
    """Return (branches, max_nesting, own_parameters) for an intact AST node."""
    branches = 0
    depth = 0
    parameters = _own_parameter_count(node, kind)

    # Identify the inner function node for variable_declarator wrappers so we
    # do not immediately stop at the declaration's own arrow_function child.
    body_root: Node = node
    if node.type == "variable_declarator":
        value = node.child_by_field_name("value")
        if value is not None:
            if value.type in ("arrow_function", "function_expression"):
                body_root = value
            elif value.type == "call_expression":
                args = value.child_by_field_name("arguments")
                inner = next(
                    (c for c in (args.named_children[:1] if args else ())
                     if c.type in ("arrow_function", "function_expression")),
                    None,
                )
                if inner is not None:
                    body_root = inner

    def is_nested_decl(child: Node) -> bool:
        if child.type in _KINDS:
            return True
        if child.type == "variable_declarator":
            v_kind, _ = _arrow_decl_name(child)
            return v_kind is not None
        return False

    def visit(cur: Node, nesting: int, is_else_if: bool = False) -> None:
        nonlocal branches, depth
        if cur is not body_root and is_nested_decl(cur):
            # Nested named declarations and methods are measured independently.
            return
        if cur.type in _BRANCHES:
            branches += 1
        if cur.type in _NESTING and not is_else_if:
            nesting += 1
            depth = max(depth, nesting)
        for child in cur.named_children:
            visit(child, nesting, cur.type == "else_clause" and child.type == "if_statement")

    visit(body_root, 0)
    return branches, depth, parameters


def _line_span(node: Node) -> tuple[int, int]:
    first = node.start_point.row + 1
    last = node.end_point.row + (1 if node.end_point.column else 0)
    return first, max(first, last)


def _measure(chunk: Chunk) -> dict[str, int]:
    """Count source lines and explainable syntax structures for one Chunk."""
    root = Parser(_language(chunk.path)).parse(chunk.text.encode("utf-8")).root_node
    target = root
    for child in root.named_children:
        if child.type in _FUNC_BOUNDARIES:
            target = child
            break
        if child.type in ("export_statement", "lexical_declaration", "variable_declaration"):
            for inner in child.named_children:
                if inner.type in _FUNC_BOUNDARIES or inner.type == "variable_declarator":
                    target = inner
                    break
            break
    branches, depth, parameters = _measure_body_node(target, chunk.kind)
    return {
        "lines": chunk.end_line - chunk.start_line + 1,
        "branches": branches,
        "nesting": depth,
        "parameters": parameters,
    }


def detect_file_anomalies(
    path: str,
    source: bytes,
    thresholds: MetricThresholds = MetricThresholds(),
) -> tuple[list[Anomaly], dict[str, Chunk], int]:
    """Measure intact AST declarations from one source file in a single parse pass.

    Returns ``(findings, flagged_chunks_by_id, declarations_measured)``.
    """
    if not source.strip():
        return [], {}, 0
    tree = Parser(_language(path)).parse(source)
    findings: list[Anomaly] = []
    chunks_by_id: dict[str, Chunk] = {}
    seen_keys: set[tuple[str, int, int, str, str]] = set()
    declarations_measured = 0

    stack: list[Node] = [tree.root_node]
    while stack:
        node = stack.pop()
        kind: str | None = None
        name: str | None = None
        if node.type in _KINDS and not node.has_error and not node.is_missing:
            kind = _KINDS[node.type]
            name_node = node.child_by_field_name("name")
            name = name_node.text.decode("utf-8", errors="replace") if name_node and name_node.text else None
        elif node.type == "variable_declarator" and not node.has_error and not node.is_missing:
            v_kind, v_name = _arrow_decl_name(node)
            if v_kind is not None and v_name is not None and (node.end_byte - node.start_byte) >= 24:
                kind = v_kind
                name = v_name

        if kind is not None:
            start_line, end_line = _line_span(node)
            declarations_measured += 1
            branches, nesting, parameters = _measure_body_node(node, kind)
            values = {
                "lines": end_line - start_line + 1,
                "branches": branches,
                "nesting": nesting,
                "parameters": parameters,
            }
            chunk_id = f"{path}:{node.start_byte}-{node.end_byte}:{kind}"
            for metric, value in sorted(values.items()):
                threshold = getattr(thresholds, metric)
                if value > threshold:
                    dedup_key = (path, start_line, end_line, kind, metric)
                    if dedup_key in seen_keys:
                        continue
                    seen_keys.add(dedup_key)
                    reason, suggestion = _explain(metric, name, kind, value, threshold)
                    findings.append(Anomaly(
                        chunk_id=chunk_id,
                        path=path,
                        metric=metric,
                        value=value,
                        threshold=threshold,
                        name=name,
                        kind=kind,
                        start_line=start_line,
                        end_line=end_line,
                        reason=reason,
                        suggestion=suggestion,
                    ))
                    if chunk_id not in chunks_by_id:
                        raw_text = source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")
                        chunks_by_id[chunk_id] = Chunk(
                            id=chunk_id,
                            path=path,
                            kind=kind,  # type: ignore[arg-type]
                            name=name,
                            start_line=start_line,
                            end_line=end_line,
                            text=raw_text[:_DISPLAY_TEXT_LIMIT],
                        )

        stack.extend(reversed(node.named_children))

    return findings, chunks_by_id, declarations_measured


def detect_code_anomalies(
    chunks: tuple[Chunk, ...], thresholds: MetricThresholds = MetricThresholds(),
) -> AnomalyReport:
    """Flag exceeded metric thresholds without claiming a code defect.

    Skips module chunks and split retrieval slices (``#p0``/``#p1``/...) so
    callers passing retrieval chunk inventories never receive duplicate
    window-boundary findings.
    """
    findings: list[Anomaly] = []
    seen_keys: set[tuple[str, int, int, str, str]] = set()
    measured = 0
    for chunk in sorted(chunks, key=lambda item: item.id):
        if chunk.kind == "module" or "#p" in chunk.id:
            continue
        measured += 1
        values = _measure(chunk)
        for metric, value in sorted(values.items()):
            threshold = getattr(thresholds, metric)
            if value > threshold:
                dedup_key = (chunk.path, chunk.start_line, chunk.end_line, chunk.kind, metric)
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
                reason, suggestion = _explain(metric, chunk.name, chunk.kind, value, threshold)
                findings.append(Anomaly(
                    chunk_id=chunk.id,
                    path=chunk.path,
                    metric=metric,
                    value=value,
                    threshold=threshold,
                    name=chunk.name,
                    kind=chunk.kind,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    reason=reason,
                    suggestion=suggestion,
                ))
    files_analyzed = len({c.path for c in chunks if c.kind != "module" and "#p" not in c.id})
    return AnomalyReport(tuple(findings), files_analyzed=files_analyzed, declarations_measured=measured)


def analyze_repository_anomalies(
    root: Path,
    paths: list[Path],
    thresholds: MetricThresholds = MetricThresholds(),
    max_chunks: int | None = None,
) -> tuple[AnomalyReport, dict[str, Chunk]]:
    """Single-pass anomaly analysis over an already-scanned JS/TS inventory."""
    all_findings: list[Anomaly] = []
    all_chunks: dict[str, Chunk] = {}
    total_decls = 0
    files_analyzed = 0
    for relative in paths:
        rel_posix = relative.as_posix()
        try:
            source = (root / relative).read_bytes()
        except OSError:
            continue
        findings, chunks_map, decl_count = detect_file_anomalies(rel_posix, source, thresholds)
        files_analyzed += 1
        total_decls += decl_count
        if max_chunks is not None and total_decls > max_chunks:
            raise ValueError(f"ML analysis exceeds {max_chunks} declarations")
        all_findings.extend(findings)
        all_chunks.update(chunks_map)
    all_findings.sort(key=lambda item: (item.path, item.start_line, item.metric, item.chunk_id))
    return (
        AnomalyReport(
            tuple(all_findings),
            files_analyzed=files_analyzed,
            declarations_measured=total_decls,
        ),
        all_chunks,
    )
