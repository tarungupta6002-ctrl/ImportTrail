"""Experimental, explainable AST code metrics and anomaly hints."""

from dataclasses import dataclass

from tree_sitter import Node, Parser

from importtrail.ml.models import Anomaly, AnomalyReport, Chunk
from importtrail.parser import _language

_BRANCHES = frozenset({"if_statement", "switch_statement", "for_statement",
                       "for_in_statement", "while_statement", "do_statement",
                       "catch_clause", "conditional_expression"})
_NESTING = frozenset({"if_statement", "switch_statement", "for_statement",
                      "for_in_statement", "while_statement", "do_statement"})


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


def _measure(chunk: Chunk) -> dict[str, int]:
    """Count source lines and explainable syntax structures."""
    root = Parser(_language(chunk.path)).parse(chunk.text.encode("utf-8")).root_node
    branches = 0
    depth = 0
    parameters = 0

    def visit(node: Node, nesting: int, is_else_if: bool = False) -> None:
        nonlocal branches, depth, parameters
        if node.type in _BRANCHES:
            branches += 1
        if node.type in _NESTING and not is_else_if:
            nesting += 1
            depth = max(depth, nesting)
        if node.type == "formal_parameters":
            parameters = max(parameters, len(node.named_children))
        for child in node.named_children:
            visit(child, nesting, node.type == "else_clause" and child.type == "if_statement")

    visit(root, 0)
    return {"lines": chunk.end_line - chunk.start_line + 1,
            "branches": branches, "nesting": depth, "parameters": parameters}


def detect_code_anomalies(
    chunks: tuple[Chunk, ...], thresholds: MetricThresholds = MetricThresholds(),
) -> AnomalyReport:
    """Flag exceeded metric thresholds without claiming a code defect."""
    findings = []
    for chunk in sorted(chunks, key=lambda item: item.id):
        if chunk.kind == "module":
            continue
        values = _measure(chunk)
        for metric, value in sorted(values.items()):
            threshold = getattr(thresholds, metric)
            if value > threshold:
                findings.append(Anomaly(chunk.id, chunk.path, metric, value, threshold))
    return AnomalyReport(tuple(findings))
