"""Offline retrieval/evidence evaluator measured at the final provider payload.

Makes no network or model calls: a recording provider captures the exact serialized
prompt that a real provider would receive. Run with ``--help`` for usage.

Suite JSON::

    {"repos": {"name": {"root": "relative/or/absolute/dir", "url": "...", "commit": "..."}},
     "cases": [{"id", "repo", "q", "expected_paths": [],
                "essential": [{"path", "start", "end"}],   # optional, source lines
                "body_tokens": [],                          # optional, legacy suites
                "direction": "dependencies"}],              # optional
     "unsupported": [{"repo", "q"}]}

``expected_paths`` entries match a whole path or a path suffix on ``/`` boundaries;
entries with ``match: "substring"`` on the case keep legacy suite semantics.
These are retrieval metrics, never answer-accuracy metrics.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
import tracemalloc
from typing import Any

from importtrail.rag.llm import LLMMessage
from importtrail.rag.qa import (
    _infer_direction,
    _retrieval_query_for_graph,
    ask_codebase,
    preview_codebase_evidence,
)
from importtrail.rag.graph_retrieval import retrieve_graph
from importtrail.rag.service import index_codebase_lexical, open_lexical_index

LIMITS = {"limit": 6, "max_context_chars": 8_000, "max_input_tokens": 4_000}


class RecordingLLM:
    """Capture the serialized user payload; answer with one valid citation."""

    name, model, is_remote = "mock", "mock-1", False

    def __init__(self) -> None:
        self.evidence: list[dict[str, Any]] = []
        self.chars = 0

    def generate(self, messages: list[LLMMessage]) -> str:
        self.chars = len(messages[-1].content)
        self.evidence = json.loads(messages[-1].content)["evidence"]
        first = self.evidence[0]["id"]
        return json.dumps({"answer": f"Grounded [{first}].", "citations": [first]})


def _matches(path: str, expected: list[str], substring: bool) -> bool:
    low = path.replace("\\", "/").lower()
    for raw in expected:
        target = raw.replace("\\", "/").lower()
        if low == target or low.endswith("/" + target) or (substring and target in low):
            return True
    return False


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))] if ordered else 0.0


def _evaluate_case(idx: Any, case: dict[str, Any]) -> dict[str, Any]:
    question = case["q"]
    expected = case["expected_paths"]
    substring = case.get("match") == "substring"
    direction = case.get("direction")

    ranked = retrieve_graph(
        idx, _retrieval_query_for_graph(question), None,
        direction=direction or _infer_direction(question),
        limit=LIMITS["limit"], seed_limit=5, filter_stop_words=True, require_coverage=True,
    )
    rank = next((i for i, hit in enumerate(ranked.hits, 1)
                 if _matches(hit.chunk.path, expected, substring)), 0)

    started = time.perf_counter()
    preview = preview_codebase_evidence(
        idx, question, None, retrieval="lexical_graph", provider="mock", model="mock-1",
        direction=direction, repo_scope=f"eval:{case['repo']}", **LIMITS)
    latency = (time.perf_counter() - started) * 1000

    sent: list[dict[str, Any]] = []
    parity = preview.status != "ready"
    if preview.status == "ready":
        llm = RecordingLLM()
        report = ask_codebase(
            idx, question, None, llm, retrieval="lexical_graph", direction=direction,
            repo_scope=f"eval:{case['repo']}", expected_snapshot_id=preview.snapshot_id,
            expected_evidence_digest=preview.evidence_digest,
            expected_consent_digest=preview.consent_digest, **LIMITS)
        sent = llm.evidence
        parity = (report.evidence_digest == preview.evidence_digest
                  and sent == json.loads(json.dumps(list(preview.evidence))))

    hit_items = [item for item in sent if _matches(item["path"], expected, substring)]
    covered_files = sum(
        any(_matches(item["path"], [target], substring) for item in sent) for target in expected)

    result: dict[str, Any] = {
        "id": case["id"], "repo": case["repo"], "status": preview.status,
        "rank": rank, "evidence_hit": bool(hit_items),
        "evidence_top1": bool(sent) and _matches(sent[0]["path"], expected, substring),
        "file_coverage": covered_files / len(expected),
        "precision": len(hit_items) / len(sent) if sent else 0.0,
        "items": len(sent), "tokens": preview.input_tokens_estimate,
        "latency_ms": latency, "parity": parity,
        "paths": [f"{item['path']}::{item['symbol_name']}" for item in sent],
    }

    lines = [(item["path"], line) for item in sent
             for start, end in item["excerpt_ranges"] for line in range(start, end + 1)]
    result["redundancy"] = 1 - len(set(lines)) / len(lines) if lines else 0.0
    code_chars = sum(len(item["code"]) for item in sent)
    payload_chars = len(json.dumps(sent, ensure_ascii=False))
    result["code_share"] = code_chars / payload_chars if sent else 0.0

    if case.get("essential"):
        sent_lines = set(lines)
        total = found = 0
        for span in case["essential"]:
            path = next((item["path"] for item in sent
                         if _matches(item["path"], [span["path"]], substring)), None)
            for line in range(span["start"], span["end"] + 1):
                total += 1
                found += path is not None and (path, line) in sent_lines
        result["line_coverage"] = found / total
        result["complete"] = found / total >= 0.8
    elif case.get("body_tokens"):
        code = "\n".join(item["code"] for item in hit_items)
        missing = [token for token in case["body_tokens"] if token not in code]
        result["complete"] = not missing
        result["missing_tokens"] = missing
    return result


def _summarize(rows: list[dict[str, Any]], false_positives: int, unsupported: int) -> dict[str, Any]:
    total = len(rows)

    def rate(values: list[float]) -> float | None:
        return round(100 * sum(values) / len(values), 1) if values else None

    return {
        "cases": total,
        "recall@1": rate([row["rank"] == 1 for row in rows]),
        "recall@3": rate([0 < row["rank"] <= 3 for row in rows]),
        "recall@6": rate([0 < row["rank"] <= 6 for row in rows]),
        "mrr": round(sum(1 / row["rank"] for row in rows if row["rank"]) / total, 3) if total else 0,
        "evidence_top1": rate([row["evidence_top1"] for row in rows]),
        "evidence_hit": rate([row["evidence_hit"] for row in rows]),
        "file_coverage": rate([row["file_coverage"] for row in rows]),
        "complete": rate([row["complete"] for row in rows if "complete" in row]),
        "line_coverage": rate([row["line_coverage"] for row in rows if "line_coverage" in row]),
        "precision": rate([row["precision"] for row in rows if row["items"]]),
        "redundancy": rate([row["redundancy"] for row in rows if row["items"]]),
        "code_share_of_payload": rate([row["code_share"] for row in rows if row["items"]]),
        "items_mean": round(sum(row["items"] for row in rows) / total, 2) if total else 0,
        "empty": sum(row["status"] != "ready" for row in rows),
        "unsupported_fp": f"{false_positives}/{unsupported}",
        "parity": f"{sum(row['parity'] for row in rows)}/{total}",
        "tokens_max": max((row["tokens"] for row in rows), default=0),
        "latency_p50_ms": round(_percentile([row["latency_ms"] for row in rows], 0.5), 1),
        "latency_p95_ms": round(_percentile([row["latency_ms"] for row in rows], 0.95), 1),
    }


def run_suite(suite_path: Path, repos_dir: Path, db_dir: Path, *, memory: bool) -> dict[str, Any]:
    """Index each repository once, then evaluate every case in the suite."""
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    roots = {name: (repos_dir / spec["root"]) for name, spec in suite["repos"].items()}
    databases = {}
    for name, root in roots.items():
        if not root.is_dir():
            raise SystemExit(f"Missing repository for suite {suite_path.name}: {root}")
        databases[name] = db_dir / f"{suite_path.stem}__{name}.sqlite"
        if not databases[name].exists():
            index_codebase_lexical(root, database_path=databases[name])

    if memory:
        tracemalloc.start()
    rows, false_positives = [], 0
    for name, root in roots.items():
        with open_lexical_index(root, database_path=databases[name]) as idx:
            rows.extend(_evaluate_case(idx, case) for case in suite["cases"] if case["repo"] == name)
            for item in suite.get("unsupported", ()):
                if item["repo"] != name:
                    continue
                preview = preview_codebase_evidence(
                    idx, item["q"], None, retrieval="lexical_graph",
                    repo_scope=f"eval:{name}", **LIMITS)
                false_positives += preview.evidence_count > 0
    summary = _summarize(rows, false_positives, len(suite.get("unsupported", ())))
    if memory:
        summary["tracemalloc_peak_mib"] = round(tracemalloc.get_traced_memory()[1] / 2**20, 1)
        tracemalloc.stop()
    return {"suite": suite_path.stem, "summary": summary, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("suites", nargs="+", type=Path)
    parser.add_argument("--repos-dir", type=Path, default=Path("."),
                        help="base directory for relative repository roots")
    parser.add_argument("--db-dir", type=Path, required=True, help="empty or reusable index cache")
    parser.add_argument("--out", type=Path, help="write full per-case results as JSON")
    parser.add_argument("--memory", action="store_true",
                        help="trace peak Python memory (slows latency numbers)")
    args = parser.parse_args()
    args.db_dir.mkdir(parents=True, exist_ok=True)
    reports = [run_suite(path, args.repos_dir, args.db_dir, memory=args.memory)
               for path in args.suites]
    for report in reports:
        print(report["suite"], json.dumps(report["summary"]))
    if args.out:
        args.out.write_text(json.dumps(reports, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
