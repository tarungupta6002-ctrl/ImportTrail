"""Compare retrieval approaches at the serialized provider payload. No network or model calls.

python run.py SUITE.json --repos-dir DIR --db-dir DIR --work-dir DIR --variant NAME --out FILE

These are retrieval metrics, never answer-accuracy metrics.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "retrieval")]

import prototype as proto  # noqa: E402
from run_eval import LIMITS, RecordingLLM, _matches  # noqa: E402

from importtrail.rag.qa import (  # noqa: E402
    ask_codebase,
    compute_snapshot_id,
    preview_codebase_evidence,
)
from importtrail.rag.semantic_fusion import SemanticCandidates  # noqa: E402
from importtrail.rag.service import open_lexical_index  # noqa: E402

VARIANTS = ("production", "production_hints", "semantic_only", "fusion", "fusion_graph", "graded",
            "graded_open",  # graded was the primary prototype; graded_open a looser secondary check
            "integrated")   # the shipped opt-in mode in src/importtrail/rag/semantic_fusion.py
HINTS = 20
CROSS_PER_REPO = 12


def payload(index: Any, question: str, scores: list[tuple[str, float]], variant: str,
            scope: str) -> dict[str, Any]:
    """Return the evidence a provider would receive and how it was graded."""
    options: dict[str, Any] = {**LIMITS, "repo_scope": scope}
    llm = RecordingLLM()
    started = time.perf_counter()
    if variant.startswith("production"):
        hints = tuple(cid for cid, _ in scores[:HINTS]) if variant.endswith("hints") else ()
        shown = preview_codebase_evidence(index, question, None, retrieval="lexical_graph",
                                          provider="mock", model="mock-1", hint_chunk_ids=hints, **options)
        elapsed = time.perf_counter() - started
        level = "strong" if shown.status == "ready" else "none"
        if level != "none":
            ask_codebase(index, question, None, llm, retrieval="lexical_graph", hint_chunk_ids=hints,
                         expected_snapshot_id=shown.snapshot_id,
                         expected_evidence_digest=shown.evidence_digest,
                         expected_consent_digest=shown.consent_digest, **options)
    elif variant == "integrated":
        semantic = SemanticCandidates(compute_snapshot_id(index), tuple(scores))
        started = time.perf_counter()
        shown = preview_codebase_evidence(index, question, None, retrieval="lexical_graph",
                                          provider="mock", model="mock-1", semantic=semantic, **options)
        elapsed = time.perf_counter() - started
        level = shown.semantic.confidence or ("strong" if shown.status == "ready" else "none")
        digests = {"expected_snapshot_id": shown.snapshot_id,
                   "expected_evidence_digest": shown.evidence_digest,
                   "expected_consent_digest": shown.consent_digest} if shown.consent_digest else {}
        ask_codebase(index, question, None, llm, retrieval="lexical_graph", semantic=semantic,
                     **digests, **options)
        if (llm.evidence != []) != (level == "strong"):
            raise AssertionError(f"Only strong evidence may reach a provider: {question}")
        if level == "weak":  # previewed to the user, never sent
            llm.evidence = json.loads(json.dumps(list(shown.evidence)))
    else:
        policy = proto.Policy(graph={"fusion": "never", "semantic_only": "never",
                                     "fusion_graph": "always"}.get(variant, "selective"))
        if variant == "semantic_only":
            policy = replace(policy, lexical_weight=0.0)
        elif variant == "graded_open":
            policy = replace(policy, weak=0.40, verify=0.15)
        snapshot = compute_snapshot_id(index)
        started = time.perf_counter()
        graded = proto.preview(index, question, scores, candidate_snapshot=snapshot, policy=policy,
                               provider="mock", model="mock-1", **options)
        elapsed = time.perf_counter() - started
        shown, level = graded.preview, graded.level
        if level != "none":
            proto.ask(index, question, llm, scores, candidate_snapshot=snapshot, expected=graded,
                      policy=policy, **options)
    sent = llm.evidence
    return {"level": level, "sent": sent, "latency_ms": elapsed * 1000,
            "tokens": shown.input_tokens_estimate,
            "parity": sent == json.loads(json.dumps(list(shown.evidence)))}


def score(case: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Measure expected files and essential source lines in the sent evidence."""
    sent, expected = result["sent"], case["expected_paths"]
    substring = case.get("match") == "substring"
    hits = [_matches(item["path"], expected, substring) for item in sent]
    row = {
        "id": case["id"], "repo": case["repo"], "category": case.get("category"),
        "level": result["level"], "rank": hits.index(True) + 1 if any(hits) else 0,
        "files": sum(any(_matches(item["path"], [path], substring) for item in sent)
                     for path in expected) / len(expected),
        "precision": sum(hits) / len(hits) if hits else None,
        "latency_ms": round(result["latency_ms"], 1), "tokens": result["tokens"],
        "parity": result["parity"],
        "evidence": [f"{item['path']}::{item['symbol_name']}" for item in sent],
    }
    if case.get("essential"):
        lines = {(item["path"], line) for item in sent
                 for start, end in item["excerpt_ranges"] for line in range(start, end + 1)}
        needed = [(next((item["path"] for item in sent
                         if _matches(item["path"], [span["path"]], substring)), None), line)
                  for span in case["essential"] for line in range(span["start"], span["end"] + 1)]
        row["lines"] = sum(item in lines for item in needed) / len(needed)
        row["complete"] = row["lines"] >= 0.8
    return row


def run(suite_path: Path, repos: Path, databases: Path, work: Path, variant: str) -> dict[str, Any]:
    """Evaluate answerable, unsupported and wrong-repository questions."""
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    chunk_ids, vectors, queries = {}, {}, {}
    for name in suite["repos"]:
        exported = json.loads((work / "chunks" / f"{suite_path.stem}__{name}.json")
                              .read_text(encoding="utf-8"))
        rows = np.fromfile(work / "vectors" / f"{suite_path.stem}__{name}.bin",
                           dtype=np.float32).reshape(-1, 384)
        chunk_ids[name] = [chunk["id"] for chunk in exported["chunks"]]
        vectors[name] = rows[:len(chunk_ids[name])]
        queries.update(zip(exported["questions"], rows[len(chunk_ids[name]):]))

    rows_out, unsupported, cross = [], [], []
    pick = random.Random(17)
    for name, spec in suite["repos"].items():
        others = [case for case in suite["cases"] if case["repo"] != name]
        with open_lexical_index(repos / spec["root"],
                                database_path=databases / f"{suite_path.stem}__{name}.sqlite") as index:
            def ask(question: str) -> dict[str, Any]:
                cosine = vectors[name] @ queries[question]
                top = np.argsort(-cosine, kind="stable")[:proto.MAX_CANDIDATES]
                scores = [(chunk_ids[name][i], float(cosine[i])) for i in top]
                return payload(index, question, scores, variant, f"eval:{name}")

            rows_out += [score(case, ask(case["q"])) for case in suite["cases"] if case["repo"] == name]
            unsupported += [{"repo": name, "kind": item.get("kind"), "q": item["q"],
                             "level": ask(item["q"])["level"]}
                            for item in suite.get("unsupported", ()) if item["repo"] == name]
            cross += [{"repo": name, "q": case["q"], "level": ask(case["q"])["level"]}
                      for case in pick.sample(others, min(CROSS_PER_REPO, len(others)))]
    return {"suite": suite_path.stem, "variant": variant, "cases": rows_out,
            "unsupported": unsupported, "cross_repository": cross}


def summarize(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool cases; accuracy, coverage and false acceptance are always reported together."""
    cases = [row for report in reports for row in report["cases"]]
    lined = [row for row in cases if "lines" in row]

    def percent(values: list[float]) -> float:
        return round(100 * sum(values) / len(values), 1) if values else 0.0

    def levels(key: str) -> str:
        items = [item["level"] for report in reports for item in report[key]]
        return f"{items.count('strong')}+{items.count('weak')}/{len(items)}"

    latency = sorted(row["latency_ms"] for row in cases)
    strong = [row for row in cases if row["level"] == "strong"]
    weak = [row for row in cases if row["level"] == "weak"]
    return {
        "cases": len(cases), "recall@1": percent([row["rank"] == 1 for row in cases]),
        "recall@3": percent([0 < row["rank"] <= 3 for row in cases]),
        "evidence_hit": percent([row["rank"] > 0 for row in cases]),
        "files": percent([row["files"] for row in cases]),
        "lines": percent([row["lines"] for row in lined]),
        "complete": percent([row["complete"] for row in lined]),
        "precision": percent([row["precision"] for row in cases if row["precision"] is not None]),
        "strong": len(strong), "strong_hit": percent([row["rank"] > 0 for row in strong]),
        "weak": len(weak), "weak_hit": percent([row["rank"] > 0 for row in weak]),
        "none": len(cases) - len(strong) - len(weak),
        "unsupported_strong+weak": levels("unsupported"),
        "cross_strong+weak": levels("cross_repository"),
        "parity": all(row["parity"] for row in cases),
        "tokens_max": max(row["tokens"] for row in cases),
        "latency_p50": latency[len(latency) // 2],
        "latency_p95": latency[max(0, math.ceil(0.95 * len(latency)) - 1)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("suite", type=Path)
    for option in ("--repos-dir", "--db-dir", "--work-dir", "--out"):
        parser.add_argument(option, type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    args = parser.parse_args()
    report = run(args.suite, args.repos_dir, args.db_dir, args.work_dir, args.variant)
    report["summary"] = summarize([report])
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(args.variant, json.dumps(report["summary"]))
