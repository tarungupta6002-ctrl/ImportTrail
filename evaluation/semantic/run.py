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
import re
import sys
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "retrieval")]

import prototype as proto  # noqa: E402
from run_eval import LIMITS, RecordingLLM, _matches  # noqa: E402

from importtrail.rag.qa import (  # noqa: E402
    ConsentMismatchError,
    ConversationTurn,
    _clean_for_llm,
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


class PayloadRecorder(RecordingLLM):
    """Also keep the question and history exactly as a provider would receive them."""

    def __init__(self) -> None:
        super().__init__()
        self.question, self.turns = "", 0

    def generate(self, messages: list[Any]) -> str:
        self.question = json.loads(messages[-1].content)["question"]
        self.turns = len(messages) - 2
        return super().generate(messages)


def consent_is_bound(index: Any, question: str, shown: Any, options: dict[str, Any]) -> bool:
    """A changed evidence, consent or question must be refused before the provider is called."""
    good = {"expected_snapshot_id": shown.snapshot_id, "expected_evidence_digest": shown.evidence_digest,
            "expected_consent_digest": shown.consent_digest}
    changes = [(question, {**good, "expected_evidence_digest": "0" * 64}),
               (question, {**good, "expected_consent_digest": "0" * 64}), (question + " ?", good)]
    for text, digests in changes:
        llm = PayloadRecorder()
        try:
            report = ask_codebase(index, text, None, llm, retrieval="lexical_graph", **digests, **options)
        except ConsentMismatchError:
            continue
        if llm.evidence or report.status != "insufficient_evidence":
            return False
    return True


def verified_lines(root: Path, item: dict[str, Any]) -> tuple[set[int], int]:
    """Compare each claimed line with the source file; return proven lines and mismatches."""
    source = (root / item["path"]).read_text(encoding="utf-8", errors="replace").split("\n")
    code = [line for line in item["code"].split("\n") if not re.fullmatch(r"\.\.\. \(L\d+-L\d+ omitted\) \.\.\.", line)]
    claimed = [line for start, end in item["excerpt_ranges"] for line in range(start, end + 1)]
    proven = set()
    for i, (line, sent) in enumerate(zip(claimed, code)):
        text = _clean_for_llm(source[line - 1], multiline=True).strip() if line <= len(source) else None
        # Syntax chunks start after "export"/"const" and end before ";": accept that only at their edges.
        trimmed = i in (0, len(code) - 1) and text and sent.strip() in text and 2 * len(sent.strip()) >= len(text)
        if text == sent.strip() or trimmed:
            proven.add(line)
    return proven, max(len(claimed), len(code)) - len(proven)


def payload(index: Any, question: str, scores: list[tuple[str, float]], variant: str,
            scope: str, history: tuple[ConversationTurn, ...] = ()) -> dict[str, Any]:
    """Return the evidence a provider would receive and how it was graded."""
    options: dict[str, Any] = {**LIMITS, "repo_scope": scope}
    if history:
        options["history"] = history
    llm = PayloadRecorder()
    consent = True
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
            consent = consent_is_bound(index, question, shown, {**options, "hint_chunk_ids": hints})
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
        if level == "strong":
            consent = consent_is_bound(index, question, shown, {**options, "semantic": semantic})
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
    if llm.question and (llm.question != _clean_for_llm(question) or llm.turns != len(history)):
        consent = False
    return {"consent": consent, "level": level, "sent": sent, "latency_ms": elapsed * 1000,
            "tokens": shown.input_tokens_estimate,
            "parity": sent == json.loads(json.dumps(list(shown.evidence)))}


def score(case: dict[str, Any], result: dict[str, Any], root: Path | None = None) -> dict[str, Any]:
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
        "parity": result["parity"], "consent": result["consent"],
        "evidence": [f"{item['path']}::{item['symbol_name']}" for item in sent],
    }
    if case.get("essential"):
        if root is None:
            lines = {(item["path"], line) for item in sent
                     for start, end in item["excerpt_ranges"] for line in range(start, end + 1)}
        else:  # count only lines whose text really is in the serialized payload
            checked = [(item["path"], *verified_lines(root, item)) for item in sent]
            lines = {(path, line) for path, proven, _ in checked for line in proven}
            row["mismatched_lines"] = sum(wrong for _, _, wrong in checked)
        needed = [(next((item["path"] for item in sent
                         if _matches(item["path"], [span["path"]], substring)), None), line)
                  for span in case["essential"] for line in range(span["start"], span["end"] + 1)]
        row["lines"] = sum(item in lines for item in needed) / len(needed)
        row["complete"] = row["lines"] >= 0.8
    if case.get("tokens"):
        code = "\n".join(item["code"] for item in sent if _matches(item["path"], expected, substring))
        row["facts"] = sum(token in code for token in case["tokens"]) / len(case["tokens"])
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

    rows_out, unsupported, cross, followups = [], [], [], []
    by_id = {case["id"]: case for case in suite["cases"]}
    pick = random.Random(17)
    for name, spec in suite["repos"].items():
        others = [case for case in suite["cases"] if case["repo"] != name]
        with open_lexical_index(repos / spec["root"],
                                database_path=databases / f"{suite_path.stem}__{name}.sqlite") as index:
            def ask(question: str, history: tuple[ConversationTurn, ...] = ()) -> dict[str, Any]:
                cosine = vectors[name] @ queries[question]
                top = np.argsort(-cosine, kind="stable")[:proto.MAX_CANDIDATES]
                scores = [(chunk_ids[name][i], float(cosine[i])) for i in top]
                return payload(index, question, scores, variant, f"eval:{name}", history)

            def refused(question: str) -> dict[str, Any]:
                result = ask(question)
                return {key: result[key] for key in ("level", "tokens", "parity", "consent")}

            root = repos / spec["root"]
            rows_out += [score(case, ask(case["q"]), root) for case in suite["cases"] if case["repo"] == name]
            unsupported += [{"repo": name, "kind": item.get("kind"), "q": item["q"],
                             **refused(item["q"])}
                            for item in suite.get("unsupported", ()) if item["repo"] == name]
            pairs = ([by_id[pair["case"]] for pair in suite["cross"] if pair["repo"] == name]
                     if "cross" in suite else pick.sample(others, min(CROSS_PER_REPO, len(others))))
            cross += [{"repo": name, "case": case["id"], "q": case["q"], **refused(case["q"])}
                      for case in pairs]
            followups += [score(case, ask(case["q"], tuple(ConversationTurn(**turn) for turn in case["history"])),
                                root) for case in suite.get("followups", ()) if case["repo"] == name]
    return {"suite": suite_path.stem, "variant": variant, "cases": rows_out,
            "unsupported": unsupported, "cross_repository": cross, "followups": followups}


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
