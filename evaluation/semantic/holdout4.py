"""Validate, report and sample the holdout4 suite. No network or model calls.

python holdout4.py validate --repos-dir DIR      check commits, spans and fact tokens against source
python holdout4.py plan                          write the frozen live-test sample
python holdout4.py report DEFAULT.json SEMANTIC.json --out FILE
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import math
from pathlib import Path
import random
import subprocess
from typing import Any

HERE = Path(__file__).resolve().parent
SUITE, PLAN = HERE / "holdout4.json", HERE / "holdout4_live_plan.json"
LIVE_SEED, BOOTSTRAP_SEED, RESAMPLES = 4104, 4105, 10_000
Row = dict[str, Any]


def validate(repos: Path) -> None:
    """Fail unless counts, commits, line ranges and fact tokens all match the fixed checkouts."""
    suite = json.loads(SUITE.read_text(encoding="utf-8"))
    cases, follow = suite["cases"], suite["followups"]
    counts = [len(suite["repos"]), len(cases), len(suite["unsupported"]), len(suite["cross"]), len(follow)]
    assert counts == [16, 96, 32, 192, 16], counts
    questions = [item["q"] for item in [*cases, *suite["unsupported"], *follow]]
    assert len(set(questions)) == len(questions), "duplicate question"
    problems = []
    for name, spec in suite["repos"].items():
        head = subprocess.run(["git", "-C", str(repos / name), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
        assert head == spec["commit"], name
        own = [case for case in cases if case["repo"] == name]
        assert sorted(case["style"] for case in own) == ["beginner"] * 3 + ["symbol"] * 3, name
    for case in [*cases, *follow]:
        text = ""
        for span in case["essential"]:
            lines = (repos / case["repo"] / span["path"]).read_text(encoding="utf-8").split("\n")
            assert 1 <= span["start"] <= span["end"] <= len(lines), case["id"]
            text += "\n".join(lines[span["start"] - 1:span["end"]]) + "\n"
        problems += [(case["id"], token) for token in case["tokens"] if token not in text]
    assert not problems, problems
    print("valid", counts)


def plan() -> None:
    """Draw the live sample from the suite alone, so retrieval results cannot influence it."""
    suite, pick = json.loads(SUITE.read_text(encoding="utf-8")), random.Random(LIVE_SEED)
    valid = pick.sample([case["id"] for case in suite["cases"]], 48)
    unsupported = pick.sample([item["id"] for item in suite["unsupported"]], 16)
    cross = pick.sample(suite["cross"], 16)
    stability = pick.sample(valid, len(valid))
    PLAN.write_text(json.dumps({"seed": LIVE_SEED, "valid": valid, "unsupported": unsupported,
                                "wrong_repo": cross, "stability_order": stability}, indent=1) + "\n",
                    encoding="utf-8", newline="\n")


def wilson(hits: int, total: int) -> str:
    """Format a rate with its 95% Wilson interval."""
    if not total:
        return "0/0"
    z, rate = 1.959964, hits / total
    base = 1 + z * z / total
    middle = (rate + z * z / (2 * total)) / base
    half = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / base
    return f"{hits}/{total} = {100 * rate:.1f}% [{100 * max(0, middle - half):.1f}, {100 * min(1, middle + half):.1f}]"


def difference(left: list[Row], right: list[Row], test: Callable[[Row], bool]) -> str:
    """Semantic minus Default in points; the 95% interval resamples whole repositories."""
    groups: dict[str, list[int]] = {}
    for a, b in zip(left, right, strict=True):
        assert (a["repo"], a.get("id"), a.get("q")) == (b["repo"], b.get("id"), b.get("q"))
        groups.setdefault(a["repo"], []).append(int(test(b)) - int(test(a)))
    values, pick = list(groups.values()), random.Random(BOOTSTRAP_SEED)

    def points(chosen: list[list[int]]) -> float:
        return 100 * sum(map(sum, chosen)) / sum(map(len, chosen))

    draws = sorted(points(pick.choices(values, k=len(values))) for _ in range(RESAMPLES))
    return f"{points(values):+.1f} [{draws[int(0.025 * RESAMPLES)]:+.1f}, {draws[int(0.975 * RESAMPLES) - 1]:+.1f}]"


def is_level(*levels: str) -> Callable[[Row], bool]:
    """Return a test for the evidence grade."""
    return lambda row: row["level"] in levels


def right_file(row: Row) -> bool:
    """At least one expected file is in the evidence."""
    return bool(row["rank"])


def report(paths: list[Path], out: Path) -> None:
    """Write every frozen metric for both modes, their paired difference and the offline gate."""
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    assert [run["variant"] for run in runs] == ["production", "integrated"]
    result: dict[str, Any] = {"modes": {}, "difference_semantic_minus_default": {}}
    metrics: list[tuple[str, str, Callable[[Row], bool]]] = []
    for level in ("strong", "weak", "none"):
        metrics.append((f"valid_{level}", "cases", is_level(level)))
    metrics += [
        ("strong_right_file", "cases", lambda row: row["level"] == "strong" and right_file(row)),
        ("strong_complete", "cases", lambda row: row["level"] == "strong" and row["complete"]),
        ("strong_all_facts", "cases", lambda row: row["level"] == "strong" and row["facts"] == 1),
        ("strong_wrong_file", "cases", lambda row: row["level"] == "strong" and not right_file(row)),
        ("strong_or_weak_complete", "cases", lambda row: bool(row["complete"])),
        ("false_rejection_none", "cases", is_level("none")),
        ("not_sent_weak_or_none", "cases", is_level("weak", "none"))]
    for key, label in (("unsupported", "unsupported"), ("cross_repository", "wrong_repo")):
        metrics += [(f"{label}_false_acceptance_strong", key, is_level("strong")),
                    (f"{label}_shown_weak", key, is_level("weak"))]
    metrics += [("followup_strong", "followups", is_level("strong")),
                ("followup_weak", "followups", is_level("weak")),
                ("followup_strong_right_file", "followups",
                 lambda row: row["level"] == "strong" and right_file(row)),
                ("followup_strong_complete", "followups",
                 lambda row: row["level"] == "strong" and row["complete"])]
    for run in runs:
        mode: dict[str, Any] = {name: wilson(sum(map(test, run[key])), len(run[key])) for name, key, test in metrics}
        for level in ("strong", "weak"):  # quality inside one grade
            rows = [row for row in run["cases"] if row["level"] == level]
            mode[f"within_{level}"] = {
                "right_file": wilson(sum(map(right_file, rows)), len(rows)),
                "complete": wilson(sum(row["complete"] for row in rows), len(rows)),
                "all_facts": wilson(sum(row["facts"] == 1 for row in rows), len(rows))}
        for field in ("style", "category"):
            tag = {case["id"]: case[field] for case in json.loads(SUITE.read_text(encoding="utf-8"))["cases"]}
            mode[f"strong_complete_by_{field}"] = {
                value: wilson(sum(row["level"] == "strong" and row["complete"] for row in rows), len(rows))
                for value in sorted(set(tag.values()))
                for rows in [[row for row in run["cases"] if tag[row["id"]] == value]]}
        everything = [*run["cases"], *run["followups"], *run["unsupported"], *run["cross_repository"]]
        mode["evidence_parity_failures"] = sum(not row["parity"] for row in everything)
        mode["consent_failures"] = sum(not row["consent"] for row in everything)
        mode["mismatched_source_lines"] = sum(row["mismatched_lines"] for row in [*run["cases"], *run["followups"]])
        result["modes"][run["variant"]] = mode
    for name, key, test in metrics:
        result["difference_semantic_minus_default"][name] = difference(runs[0][key], runs[1][key], test)

    def strong(run: Row, key: str) -> int:
        return sum(row["level"] == "strong" for row in run[key])

    cross, unsupported = [[strong(run, key) for run in runs] for key in ("cross_repository", "unsupported")]
    result["offline_gate"] = {"wrong_repo_at_least_halved": 2 * cross[1] <= cross[0],
                              "unsupported_not_higher": unsupported[1] <= unsupported[0]}
    chosen = json.loads(PLAN.read_text(encoding="utf-8"))
    cost: dict[str, Any] = {}
    for run in runs:
        levels = {row["id"]: row for row in run["cases"]}
        items = json.loads(SUITE.read_text(encoding="utf-8"))["unsupported"]
        assert [item["q"] for item in items] == [row["q"] for row in run["unsupported"]]
        absent = {item["id"]: row for item, row in zip(items, run["unsupported"], strict=True)}
        pairs = {(row["repo"], row["case"]): row for row in run["cross_repository"]}
        groups = {"valid": [levels[i] for i in chosen["valid"]],
                  "unsupported": [absent[i] for i in chosen["unsupported"]],
                  "wrong_repo": [pairs[pair["repo"], pair["case"]] for pair in chosen["wrong_repo"]]}
        repeats = [levels[i] for i in chosen["stability_order"] if levels[i]["level"] == "strong"][:10]
        sent = [row for rows in groups.values() for row in rows if row["level"] == "strong"]
        cost[run["variant"]] = {
            "calls": {name: sum(row["level"] == "strong" for row in rows) for name, rows in groups.items()},
            "stability_calls": len(repeats),
            "input_tokens_estimate": sum(row["tokens"] for row in [*sent, *repeats])}
    result["live_plan_dispatch"] = cost
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("validate", "plan", "report"))
    parser.add_argument("reports", type=Path, nargs="*")
    parser.add_argument("--repos-dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "validate":
        validate(args.repos_dir)
    elif args.command == "plan":
        plan()
    else:
        report(args.reports, args.out)
