"""Before/after retrieval metrics on the already spent holdout4 and holdout5 suites. Offline.

python evaluation/retrieval_v2/dev_eval.py --data DIR --out FILE [--experimental] [--without PART ...]
DIR holds repos4, repos5, work4, work5 (indexes are built once under db4_* and db5_*; delete them
after changing the indexer). ``--without`` switches off one experimental component to measure it.
These suites are development data: the numbers are not an unbiased estimate.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "semantic"), str(HERE.parent / "retrieval")]
SUITES = {"4": HERE.parent / "semantic" / "holdout4.json",
          "5": HERE.parent / "architecture_audit" / "holdout5.json"}
MODES = (("keyword-only", "production"), ("with browser scores", "integrated"))
# Fixed wording for every repository: no existing suite asks about a project as a whole.
PROJECT_QUESTIONS = ("What does this project do?", "Give me an overview of the architecture",
                     "What tech stack is used?", "How is the codebase organized?")


def one_repo(job: tuple[Path, str, str, bool, tuple[str, ...]]) -> dict[str, Any]:
    """Evaluate one repository with the unchanged evaluator in evaluation/semantic/run.py."""
    data, tag, name, enabled, without = job
    os.environ["IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL"] = "1" if enabled else "0"
    import numpy as np
    import run

    from importtrail.rag import experimental
    from importtrail.rag.qa import preview_codebase_evidence
    from importtrail.rag.service import open_lexical_index

    experimental.COMPONENTS = frozenset({"concepts", "hops", "filter", "rerank", "macro"} - set(without))
    if enabled:
        run.LIMITS.update(limit=20, max_context_chars=32_000, max_input_tokens=10_000)
    path = SUITES[tag]
    suite = json.loads(path.read_text(encoding="utf-8"))
    if without:  # components never affect acceptance, so an ablation needs the answerable cases only
        suite.update(unsupported=[], followups=[], cross=[{}])
        run.consent_is_bound = lambda *_: True
    pick, by_name = random.Random(17), {}  # the same wrong-repository pairs that run.py draws
    for repo in suite["repos"]:
        others = [case for case in suite["cases"] if case["repo"] != repo]
        by_name[repo] = pick.sample(others, min(run.CROSS_PER_REPO, len(others)))
    cross = suite.get("cross") or [{"repo": name, "case": case["id"]} for case in by_name[name]]
    cross = [] if without else cross
    work, questions, vectors = data / f"work{tag}", [], []
    for repo in suite["repos"]:
        exported = json.loads((work / "chunks" / f"{path.stem}__{repo}.json").read_text(encoding="utf-8"))
        rows = np.fromfile(work / "vectors" / f"{path.stem}__{repo}.bin", dtype=np.float32).reshape(-1, 384)
        count = len(exported["chunks"])
        questions += exported["questions"]
        vectors.append(rows[count:])
        if repo == name:
            chunks, own = exported["chunks"], rows[:count]
    root, database = data / f"repos{tag}", data / f"db{tag}_{'new' if enabled else 'old'}"
    with tempfile.TemporaryDirectory() as folder:
        small = Path(folder)
        (small / "chunks").mkdir()
        (small / "vectors").mkdir()
        (small / "chunks" / f"{path.stem}__{name}.json").write_text(
            json.dumps({"chunks": chunks, "questions": questions}), encoding="utf-8")
        np.concatenate([own, *vectors]).tofile(small / "vectors" / f"{path.stem}__{name}.bin")
        (small / path.name).write_text(json.dumps(
            {**suite, "repos": {name: suite["repos"][name]}, "cross": cross}), encoding="utf-8")
        reports = {mode: run.run(small / path.name, root, database, small, mode) for _, mode in MODES}
    cases = {case["id"]: case for case in suite["cases"]}
    for report in reports.values():
        for row in report["cases"]:
            case = cases[row["id"]]
            row.update(suite=tag, style=case["style"], multi=len(set(case["expected_paths"])) > 1)
            if row["level"] != "strong":
                row.update(complete=False, lines=0.0, rank=0)
    with open_lexical_index(root / suite["repos"][name]["root"],
                            database_path=database / f"{path.stem}__{name}.sqlite") as index:
        shown = [preview_codebase_evidence(index, question, None, retrieval="lexical_graph", **run.LIMITS)
                 for question in PROJECT_QUESTIONS]
    reports["project"] = [{"repo": name, "ready": view.status == "ready",
                           "overview": any(item["path"].lower().startswith(("readme", "package.json"))
                                           for item in view.evidence)} for view in shown]
    return reports


def show(title: str, reports: list[dict[str, Any]]) -> None:
    """Print one line per mode with acceptance and evidence completeness together."""
    print(title)
    for label, mode in MODES:
        rows = [row for report in reports for row in report[mode]["cases"]]

        def complete(**wanted: Any) -> str:
            chosen = [row for row in rows if all(row[key] == value for key, value in wanted.items())]
            return f"{sum(row['complete'] for row in chosen)}/{len(chosen)}"

        def accepted(key: str) -> str:
            chosen = [row for report in reports for row in report[mode][key]]
            return f"{sum(row['level'] == 'strong' for row in chosen)}/{len(chosen)}"

        sent = [row["tokens"] for row in rows if row["level"] == "strong"]
        latency = sorted(row["latency_ms"] for row in rows)
        everything = [row for report in reports for key in ("cases", "unsupported", "cross_repository")
                      for row in report[mode][key]]
        print(f"  {label}: complete h4 {complete(suite='4')} h5 {complete(suite='5')}"
              f" beginner {complete(style='beginner')} flow {complete(style='flow')} multi {complete(multi=True)}"
              f" lines {100 * sum(row['lines'] for row in rows) / len(rows):.1f}%"
              f" | accepted valid {accepted('cases')} near {accepted('unsupported')}"
              f" wrong {accepted('cross_repository')}"
              f" | tokens {round(sum(sent) / max(1, len(sent)))}/{max(sent, default=0)}"
              f" p50/p95 {latency[len(latency) // 2]:.0f}/{latency[int(0.95 * len(latency))]:.0f} ms"
              f" | consent {all(row['consent'] for row in everything)}"
              f" parity {all(row['parity'] for row in everything)}")
    project = [row for report in reports for row in report["project"]]
    print(f"  project questions: answered {sum(row['ready'] for row in project)}/{len(project)}"
          f" with README or package.json {sum(row['overview'] for row in project)}/{len(project)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--experimental", action="store_true")
    parser.add_argument("--without", nargs="*", default=[])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    os.environ["IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL"] = "1" if args.experimental else "0"
    import export_chunks

    jobs = []
    for tag, suite in SUITES.items():
        database = args.data / f"db{tag}_{'new' if args.experimental else 'old'}"
        names = list(json.loads(suite.read_text(encoding="utf-8"))["repos"])
        if not all((database / f"{suite.stem}__{name}.sqlite").exists() for name in names):
            export_chunks.export(suite, args.data / f"repos{tag}", database, args.data / f"export{tag}")
        jobs += [(args.data, tag, name, args.experimental, tuple(args.without)) for name in names]
    with ProcessPoolExecutor(args.workers) as pool:
        reports = list(pool.map(one_repo, jobs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(reports) + "\n", encoding="utf-8")
    show(f"experimental={args.experimental} without={args.without}", reports)


if __name__ == "__main__":
    main()
