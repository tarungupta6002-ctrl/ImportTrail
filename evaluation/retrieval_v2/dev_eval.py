"""Before/after retrieval metrics on the already spent holdout4 and holdout5 suites. Offline.

python evaluation/retrieval_v2/dev_eval.py --data DIR --out FILE [--experimental]
DIR holds repos4, repos5, work4, work5 (indexes are rebuilt under db_<mode>).
These suites are development data: the numbers are not an unbiased estimate.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "semantic"), str(HERE.parent / "retrieval")]
SUITES = {"4": HERE.parent / "semantic" / "holdout4.json",
          "5": HERE.parent / "architecture_audit" / "holdout5.json"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--experimental", action="store_true")
    args = parser.parse_args()
    os.environ["IMPORTTRAIL_EXPERIMENTAL_RETRIEVAL"] = "1" if args.experimental else "0"
    import export_chunks
    import run

    if args.experimental:
        run.LIMITS.update(limit=20, max_context_chars=32_000, max_input_tokens=10_000)
    results = {}
    for tag, suite in SUITES.items():
        database = args.data / f"db{tag}_{'new' if args.experimental else 'old'}"
        export_chunks.export(suite, args.data / f"repos{tag}", database, args.data / f"export{tag}")
        for variant in ("production", "integrated"):
            report = run.run(suite, args.data / f"repos{tag}", database, args.data / f"work{tag}", variant)
            spec = json.loads(suite.read_text(encoding="utf-8"))
            paths = {case["id"]: len(set(case["expected_paths"])) for case in spec["cases"]}
            styles = {case["id"]: case["style"] for case in spec["cases"]}
            for row in report["cases"]:
                row["multi"], row["style"] = paths[row["id"]] > 1, styles[row["id"]]
                if row["level"] != "strong":
                    row.update(complete=False, lines=0.0, rank=0)
            results[f"{tag}:{variant}"] = report
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results) + "\n", encoding="utf-8")
    for name, rows in (("keyword-only", "production"), ("with browser scores", "integrated")):
        for tag in SUITES:
            report = results[f"{tag}:{rows}"]
            cases = report["cases"]

            def count(select, test) -> str:
                chosen = [row for row in cases if select(row)]
                return f"{sum(bool(test(row)) for row in chosen)}/{len(chosen)}"

            def every(row):
                return True

            sent = [row["tokens"] for row in cases if row["level"] == "strong"]
            print(f"holdout{tag} {name}: complete {count(every, lambda r: r['complete'])}"
                  f" beginner {count(lambda r: r['style'] == 'beginner', lambda r: r['complete'])}"
                  f" multi {count(lambda r: r['multi'], lambda r: r['complete'])}"
                  f" rejected {count(every, lambda r: r['level'] != 'strong')}"
                  f" near {sum(r['level'] == 'strong' for r in report['unsupported'])}/{len(report['unsupported'])}"
                  f" wrong {sum(r['level'] == 'strong' for r in report['cross_repository'])}/{len(report['cross_repository'])}"
                  f" tokens {round(sum(sent) / max(1, len(sent)))}/{max(sent, default=0)}")


if __name__ == "__main__":
    main()
