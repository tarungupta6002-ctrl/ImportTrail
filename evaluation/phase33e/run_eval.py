"""CLI runner for Phase 3.3e offline evaluation and cost estimation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from evaluator import estimate_evaluation_cost, run_offline_evaluation  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 3.3e independent AI evaluation harness")
    parser.add_argument("--estimate-cost", action="store_true", help="Measure preview tokens and estimate live LLM cost (zero network calls).")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    result = estimate_evaluation_cost() if args.estimate_cost else run_offline_evaluation()
    rendered = json.dumps(result, indent=2)
    if args.out is not None:
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
