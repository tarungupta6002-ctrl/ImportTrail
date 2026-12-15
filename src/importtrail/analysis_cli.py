"""JSON command line interface for repository dependency analysis."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from importtrail.analysis import analyze_repository


def main(argv: Sequence[str] | None = None) -> int:
    """Print a JSON analysis report and return a process exit code."""
    parser = argparse.ArgumentParser(description="Analyze JavaScript and TypeScript dependencies.")
    parser.add_argument("root", nargs="?", type=Path, default=Path("."), help="Repository root")
    parser.add_argument(
        "--exclude", action="append", default=[], metavar="GLOB", help="Exclude a path or name glob"
    )
    arguments = parser.parse_args(argv)
    try:
        result = analyze_repository(arguments.root, arguments.exclude)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
