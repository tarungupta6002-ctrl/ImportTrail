"""Command line interface for repository scanning."""

import argparse
import json
from pathlib import Path
from collections.abc import Sequence

from importtrail.scanner import scan_repository


def main(argv: Sequence[str] | None = None) -> int:
    """Print matching paths as JSON and return a process exit code."""
    parser = argparse.ArgumentParser(description="Find JavaScript and TypeScript files.")
    parser.add_argument("root", nargs="?", type=Path, default=Path("."), help="Repository root")
    parser.add_argument(
        "--exclude", action="append", default=[], metavar="GLOB", help="Exclude a path or name glob"
    )
    arguments = parser.parse_args(argv)
    try:
        paths = scan_repository(arguments.root, arguments.exclude)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps([path.as_posix() for path in paths], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
