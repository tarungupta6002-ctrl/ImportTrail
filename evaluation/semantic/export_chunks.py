"""Index a suite and export the exact chunk payload the browser receives, plus its questions.

python export_chunks.py SUITE.json --repos-dir DIR --db-dir DIR --work-dir DIR
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
from pathlib import Path
from typing import Any

import importtrail.ml.dashboard as dashboard
from importtrail.rag.service import index_codebase_lexical, open_lexical_index

BROWSER_CHUNK_LIMIT = 5_000


def export(suite_path: Path, repos: Path, databases: Path, work: Path) -> None:
    """Write one ``{chunks, questions}`` file per repository."""
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    databases.mkdir(parents=True, exist_ok=True)
    (work / "chunks").mkdir(parents=True, exist_ok=True)
    # Large repositories exceed the default budget; lift it for measurement only.
    unlimited: Callable[[], int] = lambda: 10**9
    dashboard._max_files = dashboard._max_bytes = dashboard._max_chunks = unlimited
    dashboard.lexical_index_status = lambda _root: {"indexed": True}
    for name, spec in suite["repos"].items():
        root = repos / spec["root"]
        database = databases / f"{suite_path.stem}__{name}.sqlite"
        if not database.exists():
            index_codebase_lexical(root, database_path=database)
        dashboard.open_lexical_index = (
            lambda path, database=database: open_lexical_index(path, database_path=database))
        chunks: list[dict[str, Any]] = []
        offset: int | None = 0
        while offset is not None and len(chunks) < BROWSER_CHUNK_LIMIT:
            page = dashboard.lexical_dashboard_chunks(
                root, 2_000, offset=offset, include_graph_summary=False)
            chunks += page["chunks"]
            offset = page["next_offset"]
        # Cross-repository negatives need every question, so embed them all once per suite.
        questions = [case["q"] for case in [*suite["cases"], *suite.get("unsupported", ()),
                                            *suite.get("followups", ())]
                     if case["repo"] == name]
        (work / "chunks" / f"{suite_path.stem}__{name}.json").write_text(
            json.dumps({"chunks": chunks, "questions": questions}), encoding="utf-8")
        print(name, len(chunks), "chunks", len(questions), "questions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("suite", type=Path)
    for option in ("--repos-dir", "--db-dir", "--work-dir"):
        parser.add_argument(option, type=Path, required=True)
    args = parser.parse_args()
    export(args.suite, args.repos_dir, args.db_dir, args.work_dir)
