"""Offline file-level retrieval benchmark over an expanded labeled JS/TS fixture.

Usage: python -m evaluation.milestone7 (use .venv Python on Windows)
The pinned model is loaded from local cache only; this runner never downloads it.
"""

import json
from math import log2
import os
from pathlib import Path, PureWindowsPath
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from importtrail.ml.embeddings import EmbeddingProvider, MLConfig, SentenceTransformerProvider
from importtrail.rag import index_repository, open_repository_index, retrieve, retrieve_graph

FIXTURE = Path(__file__).with_name("milestone7_fixture.json")
KS = (1, 3, 5)


def score_ranking(paths: tuple[str, ...], relevant: frozenset[str]) -> dict[str, float]:
    """Score a distinct-file ranking using binary labels and full-rank MRR."""
    if not relevant:
        raise ValueError("At least one relevant file is required")
    result: dict[str, float] = {}
    first = next((rank for rank, path in enumerate(paths, 1) if path in relevant), None)
    result["mrr"] = 1 / first if first else 0.0
    for k in KS:
        top = paths[:k]
        result[f"recall_at_{k}"] = len(relevant.intersection(top)) / len(relevant)
        dcg = sum(1 / log2(rank + 1) for rank, path in enumerate(top, 1) if path in relevant)
        ideal = sum(1 / log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
        result[f"ndcg_at_{k}"] = dcg / ideal if ideal else 0.0
    return result


def _distinct_paths(hits: tuple[Any, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(hit.chunk.path for hit in hits))


def _latency(milliseconds: list[float]) -> dict[str, float]:
    ordered = sorted(milliseconds)
    return {"median_ms": round(median(ordered), 3),
            "p95_ms": round(ordered[max(0, int(len(ordered) * 0.95 + 0.999) - 1)], 3)}


def run_benchmark(provider: EmbeddingProvider, fixture: Path = FIXTURE) -> dict[str, Any]:
    """Index an isolated fixture and compare four real retrieval modes."""
    data = json.loads(fixture.read_text(encoding="utf-8"))
    files: dict[str, str] = data["files"]
    queries: list[dict[str, Any]] = data["queries"]
    if len(files) < 8 or len(queries) < 10:
        raise ValueError("Expanded fixture requires at least 8 files and 10 queries")
    if any(not set(item["target_paths"]).issubset(files) or not item["target_paths"]
           for item in queries):
        raise ValueError("Every query must label existing files")
    with TemporaryDirectory(prefix="importtrail-eval-") as temporary:
        root = Path(temporary) / "repo"
        root.mkdir()
        for relative, source in files.items():
            candidate = Path(relative)
            windows_candidate = PureWindowsPath(relative)
            if (candidate.drive or candidate.root or windows_candidate.drive or
                    windows_candidate.root or ".." in candidate.parts or
                    ".." in windows_candidate.parts):
                raise ValueError("Fixture file paths must stay inside its repository")
            target = root / candidate
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source, encoding="utf-8")
        database = Path(temporary) / "index.sqlite3"
        initial = index_repository(root, provider, database_path=database)
        repeat = index_repository(root, provider, database_path=database)
        scores: dict[str, list[dict[str, float]]] = {mode: [] for mode in
                                                      ("lexical", "semantic", "hybrid", "graph")}
        times: dict[str, list[float]] = {mode: [] for mode in scores}
        with open_repository_index(root, provider, database_path=database) as index:
            limit = max(1, len(index.list_chunks()))
            for item in queries:
                query = item["query"]
                relevant = frozenset(item["target_paths"])
                for mode in scores:
                    started = perf_counter()
                    if mode == "graph":
                        report = retrieve_graph(index, query, provider, direction="both",
                                                max_hops=2, seed_limit=3,
                                                context_limit=20, limit=limit)
                    else:
                        report = retrieve(index, query, mode=mode, provider=provider,
                                          limit=limit)
                    times[mode].append((perf_counter() - started) * 1000)
                    if report.configuration_stale or report.stale_files:
                        raise RuntimeError("Evaluation index changed during retrieval")
                    scores[mode].append(score_ranking(_distinct_paths(report.hits), relevant))
    return {"model": provider.identity.model, "revision": provider.identity.revision,
            "fixture": fixture.name, "file_count": len(files), "query_count": len(queries),
            "unit": "distinct source files", "labels": "binary, manually assigned",
            "indexing": {"initial_seconds": round(initial.elapsed_seconds, 3),
                         "unchanged_seconds": round(repeat.elapsed_seconds, 3),
                         "initial_embedded_chunks": initial.chunks_embedded,
                         "repeat_embedded_chunks": repeat.chunks_embedded},
            "methods": {mode: {"metrics": {name: round(sum(row[name] for row in values) /
                                                      len(values), 4) for name in values[0]},
                               "latency": _latency(times[mode])}
                        for mode, values in scores.items()}}


def main() -> None:
    """Print measured results or a clear cache error; never enable downloads."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    provider = SentenceTransformerProvider(MLConfig(allow_download=False))
    try:
        print(json.dumps(run_benchmark(provider), indent=2))
    except (RuntimeError, OSError, ValueError) as error:
        print(json.dumps({"model": provider.identity.model,
                          "revision": provider.identity.revision, "error": str(error)}, indent=2))
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
