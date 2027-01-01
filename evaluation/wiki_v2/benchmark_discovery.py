"""Reproducible, portable offline benchmark for Detailed Wiki discovery (Phase DW-2).

Contains zero private data and zero machine-specific paths. Pass repositories via CLI:

    python evaluation/wiki_v2/benchmark_discovery.py \\
        --repo nanoid=/path/to/nanoid \\
        --repo p-queue=/path/to/p-queue \\
        --out /tmp/dw2_bench.json

Measures per repository:
- Quick Wiki v1 vs Detailed Wiki v2 feature/page counts
- Archetypes detected (including library entry resolution)
- Core / missing / shared / excluded file counts
- Single-file feature and single-file subfeature fragmentation counts
- Cross-layer edge count and average adaptive sections per feature
- Wall-clock runtime (ms) and process peak RSS (MiB)
"""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

from importtrail.analysis import analyze_repository
from importtrail.rag.service import index_codebase_lexical, open_lexical_index
from importtrail.rag.wiki import topics as v1_topics
from importtrail.rag.wiki_discover import discover_repository
from importtrail.rag.wiki_sections import plan_feature_sections


def _peak_rss_mib() -> float:
    """Return current process peak RSS in MiB across Windows, Linux, and macOS."""
    if sys.platform == "win32":
        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PMC), ctypes.c_ulong]
        kernel32.K32GetProcessMemoryInfo.restype = ctypes.c_int
        if kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)
        return 0.0
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes; Linux reports KiB.
        divisor = (1024 * 1024) if sys.platform == "darwin" else 1024
        return round(usage / divisor, 2)
    except Exception:
        return 0.0


def evaluate_repo(label: str, repo_path: Path) -> dict[str, Any]:
    """Run Quick Wiki v1 and Detailed Wiki v2 discovery on one local repository."""
    if not repo_path.is_dir():
        raise FileNotFoundError(f"Repository path not found: {repo_path}")

    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "idx.sqlite3"
        t0 = time.perf_counter()
        index_codebase_lexical(repo_path, database_path=db)
        with open_lexical_index(repo_path, database_path=db) as index:
            rep = discover_repository(index)
            with index.snapshot():
                chunks = index.list_chunks()
        elapsed_ms = round((time.perf_counter() - t0) * 1000)

        analysis = analyze_repository(repo_path)
        eligible = {p for p, role in rep.file_roles.items() if role in ("core", "schema", "infra")}
        v1_imports = [(d.source, d.target) for d in analysis.dependencies if d.source in eligible and d.target in eligible]
        v1_pages = v1_topics(sorted(eligible), v1_imports, rep.routes)

        section_counts = [len(plan_feature_sections(rep, node, chunks)) for node in rep.features]
        sub_nodes = [sub for node in rep.features for sub in node.subfeatures]
        single_file_features = sum(1 for node in rep.features if len(node.files) == 1)
        single_file_subs = sum(1 for sub in sub_nodes if len(sub.files) == 1)
        infra_nodes = [node for node in rep.features if node.title == "Infrastructure"]
        schema_owners = [node.title for node in rep.features if any(f.endswith((".prisma", ".sql", ".graphql", ".gql")) for f in node.files)]

        return {
            "repo": label,
            "archetypes": list(rep.archetypes.active_labels),
            "library_entries": list(rep.archetypes.library_entries),
            "v1_pages": len(v1_pages),
            "v2_features": len(rep.features),
            "v2_subfeatures": len(sub_nodes),
            "v2_primary_features": sum(1 for node in rep.features if node.tier == "primary"),
            "v2_secondary_features": sum(1 for node in rep.features if node.tier == "secondary"),
            "single_file_features": single_file_features,
            "single_file_subfeatures": single_file_subs,
            "core_files": len(eligible),
            "missing_core_files": len(rep.missing_core_files),
            "shared_files": sum(1 for owners in rep.shared_by.values() if len(owners) >= 2),
            "cross_layer_edges": len(rep.cross_layer_edges),
            "excluded_counts": dict(sorted(rep.excluded_counts.items())),
            "avg_sections_per_feature": round(sum(section_counts) / max(1, len(section_counts)), 2),
            "infrastructure_file_count": sum(len(n.files) for n in infra_nodes),
            "schema_owner_features": schema_owners,
            "top_features": [
                {
                    "title": n.title,
                    "domain": n.domain,
                    "tier": n.tier,
                    "files": len(n.files),
                    "routes": len(n.routes),
                    "subfeatures": len(n.subfeatures),
                }
                for n in rep.features[:12]
            ],
            "elapsed_ms": elapsed_ms,
            "peak_rss_mib": _peak_rss_mib(),
        }


def _parse_repo_arg(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        path = Path(raw)
        return path.name, path
    label, path_str = raw.split("=", 1)
    return label.strip(), Path(path_str.strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Detailed Wiki v2 discovery offline.")
    parser.add_argument(
        "--repo",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Repository to benchmark (repeatable). Use --repos-json to load a list from file.",
    )
    parser.add_argument(
        "--repos-json",
        type=Path,
        default=None,
        help="Optional JSON file mapping repository label -> local path.",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write JSON results.")
    args = parser.parse_args(argv)

    targets: list[tuple[str, Path]] = []
    if args.repos_json is not None:
        mapping = json.loads(args.repos_json.read_text(encoding="utf-8"))
        for label, path_str in mapping.items():
            targets.append((str(label), Path(str(path_str))))
    for item in args.repo:
        targets.append(_parse_repo_arg(item))

    if not targets:
        parser.error("Provide at least one --repo LABEL=PATH or --repos-json FILE.")

    results = [evaluate_repo(label, path) for label, path in targets]
    output = {"results": results}
    rendered = json.dumps(output, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
