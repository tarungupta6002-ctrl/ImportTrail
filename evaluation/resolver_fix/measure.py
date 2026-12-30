"""Dependency graph, impact and Wiki figures per repository, to compare before and after. Offline.

python evaluation/resolver_fix/measure.py OUT.json REPO [REPO ...]
Set LOCALAPPDATA/XDG_CACHE_HOME to a scratch folder so no real index or Wiki cache is touched.
"""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
import sys

from importtrail.analysis import analyze_repository
from importtrail.impact import analyze_impact
from importtrail.rag import wiki
from importtrail.rag.service import index_codebase_lexical, open_lexical_index


def measure(repo: Path) -> dict:
    analysis = analyze_repository(repo)
    paths = {f.path for f in analysis.files}
    edges = sorted({(d.source, d.target) for d in analysis.dependencies if d.target in paths})
    imports = [i for f in analysis.files for i in f.imports]
    reverse: dict[str, set[str]] = {}
    for source, target in edges:
        reverse.setdefault(target, set()).add(source)

    def dependents(start: str) -> set[str]:
        seen, queue = set(), [start]
        while queue:
            for other in reverse.get(queue.pop(), ()):
                if other not in seen and other != start:
                    seen.add(other)
                    queue.append(other)
        return seen

    index_codebase_lexical(repo)
    with open_lexical_index(repo) as index:
        plan = wiki.build_plan(index)
    pages = {}
    for page in plan.pages:
        payload = wiki.page_payload(plan, page)
        pages[page.id] = {"title": page.title, "files": sorted(page.files), "digest": payload.digest,
                          "tokens": payload.tokens, "diagram_edges": len(wiki.diagram(plan, page)["edges"])}
    return {
        "files": len(paths),
        "edges": [list(edge) for edge in edges],
        "unresolved_local": sorted({f"{i.source} -> {i.specifier}" for i in imports
                                    if i.resolution == "unresolved" and i.specifier.startswith(".")}),
        "unresolved": sum(i.resolution == "unresolved" for i in imports),
        "ambiguous": sum(i.resolution == "ambiguous" for i in imports),
        "impact_total": sum(len(dependents(path)) for path in paths),
        "impact_sample": {path: len(analyze_impact(repo, path).to_dict()["affected_files"])
                          for path in sorted(paths, key=lambda p: (-len(reverse.get(p, ())), p))[:3]},
        "pages": pages,
    }


if __name__ == "__main__":
    out, repos = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    found = {repo.name: measure(repo) for repo in repos}
    out.write_text(json.dumps(found, indent=1, sort_keys=True), encoding="utf-8")
    for name, row in found.items():
        print(f"{name:32} files {row['files']:5} edges {len(row['edges']):5} "
              f"unresolved-local {len(row['unresolved_local']):4} impact {row['impact_total']:6}")
