# Python SDK

ImportTrail runs locally with Python 3.12 or newer. Public APIs are exported
from `importtrail`; report paths are relative to the requested root.

```python
from pathlib import Path
from importtrail import analyze_repository, analyze_impact, find_cycles, graph_to_dict

root = Path(r"D:\ImportTrail")
analysis = analyze_repository(root)
print(analysis.to_dict()["dependencies"])
print(graph_to_dict(analysis)["edges"])
print(find_cycles(analysis, limit=100).to_dict())

impact = analyze_impact(root, "frontend/src/main.tsx")
print(impact.to_dict())
```

`scan_repository(root, exclude=())` returns stable root-relative `Path`
objects. `analyze_repository(root, exclude=())` returns typed file, dependency,
and diagnostic records plus a NetworkX directed graph. Its edges point from
the importer to a resolved local source file or external package. Unresolved
and ambiguous imports create diagnostics, not edges. `find_cycles` reports
local-file cycles and a truncation flag. `analyze_impact` traverses reverse
local dependencies and reports potential static impact and dependency chains.

```python
from importtrail import analyze_repository, export_graph

result = analyze_repository(root)
export_graph(result, "graph.json", "json")
export_graph(result, "graph.graphml", "graphml", overwrite=True)
```

JSON export contains sorted nodes and edges with import occurrences. GraphML
preserves direction and stores occurrences in an `occurrences_json` edge
attribute. Existing outputs are protected unless `overwrite=True`.
