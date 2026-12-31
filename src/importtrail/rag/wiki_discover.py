"""Generic, repository-independent hierarchical feature discovery (Phase DW-1).

Design invariants:
- Zero repository-, domain-, or filename-specific rules (no ecommerce/auth/vendor hardcoding).
- Preserves ALL discovered features (never silently drops items at an arbitrary 16-24 cap);
  large repositories are organized into a 3-level hierarchy (domain -> feature -> subfeature)
  with ``tier`` / ``page_group`` metadata for pagination or on-demand expansion.
- Supports multi-membership: shared files (middleware, services, models, validators, stores)
  keep 1 ``primary_owner`` plus ``shared_by`` links to every feature that uses them.
- Stitches cross-layer evidence edges (ui <-> http <-> logic <-> data <-> infra <-> cli)
  exclusively from verified imports, call edges, HTTP route matches, and schema references.
- Quick Wiki (``wiki_topics.py`` / ``wiki.py``) remains completely untouched.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any, Literal

from importtrail.analysis import analyze_repository
from importtrail.ml.models import Chunk
from importtrail.rag.priority import is_tool_config, package_scripts, side_folder
from importtrail.rag.project_docs import document_chunks, load_documents
from importtrail.rag.retrieval import _fresh_paths, _is_non_prod_path, _is_type_only_path
from importtrail.rag.storage import SQLiteIndex
from importtrail.rag.wiki_topics import Route, called_routes, file_stem, find_routes, stem, words

FileRole = Literal[
    "core",
    "schema",
    "infra",
    "test",
    "fixture",
    "benchmark",
    "docs",
    "generated",
    "example",
]
LayerName = Literal["ui", "http", "logic", "data", "infra", "cli"]
EdgeKind = Literal["import", "call", "http_route", "schema_ref", "reexport", "middleware"]

_SUBFEATURE_SPLIT_FILES = 10
_PRIMARY_TIER_LIMIT = 18
_MAX_SOURCE_READ_CHARS = 180_000
_MAX_SHARED_OWNERS = 8

_TEST_RE = re.compile(
    r"(^|/)(tests?|__tests__|__mocks__|spec|e2e|cypress|playwright)/|\.(test|spec|e2e)\.[cm]?[jt]sx?$"
    r"|(^|/)test-d/|\.test-d\.",
    re.I,
)
_FIXTURE_RE = re.compile(r"(^|/)(fixtures?|__fixtures__|mocks?|seeds?|testdata|samples?)/", re.I)
_BENCH_RE = re.compile(r"(^|/)(bench|benchmarks?|perf)/|(^|/)bench(mark)?\.[cm]?[jt]sx?$|\.bench\.", re.I)
_GENERATED_NAME_RE = re.compile(r"\.(generated|gen|pb|bundle|min)\.[a-z]+$", re.I)
_GENERATED_HEADER_RE = re.compile(
    r"@generated\b|auto-?generated|do not (?:edit|modify)|code generator",
    re.I,
)
_SCHEMA_SUFFIXES = (".prisma", ".graphql", ".gql", ".sql")
_SCHEMA_NAME_RE = re.compile(r"(^|/)(models?|entities|schemas?|dto|types|db/schema)/|\.(entity|model|schema)\.", re.I)
_INFRA_RE = re.compile(
    r"(^|/)(middlewares?|config|configs?|env|logger|logging|telemetry|metrics|bootstrap|plugins?|utils?|helpers?|common|shared|lib/db|database|adapters?|clients?|connectors?|errors?|exceptions?)/"
    r"|\.(middleware|config|plugin|logger|error|exception)\.",
    re.I,
)
_UI_SUFFIXES = (".tsx", ".jsx", ".vue", ".svelte")
_UI_RE = re.compile(r"(^|/)(components?|pages?|views?|screens?|layouts?|hooks?|widgets?|ui)/", re.I)
_HTTP_RE = re.compile(r"(^|/)(routes?|routers?|controllers?|api|handlers?|endpoints?|resolvers?)/", re.I)
_CLI_RE = re.compile(r"(^|/)(cli|bin|commands?|cmd)/", re.I)
_DATA_CODE_RE = re.compile(
    r"\b(?:prisma|drizzle|sequelize|typeorm|mongoose|knex|kysely|supabase|pg|sqlite|"
    r"select\s+.+\s+from|insert\s+into|update\s+\w+\s+set|delete\s+from|create\s+table|"
    r"findMany|findUnique|findFirst|findById|createMany|upsert)\b",
    re.I,
)
_SCHEMA_DECL_RE = {
    ".prisma": re.compile(r"^\s*(?:model|enum|type|view)\s+(\w+)\s*\{", re.M),
    ".graphql": re.compile(r"^\s*(?:extend\s+)?(?:type|input|enum|interface|union|scalar)\s+(\w+)", re.M),
    ".gql": re.compile(r"^\s*(?:extend\s+)?(?:type|input|enum|interface|union|scalar)\s+(\w+)", re.M),
    ".sql": re.compile(r"^\s*CREATE\s+(?:TABLE|TYPE|VIEW)\s+(?:IF\s+NOT\s+EXISTS\s+)?[\"`\[]?([\w.]+)", re.I | re.M),
}
_CLI_CODE_RE = re.compile(
    r"^#!.*node|\b(?:commander|yargs|cac|oclif|meow|clipanion|parseArgs|process\.argv)\b",
    re.M,
)
_GENERIC_GROUP_NAMES = frozenset(
    {
        "src", "source", "lib", "app", "server", "client", "packages", "apps",
        "index", "main", "core", "common", "shared", "utils", "helpers",
        "route", "page", "layout", "loading", "error", "template", "default",
    }
)


@dataclass(frozen=True, slots=True)
class ArchetypeProfile:
    """Non-exclusive structural capabilities detected purely from repository code."""

    has_http_routes: bool
    has_ui_components: bool
    has_data_schemas: bool
    has_cli_entries: bool
    has_library_exports: bool
    entry_files: tuple[str, ...] = ()
    schema_files: tuple[str, ...] = ()
    cli_files: tuple[str, ...] = ()
    library_entries: tuple[str, ...] = ()

    @property
    def active_labels(self) -> tuple[str, ...]:
        labels = []
        if self.has_http_routes:
            labels.append("http_api")
        if self.has_ui_components:
            labels.append("ui")
        if self.has_data_schemas:
            labels.append("data_schema")
        if self.has_cli_entries:
            labels.append("cli")
        if self.has_library_exports:
            labels.append("library")
        return tuple(labels) or ("module",)

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_http_routes": self.has_http_routes,
            "has_ui_components": self.has_ui_components,
            "has_data_schemas": self.has_data_schemas,
            "has_cli_entries": self.has_cli_entries,
            "has_library_exports": self.has_library_exports,
            "labels": list(self.active_labels),
            "entry_files": list(self.entry_files),
            "schema_files": list(self.schema_files),
            "cli_files": list(self.cli_files),
            "library_entries": list(self.library_entries),
        }


@dataclass(frozen=True, slots=True)
class CrossLayerEdge:
    """A single source-verified relationship connecting two repository files."""

    kind: EdgeKind
    source: str
    target: str
    source_layer: LayerName
    target_layer: LayerName
    detail: str = ""
    line: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "source": self.source,
            "target": self.target,
            "source_layer": self.source_layer,
            "target_layer": self.target_layer,
            "detail": self.detail,
            "line": self.line,
        }


@dataclass(frozen=True, slots=True)
class FeatureNode:
    """One node in the 3-level hierarchy (domain -> feature -> subfeature)."""

    id: str
    title: str
    domain: str
    level: int  # 1=domain overview/arch, 2=feature, 3=subfeature
    tier: Literal["primary", "secondary"]
    page_group: int
    files: tuple[str, ...]
    shared_files: tuple[str, ...] = ()
    routes: tuple[str, ...] = ()
    layers: tuple[LayerName, ...] = ()
    subfeatures: tuple[FeatureNode, ...] = ()
    parent_id: str | None = None
    related_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "domain": self.domain,
            "level": self.level,
            "tier": self.tier,
            "page_group": self.page_group,
            "files": list(self.files),
            "shared_files": list(self.shared_files),
            "routes": list(self.routes),
            "layers": list(self.layers),
            "parent_id": self.parent_id,
            "related_ids": list(self.related_ids),
            "subfeatures": [child.to_dict() for child in self.subfeatures],
        }


@dataclass(frozen=True, slots=True)
class DiscoveryReport:
    """Complete deterministic structural map produced by Phase DW-1."""

    repository_root: str
    archetypes: ArchetypeProfile
    file_roles: dict[str, FileRole]
    file_layers: dict[str, LayerName]
    features: tuple[FeatureNode, ...]
    primary_owner: dict[str, str]
    shared_by: dict[str, tuple[str, ...]]
    cross_layer_edges: tuple[CrossLayerEdge, ...]
    routes: tuple[Route, ...]
    schema_entities: dict[str, tuple[str, ...]]  # schema_path -> entity names
    excluded_counts: dict[str, int]
    missing_core_files: tuple[str, ...]

    def all_nodes(self) -> list[FeatureNode]:
        out: list[FeatureNode] = []
        for node in self.features:
            out.append(node)
            out.extend(node.subfeatures)
        return out

    def select_nodes(self, feature_ids: Iterable[str] | None = None) -> list[FeatureNode]:
        """Select either specific features (plus subfeatures) or the entire repository tree."""
        every = self.all_nodes()
        if feature_ids is None:
            return every
        wanted = set(feature_ids)
        return [n for n in every if n.id in wanted or (n.parent_id and n.parent_id in wanted)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "archetypes": self.archetypes.to_dict(),
            "feature_count": len(self.features),
            "subfeature_count": sum(len(f.subfeatures) for f in self.features),
            "core_file_count": sum(1 for r in self.file_roles.values() if r in ("core", "schema", "infra")),
            "shared_file_count": sum(1 for owners in self.shared_by.values() if len(owners) >= 2),
            "cross_layer_edge_count": len(self.cross_layer_edges),
            "excluded_counts": dict(sorted(self.excluded_counts.items())),
            "missing_core_files": list(self.missing_core_files),
            "features": [f.to_dict() for f in self.features],
        }


def _human_title(raw: str) -> str:
    cleaned = raw.strip("()[]_ -/")
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", cleaned).replace("_", " ").replace("-", " ")
    parts = [p for p in spaced.split() if p]
    return " ".join(p[:1].upper() + p[1:] for p in parts) or "Core"


def _read_package_json(root: Path) -> dict[str, Any]:
    pkg = root / "package.json"
    if not pkg.is_file():
        return {}
    try:
        data = json.loads(pkg.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _package_bin_files(pkg: Mapping[str, Any]) -> set[str]:
    bins: set[str] = set()
    raw = pkg.get("bin")
    if isinstance(raw, str):
        bins.add(raw.lstrip("./").replace("\\", "/"))
    elif isinstance(raw, Mapping):
        for target in raw.values():
            if isinstance(target, str):
                bins.add(target.lstrip("./").replace("\\", "/"))
    return bins


def _package_export_files(pkg: Mapping[str, Any]) -> set[str]:
    found: set[str] = set()
    for key in ("main", "module", "types"):
        val = pkg.get(key)
        if isinstance(val, str) and not val.startswith("http"):
            found.add(val.lstrip("./").replace("\\", "/"))
    exports = pkg.get("exports")
    if isinstance(exports, str):
        found.add(exports.lstrip("./").replace("\\", "/"))
    elif isinstance(exports, Mapping):
        stack: list[Any] = list(exports.values())
        while stack:
            item = stack.pop()
            if isinstance(item, str):
                found.add(item.lstrip("./").replace("\\", "/"))
            elif isinstance(item, Mapping):
                stack.extend(item.values())
    return found


def classify_file_role(path: str, text: str = "", *, bin_files: set[str] | None = None) -> FileRole:
    """Classify a repository file generically without repo-specific hardcoding."""
    posix = path.replace("\\", "/")
    lower = posix.lower()
    if _BENCH_RE.search(posix):
        return "benchmark"
    if _FIXTURE_RE.search(posix):
        return "fixture"
    if _TEST_RE.search(posix):
        return "test"
    if _GENERATED_NAME_RE.search(posix) or (text and _GENERATED_HEADER_RE.search(text[:500])):
        return "generated"
    if side_folder(posix):
        return "example" if any(seg in lower for seg in ("example", "demo", "sample")) else "docs"
    if is_tool_config(posix) or PurePosixPath(posix).name.startswith(".") or _is_type_only_path(posix):
        return "infra"
    if lower.endswith(_SCHEMA_SUFFIXES) or _SCHEMA_NAME_RE.search(posix):
        return "schema"
    if _is_non_prod_path(posix):
        return "docs" if lower.endswith((".md", ".mdx", ".txt")) else "example"
    if bin_files and posix in bin_files:
        return "core"
    if _INFRA_RE.search(posix):
        return "infra"
    return "core"


def classify_file_layer(
    path: str,
    role: FileRole,
    text: str,
    *,
    route_files: set[str],
    bin_files: set[str],
) -> LayerName:
    """Assign a single primary architectural layer for cross-layer stitching."""
    posix = path.replace("\\", "/")
    lower = posix.lower()
    if role == "schema" or lower.endswith(_SCHEMA_SUFFIXES):
        return "data"
    if posix in bin_files or _CLI_RE.search(posix) or (text and _CLI_CODE_RE.search(text[:1200])):
        return "cli"
    if posix in route_files or _HTTP_RE.search(posix):
        return "http"
    if lower.endswith(_UI_SUFFIXES) or _UI_RE.search(posix):
        return "ui"
    if role == "infra":
        return "infra"
    if text and _DATA_CODE_RE.search(text):
        return "data"
    return "logic"


def _feature_key_for_path(path: str) -> str:
    """Derive a generic, role-free grouping token for a file path."""
    parts = [p for p in PurePosixPath(path.replace("\\", "/")).parts]
    folders = [p for p in parts[:-1] if p.lower() not in _GENERIC_GROUP_NAMES and not p.startswith("(")]
    if folders:
        # Prefer the first non-generic folder under src/app/lib (e.g., features/cart -> cart, routes/api/auth -> auth).
        for seg in folders:
            clean = seg.strip("()[]").lower()
            if clean and clean not in ("api", "routes", "router", "pages", "components", "services", "plugins", "hooks", "modules", "features", "v1", "v2", "v3"):
                return stem(clean)
        return stem(folders[0].strip("()[]"))
    base = file_stem(path)
    if base and base not in _GENERIC_GROUP_NAMES:
        return base
    return "core"


def _split_subfeatures(
    parent_id: str,
    domain: str,
    paths: list[str],
    file_layers: Mapping[str, LayerName],
    route_by_file: Mapping[str, list[str]],
    imports_map: Mapping[str, set[str]],
    tier: Literal["primary", "secondary"],
    page_group: int,
) -> tuple[FeatureNode, ...]:
    """Deterministically split an oversized feature (>10 files) into subfeatures."""
    if len(paths) <= _SUBFEATURE_SPLIT_FILES:
        return ()
    buckets: dict[str, list[str]] = defaultdict(list)
    # Use deepest meaningful folder or layer when folders are flat.
    for path in sorted(paths):
        parts = [p for p in PurePosixPath(path).parts[:-1] if p.lower() not in _GENERIC_GROUP_NAMES]
        if len(parts) >= 2:
            sub_key = stem(parts[-1].strip("()[]")) or parts[-1].lower()
        elif parts:
            sub_key = stem(parts[0].strip("()[]")) or parts[0].lower()
        else:
            sub_key = file_layers.get(path, "logic")
        buckets[sub_key].append(path)

    # If everything fell into 1 bucket, group by architectural layer.
    if len(buckets) <= 1:
        buckets = defaultdict(list)
        for path in sorted(paths):
            buckets[file_layers.get(path, "logic")].append(path)

    if len(buckets) <= 1:
        # Final fallback: weakly connected components inside the feature.
        seen: set[str] = set()
        comp_idx = 1
        path_set = set(paths)
        for start in sorted(paths):
            if start in seen:
                continue
            queue: deque[str] = deque([start])
            comp: list[str] = []
            while queue:
                cur = queue.popleft()
                if cur in seen:
                    continue
                seen.add(cur)
                comp.append(cur)
                for nxt in imports_map.get(cur, ()):
                    if nxt in path_set and nxt not in seen:
                        queue.append(nxt)
            buckets[f"part-{comp_idx}"] = sorted(comp)
            comp_idx += 1

    if len(buckets) <= 1:
        return ()

    subs: list[FeatureNode] = []
    for sub_key, members in sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        sub_routes = sorted({r for m in members for r in route_by_file.get(m, ())})
        sub_layers = tuple(sorted({file_layers[m] for m in members if m in file_layers}))
        sid = f"{parent_id}-sub-{sha256(sub_key.encode()).hexdigest()[:6]}"
        subs.append(
            FeatureNode(
                id=sid,
                title=_human_title(sub_key),
                domain=domain,
                level=3,
                tier=tier,
                page_group=page_group,
                files=tuple(sorted(members)),
                routes=tuple(sub_routes),
                layers=sub_layers,
                parent_id=parent_id,
            )
        )
    return tuple(subs)


def _extract_schema_entities(schema_sources: Mapping[str, str]) -> dict[str, tuple[str, ...]]:
    entities: dict[str, tuple[str, ...]] = {}
    for path, text in sorted(schema_sources.items()):
        suffix = PurePosixPath(path.lower()).suffix
        pattern = _SCHEMA_DECL_RE.get(suffix)
        if pattern is None:
            continue
        names = list(dict.fromkeys(m.group(1) for m in pattern.finditer(text)))
        if names:
            entities[path] = tuple(names)
    return entities


def discover_repository(index: SQLiteIndex) -> DiscoveryReport:
    """Discover archetypes, roles, hierarchical features, shared files, and cross-layer links.

    Purely deterministic and zero AI calls. Preserves every eligible production file and
    every discovered feature (no silent truncation).
    """
    with index.snapshot():
        indexed_files = index.list_files()
        chunks = index.list_chunks()
        try:
            call_rows = index.list_all_chunk_calls()
        except Exception:
            call_rows = []
    root = Path(index.metadata.repository_root)
    fresh, _ = _fresh_paths(root, indexed_files)
    pkg = _read_package_json(root)
    bin_files = _package_bin_files(pkg)
    export_files = _package_export_files(pkg)
    scripts = package_scripts(root)

    # Read production sources (bounded per file for 512 MiB safety).
    sources: dict[str, str] = {}
    file_roles: dict[str, FileRole] = {}
    excluded_counts: dict[str, int] = defaultdict(int)
    for meta in sorted(indexed_files, key=lambda f: f.path):
        if meta.path not in fresh:
            continue
        text = ""
        try:
            target = (root / meta.path).resolve()
            if target.is_relative_to(root.resolve()) and target.is_file():
                text = target.read_text(encoding="utf-8", errors="replace")[:_MAX_SOURCE_READ_CHARS]
        except OSError:
            text = ""
        role = classify_file_role(meta.path, text, bin_files=bin_files)
        file_roles[meta.path] = role
        if role in ("core", "schema", "infra"):
            sources[meta.path] = text
        else:
            excluded_counts[role] += 1

    # Also read non-indexed schema files (.prisma, .sql, .graphql, .gql) via project_docs.
    documents = load_documents(root)
    schema_sources: dict[str, str] = {
        path: text for path, text in documents if PurePosixPath(path.lower()).suffix in _SCHEMA_SUFFIXES
    }
    for path in schema_sources:
        file_roles.setdefault(path, "schema")
    schema_entities = _extract_schema_entities(schema_sources)

    eligible_paths = set(sources)
    analysis = analyze_repository(root)
    dep_edges = [d for d in analysis.dependencies if d.source in eligible_paths and d.target in eligible_paths and d.source != d.target]
    imports_pairs = sorted({(d.source, d.target) for d in dep_edges})
    targets = {(d.source, d.specifier): d.target for d in dep_edges}

    imports_out: dict[str, set[str]] = defaultdict(set)
    imports_in: dict[str, set[str]] = defaultdict(set)
    for src, tgt in imports_pairs:
        imports_out[src].add(tgt)
        imports_in[tgt].add(src)

    routes = tuple(find_routes(sources, targets))
    route_by_file: dict[str, list[str]] = defaultdict(list)
    route_files: set[str] = set()
    for route in routes:
        route_files.add(route.declared_in)
        route_files.add(route.handler)
        route_by_file[route.declared_in].append(route.label)
        if route.handler != route.declared_in:
            route_by_file[route.handler].append(route.label)

    file_layers: dict[str, LayerName] = {}
    for path in sorted(eligible_paths):
        file_layers[path] = classify_file_layer(
            path, file_roles[path], sources[path], route_files=route_files, bin_files=bin_files
        )
    for path in schema_sources:
        file_layers[path] = "data"

    # Build archetypes purely from observed evidence.
    cli_files = tuple(sorted(p for p, layer in file_layers.items() if layer == "cli"))
    schema_files = tuple(sorted(set(schema_sources) | {p for p, r in file_roles.items() if r == "schema"}))
    ui_present = any(layer == "ui" for layer in file_layers.values())
    lib_entries = tuple(sorted(p for p in export_files if p in eligible_paths or p.replace(".js", ".ts") in eligible_paths))
    entry_candidates = sorted(
        (p for p in eligible_paths if not imports_in.get(p) and p not in scripts and file_roles[p] == "core"),
        key=lambda p: (p.count("/"), p),
    )[:8]
    archetypes = ArchetypeProfile(
        has_http_routes=bool(routes),
        has_ui_components=ui_present,
        has_data_schemas=bool(schema_files),
        has_cli_entries=bool(cli_files or bin_files),
        has_library_exports=bool(lib_entries),
        entry_files=tuple(entry_candidates),
        schema_files=schema_files,
        cli_files=cli_files,
        library_entries=lib_entries,
    )

    # Cross-layer evidence edges (import + call + HTTP route call + schema ref).
    cross_edges: list[CrossLayerEdge] = []
    seen_edges: set[tuple[str, str, str]] = set()

    def add_edge(kind: EdgeKind, src: str, tgt: str, detail: str = "", line: int | None = None) -> None:
        if src == tgt:
            return
        key = (kind, src, tgt)
        if key in seen_edges:
            return
        seen_edges.add(key)
        cross_edges.append(
            CrossLayerEdge(
                kind=kind,
                source=src,
                target=tgt,
                source_layer=file_layers.get(src, "logic"),
                target_layer=file_layers.get(tgt, "logic"),
                detail=detail,
                line=line,
            )
        )

    for src, tgt in imports_pairs:
        add_edge("import", src, tgt)

    chunk_by_id: dict[str, Chunk] = {c.id: c for c in chunks}
    for row in call_rows:
        caller = chunk_by_id.get(str(row["caller_chunk_id"]))
        callee = chunk_by_id.get(str(row["callee_chunk_id"]))
        if caller and callee and caller.path in eligible_paths and callee.path in eligible_paths:
            if caller.path != callee.path:
                add_edge("call", caller.path, callee.path, detail=callee.name or "", line=int(row["line"]))

    if routes:
        for path, text in sorted(sources.items()):
            for matched in called_routes(text, routes):
                if matched.declared_in != path:
                    add_edge("http_route", path, matched.declared_in, detail=matched.label)
                if matched.handler != path:
                    add_edge("http_route", path, matched.handler, detail=matched.label)

    if schema_entities:
        for path, text in sorted(sources.items()):
            for schema_path, names in schema_entities.items():
                if any(re.search(rf"\b{re.escape(name)}\b", text) for name in names[:40]):
                    add_edge("schema_ref", path, schema_path, detail="schema")

    # Group ALL eligible core/schema files into generic feature groups (zero silent drops!).
    # Standalone infra/config/declaration files belong to a single Infrastructure domain node,
    # never masquerading as top-level product features (e.g., `.prettierrc` or `index.d.ts`).
    raw_groups: dict[str, list[str]] = defaultdict(list)
    for path in sorted(eligible_paths):
        if file_roles[path] == "infra" and path not in route_files:
            raw_groups["infrastructure"].append(path)
            continue
        key = _feature_key_for_path(path)
        raw_groups[key].append(path)

    # Also attach schema files to the dominant feature that references them (or Data Layer).
    for schema_path in sorted(schema_sources):
        referrers = [e.source for e in cross_edges if e.kind == "schema_ref" and e.target == schema_path]
        if referrers:
            key = _feature_key_for_path(sorted(referrers)[0])
        else:
            key = "data-schema"
        raw_groups[key].append(schema_path)

    primary_owner: dict[str, str] = {}
    feature_map_files: dict[str, set[str]] = {}
    for key, members in sorted(raw_groups.items()):
        fid = f"feat-{sha256(key.encode()).hexdigest()[:8]}"
        feature_map_files[fid] = set(members)
        for path in members:
            primary_owner[path] = fid

    # Compute multi-membership: any file referenced via import/call/http_route/schema_ref by another feature.
    shared_sets: dict[str, set[str]] = defaultdict(set)
    for path, owner_id in primary_owner.items():
        shared_sets[path].add(owner_id)
    for edge in cross_edges:
        src_owner = primary_owner.get(edge.source)
        tgt_owner = primary_owner.get(edge.target)
        if src_owner and tgt_owner and src_owner != tgt_owner:
            # Target file is shared by the source feature.
            if len(shared_sets[edge.target]) < _MAX_SHARED_OWNERS:
                shared_sets[edge.target].add(src_owner)

    shared_by: dict[str, tuple[str, ...]] = {
        path: tuple(sorted(owners)) for path, owners in sorted(shared_sets.items())
    }

    # Build FeatureNode tree sorted by importance (routes + cross-layer edges + file count).
    # Zero features are dropped — overflow beyond _PRIMARY_TIER_LIMIT gets tier="secondary" + page_group.
    ranked_groups: list[tuple[int, str, list[str]]] = []
    for key, members in raw_groups.items():
        route_count = sum(len(route_by_file.get(m, ())) for m in members)
        score = len(members) + route_count * 2
        ranked_groups.append((score, key, sorted(set(members))))
    ranked_groups.sort(key=lambda item: (-item[0], item[1]))

    features: list[FeatureNode] = []
    for idx, (_score, key, members) in enumerate(ranked_groups):
        fid = f"feat-{sha256(key.encode()).hexdigest()[:8]}"
        f_routes = tuple(sorted({r for m in members for r in route_by_file.get(m, ())}))
        f_layers = tuple(sorted({file_layers[m] for m in members if m in file_layers}))
        # Domain assignment based purely on generic observed evidence.
        if f_routes:
            domain = "Features & APIs"
        elif "data" in f_layers and all(file_roles.get(m) == "schema" for m in members):
            domain = "Data Layer"
        elif "cli" in f_layers:
            domain = "CLI Commands"
        elif all(file_roles.get(m) == "infra" for m in members):
            domain = "Infrastructure"
        elif "ui" in f_layers:
            domain = "User Interface"
        else:
            domain = "Core Modules"

        shared_in = tuple(
            sorted(
                {
                    edge.target
                    for edge in cross_edges
                    if edge.source in feature_map_files[fid]
                    and edge.target not in feature_map_files[fid]
                }
            )
        )
        related_ids = tuple(
            sorted(
                {
                    primary_owner[edge.target]
                    for edge in cross_edges
                    if edge.source in feature_map_files[fid]
                    and edge.target in primary_owner
                    and primary_owner[edge.target] != fid
                }
                | {
                    primary_owner[edge.source]
                    for edge in cross_edges
                    if edge.target in feature_map_files[fid]
                    and edge.source in primary_owner
                    and primary_owner[edge.source] != fid
                }
            )
        )
        tier: Literal["primary", "secondary"] = "primary" if idx < _PRIMARY_TIER_LIMIT else "secondary"
        page_group = idx // _PRIMARY_TIER_LIMIT
        subfeatures = _split_subfeatures(
            fid, domain, members, file_layers, route_by_file, imports_out, tier, page_group
        )
        features.append(
            FeatureNode(
                id=fid,
                title=_human_title(key),
                domain=domain,
                level=2,
                tier=tier,
                page_group=page_group,
                files=tuple(members),
                shared_files=shared_in,
                routes=f_routes,
                layers=f_layers,
                subfeatures=subfeatures,
                related_ids=related_ids,
            )
        )

    all_assigned = set(primary_owner)
    missing_core = tuple(
        sorted(p for p, role in file_roles.items() if role in ("core", "schema", "infra") and p not in all_assigned)
    )

    return DiscoveryReport(
        repository_root=str(root),
        archetypes=archetypes,
        file_roles=file_roles,
        file_layers=file_layers,
        features=tuple(features),
        primary_owner=primary_owner,
        shared_by=shared_by,
        cross_layer_edges=tuple(cross_edges),
        routes=routes,
        schema_entities=schema_entities,
        excluded_counts=dict(excluded_counts),
        missing_core_files=missing_core,
    )
