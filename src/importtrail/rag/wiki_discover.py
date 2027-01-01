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
_MIN_SUBFEATURE_FILES = 2
_ROLLUP_MIN_GROUPS = 12
_PRIMARY_TIER_LIMIT = 18
_MAX_SOURCE_READ_CHARS = 180_000
_MAX_SHARED_OWNERS = 8

_TEST_RE = re.compile(
    r"(^|/)(tests?|__tests__|__mocks__|spec|e2e|cypress|playwright)/|\.(test|spec|e2e)\.[cm]?[jt]sx?$"
    r"|(^|/)test-d/|\.test-d\.",
    re.I,
)
_FIXTURE_RE = re.compile(r"(^|/)(fixtures?|__fixtures__|mocks?|seeds?|testdata|samples?)/", re.I)
_SCRATCH_RE = re.compile(r"(^|/)(scratch|tmp|temp|backups?)/", re.I)
_BENCH_RE = re.compile(r"(^|/)(bench|benchmarks?|perf)/|(^|/)bench(mark)?\.[cm]?[jt]sx?$|\.bench\.", re.I)
_GENERATED_NAME_RE = re.compile(r"\.(generated|gen|pb|bundle|min)\.[a-z]+$", re.I)
_GENERATED_HEADER_RE = re.compile(
    r"@generated\b|auto-?generated|do not (?:edit|modify)|code generator",
    re.I,
)
_SCHEMA_SUFFIXES = (".prisma", ".graphql", ".gql", ".sql")
_SCHEMA_NAME_RE = re.compile(r"(^|/)(models?|entities|schemas?|dto|types|db/schema)/|\.(entity|model|schema)\.", re.I)
_INFRA_RE = re.compile(
    r"(^|/)(middlewares?|config|configs?|env|logger|logging|telemetry|metrics|bootstrap|utils?|helpers?|common|shared|lib/db|database|adapters?|clients?|connectors?|errors?|exceptions?)/"
    r"|\.(middleware|config|plugin|logger|error|exception)\.",
    re.I,
)
_INFRA_BASENAME_RE = re.compile(
    r"^(?:middleware|utils?|helpers?|constants?|policy-constants?|config|env|logger|logging|rate[-_]?limit|errors?|exceptions?|prisma|db)$",
    re.I,
)
_PLUGIN_DIR_RE = re.compile(r"(^|/)plugins?/", re.I)
_PLUGIN_INFRA_SUBDIR_RE = re.compile(
    r"(^|/)plugins?/(?:external|vendor|third[-_]?party|core|global|system|shared|infra|middleware)/",
    re.I,
)
_PLUGIN_DOMAIN_HINT_RE = re.compile(
    r"\b(?:repository|repo|service|manager|authorization|auth|password|session|user|account|role|"
    r"CREATE\s+TABLE|SELECT\s+.+\s+FROM|INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|"
    r"knex|prisma|drizzle|sequelize|typeorm|mongoose|sql)\b",
    re.I,
)
_PLUGIN_WRAPPER_RE = re.compile(
    r"from\s+['\"](?:@fastify/|fastify-|express-|koa-|hono/|helmet|cors|morgan|compression|cookie-parser)",
    re.I,
)
_JSON_COMMENT_RE = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")
_JSON_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_COMPILED_OUT_DIRS = ("dist", "build", "out", "cjs", "esm", "lib")
_SOURCE_ROOT_DIRS = ("src", "source", "lib")
_SOURCE_EXT_CANDIDATES = (".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs")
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
        "src", "source", "lib", "libs", "app", "server", "client", "packages", "apps",
        "modules", "workspaces", "dist", "build", "index", "main", "core", "common",
        "shared", "utils", "helpers", "route", "page", "layout", "loading", "error",
        "template", "default",
    }
)
_NESTED_TOOL_CONFIG_RE = re.compile(
    r"(^|/)(?:config|configs|scripts|tooling)/(?:vitest|jest|playwright|cypress|eslint|prettier|rollup|webpack|vite|tsup|babel|postcss|tailwind|turbo|tsbuildinfo)(?:\.[a-z0-9]+)?\.[cm]?[jt]sx?$",
    re.I,
)
_MONGOOSE_MODEL_RE = re.compile(
    r"\bmongoose\.model\s*\(\s*['\"`]([A-Za-z_]\w*)['\"`]",
)
_GENERIC_FEATURE_TITLES = frozenset(
    {"controller", "route", "router", "component", "service", "utility", "helper", "infrastructure", "core", "module"}
)
_SKIP_LABEL_TOKENS = frozenset(
    {
        "index", "main", "app", "page", "route", "layout", "types", "type", "utils", "util",
        "helpers", "helper", "common", "shared", "base", "default", "config", "constants",
        "controller", "service", "model", "plugin", "middleware", "component", "components",
        "src", "source", "lib", "api", "v1", "v2", "v3", "js", "ts", "tsx", "jsx", "mjs", "cjs",
        "spec", "test", "vitest", "jest",
    }
)
_MAX_WORKSPACE_MANIFESTS = 40
_WORKSPACE_SCAN_ROOTS = ("packages", "apps", "libs", "modules")
_PNPM_PKG_LINE_RE = re.compile(r"^\s*-\s*['\"]?([^'\"#\n]+?)['\"]?\s*$")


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
    workspace_packages: tuple[str, ...] = ()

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
            "workspace_packages": list(self.workspace_packages),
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


def _read_jsonc(path: Path) -> dict[str, Any]:
    """Read a JSON or JSONC config file safely without executing anything."""
    if not path.is_file():
        return {}
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
        cleaned = _JSON_TRAILING_COMMA_RE.sub(r"\1", _JSON_COMMENT_RE.sub("", raw))
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _strip_dist_ext(rel_path: str) -> str:
    lower = rel_path.lower()
    for suffix in (".d.mts", ".d.cts", ".d.ts", ".mjs", ".cjs", ".mts", ".cts", ".tsx", ".jsx", ".ts", ".js"):
        if lower.endswith(suffix):
            return rel_path[: -len(suffix)]
    return rel_path


def _read_pnpm_workspace_globs(root: Path) -> list[str]:
    """Parse ``packages:`` entries from ``pnpm-workspace.yaml`` without external YAML deps."""
    ws = root / "pnpm-workspace.yaml"
    if not ws.is_file():
        return []
    try:
        lines = ws.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    globs: list[str] = []
    in_packages = False
    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("packages:"):
            in_packages = True
            inline = stripped.split(":", 1)[1].strip()
            if inline.startswith("[") and inline.endswith("]"):
                for item in inline[1:-1].split(","):
                    val = item.strip().strip("'\"")
                    if val and not val.startswith("!"):
                        globs.append(val)
                in_packages = False
            continue
        if in_packages:
            if not raw[0].isspace() and not stripped.startswith("-"):
                break
            m = _PNPM_PKG_LINE_RE.match(raw)
            if m:
                val = m.group(1).strip()
                if val and not val.startswith("!"):
                    globs.append(val)
    return globs


def _discover_workspace_manifests(root: Path, root_pkg: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Discover nested workspace ``package.json`` manifests safely within repository bounds."""
    resolved_root = root.resolve()
    patterns: list[str] = []
    raw_ws = root_pkg.get("workspaces")
    if isinstance(raw_ws, list):
        patterns.extend(str(p).strip() for p in raw_ws if isinstance(p, str) and not str(p).strip().startswith("!"))
    elif isinstance(raw_ws, Mapping) and isinstance(raw_ws.get("packages"), list):
        patterns.extend(
            str(p).strip() for p in raw_ws["packages"] if isinstance(p, str) and not str(p).strip().startswith("!")
        )
    patterns.extend(_read_pnpm_workspace_globs(root))
    for base in _WORKSPACE_SCAN_ROOTS:
        patterns.append(f"{base}/*")

    seen_dirs: set[str] = set()
    manifests: list[tuple[str, dict[str, Any]]] = []
    for pattern in patterns:
        if len(manifests) >= _MAX_WORKSPACE_MANIFESTS:
            break
        clean = pattern.strip().lstrip("./").replace("\\", "/").strip("/")
        if not clean or ".." in clean.split("/"):
            continue
        try:
            candidates = sorted(root.glob(f"{clean}/package.json"))
        except (OSError, ValueError):
            continue
        for pkg_file in candidates:
            if len(manifests) >= _MAX_WORKSPACE_MANIFESTS:
                break
            try:
                resolved_pkg = pkg_file.resolve()
                if not resolved_pkg.is_relative_to(resolved_root) or not resolved_pkg.is_file():
                    continue
                rel_dir = resolved_pkg.parent.relative_to(resolved_root).as_posix()
            except (OSError, ValueError):
                continue
            if rel_dir in ("", ".") or rel_dir in seen_dirs:
                continue
            if any(seg in ("node_modules", "dist", "build", ".git", "examples", "fixtures", "test", "tests") for seg in rel_dir.split("/")):
                continue
            data = _read_package_json(resolved_pkg.parent)
            if not data:
                continue
            seen_dirs.add(rel_dir)
            manifests.append((rel_dir, data))
    return manifests


def _resolve_library_entries(
    root: Path,
    export_files: set[str],
    eligible_paths: set[str],
    *,
    pkg_dir: Path | None = None,
    rel_prefix: str = "",
) -> tuple[str, ...]:
    """Resolve package.json main/module/types/exports entries to source files.

    Handles compiled TypeScript libraries (e.g. ``./dist/index.js`` -> ``source/index.ts``)
    and nested workspace packages (e.g. ``packages/core/package.json``) by reading the
    package's own ``tsconfig.json`` (falling back to root ``tsconfig.json``) ``outDir`` /
    ``rootDir`` and common source roots (``src/``, ``source/``, ``lib/``).
    """
    if not export_files:
        return ()
    tsconfig = _read_jsonc((pkg_dir or root) / "tsconfig.json")
    if not tsconfig and pkg_dir is not None and pkg_dir != root:
        tsconfig = _read_jsonc(root / "tsconfig.json")
    compiler = tsconfig.get("compilerOptions") if isinstance(tsconfig.get("compilerOptions"), Mapping) else {}
    out_dir = str(compiler.get("outDir", "")).strip().strip("./").replace("\\", "/").strip("/")
    root_dir = str(compiler.get("rootDir", "")).strip().strip("./").replace("\\", "/").strip("/")
    includes = tsconfig.get("include") if isinstance(tsconfig.get("include"), list) else []
    include_dirs = [
        str(item).strip().strip("./").replace("\\", "/").split("*", 1)[0].strip("/")
        for item in includes
        if isinstance(item, str)
    ]
    source_roots = list(dict.fromkeys([d for d in (root_dir, *include_dirs, *_SOURCE_ROOT_DIRS, "") if d is not None]))
    resolved: set[str] = set()
    prefix = f"{rel_prefix}/" if rel_prefix else ""

    def _match_stem(stem_path: str) -> str | None:
        full_stem = f"{prefix}{stem_path}" if prefix else stem_path
        for ext in _SOURCE_EXT_CANDIDATES:
            cand = full_stem + ext
            if cand in eligible_paths:
                return cand
        return None

    for raw in export_files:
        entry = raw.strip().lstrip("./").replace("\\", "/")
        if not entry or entry.startswith(".") or "*" in entry:
            continue
        prefixed_entry = f"{prefix}{entry}" if prefix else entry
        if prefixed_entry in eligible_paths:
            resolved.add(prefixed_entry)
            continue
        stem_entry = _strip_dist_ext(entry)
        hit = _match_stem(stem_entry)
        if hit:
            resolved.add(hit)
            continue
        # Map configured outDir -> rootDir / include dirs.
        relative_tail = ""
        if out_dir and stem_entry.startswith(out_dir + "/"):
            relative_tail = stem_entry[len(out_dir) + 1 :]
        else:
            for build_dir in _COMPILED_OUT_DIRS:
                if stem_entry.startswith(build_dir + "/"):
                    relative_tail = stem_entry[len(build_dir) + 1 :]
                    break
        if relative_tail:
            for sroot in source_roots:
                candidate_stem = f"{sroot}/{relative_tail}" if sroot else relative_tail
                hit = _match_stem(candidate_stem)
                if hit:
                    resolved.add(hit)
                    break
    return tuple(sorted(resolved))


def _singular_key(raw: str) -> str:
    """Clean singular token without mangling words ending in 'ses'/'xes'/'zes'."""
    word = raw.strip("()[]").lower()
    if word.endswith(("sses", "shes", "ches", "xes", "zes")) and len(word) > 4:
        return word[:-2]
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    return stem(word)


def _is_domain_plugin(path: str, text: str) -> bool:
    """Distinguish generic domain/app plugins from pure framework/vendor plugins."""
    if _PLUGIN_INFRA_SUBDIR_RE.search(path):
        return False
    # Explicit non-external wrapper folder (e.g. plugins/app/...) with domain code.
    if text and _PLUGIN_DOMAIN_HINT_RE.search(text):
        return True
    # Pure framework wrapper registering an external middleware plugin with no domain hint.
    if text and _PLUGIN_WRAPPER_RE.search(text) and not _PLUGIN_DOMAIN_HINT_RE.search(text):
        return False
    # Nested directory inside plugins/ that isn't marked external (e.g. plugins/app/tasks/...).
    parts = PurePosixPath(path.replace("\\", "/")).parts
    for idx, seg in enumerate(parts):
        if seg.lower() in ("plugin", "plugins") and idx + 2 < len(parts):
            return True
    return False


def classify_file_role(path: str, text: str = "", *, bin_files: set[str] | None = None) -> FileRole:
    """Classify a repository file generically without repo-specific hardcoding."""
    posix = path.replace("\\", "/")
    lower = posix.lower()
    if _BENCH_RE.search(posix):
        return "benchmark"
    if _FIXTURE_RE.search(posix):
        return "fixture"
    if _TEST_RE.search(posix) or _NESTED_TOOL_CONFIG_RE.search(posix):
        return "test"
    if _SCRATCH_RE.search(posix):
        return "example"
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
    name_stem = PurePosixPath(posix).name.rsplit(".", 1)[0]
    if _INFRA_BASENAME_RE.match(name_stem) and not _HTTP_RE.search(posix) and not lower.endswith(_UI_SUFFIXES):
        return "infra"
    if _PLUGIN_DIR_RE.search(posix):
        return "core" if _is_domain_plugin(posix, text) else "infra"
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


def _feature_key_for_path(path: str, workspace_packages: frozenset[str] = frozenset()) -> str:
    """Derive a generic, role-free grouping token for a file path (monorepo-aware)."""
    posix = path.replace("\\", "/")
    # Strip a matched workspace prefix when deeper subfeature folders exist beneath src/lib;
    # otherwise group directly by the workspace package name so sibling packages stay distinct.
    if workspace_packages:
        for ws_dir in sorted(workspace_packages, key=len, reverse=True):
            ws_prefix = ws_dir + "/"
            if posix.startswith(ws_prefix):
                inner = posix[len(ws_prefix):]
                inner_parts = PurePosixPath(inner).parts
                inner_folders = [
                    p for p in inner_parts[:-1]
                    if p.lower() not in _GENERIC_GROUP_NAMES and not p.startswith("(")
                ]
                skip_ws_containers = (
                    "api", "routes", "router", "pages", "components", "services",
                    "plugins", "plugin", "hooks", "modules", "features", "v1", "v2", "v3",
                    "v4", "classic", "mini", "internal", "external", "app", "apps",
                )
                for seg in inner_folders:
                    clean = seg.strip("()[]").lower()
                    if clean and clean not in skip_ws_containers:
                        return _singular_key(clean)
                pkg_name = PurePosixPath(ws_dir).name.strip("()[]").lower()
                if pkg_name and pkg_name not in _GENERIC_GROUP_NAMES:
                    return _singular_key(pkg_name)
                break
    parts = [p for p in PurePosixPath(posix).parts]
    folders = [p for p in parts[:-1] if p.lower() not in _GENERIC_GROUP_NAMES and not p.startswith("(")]
    skip_containers = (
        "api", "routes", "router", "pages", "components", "services",
        "plugins", "plugin", "hooks", "modules", "features", "v1", "v2", "v3",
        "internal", "external", "app", "apps",
    )
    if folders:
        # Prefer the first non-generic folder under src/app/lib/plugins (e.g. plugins/app/tasks -> task).
        for seg in folders:
            clean = seg.strip("()[]").lower()
            if clean and clean not in skip_containers:
                return _singular_key(clean)
        return _singular_key(folders[0].strip("()[]"))
    base = _singular_key(file_stem(path))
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
    parent_title: str = "",
) -> tuple[FeatureNode, ...]:
    """Deterministically split an oversized feature (>10 files) into non-fragmented subfeatures."""
    if len(paths) <= _SUBFEATURE_SPLIT_FILES:
        return ()
    buckets: dict[str, list[str]] = defaultdict(list)
    for path in sorted(paths):
        parts = [p for p in PurePosixPath(path).parts[:-1] if p.lower() not in _GENERIC_GROUP_NAMES]
        if len(parts) >= 2:
            sub_key = _singular_key(parts[-1]) or parts[-1].lower()
        elif parts:
            sub_key = _singular_key(parts[0]) or parts[0].lower()
        else:
            sub_key = file_layers.get(path, "logic")
        buckets[sub_key].append(path)

    # Merge tiny single-file buckets into a single "general" bucket to avoid fragmentation.
    tiny = [k for k, v in buckets.items() if len(v) < _MIN_SUBFEATURE_FILES]
    if len(tiny) >= 2 or (tiny and len(buckets) - len(tiny) >= 1):
        merged: dict[str, list[str]] = {k: v for k, v in buckets.items() if len(v) >= _MIN_SUBFEATURE_FILES}
        general_files = sorted(f for k in tiny for f in buckets[k])
        if general_files:
            merged["general"] = general_files
        buckets = merged

    # If everything fell into 1 bucket, group by architectural layer.
    if len(buckets) <= 1:
        layer_buckets: dict[str, list[str]] = defaultdict(list)
        for path in sorted(paths):
            layer_buckets[file_layers.get(path, "logic")].append(path)
        if sum(1 for v in layer_buckets.values() if len(v) >= _MIN_SUBFEATURE_FILES) >= 2:
            buckets = layer_buckets

    if len(buckets) <= 1:
        # Final fallback: weakly connected components with >= 2 files inside the feature.
        seen: set[str] = set()
        comps: list[list[str]] = []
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
            comps.append(sorted(comp))
        if sum(1 for c in comps if len(c) >= _MIN_SUBFEATURE_FILES) >= 2:
            buckets = {}
            misc: list[str] = []
            idx = 1
            for comp in comps:
                if len(comp) >= _MIN_SUBFEATURE_FILES:
                    buckets[f"part-{idx}"] = comp
                    idx += 1
                else:
                    misc.extend(comp)
            if misc:
                buckets["general"] = sorted(misc)

    if len(buckets) <= 1:
        return ()

    def _meaningful_member_label(items: list[str]) -> str:
        picked: list[str] = []
        seen_tok: set[str] = set()
        for item in sorted(items):
            p = PurePosixPath(item)
            raw_tokens = re.split(r"[-_./]", p.stem.lower())
            if p.stem.lower() in ("index", "route", "page", "layout") and len(p.parts) >= 2:
                raw_tokens = re.split(r"[-_./]", p.parts[-2].strip("()[]").lower())
            for tok in raw_tokens:
                if tok and tok not in _SKIP_LABEL_TOKENS and len(tok) >= 3 and tok not in seen_tok:
                    seen_tok.add(tok)
                    picked.append(_human_title(tok))
                if len(picked) >= 2:
                    break
            if len(picked) >= 2:
                break
        return " & ".join(picked)

    _generic_sub_titles = frozenset({"general", "component", "components", "core", "ui"})
    subs: list[FeatureNode] = []
    used_titles: set[str] = {parent_title.strip().lower()} if parent_title else set()
    for sub_key, members in sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        sub_routes = sorted({r for m in members for r in route_by_file.get(m, ())})
        sub_layers = tuple(sorted({file_layers[m] for m in members if m in file_layers}))
        title = _human_title(sub_key)
        # Replace generic subfeature names ("General", "Part 1", "Part 2", "Component") with evidence-backed labels.
        is_generic = title.lower() in _generic_sub_titles or bool(re.fullmatch(r"part\s+\d+", title.lower()))
        if is_generic:
            better = _meaningful_member_label(members)
            if better and better.lower() not in used_titles:
                title = better
        # Prevent duplicate parent-child names (e.g. "Chat" under "Chat").
        if title.lower() in used_titles:
            if sub_routes:
                title = f"{title} API" if "api" not in title.lower() else f"{title} Routes"
            elif sub_layers == ("ui",):
                title = "UI Views" if "ui views" not in used_titles else f"{title} Views"
            elif len(sub_layers) == 1:
                layer_label = {"ui": "UI", "http": "Routes", "logic": "Core Logic", "data": "Data", "infra": "Adapters", "cli": "Commands"}[sub_layers[0]]
                title = layer_label if layer_label.lower() not in used_titles else f"{title} ({layer_label})"
            else:
                title = f"{title} Details"
        used_titles.add(title.lower())
        sid = f"{parent_id}-sub-{sha256(sub_key.encode()).hexdigest()[:6]}"
        subs.append(
            FeatureNode(
                id=sid,
                title=title,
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


_MIDDLEWARE_PATH_RE = re.compile(r"(^|/)middlewares?(/|\.[cm]?[jt]sx?$)", re.I)
_DRIZZLE_TABLE_RE = re.compile(
    r"\b(?:pgTable|sqliteTable|mysqlTable)\s*\(\s*['\"`]([A-Za-z_][\w-]*)['\"`]",
)
_KNEX_TABLE_RE = re.compile(
    r"\.createTable\s*\(\s*['\"`]([A-Za-z_][\w-]*)['\"`]",
)


def _extract_schema_entities(schema_sources: Mapping[str, str]) -> dict[str, tuple[str, ...]]:
    entities: dict[str, tuple[str, ...]] = {}
    for path, text in sorted(schema_sources.items()):
        suffix = PurePosixPath(path.lower()).suffix
        pattern = _SCHEMA_DECL_RE.get(suffix)
        if pattern is not None:
            names = list(dict.fromkeys(m.group(1) for m in pattern.finditer(text)))
            if names:
                entities[path] = tuple(names)
            continue
        if suffix in (".ts", ".js", ".mts", ".cts", ".mjs", ".cjs"):
            found = list(dict.fromkeys([
                *[m.group(1) for m in _DRIZZLE_TABLE_RE.finditer(text)],
                *[m.group(1) for m in _KNEX_TABLE_RE.finditer(text)],
                *[m.group(1) for m in _MONGOOSE_MODEL_RE.finditer(text)],
            ]))
            if found:
                entities[path] = tuple(found)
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
    ws_manifests = _discover_workspace_manifests(root, pkg)
    ws_pkg_names = tuple(sorted(rel for rel, _data in ws_manifests))
    ws_pkg_set = frozenset(ws_pkg_names)
    bin_files = _package_bin_files(pkg)
    export_files = _package_export_files(pkg)
    for rel_dir, ws_pkg in ws_manifests:
        for b in _package_bin_files(ws_pkg):
            bin_files.add(f"{rel_dir}/{b}")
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

    # Also read non-indexed schema files (.prisma, .sql, .graphql, .gql) via project_docs,
    # plus generic Drizzle (pgTable/sqliteTable/mysqlTable) and Knex (createTable) JS/TS schemas.
    documents = load_documents(root)
    schema_sources: dict[str, str] = {
        path: text for path, text in documents if PurePosixPath(path.lower()).suffix in _SCHEMA_SUFFIXES
    }
    for path, text in sources.items():
        if path in schema_sources:
            continue
        if _DRIZZLE_TABLE_RE.search(text) or _KNEX_TABLE_RE.search(text) or _MONGOOSE_MODEL_RE.search(text):
            schema_sources[path] = text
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

    # Build archetypes purely from observed evidence (root + workspace manifests).
    cli_files = tuple(sorted(p for p, layer in file_layers.items() if layer == "cli"))
    schema_files = tuple(sorted(set(schema_sources) | {p for p, r in file_roles.items() if r == "schema"}))
    ui_present = any(layer == "ui" for layer in file_layers.values())
    lib_entry_set = set(_resolve_library_entries(root, export_files, eligible_paths))
    ws_export_present = False
    for rel_dir, ws_pkg in ws_manifests:
        ws_exports = _package_export_files(ws_pkg)
        if ws_exports:
            ws_export_present = True
            lib_entry_set.update(
                _resolve_library_entries(
                    root, ws_exports, eligible_paths, pkg_dir=root / rel_dir, rel_prefix=rel_dir
                )
            )
    lib_entries = tuple(sorted(lib_entry_set))
    has_lib_exports = bool(lib_entries) or (
        (bool(export_files) or ws_export_present) and not pkg.get("private") and not routes and not ui_present
    ) or (
        ws_export_present and not routes and not ui_present
    )

    # In pure libraries (no HTTP routes, no UI components), `middleware/` modules and
    # core entry-adjacent modules (error/utils imported directly by library entries) are
    # core library APIs rather than server infrastructure boilerplate.
    entry_direct_deps: set[str] = set()
    for entry_p in (*lib_entries, *cli_files):
        entry_direct_deps.update(imports_out.get(entry_p, ()))
    if has_lib_exports and not routes and not ui_present:
        for path in sorted(eligible_paths):
            if file_roles.get(path) != "infra" or is_tool_config(path) or _is_type_only_path(path):
                continue
            if _MIDDLEWARE_PATH_RE.search(path) or (path in entry_direct_deps and not _INFRA_BASENAME_RE.match("logger")):
                if not re.search(r"(^|/)(logger|logging|telemetry|metrics|env|config)\.", path, re.I):
                    file_roles[path] = "core"
                    file_layers[path] = "logic"
    elif (cli_files or bin_files) and not routes and not ui_present:
        # In pure CLI tools, modules directly imported by the CLI entry are core CLI behavior
        # (e.g. config loading, promise helpers), not generic server infra.
        for path in sorted(eligible_paths):
            if file_roles.get(path) != "infra" or is_tool_config(path) or _is_type_only_path(path):
                continue
            if path in entry_direct_deps and not re.search(r"(^|/)(logger|logging)\.", path, re.I):
                file_roles[path] = "core"
                file_layers[path] = "logic"

    entry_candidates = sorted(
        (p for p in eligible_paths if not imports_in.get(p) and p not in scripts and file_roles[p] == "core"),
        key=lambda p: (p.count("/"), p),
    )[:8]
    archetypes = ArchetypeProfile(
        has_http_routes=bool(routes),
        has_ui_components=ui_present,
        has_data_schemas=bool(schema_files),
        has_cli_entries=bool(cli_files or bin_files),
        has_library_exports=has_lib_exports,
        entry_files=tuple(entry_candidates),
        schema_files=schema_files,
        cli_files=cli_files,
        library_entries=lib_entries,
        workspace_packages=ws_pkg_names,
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
        # Only production core/schema files (never tool configs or infra) count as schema references.
        for path, text in sorted(sources.items()):
            if file_roles.get(path) not in ("core", "schema"):
                continue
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
        key = _feature_key_for_path(path, ws_pkg_set)
        raw_groups[key].append(path)

    # Attach a schema file to a feature ONLY when a single feature references it;
    # shared/global schemas (0 or 2+ referencing features) belong in "data-schema".
    for schema_path in sorted(schema_sources):
        ref_keys = sorted(
            {
                _feature_key_for_path(e.source, ws_pkg_set)
                for e in cross_edges
                if e.kind == "schema_ref" and e.target == schema_path and file_roles.get(e.source) == "core"
            }
        )
        key = ref_keys[0] if len(ref_keys) == 1 else "data-schema"
        raw_groups[key].append(schema_path)

    # Anti-fragmentation rollup for large repositories (>12 groups):
    # Fold orphan 1-file non-route, non-schema, non-entry modules into either:
    #   1. Their dominant connected multi-file/route feature weighted by call/route/schema/import edges, OR
    #   2. A shared layer bucket ("shared-pages" / "core-utilities" / "shared-utilities").
    _edge_weight = {"call": 3, "http_route": 2, "schema_ref": 2, "import": 1}
    if len(raw_groups) > _ROLLUP_MIN_GROUPS:
        protected_paths = set(bin_files) | set(lib_entries) | route_files | set(schema_sources)
        multi_keys = {
            k for k, members in raw_groups.items()
            if len(members) >= 2 or any(m in protected_paths for m in members)
        }
        # Only roll up 1-file orphans when the repo actually has multi-file or route-backed
        # features; never collapse a repo of 25 standalone single-file modules into one blob.
        if len(multi_keys) >= 2:
            rolled: dict[str, list[str]] = defaultdict(list)
            for key, members in sorted(raw_groups.items()):
                if key in multi_keys or key == "infrastructure" or key == "data-schema":
                    rolled[key].extend(members)
                    continue
                path = members[0]
                # Weight verified call edges highest, then route/schema, then plain imports.
                neighbor_weights: dict[str, int] = defaultdict(int)
                for edge in cross_edges:
                    other = edge.target if edge.source == path else (edge.source if edge.target == path else None)
                    if not other or other not in eligible_paths or file_roles.get(other) == "infra":
                        continue
                    other_key = _feature_key_for_path(other, ws_pkg_set)
                    if other_key in multi_keys and other_key != key:
                        neighbor_weights[other_key] += _edge_weight.get(edge.kind, 1)
                total_w = sum(neighbor_weights.values())
                top_key, top_w = (
                    max(neighbor_weights.items(), key=lambda kv: (kv[1], kv[0]))
                    if neighbor_weights
                    else ("", 0)
                )
                if len(neighbor_weights) == 1 or (total_w > 0 and top_w / total_w >= 0.65 and len(neighbor_weights) <= 3):
                    rolled[top_key].extend(members)
                elif len(neighbor_weights) >= 3:
                    rolled["shared-utilities"].extend(members)
                elif file_layers.get(path) == "ui":
                    rolled["shared-pages"].extend(members)
                elif file_layers.get(path) == "data":
                    rolled["data-schema"].extend(members)
                else:
                    rolled["core-utilities"].extend(members)
            raw_groups = rolled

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
        feat_title = _human_title(key)
        if feat_title.lower() in _GENERIC_FEATURE_TITLES:
            hints: list[str] = []
            seen_hints: set[str] = set()
            for r in f_routes:
                for seg in r.split()[-1].split("/"):
                    tok = seg.strip(":[]{}*").lower()
                    if tok and tok not in _SKIP_LABEL_TOKENS and len(tok) >= 3 and tok not in seen_hints:
                        seen_hints.add(tok)
                        hints.append(_human_title(tok))
            for m in members:
                if is_tool_config(m) or _is_type_only_path(m):
                    continue
                for tok in re.split(r"[-_./]", PurePosixPath(m).stem.lower()):
                    if tok and tok not in _SKIP_LABEL_TOKENS and len(tok) >= 3 and tok not in seen_hints:
                        seen_hints.add(tok)
                        hints.append(_human_title(tok))
                if len(hints) >= 2:
                    break
            if hints:
                suffix = feat_title if feat_title.lower() in ("controller", "route", "service", "component") else ""
                base_label = " & ".join(hints[:2])
                feat_title = f"{base_label} {suffix}".strip() if suffix else base_label
        subfeatures = _split_subfeatures(
            fid, domain, members, file_layers, route_by_file, imports_out, tier, page_group, parent_title=feat_title
        )
        features.append(
            FeatureNode(
                id=fid,
                title=feat_title,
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
