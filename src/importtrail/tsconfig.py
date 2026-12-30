"""Safe, pure-stdlib TypeScript/JavaScript path alias loader (tsconfig/jsconfig)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path, PurePosixPath
from typing import Any

from importtrail.scanner import DEFAULT_EXCLUDED_DIRS

CONFIG_FILENAMES = frozenset({"tsconfig.json", "jsconfig.json"})
_MAX_CONFIG_BYTES = 256_000
_MAX_EXTENDS_DEPTH = 8
_MAX_CONFIG_FILES = 64


def is_config_filename(name: str) -> bool:
    """Return True for tsconfig.json, jsconfig.json, and tsconfig.*.json / jsconfig.*.json."""
    low = name.lower()
    if low in CONFIG_FILENAMES:
        return True
    return low.endswith(".json") and (low.startswith("tsconfig.") or low.startswith("jsconfig."))


@dataclass(frozen=True, slots=True)
class PathRule:
    """One compiled compilerOptions.paths entry anchored inside the repo."""

    pattern: str
    prefix: str
    suffix: str
    wildcard: bool
    targets: tuple[str, ...]  # root-relative POSIX patterns (may contain '*')


@dataclass(frozen=True, slots=True)
class AliasConfig:
    """Resolved baseUrl and paths rules scoped to one config directory."""

    directory: str  # root-relative POSIX dir ("" for repo root)
    base_url: str | None  # root-relative POSIX dir ("" for repo root)
    rules: tuple[PathRule, ...]  # ordered by specificity (exact > longest prefix)


def _strip_jsonc(raw: str) -> str:
    """Strip // comments, /* */ comments, and trailing commas outside strings."""
    out: list[str] = []
    i = 0
    n = len(raw)
    in_string = False
    while i < n:
        ch = raw[i]
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(raw[i + 1])
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and raw[i + 1] == "/":
            i += 2
            while i < n and raw[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and raw[i + 1] == "*":
            i += 2
            while i + 1 < n and not (raw[i] == "*" and raw[i + 1] == "/"):
                if raw[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1

    # Remove trailing commas before } or ] outside strings.
    cleaned = "".join(out)
    result: list[str] = []
    i = 0
    m = len(cleaned)
    in_string = False
    while i < m:
        ch = cleaned[i]
        if in_string:
            result.append(ch)
            if ch == "\\" and i + 1 < m:
                result.append(cleaned[i + 1])
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            result.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < m and cleaned[j] in " \t\r\n":
                j += 1
            if j < m and cleaned[j] in "}]":
                i += 1
                continue
        result.append(ch)
        i += 1
    return "".join(result)


def _norm_rel(base_dir: str, value: str) -> str | None:
    """Resolve a config-relative POSIX path without escaping the repository root."""
    if not value or "\\" in value or "\x00" in value:
        # Convert Windows slashes safely only inside relative paths.
        value = value.replace("\\", "/")
    if value.startswith("/") or ":" in value or "\x00" in value:
        return None
    joined = PurePosixPath(base_dir) / value if base_dir else PurePosixPath(value)
    parts: list[str] = []
    for part in joined.parts:
        if part in ("", "."):
            continue
        if part == "..":
            if not parts:
                return None
            parts.pop()
            continue
        parts.append(part)
    return "/".join(parts)


def _read_jsonc(path: Path) -> dict[str, Any] | None:
    try:
        if not path.is_file() or path.is_symlink() or path.stat().st_size > _MAX_CONFIG_BYTES:
            return None
        text = path.read_text(encoding="utf-8-sig")
        data = json.loads(_strip_jsonc(text))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _resolve_extends_path(repo_root: Path, config_path: Path, spec: str) -> Path | None:
    """Resolve only local relative extends paths strictly inside repo_root."""
    if not isinstance(spec, str) or not spec.startswith("."):
        return None
    if "\\" in spec:
        spec = spec.replace("\\", "/")
    if "\x00" in spec or ":" in spec:
        return None
    candidates = [config_path.parent / spec]
    if not spec.lower().endswith(".json"):
        candidates.append(config_path.parent / f"{spec}.json")
        candidates.append(config_path.parent / spec / "tsconfig.json")
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
            if resolved.is_file() and resolved.is_relative_to(repo_root):
                return resolved
        except (OSError, RuntimeError, ValueError):
            continue
    return None


def _compile_paths(
    raw_paths: dict[str, Any],
    anchor_dir: str,
) -> dict[str, PathRule]:
    """Convert raw compilerOptions.paths entries relative to anchor_dir."""
    compiled: dict[str, PathRule] = {}
    for pattern, targets in raw_paths.items():
        if not isinstance(pattern, str) or not isinstance(targets, list):
            continue
        if pattern.count("*") > 1:
            continue
        wildcard = "*" in pattern
        if wildcard:
            prefix, suffix = pattern.split("*", 1)
        else:
            prefix, suffix = pattern, ""
        resolved_targets: list[str] = []
        for target in targets:
            if not isinstance(target, str) or target.count("*") > 1:
                continue
            if "*" in target:
                t_pre, t_suf = target.split("*", 1)
                norm_pre = _norm_rel(anchor_dir, t_pre) if t_pre not in ("", ".") else anchor_dir
                if norm_pre is None:
                    continue
                if (not t_pre or t_pre.endswith("/")) and norm_pre:  # "*" means a child, not a prefix
                    norm_target = f"{norm_pre}/*{t_suf}"
                elif norm_pre:
                    norm_target = f"{norm_pre}*{t_suf}"
                else:
                    norm_target = f"*{t_suf}"
                resolved_targets.append(norm_target)
            else:
                norm_target = _norm_rel(anchor_dir, target)
                if norm_target is not None:
                    resolved_targets.append(norm_target)
        if targets:
            # Keep rules whose targets all escaped root with empty targets so
            # resolver emits unresolved_alias instead of misclassifying as npm package.
            compiled[pattern] = PathRule(
                pattern=pattern,
                prefix=prefix,
                suffix=suffix,
                wildcard=wildcard,
                targets=tuple(resolved_targets),
            )
    return compiled


def _load_merged(
    repo_root: Path,
    config_path: Path,
    visited: set[Path],
    depth: int = 0,
) -> tuple[str | None, dict[str, PathRule]]:
    """Load one config with local extends inheritance and cycle protection."""
    resolved = config_path.resolve(strict=True)
    if not resolved.is_relative_to(repo_root) or resolved in visited or depth > _MAX_EXTENDS_DEPTH:
        return None, {}
    visited = visited | {resolved}
    data = _read_jsonc(resolved)
    if data is None:
        return None, {}

    base_url: str | None = None
    rules: dict[str, PathRule] = {}

    extends = data.get("extends")
    extends_list = extends if isinstance(extends, list) else ([extends] if isinstance(extends, str) else [])
    for parent_spec in extends_list:
        parent_path = _resolve_extends_path(repo_root, resolved, parent_spec)
        if parent_path is None:
            continue
        p_base, p_rules = _load_merged(repo_root, parent_path, visited, depth + 1)
        if p_base is not None:
            base_url = p_base
        rules.update(p_rules)

    options = data.get("compilerOptions")
    if not isinstance(options, dict):
        return base_url, rules

    rel_dir = resolved.parent.relative_to(repo_root).as_posix()
    if rel_dir == ".":
        rel_dir = ""

    raw_base = options.get("baseUrl")
    base_url_invalid = False
    if isinstance(raw_base, str):
        norm_base = _norm_rel(rel_dir, raw_base)
        if norm_base is not None:
            base_url = norm_base
        else:
            base_url_invalid = True

    raw_paths = options.get("paths")
    if isinstance(raw_paths, dict):
        # TypeScript anchors paths to baseUrl (including inherited baseUrl), else config dir.
        if base_url_invalid:
            # Child baseUrl escaped repo root; reject paths anchored to it.
            rules.update(_compile_paths({k: ["../__invalid__"] for k in raw_paths if isinstance(k, str)}, ""))
        else:
            paths_anchor = base_url if base_url is not None else rel_dir
            rules.update(_compile_paths(raw_paths, paths_anchor))

    return base_url, rules


def _sort_rules(rules: dict[str, PathRule]) -> tuple[PathRule, ...]:
    """Sort rules by TypeScript match specificity: exact > longest prefix > pattern."""
    return tuple(
        sorted(
            rules.values(),
            key=lambda r: (1 if r.wildcard else 0, -len(r.prefix), -len(r.suffix), r.pattern),
        )
    )


def load_alias_configs(root: Path) -> tuple[AliasConfig, ...]:
    """Discover tsconfig.json and jsconfig.json files inside *root* safely."""
    try:
        repo_root = root.resolve(strict=True)
    except (OSError, RuntimeError):
        return ()
    if not repo_root.is_dir():
        return ()

    found: dict[str, Path] = {}
    for current, directories, files in os.walk(repo_root, topdown=True, followlinks=False):
        current_path = Path(current)
        directories[:] = sorted(
            d for d in directories
            if d not in DEFAULT_EXCLUDED_DIRS and not (current_path / d).is_symlink()
        )
        # Prefer tsconfig.json over jsconfig.json in the same directory.
        rel_dir = current_path.relative_to(repo_root).as_posix()
        if rel_dir == ".":
            rel_dir = ""
        for name in ("tsconfig.json", "jsconfig.json"):
            if name in files:
                candidate = current_path / name
                if not candidate.is_symlink() and len(found) < _MAX_CONFIG_FILES:
                    found.setdefault(rel_dir, candidate)
                    break

    configs: list[AliasConfig] = []
    for rel_dir in sorted(found):
        base_url, rules = _load_merged(repo_root, found[rel_dir], set())
        if base_url is None and not rules:
            continue
        configs.append(AliasConfig(
            directory=rel_dir,
            base_url=base_url,
            rules=_sort_rules(rules),
        ))
    # Sort deepest directory first so nearest config lookup is O(n) first match.
    configs.sort(key=lambda cfg: (-len(cfg.directory), cfg.directory))
    return tuple(configs)


def config_for_source(source: str, configs: tuple[AliasConfig, ...]) -> AliasConfig | None:
    """Return the nearest AliasConfig governing root-relative *source*."""
    if not configs:
        return None
    for cfg in configs:
        if not cfg.directory or source.startswith(cfg.directory + "/"):
            return cfg
    return None


def match_alias_rule(specifier: str, config: AliasConfig) -> tuple[PathRule, str] | None:
    """Return the highest-specificity matching rule and wildcard capture."""
    for rule in config.rules:
        if not rule.wildcard:
            if specifier == rule.pattern:
                return rule, ""
            continue
        if (
            len(specifier) >= len(rule.prefix) + len(rule.suffix)
            and specifier.startswith(rule.prefix)
            and (not rule.suffix or specifier.endswith(rule.suffix))
        ):
            end = len(specifier) - len(rule.suffix) if rule.suffix else len(specifier)
            return rule, specifier[len(rule.prefix):end]
    return None


def expand_alias_targets(rule: PathRule, matched: str) -> tuple[str, ...]:
    """Substitute wildcard capture into root-relative candidate path templates."""
    expanded: list[str] = []
    for target in rule.targets:
        raw = target.replace("*", matched) if "*" in target else target
        norm = _norm_rel("", raw)
        if norm is not None:
            expanded.append(norm)
    return tuple(expanded)
