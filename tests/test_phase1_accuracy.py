"""Regression tests for Batch 2D Phase 1: aliases, dynamic/type-only imports, large repos."""

from __future__ import annotations

import base64
from hashlib import sha1
from pathlib import Path
import time

import pytest

from importtrail import analyze_impact, analyze_repository, find_cycles
from importtrail.github import snapshots
from importtrail.github.snapshots import GitHubError, SnapshotStore
from importtrail.scanner import scan_repository

SESSION = "a" * 64


def _write(root: Path, relative: str, content: str | bytes = "") -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def test_tsconfig_jsonc_aliases_fallbacks_and_nested_configs(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "tsconfig.json",
        """{
          // Comment with fake URL "https://example.com/*"
          "compilerOptions": {
            "baseUrl": ".",
            "paths": {
              "@/*": ["./src/*"],
              "~/*": ["./src/shared/*", "./src/fallback/*"],
              "config": ["./src/config.ts"],
            },
          },
          /* trailing comma test */
        }""",
    )
    _write(tmp_path, "src/config.ts", "export const apiUrl = 'https://example.com';\n")
    _write(tmp_path, "src/lib/cart.ts", "export const cart = () => [];\n")
    _write(tmp_path, "src/fallback/util.ts", "export const util = () => 1;\n")
    _write(
        tmp_path,
        "src/app/page.ts",
        "\n".join([
            "import { cart } from '@/lib/cart';",
            "import { util } from '~/util';",
            "import { apiUrl } from 'config';",
            "import { missing } from '@/does/not/exist';",
            "export const run = () => [cart(), util(), apiUrl, missing];",
        ]),
    )
    # Nested jsconfig overriding alias in subpackage.
    _write(
        tmp_path,
        "sub/jsconfig.json",
        '{"compilerOptions":{"paths":{"@/*":["./local/*"]}}}',
    )
    _write(tmp_path, "sub/local/helper.js", "export const help = 1;\n")
    _write(tmp_path, "sub/index.js", "import { help } from '@/helper';\nexport { help };\n")

    result = analyze_repository(tmp_path)
    by_src = {(d.source, d.target) for d in result.dependencies}
    assert ("src/app/page.ts", "src/lib/cart.ts") in by_src
    assert ("src/app/page.ts", "src/fallback/util.ts") in by_src
    assert ("src/app/page.ts", "src/config.ts") in by_src
    assert ("sub/index.js", "sub/local/helper.js") in by_src

    # Missing alias must NOT be misclassified as external npm package.
    page_diags = [d for d in result.diagnostics if d.source == "src/app/page.ts"]
    assert len(page_diags) == 1
    assert page_diags[0].code == "unresolved_alias"
    assert page_diags[0].severity == "warning"
    assert page_diags[0].suggestion

    # Impact analysis finds alias dependents.
    impact = analyze_impact(tmp_path, "src/lib/cart.ts")
    assert impact.direct_dependents == ("src/app/page.ts",)


def test_tsconfig_extends_cycle_and_escape_protection(tmp_path: Path) -> None:
    _write(tmp_path, "outside/secret.ts", "export const s = 1;\n")
    repo = tmp_path / "repo"
    _write(repo, "a.json", '{"extends":"./b.json","compilerOptions":{"paths":{"@/*":["./src/*"]}}}')
    _write(repo, "b.json", '{"extends":"./a.json"}')
    _write(
        repo,
        "tsconfig.json",
        '{"extends":"./a.json","compilerOptions":{"paths":{"@out/*":["../outside/*"]}}}',
    )
    _write(repo, "src/ok.ts", "export const ok = 1;\n")
    _write(repo, "src/main.ts", "import { ok } from '@/ok';\nimport { s } from '@out/secret';\n")

    result = analyze_repository(repo)
    resolved = {(d.source, d.target) for d in result.dependencies}
    assert ("src/main.ts", "src/ok.ts") in resolved
    assert not any("secret" in target for _, target in resolved)
    assert any(d.code == "unresolved_alias" and d.specifier == "@out/secret" for d in result.diagnostics)


def test_tsconfig_paths_inherit_parent_baseurl(tmp_path: Path) -> None:
    _write(tmp_path, "tsconfig.base.json", '{"compilerOptions":{"baseUrl":"./src"}}')
    _write(
        tmp_path,
        "tsconfig.json",
        '{"extends":"./tsconfig.base.json","compilerOptions":{"paths":{"@lib/*":["lib/*"]}}}',
    )
    _write(tmp_path, "src/lib/math.ts", "export const add = (a: number, b: number) => a + b;\n")
    _write(tmp_path, "src/main.ts", "import { add } from '@lib/math';\nexport const sum = add(1, 2);\n")

    result = analyze_repository(tmp_path)
    assert ("src/main.ts", "src/lib/math.ts") in {(d.source, d.target) for d in result.dependencies}


def test_static_dynamic_imports_and_runtime_diagnostics(tmp_path: Path) -> None:
    _write(tmp_path, "src/Dashboard.tsx", "export default function Dashboard() { return null; }\n")
    _write(tmp_path, "src/mod.ts", "export const m = 1;\n")
    _write(tmp_path, "src/Header.tsx", "export const Header = () => null;\n")
    _write(tmp_path, "src/Static.ts", "export const s = 1;\n")
    _write(
        tmp_path,
        "src/app.tsx",
        "\n".join([
            "import { lazy } from 'react';",
            "const Dashboard = lazy(() => import('./Dashboard'));",
            "async function load(name: string) {",
            "  const mod = await import('./mod');",
            "  await import(`./Static`);",
            "  await import('./Header');",
            "  await import(`./${name}`);",
            "  await import(name);",
            "  // import('./not-a-real-import')",
            "  const text = \"import('./also-not-real')\";",
            "  return [Dashboard, mod, text];",
            "}",
            "export { load };",
        ]),
    )

    result = analyze_repository(tmp_path)
    dyn_targets = {
        d.target for d in result.dependencies
        if d.source == "src/app.tsx" and d.kind == "dynamic_import" and d.dynamic
    }
    assert dyn_targets == {"src/Dashboard.tsx", "src/mod.ts", "src/Static.ts", "src/Header.tsx"}

    spec_diags = [d for d in result.diagnostics if d.code == "dynamic_specifier"]
    assert len(spec_diags) == 2
    assert all(d.severity == "info" for d in spec_diags)


def test_type_only_imports_exports_and_cycle_separation(tmp_path: Path) -> None:
    # Type-only loop (a <-> b) must NOT show up as runtime cycle.
    _write(tmp_path, "src/a.ts", "import type { B } from './b';\nexport interface A { b?: B }\n")
    _write(tmp_path, "src/b.ts", "import { type A } from './a';\nexport interface B { a?: A }\n")
    # Mixed value+type import loop (c <-> d) IS a real runtime cycle.
    _write(tmp_path, "src/c.ts", "import { type D, makeD } from './d';\nexport const makeC = (): D => makeD();\n")
    _write(tmp_path, "src/d.ts", "import { makeC } from './c';\nexport interface D { x: number }\nexport const makeD = (): D => ({ x: 1, c: makeC } as unknown as D);\n")
    # Type-only re-export.
    _write(tmp_path, "src/types.ts", "export type { A } from './a';\n")

    result = analyze_repository(tmp_path)
    cycles = find_cycles(result)
    assert cycles.cycles == (("src/c.ts", "src/d.ts"),)
    assert cycles.type_only_cycles == (("src/a.ts", "src/b.ts"),)

    # Impact traversal still sees type-only dependents.
    assert "src/a.ts" in analyze_impact(tmp_path, "src/b.ts").direct_dependents
    assert "src/types.ts" in analyze_impact(tmp_path, "src/a.ts").direct_dependents


def test_agent_dirs_excluded_and_oversized_source_skips_partially(tmp_path: Path) -> None:
    _write(tmp_path, "src/ok.ts", "export const ok = 1;\n")
    _write(tmp_path, "src/big.ts", "export const x = '" + ("a" * 500) + "';\n")
    for hidden in (".agent", ".agents", ".gemini", ".claude", "node_modules", "dist"):
        _write(tmp_path, f"{hidden}/ignored.js", "export const ignored = 1;\n")

    paths = [p.as_posix() for p in scan_repository(tmp_path)]
    assert paths == ["src/big.ts", "src/ok.ts"]

    partial = analyze_repository(tmp_path, max_file_bytes=200)
    assert partial.partial is True
    assert [s.path for s in partial.skipped_files] == ["src/big.ts"]
    assert any(d.code == "skipped_file" and d.source == "src/big.ts" for d in partial.diagnostics)
    assert [f.path for f in partial.files] == ["src/ok.ts"]


def test_importtrail_frontend_has_zero_runtime_cycles_and_zero_dynamic_warnings() -> None:
    frontend = Path(__file__).resolve().parents[1] / "frontend"
    result = analyze_repository(frontend)
    cycles = find_cycles(result)

    assert len(result.diagnostics) == 0
    assert cycles.cycles == ()
    assert ("src/LandingPage.tsx", "src/RootApp.tsx") in cycles.type_only_cycles
    dynamic_deps = [d for d in result.dependencies if d.kind == "dynamic_import" and d.dynamic]
    assert len(dynamic_deps) == 9  # includes the lazily loaded WikiPanel


class _ParallelFixtureClient:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.calls: list[str] = []

    def get(self, path: str, limit: int = 8_000_000) -> dict[str, object]:
        self.calls.append(path)
        if path == "/repos/example/demo":
            return {"private": False, "visibility": "public", "default_branch": "main"}
        if path.startswith("/repos/example/demo/commits/"):
            return {"sha": "b" * 40, "commit": {"tree": {"sha": "c" * 40}}}
        if path.startswith("/repos/example/demo/git/trees/"):
            tree = []
            for p, content in sorted(self.files.items()):
                digest = sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
                tree.append({"path": p, "type": "blob", "mode": "100644", "size": len(content), "sha": digest})
            return {"truncated": False, "tree": tree}
        if path.startswith("/repos/example/demo/git/blobs/"):
            target_sha = path.rsplit("/", 1)[-1]
            for content in self.files.values():
                digest = sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
                if digest == target_sha:
                    time.sleep(0.01)
                    return {
                        "sha": digest,
                        "encoding": "base64",
                        "content": base64.b64encode(content).decode("ascii"),
                    }
        raise GitHubError("Not found", 404)


def test_github_snapshot_skips_oversized_source_keeps_tsconfig_and_exposes_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = {
        "tsconfig.json": b'{"compilerOptions":{"paths":{"@/*":["./src/*"]}}}',
        "src/lib/cart.ts": b"export const cart = 1;\n",
        "src/app.ts": b"import { cart } from '@/lib/cart';\nexport const x = cart;\n",
        "src/huge-generated.js": b"x" * 260_000,
        ".agent/skills/live-browser.js": b"y" * 600_000,
        "src/extra1.ts": b"export const e1 = 1;\n",
        "src/extra2.ts": b"export const e2 = 2;\n",
        "src/extra3.ts": b"export const e3 = 3;\n",
    }
    monkeypatch.setattr(snapshots, "_MAX_FILES", 10)
    client = _ParallelFixtureClient(files)
    store = SnapshotStore(tmp_path / "cache", client)  # type: ignore[arg-type]

    snap = store.import_repository("https://github.com/example/demo", None, SESSION)
    assert snap.file_count == 5  # cart, app, extra1..3 (huge-generated skipped, .agent excluded, tsconfig separate)
    assert snap.partial is True
    assert [s["path"] for s in snap.skipped_files] == ["src/huge-generated.js"]
    assert (snap.root / "tsconfig.json").is_file()

    result = analyze_repository(snap.root)
    assert ("src/app.ts", "src/lib/cart.ts") in {(d.source, d.target) for d in result.dependencies}
    assert analyze_impact(snap.root, "src/lib/cart.ts").direct_dependents == ("src/app.ts",)
