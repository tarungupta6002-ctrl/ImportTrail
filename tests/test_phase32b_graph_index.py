"""Milestone 3.2b tests: .d.ts docs, test->impl, barrels/CJS/cycles, scope-aware calls,
SQLite-backed retrieve_graph (hosted & local), and incremental-vs-clean parity.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from importtrail.rag.graph_index import materialize_graph_index
from importtrail.rag.graph_retrieval import retrieve_graph
from importtrail.rag.indexing import index_repository_lexical, open_lexical_index


def _graph_snapshot(root: Path, db_path: Path | None = None) -> dict[str, object]:
    with open_lexical_index(root, database_path=db_path) as idx:
        chunks = {c.id: (c.path, c.kind, c.name) for c in idx.list_chunks()}
        links = [
            (r["source_path"], r["target_path"], r["kind"], r["depth"])
            for r in idx.list_all_file_links()
        ]
        docs = [
            (r["runtime_path"], r["symbol_name"], r["doc_source_path"], r["doc_text"])
            for r in idx.list_all_symbol_docs()
        ]
        calls = [
            (chunks[r["caller_chunk_id"]], chunks[r["callee_chunk_id"]], r["via_symbol"], r["resolution"])
            for r in idx.list_all_chunk_calls()
        ]
    return {"links": links, "docs": docs, "calls": calls}


def test_dts_dmts_dcts_linking_and_runtime_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    root.mkdir()
    (root / "math.js").write_text("export function addNumbers(a, b) { return a + b; }\n", encoding="utf-8")
    (root / "math.d.ts").write_text(
        "/** Adds two numbers together. */\n"
        "export declare function addNumbers(a: number, b: number): number;\n"
        "/** Ghost doc for missing runtime export. */\n"
        "export declare function doesNotExist(): void;\n",
        encoding="utf-8",
    )
    (root / "esm.mjs").write_text("export function parseItem(x) { return x; }\n", encoding="utf-8")
    (root / "esm.d.mts").write_text(
        "/** Parses an ESM item. */\nexport declare function parseItem(x: string): string;\n",
        encoding="utf-8",
    )
    (root / "cjs.cjs").write_text("function runTask() { return 1; }\nexports.runTask = runTask;\n", encoding="utf-8")
    (root / "cjs.d.cts").write_text(
        "/** Runs a CJS task. */\nexport declare function runTask(): number;\n",
        encoding="utf-8",
    )

    index_repository_lexical(root)
    snap = _graph_snapshot(root)
    assert ("math.d.ts", "math.js", "dts_doc_of", 1) in snap["links"]
    assert ("esm.d.mts", "esm.mjs", "dts_doc_of", 1) in snap["links"]
    assert ("cjs.d.cts", "cjs.cjs", "dts_doc_of", 1) in snap["links"]
    doc_symbols = {(rt, sym, src) for rt, sym, src, _txt in snap["docs"]}
    assert ("math.js", "addNumbers", "math.d.ts") in doc_symbols
    assert ("esm.mjs", "parseItem", "esm.d.mts") in doc_symbols
    assert ("cjs.cjs", "runTask", "cjs.d.cts") in doc_symbols
    # Unverified declaration must NOT fabricate a doc link.
    assert not any(sym == "doesNotExist" for _rt, sym, _src, _txt in snap["docs"])


def test_test_links_skip_fixtures_mocks_and_resolve_aliases_and_barrels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    (root / "src" / "lib").mkdir(parents=True)
    (root / "src" / "__tests__").mkdir(parents=True)
    (root / "src" / "fixtures").mkdir(parents=True)
    (root / "src" / "__mocks__").mkdir(parents=True)
    (root / "tsconfig.json").write_text(
        json.dumps({"compilerOptions": {"baseUrl": ".", "paths": {"@/*": ["src/*"]}}}),
        encoding="utf-8",
    )
    (root / "src" / "lib" / "calc.ts").write_text(
        "export function computeTotal(n: number) { return n * 2; }\n", encoding="utf-8"
    )
    (root / "src" / "lib" / "index.ts").write_text(
        "export { computeTotal } from './calc';\n", encoding="utf-8"
    )
    (root / "src" / "fixtures" / "data.ts").write_text("export const sample = 1;\n", encoding="utf-8")
    (root / "src" / "__mocks__" / "api.ts").write_text("export const mockApi = 1;\n", encoding="utf-8")
    (root / "src" / "__tests__" / "calc.test.ts").write_text(
        "import { computeTotal as calc } from '@/lib';\n"
        "import { sample } from '../fixtures/data';\n"
        "import { mockApi } from '../__mocks__/api';\n"
        "export function runTest() { return calc(sample + mockApi); }\n",
        encoding="utf-8",
    )

    index_repository_lexical(root)
    snap = _graph_snapshot(root)
    test_links = [(s, t, k) for s, t, k, _d in snap["links"] if k == "test_of"]
    assert ("src/__tests__/calc.test.ts", "src/lib/calc.ts", "test_of") in test_links
    assert not any("fixtures" in t or "__mocks__" in t for _s, t, _k in test_links)


def test_barrels_cycles_ambiguity_and_commonjs_reexports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    (root / "lib").mkdir(parents=True)
    # Circular re-exports must terminate safely with zero false edges.
    (root / "cycA.ts").write_text("export * from './cycB';\n", encoding="utf-8")
    (root / "cycB.ts").write_text("export * from './cycA';\n", encoding="utf-8")
    # Ambiguous wildcard re-export: both left.ts and right.ts export dupFn.
    (root / "left.ts").write_text("export function dupFn() { return 1; }\n", encoding="utf-8")
    (root / "right.ts").write_text("export function dupFn() { return 2; }\n", encoding="utf-8")
    (root / "ambig.ts").write_text("export * from './left';\nexport * from './right';\n", encoding="utf-8")
    # CommonJS direct shim.
    (root / "lib" / "matcher.js").write_text("function matchPath(p) { return Boolean(p); }\nmodule.exports = matchPath;\n", encoding="utf-8")
    (root / "posix.js").write_text("'use strict';\nmodule.exports = require('./lib/matcher');\n", encoding="utf-8")
    # Caller invoking ambiguous dupFn and circular missingFn.
    (root / "caller.ts").write_text(
        "import { dupFn } from './ambig';\n"
        "import { missingFn } from './cycA';\n"
        "export function runCaller() { return dupFn() + missingFn(); }\n",
        encoding="utf-8",
    )

    index_repository_lexical(root)
    snap = _graph_snapshot(root)
    assert ("posix.js", "lib/matcher.js", "reexport_of", 1) in snap["links"]
    assert ("cycA.ts", "cycB.ts", "reexport_of", 1) in snap["links"]
    assert ("cycB.ts", "cycA.ts", "reexport_of", 1) in snap["links"]
    # Ambiguous & circular missing calls must NOT produce fabricated chunk_calls edges.
    caller_edges = [e for e in snap["calls"] if e[0][0] == "caller.ts"]
    assert caller_edges == []


def test_scope_aware_calls_aliases_members_shadowing_and_dynamic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    root.mkdir()
    (root / "helpers.ts").write_text(
        "export function realHelper(x: number) { return x + 1; }\n"
        "export function nsHelper(x: number) { return x + 2; }\n",
        encoding="utf-8",
    )
    (root / "service.ts").write_text(
        "import { realHelper as aliased } from './helpers';\n"
        "import * as ns from './helpers';\n"
        "function localFn(x: number) { return x * 3; }\n"
        "export function caller(handlers: Record<string, () => number>) {\n"
        "  const a = aliased(1);\n"
        "  const b = ns.nsHelper(2);\n"
        "  const c = localFn(3);\n"
        "  const d = handlers['dyn']();\n"
        "  return a + b + c + d;\n"
        "}\n"
        "export function shadowed(aliased: (x: number) => number, localFn: (x: number) => number) {\n"
        "  return aliased(1) + localFn(2);\n"
        "}\n"
        "export class Worker {\n"
        "  step() { return 1; }\n"
        "  run() { return this.step(); }\n"
        "}\n",
        encoding="utf-8",
    )

    index_repository_lexical(root)
    snap = _graph_snapshot(root)
    # Manually verified expected call graph (exact precision = 1.0, 0 false edges).
    expected_calls = {
        (("service.ts", "function", "caller"), ("helpers.ts", "function", "realHelper"), "aliased", "imported"),
        (("service.ts", "function", "caller"), ("helpers.ts", "function", "nsHelper"), "ns.nsHelper", "imported"),
        (("service.ts", "function", "caller"), ("service.ts", "function", "localFn"), "localFn", "local"),
        (("service.ts", "method", "run"), ("service.ts", "method", "step"), "step", "local"),
    }
    actual_calls = set(snap["calls"])
    assert actual_calls == expected_calls


def test_sqlite_graph_retrieval_hosted_no_ml_and_incremental_matches_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    root.mkdir()
    (root / "target.ts").write_text("export function computePrice(n: number) { return n * 10; }\n", encoding="utf-8")
    (root / "target.d.ts").write_text("/** Computes final price. */\nexport declare function computePrice(n: number): number;\n", encoding="utf-8")
    (root / "entry.ts").write_text(
        "import { computePrice } from './target';\n"
        "export function checkout() { return computePrice(5); }\n",
        encoding="utf-8",
    )

    inc_db = tmp_path / "inc.sqlite3"
    index_repository_lexical(root, database_path=inc_db)

    # SQLite-backed retrieve_graph works with provider=None (hosted/no-ML mode).
    with open_lexical_index(root, database_path=inc_db) as idx:
        rep = retrieve_graph(idx, "checkout", provider=None, direction="dependencies", max_hops=1, seed_limit=1)
        paths = [h.chunk.path for h in rep.hits]
        assert paths[0] == "entry.ts"
        assert "target.ts" in paths

    # Modify ONLY the target file (rename exported function) -> incremental must match clean rebuild identically!
    (root / "target.ts").write_text("export function computeTax(n: number) { return n * 2; }\n", encoding="utf-8")
    index_repository_lexical(root, database_path=inc_db)
    clean_db = tmp_path / "clean.sqlite3"
    index_repository_lexical(root, database_path=clean_db)
    assert _graph_snapshot(root, inc_db) == _graph_snapshot(root, clean_db)
    # Stale call to computePrice & stale doc for computePrice must be completely gone!
    after_snap = _graph_snapshot(root, inc_db)
    assert after_snap["calls"] == []
    assert after_snap["docs"] == []

    # Delete target.ts entirely -> zero orphaned links/calls/docs!
    (root / "target.ts").unlink()
    index_repository_lexical(root, database_path=inc_db)
    index_repository_lexical(root, database_path=clean_db)
    assert _graph_snapshot(root, inc_db) == _graph_snapshot(root, clean_db)
    assert _graph_snapshot(root, inc_db)["calls"] == []
    assert _graph_snapshot(root, inc_db)["docs"] == []
    assert _graph_snapshot(root, inc_db)["links"] == []


def test_commonjs_require_exports_split_alias_curried_and_loop_shadowing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    (root / "lib").mkdir(parents=True)
    (root / "lib" / "parse.js").write_text(
        "function parse(input) { return input; }\n"
        "parse.fast = (input) => parse(input);\n"
        "module.exports = parse;\n",
        encoding="utf-8",
    )
    (root / "lib" / "utils.js").write_text(
        "exports.hasChars = (s) => Boolean(s);\n"
        "exports.isChar = (s) => s.length === 1 && exports.hasChars(s);\n"
        "exports.clean = (s) => s.trim();\n",
        encoding="utf-8",
    )
    (root / "lib" / "main.js").write_text(
        "const parse = require('./parse');\n"
        "const { clean } = require('./utils');\n"
        "const utils = require('./utils');\n"
        "const main = (items) => {\n"
        "  const fns = [() => 1];\n"
        "  for (const isMatch of fns) { if (isMatch()) return true; }\n"
        "  return main.make(items);\n"
        "};\n"
        "main.make = (v) => parse.fast(utils.isChar(clean(v))) || parse(v);\n"
        "main.parse = (v) => v;\n"
        "main.isMatch = (v) => main(v)(v);\n"
        "module.exports = main;\n",
        encoding="utf-8",
    )

    index_repository_lexical(root)
    snap = _graph_snapshot(root)
    edges = set(snap["calls"])
    # Cross-file CJS default, static prop, destructured require, and namespace member calls.
    assert (("lib/main.js", "function", "make"), ("lib/parse.js", "function", "parse"), "parse", "imported") in edges
    assert (("lib/main.js", "function", "make"), ("lib/parse.js", "function", "fast"), "parse.fast", "imported") in edges
    assert (("lib/main.js", "function", "make"), ("lib/utils.js", "function", "isChar"), "utils.isChar", "imported") in edges
    assert (("lib/main.js", "function", "make"), ("lib/utils.js", "function", "clean"), "clean", "imported") in edges
    # Self exports call, self static call, and curried call.
    assert (("lib/utils.js", "function", "isChar"), ("lib/utils.js", "function", "hasChars"), "exports.hasChars", "local") in edges
    assert (("lib/main.js", "function", "main"), ("lib/main.js", "function", "make"), "main.make", "local") in edges
    assert (("lib/main.js", "function", "isMatch"), ("lib/main.js", "function", "main"), "main", "local") in edges
    # Must NOT fall back to same-file main.parse or emit shadowed loop variable isMatch.
    assert (("lib/main.js", "function", "make"), ("lib/main.js", "function", "parse"), "parse", "local") not in edges
    assert not any(c[0] == ("lib/main.js", "function", "main") and c[1][2] == "isMatch" for c in edges)


def test_esm_default_object_one_char_key_and_alias_and_v3_graph_retrieval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "repo"
    root.mkdir()
    (root / "utils.js").write_text(
        "function isUndefined(v) {\n  return v === undefined;\n}\n"
        "export default { u: isUndefined };\n",
        encoding="utf-8",
    )
    (root / "utils.d.ts").write_text(
        "/** Returns true when value is undefined. */\n"
        "export declare function isUndefined(v: unknown): boolean;\n",
        encoding="utf-8",
    )
    (root / "entry.js").write_text(
        "import U from './utils';\n"
        "const Utils = U;\n"
        "export function checkVal(x) { return Utils.u(x); }\n",
        encoding="utf-8",
    )

    index_repository_lexical(root)
    snap = _graph_snapshot(root)
    assert (("entry.js", "function", "checkVal"), ("utils.js", "function", "isUndefined"), "Utils.u", "imported") in set(snap["calls"])

    # retrieve_graph in hosted mode (provider=None) surfaces v3 symbol_docs & call_edges.
    with open_lexical_index(root) as idx:
        rep = retrieve_graph(idx, "checkVal", provider=None, direction="dependencies", max_hops=1, seed_limit=1)
        by_path = {h.chunk.path: h for h in rep.hits if h.chunk.kind == "function"}
        assert by_path["entry.js"].call_edges
        assert by_path["entry.js"].call_edges[0]["via_symbol"] == "Utils.u"
        assert by_path["utils.js"].symbol_docs
        assert by_path["utils.js"].symbol_docs[0]["doc_source_path"] == "utils.d.ts"

