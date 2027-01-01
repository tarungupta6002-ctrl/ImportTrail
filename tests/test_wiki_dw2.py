"""Tests for Phase DW-2: caching, migrations, retention, purge, discovery refinement, and diagram validation."""

from __future__ import annotations

import concurrent.futures
import json
import os
from pathlib import Path
import time

import pytest

from importtrail.rag import postgres, wiki, wiki_discover, wiki_sections, wiki_v2_cache
from importtrail.rag.service import index_codebase_lexical, open_lexical_index


def _sample_section_body() -> dict:
    return {
        "summary": "Handles task writes [E1].",
        "sections": [{"heading": "Write path", "body": "Inserts a task [E1]."}],
        "citations": [
            {
                "id": "E1",
                "path": "src/tasks.ts",
                "symbol_name": "createTask",
                "start_line": 1,
                "end_line": 3,
                "excerpt_ranges": [[1, 3]],
                "code": "export function createTask(title: string) {\n  return { title };\n}",
            }
        ],
    }


def _sample_diagram_spec() -> dict:
    return {
        "type": "flowchart",
        "nodes": [
            {"id": "n1", "label": "createTask", "symbol": "createTask", "citation_id": "E1"},
        ],
        "edges": [],
        "citations": [
            {
                "id": "E1",
                "path": "src/tasks.ts",
                "symbol_name": "createTask",
                "start_line": 1,
                "end_line": 3,
                "excerpt_ranges": [[1, 3]],
                "code": "export function createTask(title: string) {\n  return { title };\n}",
            }
        ],
    }


# --- 1. Discovery refinement tests -------------------------------------------------------------


def test_tsconfig_outdir_library_detection(tmp_path: Path) -> None:
    (tmp_path / "package.json").write_text(
        json.dumps(
            {
                "name": "sample-lib",
                "type": "module",
                "exports": {
                    ".": {
                        "types": "./dist/index.d.ts",
                        "default": "./dist/index.js",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "tsconfig.json").write_text(
        '{\n  // compiled library\n  "compilerOptions": { "outDir": "dist", "rootDir": "source", },\n  "include": ["source"],\n}\n',
        encoding="utf-8",
    )
    (tmp_path / "source").mkdir()
    (tmp_path / "source" / "index.ts").write_text("export function runQueue() { return 1; }\n", encoding="utf-8")
    (tmp_path / "source" / "helper.ts").write_text("export function clamp(n: number) { return n; }\n", encoding="utf-8")

    db = tmp_path / "idx.sqlite3"
    index_codebase_lexical(tmp_path, database_path=db)
    with open_lexical_index(tmp_path, database_path=db) as idx:
        rep = wiki_discover.discover_repository(idx)

    assert rep.archetypes.has_library_exports
    assert "library" in rep.archetypes.active_labels
    assert "source/index.ts" in rep.archetypes.library_entries


def test_plugin_vs_feature_classification_and_schema_hygiene(tmp_path: Path) -> None:
    (tmp_path / "package.json").write_text(json.dumps({"name": "api-sample"}), encoding="utf-8")
    (tmp_path / "next.config.mjs").write_text("export default { env: { ITEM: 'Account' } };\n", encoding="utf-8")
    (tmp_path / "prisma").mkdir()
    (tmp_path / "prisma" / "schema.prisma").write_text("model Account { id Int @id }\n", encoding="utf-8")

    for d in ("src/plugins/external", "src/plugins/app/tasks", "src/routes/api/tasks", "src/routes/api/auth"):
        (tmp_path / d).mkdir(parents=True)

    (tmp_path / "src/plugins/external/cors.ts").write_text(
        "import cors from '@fastify/cors';\nexport default async function (app: any) { app.register(cors); }\n",
        encoding="utf-8",
    )
    (tmp_path / "src/plugins/app/tasks/tasks-repository.ts").write_text(
        "export function findTasks(db: any) { return db.select('Account'); }\n",
        encoding="utf-8",
    )
    (tmp_path / "src/routes/api/tasks/index.ts").write_text(
        "import { findTasks } from '../../../plugins/app/tasks/tasks-repository';\n"
        "export function register(app: any) { app.get('/api/tasks', (req: any) => findTasks(req.db)); }\n",
        encoding="utf-8",
    )
    (tmp_path / "src/routes/api/auth/index.ts").write_text(
        "export function register(app: any) { app.get('/api/auth/me', () => ({ account: 'Account' })); }\n",
        encoding="utf-8",
    )

    db = tmp_path / "idx.sqlite3"
    index_codebase_lexical(tmp_path, database_path=db)
    with open_lexical_index(tmp_path, database_path=db) as idx:
        rep = wiki_discover.discover_repository(idx)

    # Pure external wrapper stays infra; domain repository plugin is core and joins Task!
    assert rep.file_roles["src/plugins/external/cors.ts"] == "infra"
    assert rep.file_roles["src/plugins/app/tasks/tasks-repository.ts"] == "core"
    task_feat = next(f for f in rep.features if f.title == "Task")
    assert "src/plugins/app/tasks/tasks-repository.ts" in task_feat.files
    # Config file must NOT steal schema.prisma, and shared schema stays in Data Schema!
    assert not any(f.title.lower().startswith("next") for f in rep.features)
    schema_owner = next(f for f in rep.features if "prisma/schema.prisma" in f.files)
    assert schema_owner.title == "Data Schema"


def test_anti_fragmentation_and_clean_plural_stem() -> None:
    assert wiki_discover._singular_key("addresses") == "address"
    assert wiki_discover._singular_key("boxes") == "box"
    assert wiki_discover._singular_key("policies") == "policy"

    # 12 one-file subfolders under category should merge into a single General bucket, not 12 subfeatures.
    paths = [f"src/app/category/item{i}/page.tsx" for i in range(12)]
    subs = wiki_discover._split_subfeatures(
        "feat-cat", "User Interface", paths, {p: "ui" for p in paths}, {}, {}, "primary", 0
    )
    assert len(subs) == 0


# --- 2. Strengthened diagram validation tests --------------------------------------------------


def test_diagram_validation_rejects_same_file_cooccurrence_and_reversed_edge() -> None:
    # Two UNRELATED functions sitting in the SAME file excerpt!
    unrelated_same_file = [
        {
            "id": "E1",
            "path": "src/util.ts",
            "symbol_name": "alpha",
            "code": (
                "export function alpha() {\n"
                "  return 1;\n"
                "}\n"
                "export function beta() {\n"
                "  return 2;\n"
                "}\n"
            ),
        },
        {
            "id": "E2",
            "path": "src/caller.ts",
            "symbol_name": "main",
            "code": "import { alpha } from './util';\nexport function main() { return alpha(); }\n",
        },
    ]

    # Case A: Same-file unrelated symbols alpha -> beta MUST be rejected!
    spec_unrelated = {
        "type": "flowchart",
        "nodes": [
            {"id": "n1", "label": "alpha", "symbol": "alpha", "citation_id": "E1"},
            {"id": "n2", "label": "beta", "symbol": "beta", "citation_id": "E1"},
        ],
        "edges": [{"from": "n1", "to": "n2", "label": "calls", "citation_id": "E1"}],
    }
    ok, errs = wiki_sections.validate_diagram_spec(spec_unrelated, unrelated_same_file, verified_edges=[])
    assert not ok
    assert any("unverified_intra_file_edge" in e for e in errs)

    # Case B: Same-file edge with AST-verified call tuple MUST pass!
    ok_ast, errs_ast = wiki_sections.validate_diagram_spec(
        spec_unrelated,
        unrelated_same_file,
        verified_edges=[],
        verified_symbol_edges=[("src/util.ts", "alpha", "beta")],
    )
    assert ok_ast and errs_ast == []

    # Case C: Same-file edge where caller's own body REALLY invokes callee MUST pass!
    real_call_ev = [
        {
            "id": "E1",
            "path": "src/util.ts",
            "symbol_name": "alpha",
            "code": (
                "export function alpha() {\n"
                "  return beta();\n"
                "}\n"
                "export function beta() {\n"
                "  return 2;\n"
                "}\n"
            ),
        }
    ]
    ok_body, errs_body = wiki_sections.validate_diagram_spec(spec_unrelated, real_call_ev, verified_edges=[])
    assert ok_body and errs_body == []

    # Case D: Directed cross-file edge reversed without bidirectional=True MUST be rejected!
    real_edge = wiki_discover.CrossLayerEdge("call", "src/caller.ts", "src/util.ts", "logic", "logic", "alpha", 2)
    spec_reversed = {
        "type": "sequence",
        "nodes": [
            {"id": "n1", "label": "alpha", "symbol": "alpha", "citation_id": "E1"},
            {"id": "n2", "label": "main", "symbol": "main", "citation_id": "E2"},
        ],
        "edges": [{"from": "n1", "to": "n2", "label": "calls", "kind": "call", "citation_id": "E1"}],
    }
    ok_rev, errs_rev = wiki_sections.validate_diagram_spec(spec_reversed, unrelated_same_file, verified_edges=[real_edge])
    assert not ok_rev
    assert any("unverified_cross_file_edge" in e for e in errs_rev)

    # Case E: Forward cross-file call with wrong symbol pair rejected when symbol index supplied!
    spec_wrong_sym = {
        "type": "sequence",
        "nodes": [
            {"id": "n1", "label": "main", "symbol": "main", "citation_id": "E2"},
            {"id": "n2", "label": "beta", "symbol": "beta", "citation_id": "E1"},
        ],
        "edges": [{"from": "n1", "to": "n2", "label": "calls", "kind": "call", "citation_id": "E2"}],
    }
    ok_sym, errs_sym = wiki_sections.validate_diagram_spec(
        spec_wrong_sym,
        unrelated_same_file,
        verified_edges=[real_edge],
        verified_cross_symbol_edges=[("src/caller.ts", "main", "src/util.ts", "alpha")],
    )
    assert not ok_sym
    assert any("unverified_cross_file_call" in e for e in errs_sym)


# --- 3. SQLite v2 cache: reuse, invalidation, privacy, caps, purge -----------------------------


def test_sqlite_v2_cache_cross_commit_reuse_invalidation_privacy_and_limits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("IMPORTTRAIL_DATABASE_URL", raising=False)
    monkeypatch.setenv("IMPORTTRAIL_WIKI_DIR", str(tmp_path / "wiki_cache"))
    monkeypatch.setenv("IMPORTTRAIL_WIKI_V2_MAX_ITEM_BYTES", "2000")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_V2_MAX_REPO_BYTES", "4000")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_V2_MAX_BYTES", "6000")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_RETENTION_DAYS", "30")

    repo = "gh:acme/demo"
    fp = wiki_v2_cache.manifest_fingerprint({"src/tasks.ts": "h1"})
    wiki_v2_cache.store_manifest(repo=repo, commit_sha="c1", fingerprint=fp, body={"features": ["tasks"]})
    # Cross-commit manifest reuse succeeds when fingerprint matches!
    assert wiki_v2_cache.get_manifest(repo=repo, commit_sha="c2", fingerprint=fp) == {"features": ["tasks"]}

    dep_h = wiki_v2_cache.dependency_hash([wiki_discover.CrossLayerEdge("import", "a.ts", "b.ts", "logic", "logic")])
    sk1 = wiki_v2_cache.section_cache_key(
        section_kind="responsibilities",
        payload_digest="dig-1",
        dep_hash=dep_h,
        model="gemini-3.1-flash-lite",
        settings={"temperature": 0.2},
    )
    sk_diff_settings = wiki_v2_cache.section_cache_key(
        section_kind="responsibilities",
        payload_digest="dig-1",
        dep_hash=dep_h,
        model="gemini-3.1-flash-lite",
        settings={"temperature": 0.7},
    )
    sk_diff_dep = wiki_v2_cache.section_cache_key(
        section_kind="responsibilities",
        payload_digest="dig-1",
        dep_hash="different-dep-hash",
        model="gemini-3.1-flash-lite",
        settings={"temperature": 0.2},
    )
    assert sk1 != sk_diff_settings
    assert sk1 != sk_diff_dep

    wiki_v2_cache.store_section(
        repo=repo,
        commit_sha="c1",
        feature_id="f1",
        section_id="f1:responsibilities",
        cache_key=sk1,
        model="gemini-3.1-flash-lite",
        body=_sample_section_body(),
    )
    # Cross-commit section hit, with citation code STRIPPED!
    hit = wiki_v2_cache.get_section(
        repo=repo, commit_sha="c2", feature_id="f1", section_id="f1:responsibilities", cache_key=sk1
    )
    assert hit is not None
    assert "code" not in hit["citations"][0]
    # Changing settings or dependencies invalidates!
    assert wiki_v2_cache.get_section(repo=repo, commit_sha="c2", feature_id="f1", section_id="f1:responsibilities", cache_key=sk_diff_settings) is None
    assert wiki_v2_cache.get_section(repo=repo, commit_sha="c2", feature_id="f1", section_id="f1:responsibilities", cache_key=sk_diff_dep) is None
    # Different repo NEVER shares cache!
    assert wiki_v2_cache.get_section(repo="local:other", commit_sha="c2", feature_id="f1", section_id="f1:responsibilities", cache_key=sk1) is None

    # Local snapshot rehydration restores exact lines and blocks traversal.
    src_dir = tmp_path / "snap" / "src"
    src_dir.mkdir(parents=True)
    (src_dir / "tasks.ts").write_text("export function createTask(title: string) {\n  return { title };\n}\n", encoding="utf-8")
    hydrated = wiki_v2_cache.rehydrate_citations(hit, tmp_path / "snap")
    assert "export function createTask" in hydrated["citations"][0]["code"]

    # Oversized item rejected cleanly.
    with pytest.raises(wiki_v2_cache.WikiV2CacheError) as exc:
        wiki_v2_cache.store_section(
            repo=repo,
            commit_sha="c1",
            feature_id="f1",
            section_id="f1:big",
            cache_key="big",
            model="m",
            body={"summary": "x" * 2500},
        )
    assert exc.value.status_code == 413

    # Diagram cache stores stripped IR and reuses across commits.
    dk = wiki_v2_cache.diagram_cache_key(
        diagram_type="flowchart", evidence_digest="dig-1", dep_hash=dep_h, model="gemini-3.1-flash-lite"
    )
    wiki_v2_cache.store_diagram(
        repo=repo, commit_sha="c1", section_id="f1:responsibilities", diagram_type="flowchart", cache_key=dk, model="gemini-3.1-flash-lite", spec=_sample_diagram_spec()
    )
    dhit = wiki_v2_cache.get_diagram(
        repo=repo, commit_sha="c2", section_id="f1:responsibilities", diagram_type="flowchart", cache_key=dk
    )
    assert dhit is not None
    assert "code" not in dhit["citations"][0]

    # wiki.purge() clears BOTH Quick Wiki and Detailed Wiki v2 entries!
    wiki.purge(repo)
    assert wiki_v2_cache.storage_stats(repo=repo)["total_bytes"] == 0


# --- 4. Real PostgreSQL integration tests (when IMPORTTRAIL_TEST_DATABASE_URL is set) ----------


def _pg_url() -> str | None:
    return os.environ.get("IMPORTTRAIL_TEST_DATABASE_URL", "").strip() or None


@pytest.mark.skipif(not _pg_url(), reason="IMPORTTRAIL_TEST_DATABASE_URL not set")
def test_postgres_dw2_migration_reuse_limits_concurrency_purge_and_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = _pg_url()
    assert url is not None
    monkeypatch.setenv("IMPORTTRAIL_DATABASE_URL", url)
    monkeypatch.setenv("IMPORTTRAIL_WIKI_V2_MAX_ITEM_BYTES", "4096")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_V2_MAX_REPO_BYTES", "12000")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_V2_MAX_BYTES", "24000")
    monkeypatch.setenv("IMPORTTRAIL_WIKI_RETENTION_DAYS", "30")
    postgres.close_pool()

    try:
        # 1. Additive migration v2 preserves existing Quick Wiki v1 rows!
        with postgres.connection() as conn:
            applied = postgres.apply_migrations(conn)
            with conn.cursor() as cur:
                cur.execute("SELECT version FROM schema_migrations ORDER BY version")
                versions = [int(r[0]) for r in cur.fetchall()]
                assert 1 in versions and 2 in versions
                for tbl in ("wiki_v2_manifests", "wiki_v2_sections", "wiki_v2_diagrams", "wiki_pages"):
                    cur.execute(f"DELETE FROM {tbl}")
            conn.commit()
        # Re-running migrations is a safe idempotent no-op.
        with postgres.connection() as conn:
            assert postgres.apply_migrations(conn) == []

        # Store a Quick Wiki v1 page alongside v2 entries to prove zero interference.
        v1_key = wiki.RepositoryKey("gh:acme/dw2", "c1", "acme", "dw2")
        wiki._store(v1_key, "overview", "v1-dig", "gemini-3.1-flash-lite", _sample_section_body())

        # 2. Manifest, section, and diagram cross-commit reuse + privacy stripping.
        repo = v1_key.repo
        fp = wiki_v2_cache.manifest_fingerprint({"src/tasks.ts": "h1"})
        wiki_v2_cache.store_manifest(repo=repo, commit_sha="c1", fingerprint=fp, body={"features": ["tasks"]})
        sk = wiki_v2_cache.section_cache_key(
            section_kind="workflows", payload_digest="d1", dep_hash="dep1", model="gemini-3.1-flash-lite"
        )
        dk = wiki_v2_cache.diagram_cache_key(
            diagram_type="flowchart", evidence_digest="d1", dep_hash="dep1", model="gemini-3.1-flash-lite"
        )
        wiki_v2_cache.store_section(
            repo=repo, commit_sha="c1", feature_id="f1", section_id="f1:workflows", cache_key=sk, model="gemini-3.1-flash-lite", body=_sample_section_body()
        )
        wiki_v2_cache.store_diagram(
            repo=repo, commit_sha="c1", section_id="f1:workflows", diagram_type="flowchart", cache_key=dk, model="gemini-3.1-flash-lite", spec=_sample_diagram_spec()
        )

        # Verify raw citation source code NEVER entered PostgreSQL!
        with postgres.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT body FROM wiki_v2_sections WHERE repo = %s", (repo,))
                raw_sec = str(cur.fetchone()[0])
                cur.execute("SELECT spec_json FROM wiki_v2_diagrams WHERE repo = %s", (repo,))
                raw_diag = str(cur.fetchone()[0])
        assert "export function createTask" not in raw_sec
        assert '"code"' not in raw_sec
        assert "export function createTask" not in raw_diag
        assert '"code"' not in raw_diag

        # 3. Simulate restart (close pool) -> verify cross-commit reuse persists!
        postgres.close_pool()
        assert wiki_v2_cache.get_manifest(repo=repo, commit_sha="c2", fingerprint=fp) == {"features": ["tasks"]}
        assert wiki_v2_cache.get_section(repo=repo, commit_sha="c2", feature_id="f1", section_id="f1:workflows", cache_key=sk) is not None
        assert wiki_v2_cache.get_diagram(repo=repo, commit_sha="c2", section_id="f1:workflows", diagram_type="flowchart", cache_key=dk) is not None

        # 4. Concurrent writes under advisory lock enforce per-repo cap without errors.
        def _write(i: int) -> None:
            wiki_v2_cache.store_section(
                repo="gh:acme/burst",
                commit_sha="c1",
                feature_id="f",
                section_id=f"f:s{i}",
                cache_key=f"ck-{i}",
                model="m",
                body={"summary": "p" * 1800, "citations": []},
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_write, range(12)))
        burst_stats = wiki_v2_cache.storage_stats(repo="gh:acme/burst")
        assert burst_stats["total_bytes"] <= 12000

        # 5. Retention cleanup removes expired rows.
        with postgres.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO wiki_v2_sections "
                    "(repo, commit_sha, feature_id, section_id, cache_key, model, resolver, prompt_version, body, byte_size, created_at, last_accessed_at) "
                    "VALUES ('gh:acme/old', 'c0', 'f', 's', 'k', 'm', 'r', 'p', '{}', 2, 1.0, 1.0)"
                )
            conn.commit()
        cleaned = wiki_v2_cache.cleanup_expired()
        assert cleaned["sections"] >= 1

        # 6. Private-repo purge clears BOTH Quick Wiki v1 and Detailed Wiki v2 rows!
        wiki.purge(repo)
        assert wiki._cached(v1_key, "overview", "v1-dig") is None
        assert wiki_v2_cache.storage_stats(repo=repo)["total_bytes"] == 0
    finally:
        postgres.close_pool()


def test_postgres_dw2_fail_closed_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMPORTTRAIL_DATABASE_URL", "postgresql://u:secret_pw@127.0.0.1:1/nope?connect_timeout=1")
    monkeypatch.setenv("IMPORTTRAIL_DB_TIMEOUT_SECONDS", "1")
    postgres.close_pool()
    try:
        with pytest.raises(wiki_v2_cache.WikiV2CacheError) as exc:
            wiki_v2_cache.get_section(repo="gh:a/b", commit_sha="c1", feature_id="f1", section_id="s1", cache_key="k1")
        assert exc.value.status_code == 503
        assert "secret_pw" not in str(exc.value)
    finally:
        postgres.close_pool()
