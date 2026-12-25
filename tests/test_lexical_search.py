"""Regression tests for lightweight lexical-only FTS5/BM25 indexing and search."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading

from fastapi.testclient import TestClient
import pytest

from importtrail.api import app as api_app
from importtrail.ml.dashboard import MLBusyError, MLLimitError, lexical_dashboard_index, lexical_dashboard_search
from importtrail.ml.models import ModelIdentity
from importtrail.rag.indexing import (
    _lexical_metadata,
    _metadata,
    index_repository,
    index_repository_lexical,
    open_lexical_index,
)
from importtrail.rag.service import index_status, lexical_index_status, search_codebase_lexical
from importtrail.rag.storage import SQLiteIndex, default_index_path


class _WorkingProvider:
    identity = ModelIdentity("fixture-embed", "rev-1")

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


def _make_repo(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir()
    (repo / "src").mkdir()
    (repo / "src" / "alpha.ts").write_text(
        "export function alphaHelper(value: number) { return value + 1; }\n",
        encoding="utf-8",
    )
    (repo / "src" / "beta.ts").write_text(
        "import { alphaHelper } from './alpha';\nexport function runBeta() { return alphaHelper(2); }\n",
        encoding="utf-8",
    )
    return repo


def test_lexical_and_embedding_indexes_use_separate_databases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repo = _make_repo(tmp_path)
    provider = _WorkingProvider()

    lex_path = default_index_path(_lexical_metadata(repo.resolve(), ()))
    emb_path = default_index_path(_metadata(repo.resolve(), (), provider))
    assert lex_path != emb_path
    assert "lexical-indexes" in lex_path.parts
    assert "indexes" in emb_path.parts

    index_repository(repo, provider)
    index_repository_lexical(repo)

    assert lex_path.is_file()
    assert emb_path.is_file()

    emb_status = index_status(repo, provider)
    lex_status = lexical_index_status(repo)
    assert emb_status["indexed"] is True and emb_status["configuration_stale"] is False
    assert lex_status["indexed"] is True and lex_status["configuration_stale"] is False
    assert lex_status["mode"] == "lexical" and lex_status["lexical_ready"] is True

    # Lexical DB stores zero embeddings.
    with open_lexical_index(repo) as idx:
        chunks = idx.list_chunks()
        assert chunks
        assert all(idx.get_embedding(chunk.id) is None for chunk in chunks)


def test_lexical_indexing_and_real_frontend_searches_need_no_ml_or_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(
        api_app,
        "embedding_model",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Must not load embedding model")),
    )
    frontend = Path(__file__).resolve().parents[1] / "frontend"
    report = index_repository_lexical(frontend)
    assert report.added > 0
    assert report.chunks_embedded == 0
    assert report.embeddings_reused == 0

    for term, expected_path in (
        ("serverHealth", "src/api/client.ts"),
        ("ragSearch", "src/api/client.ts"),
        ("analyzeImpact", "src/api/client.ts"),
    ):
        result = search_codebase_lexical(frontend, term, limit=10)
        assert result.mode == "lexical"
        assert result.configuration_stale is False
        assert result.hits, f"Expected hits for {term}"
        paths = [hit.chunk.path for hit in result.hits]
        assert expected_path in paths, f"{expected_path} missing from {paths} for {term}"
        top = result.hits[0]
        assert top.rank == 1
        assert top.lexical_score is not None and top.lexical_score > 0
        assert top.semantic_score is None
        assert top.chunk.start_line >= 1
        assert top.chunk.end_line >= top.chunk.start_line
        assert term.lower() in " ".join(hit.chunk.text.lower() for hit in result.hits)


def test_lexical_incremental_refresh_staleness_and_corrupt_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repo = _make_repo(tmp_path)

    first = index_repository_lexical(repo)
    assert first.added == 2 and first.modified == 0 and first.deleted == 0

    second = index_repository_lexical(repo)
    assert second.added == 0 and second.modified == 0 and second.unchanged == 2

    # Modifying a file marks it stale during search until refreshed.
    (repo / "src" / "alpha.ts").write_text(
        "export function alphaRenamed(value: number) { return value + 10; }\n",
        encoding="utf-8",
    )
    stale_search = search_codebase_lexical(repo, "alphaHelper")
    assert "src/alpha.ts" in stale_search.stale_files
    assert all(hit.chunk.path != "src/alpha.ts" for hit in stale_search.hits)

    # Refresh re-indexes modified file cleanly.
    refreshed = index_repository_lexical(repo)
    assert refreshed.modified == 1 and refreshed.unchanged == 1
    fresh_search = search_codebase_lexical(repo, "alphaRenamed")
    assert "src/alpha.ts" in [hit.chunk.path for hit in fresh_search.hits]

    # Deleting a file removes it from the index.
    (repo / "src" / "beta.ts").unlink()
    after_delete = index_repository_lexical(repo)
    assert after_delete.deleted == 1

    # Failed refresh preserves the previous valid lexical index.
    monkeypatch.setattr(
        "importtrail.rag.indexing.extract_source",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom during refresh")),
    )
    (repo / "src" / "alpha.ts").write_text("export function broken() { return 0; }\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="boom during refresh"):
        index_repository_lexical(repo)
    after_fail = lexical_index_status(repo)
    assert after_fail["indexed"] is True and after_fail["state"] == "ready"
    assert after_fail["file_count"] == 1

    # Empty and corrupt lexical databases report indexed=False.
    empty_db = tmp_path / "empty-lex.sqlite3"
    with SQLiteIndex(_lexical_metadata(repo.resolve(), ()), empty_db):
        pass
    empty_status = lexical_index_status(repo, database_path=empty_db)
    assert empty_status["indexed"] is False and empty_status["state"] == "empty"

    corrupt_db = tmp_path / "corrupt-lex.sqlite3"
    corrupt_db.write_bytes(b"corrupt")
    corrupt_status = lexical_index_status(repo, database_path=corrupt_db)
    assert corrupt_status["indexed"] is False and corrupt_status["state"] == "failed"


def test_lexical_api_hosted_mode_security_limits_and_busy_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("IMPORTTRAIL_HOSTED", "1")
    repo = _make_repo(tmp_path)
    client = TestClient(api_app.app)

    # Real local filesystem paths stay blocked with 403 in hosted mode.
    assert client.post("/api/lexical/status", json={"path": str(repo)}).status_code == 403
    assert client.post("/api/lexical/index", json={"path": str(repo)}).status_code == 403
    assert client.post("/api/lexical/search", json={"path": str(repo), "query": "alpha"}).status_code == 403

    # Simulate a session-owned GitHub snapshot root.
    monkeypatch.setattr(api_app, "_validate_root", lambda _p, _r: repo.resolve())
    st = client.post("/api/lexical/status", json={"path": str(repo)})
    assert st.status_code == 200
    assert st.json()["indexed"] is False and st.json()["state"] == "missing"
    assert st.json()["lexical_ready"] is True

    # Search before indexing returns 409.
    assert client.post("/api/lexical/search", json={"path": str(repo), "query": "alphaHelper"}).status_code == 409

    # Index and search succeed without ML models or API keys.
    idx = client.post("/api/lexical/index", json={"path": str(repo)})
    assert idx.status_code == 200
    body = idx.json()
    assert body["indexed"] is True and body["state"] == "ready"
    assert body["chunks_embedded"] == 0

    sr = client.post("/api/lexical/search", json={"path": str(repo), "query": "alphaHelper", "limit": 5})
    assert sr.status_code == 200
    hits = sr.json()["hits"]
    assert hits and "src/alpha.ts" in [h["chunk"]["path"] for h in hits]
    scores = [h["lexical_score"] for h in hits]
    assert all(score > 0 for score in scores)
    assert scores == sorted(scores, reverse=True)

    # Embedding/ML status remains accurately unready.
    monkeypatch.setattr("importtrail.rag.service.ml_extra_installed", lambda: False)
    ml_st = client.post("/api/ml/status", json={"path": str(repo)})
    assert ml_st.status_code == 200 and ml_st.json()["model_ready"] is False

    # Budget limit raises MLLimitError -> HTTP 413.
    monkeypatch.setattr("importtrail.ml.dashboard._budget",
                        lambda _r: (_ for _ in ()).throw(MLLimitError("too many files")))
    assert client.post("/api/lexical/index", json={"path": str(repo)}).status_code == 413

    # Busy lock raises MLBusyError -> HTTP 409.
    monkeypatch.setattr(api_app, "lexical_dashboard_index",
                        lambda _r: (_ for _ in ()).throw(MLBusyError("already running")))
    assert client.post("/api/lexical/index", json={"path": str(repo)}).status_code == 409


def test_lexical_concurrent_threads_and_processes_preserve_wal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repo = _make_repo(tmp_path)
    db_path = tmp_path / "lex-concurrent" / "index.sqlite3"

    barrier = threading.Barrier(4)

    def _worker(_i: int) -> None:
        barrier.wait(timeout=10)
        index_repository_lexical(repo, database_path=db_path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for fut in [pool.submit(_worker, i) for i in range(4)]:
            fut.result(timeout=15)

    conn = sqlite3.connect(db_path)
    try:
        mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
    finally:
        conn.close()
    assert mode == "wal"

    # Separate processes racing against the same lexical DB.
    script = (
        "from pathlib import Path\n"
        "from importtrail.rag.indexing import index_repository_lexical\n"
        f"index_repository_lexical(Path({str(repo)!r}), database_path=Path({str(db_path)!r}))\n"
    )
    p1 = subprocess.Popen([sys.executable, "-c", script])
    p2 = subprocess.Popen([sys.executable, "-c", script])
    assert p1.wait(timeout=20) == 0
    assert p2.wait(timeout=20) == 0
    status = lexical_index_status(repo, database_path=db_path)
    assert status["indexed"] is True and status["state"] == "ready"
    res = search_codebase_lexical(repo, "alphaHelper", database_path=db_path)
    assert res.hits


def test_expired_and_orphaned_snapshot_indexes_cleaned_without_touching_active_or_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import time
    from importtrail.github.snapshots import SnapshotStore

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    gh_base = tmp_path / "cache" / "ImportTrail" / "github"
    store = SnapshotStore(base=gh_base)

    def _make_snapshot(name: str, created_at: float) -> Path:
        folder = gh_base / name
        source = folder / "source"
        source.mkdir(parents=True)
        (source / "index.ts").write_text(
            f"export function fn_{name}() {{ return '{name}'; }}\n", encoding="utf-8"
        )
        manifest = {
            "token": "gh:" + "a" * 47 + ("1" if name == "expired" else "2" if name == "active" else "3"),
            "session": "s" * 64,
            "owner": "example",
            "repo": name,
            "commit": "b" * 40,
            "requested_ref": "main",
            "created_at": created_at,
            "file_count": 1,
        }
        (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return source

    now = time.time()
    old = now - (8 * 24 * 3600)
    expired_src = _make_snapshot("expired", old)
    active_src = _make_snapshot("active", old)
    orphan_src = _make_snapshot("orphan", old)
    local_repo = _make_repo(tmp_path)

    provider = _WorkingProvider()
    expired_lex = default_index_path(_lexical_metadata(expired_src.resolve(), ()))
    expired_emb = default_index_path(_metadata(expired_src.resolve(), (), provider))
    active_lex = default_index_path(_lexical_metadata(active_src.resolve(), ()))
    orphan_lex = default_index_path(_lexical_metadata(orphan_src.resolve(), ()))
    local_lex = default_index_path(_lexical_metadata(local_repo.resolve(), ()))
    local_emb = default_index_path(_metadata(local_repo.resolve(), (), provider))

    index_repository_lexical(expired_src)
    index_repository(expired_src, provider)
    index_repository_lexical(active_src)
    index_repository_lexical(orphan_src)
    index_repository_lexical(local_repo)
    index_repository(local_repo, provider)

    # Simulate an already-removed snapshot folder that left an orphaned lexical index.
    import shutil
    shutil.rmtree(orphan_src.parent)
    assert orphan_lex.exists()
    assert expired_lex.exists() and expired_emb.exists()
    assert active_lex.exists() and local_lex.exists() and local_emb.exists()

    with store.hold(active_src):
        store.cleanup()
        # Active snapshot and its index must survive cleanup even if past TTL.
        assert active_src.exists()
        assert active_lex.exists()

    # Expired snapshot + both of its indexes, plus the pre-existing orphan, are deleted.
    assert not expired_src.parent.exists()
    assert not expired_lex.exists() and not expired_lex.parent.exists()
    assert not expired_emb.exists() and not expired_emb.parent.exists()
    assert not orphan_lex.exists() and not orphan_lex.parent.exists()

    # Local repository indexes are never touched.
    assert local_lex.exists()
    assert local_emb.exists()
    assert lexical_index_status(local_repo)["indexed"] is True


def test_lexical_empty_repo_no_match_and_session_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    # Empty repository: zero supported source files -> indexed=False, state='empty'.
    empty_repo = tmp_path / "empty_repo"
    empty_repo.mkdir()
    (empty_repo / "README.md").write_text("docs only\n", encoding="utf-8")
    empty_report = index_repository_lexical(empty_repo)
    assert empty_report.added == 0
    empty_status = lexical_index_status(empty_repo)
    assert empty_status["indexed"] is False and empty_status["state"] == "empty"

    # No-match query on a real indexed repository returns empty hits cleanly.
    repo = _make_repo(tmp_path)
    index_repository_lexical(repo)
    no_match = search_codebase_lexical(repo, "definitelyNonExistentIdentifierXYZ")
    assert no_match.mode == "lexical"
    assert no_match.hits == ()
    assert no_match.stale_files == ()
    assert no_match.configuration_stale is False

    # Two independent sessions importing the same repo get isolated snapshot & index paths.
    import json
    import time
    from importtrail.github.snapshots import SnapshotStore

    gh_base = tmp_path / "cache" / "ImportTrail" / "github"
    store = SnapshotStore(base=gh_base)
    s1 = "1" * 64
    s2 = "2" * 64
    t1 = "gh:" + "a" * 48
    t2 = "gh:" + "b" * 48
    for name, sess, tok in (("sess1", s1, t1), ("sess2", s2, t2)):
        src = gh_base / name / "source"
        src.mkdir(parents=True)
        (src / "mod.ts").write_text("export function shared() { return 1; }\n", encoding="utf-8")
        (gh_base / name / "manifest.json").write_text(json.dumps({
            "token": tok, "session": sess, "owner": "example", "repo": "shared",
            "commit": "c" * 40, "requested_ref": "main",
            "created_at": time.time(), "file_count": 1,
        }), encoding="utf-8")
        index_repository_lexical(src)

    snap1 = store.find(t1, s1)
    snap2 = store.find(t2, s2)
    assert snap1.root != snap2.root
    assert default_index_path(_lexical_metadata(snap1.root.resolve(), ())) != default_index_path(
        _lexical_metadata(snap2.root.resolve(), ())
    )
    with pytest.raises(Exception):
        store.find(t1, s2)
    with pytest.raises(Exception):
        store.find(t2, s1)


def test_exact_symbol_definition_ranks_first_ahead_of_callers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repo = tmp_path / "sym_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "helper.ts").write_text(
        "export function selectCompactWindow(code: string) {\n"
        "  return code.slice(0, 120);\n"
        "}\n\n"
        "export function CodeSnippet(code: string) {\n"
        "  const a = selectCompactWindow(code);\n"
        "  const b = selectCompactWindow(a);\n"
        "  const c = selectCompactWindow(b);\n"
        "  return { selectCompactWindow: c };\n"
        "}\n",
        encoding="utf-8",
    )
    index_repository_lexical(repo)
    result = lexical_dashboard_search(repo, "selectCompactWindow", limit=5)
    assert result["hits"]
    top = result["hits"][0]
    assert top["chunk"]["name"] == "selectCompactWindow"
    assert "Exact symbol definition" in top.get("match_reasons", [])
    assert top.get("confidence") == "strong"


def test_exact_definition_prefers_production_and_matches_exported_constants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repo = tmp_path / "prod_vs_test"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "src" / "store.ts").write_text(
        "type State = { count: number };\n"
        "export const createStore = (initial: State) => {\n"
        "  return { get: () => initial };\n"
        "};\n",
        encoding="utf-8",
    )
    (repo / "tests" / "store.test.ts").write_text(
        "function createStore() {\n"
        "  return { get: () => ({ count: 0 }) };\n"
        "}\n"
        "export const runStoreTest = () => createStore();\n",
        encoding="utf-8",
    )
    (repo / "src" / "alphabet.js").write_text(
        "// Safe characters\n"
        "export let urlAlphabet = 'abc123';\n",
        encoding="utf-8",
    )
    (repo / "src" / "index.js").write_text(
        "import { urlAlphabet } from './alphabet.js';\n"
        "export { urlAlphabet };\n"
        "export const sample = () => urlAlphabet[0];\n",
        encoding="utf-8",
    )
    index_repository_lexical(repo)

    store_res = lexical_dashboard_search(repo, "createStore", limit=5)
    assert store_res["hits"]
    assert store_res["hits"][0]["chunk"]["path"] == "src/store.ts"
    assert "Exact symbol definition" in store_res["hits"][0].get("match_reasons", [])

    # Explicit test intent still surfaces test definitions.
    store_test_res = lexical_dashboard_search(repo, "createStore test", limit=5)
    assert any(hit["chunk"]["path"] == "tests/store.test.ts" for hit in store_test_res["hits"])

    alpha_res = lexical_dashboard_search(repo, "urlAlphabet", limit=5)
    assert alpha_res["hits"]
    alpha_top = alpha_res["hits"][0]
    assert alpha_top["chunk"]["path"] == "src/alphabet.js"
    assert "Exact symbol definition" in alpha_top.get("match_reasons", [])
    assert alpha_top["matched_lines"][0] == 2
