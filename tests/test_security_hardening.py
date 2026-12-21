"""Regression tests for Phase 8 Milestone 4 Batch 1 security and concurrency."""

from pathlib import Path
import threading
import time

from fastapi.testclient import TestClient
import pytest

from importtrail.api import app as api_module
from importtrail.api.security import SlidingWindowRateLimiter, parse_cors_origins
from importtrail.github.snapshots import SnapshotStore
from importtrail.ml.models import Chunk
from importtrail.rag import FileMetadata, IndexMetadata, SQLiteIndex


@pytest.fixture(autouse=True)
def _reset_rate_limiter() -> None:
    api_module._rate_limiter.reset()


def _repo(root: Path) -> None:
    (root / "src").mkdir(exist_ok=True)
    (root / "src" / "a.ts").write_text("import './b';\nexport const a = 1;\n", encoding="utf-8")
    (root / "src" / "b.ts").write_text("export const b = 2;\n", encoding="utf-8")


def test_health_endpoint_and_security_headers() -> None:
    with TestClient(api_module.app) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert isinstance(body["version"], str) and body["version"]
    assert body["hosted"] is False
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert "camera=()" in response.headers["permissions-policy"]
    assert "default-src 'none'" in response.headers["content-security-policy"]


def test_cors_origin_parsing_rejects_wildcards_and_paths() -> None:
    assert parse_cors_origins("") == []
    assert parse_cors_origins("*, https://app.example.com/, http://localhost:5173/bad, ftp://x.test") == [
        "https://app.example.com"
    ]
    assert parse_cors_origins("http://localhost:5173, https://staging.example.com") == [
        "http://localhost:5173",
        "https://staging.example.com",
    ]


def test_request_size_limit_and_invalid_content_length(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMPORTTRAIL_MAX_REQUEST_BYTES", "128")
    with TestClient(api_module.app) as client:
        oversized = client.post(
            "/api/analyze",
            content='{"path": "' + "a" * 300 + '"}',
            headers={"Content-Type": "application/json"},
        )
        assert oversized.status_code == 413
        bad_len = client.get("/api/health", headers={"Content-Length": "abc"})
        assert bad_len.status_code == 400
        neg_len = client.get("/api/health", headers={"Content-Length": "-5"})
        assert neg_len.status_code == 400


def test_rate_limiter_enforces_limit_and_exempts_health(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMPORTTRAIL_RATE_LIMIT_RPM", "2")
    with TestClient(api_module.app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/health").status_code == 200
        assert client.post("/api/analyze", json={"path": ""}).status_code == 422
        assert client.post("/api/analyze", json={"path": ""}).status_code == 422
        limited = client.post("/api/analyze", json={"path": ""})
        assert limited.status_code == 429
        assert int(limited.headers["retry-after"]) >= 1

    monkeypatch.setenv("IMPORTTRAIL_RATE_LIMIT_ENABLED", "0")
    with TestClient(api_module.app) as client:
        assert client.post("/api/analyze", json={"path": ""}).status_code == 422


def test_sliding_window_limiter_bounds_tracked_keys() -> None:
    limiter = SlidingWindowRateLimiter(max_keys=3)
    for index in range(10):
        allowed, _ = limiter.allow(f"client-{index}", limit=5)
        assert allowed is True
    assert len(limiter._buckets) <= 3


def test_exclude_pattern_validation(tmp_path: Path) -> None:
    _repo(tmp_path)
    with TestClient(api_module.app) as client:
        assert client.post("/api/analyze", json={"path": str(tmp_path), "exclude": [""]}).status_code == 422
        assert client.post("/api/analyze", json={"path": str(tmp_path), "exclude": ["a\x00b"]}).status_code == 422
        assert client.post("/api/analyze", json={"path": str(tmp_path), "exclude": ["a\nb"]}).status_code == 422
        assert client.post("/api/analyze", json={"path": str(tmp_path), "exclude": ["x" * 201]}).status_code == 422
        assert client.post("/api/analyze", json={"path": str(tmp_path), "exclude": ["a"] * 65}).status_code == 422
        assert client.post(
            "/api/impact",
            json={"path": str(tmp_path), "file": "src/a.ts", "exclude": ["a\rb"]},
        ).status_code == 422
        ok = client.post("/api/analyze", json={"path": str(tmp_path), "exclude": ["src/b.ts"]})
        assert ok.status_code == 200
        assert [item["path"] for item in ok.json()["files"]] == ["src/a.ts"]


def test_analysis_and_rag_index_resource_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _repo(tmp_path)
    monkeypatch.setenv("IMPORTTRAIL_MAX_FILES", "1")
    with TestClient(api_module.app) as client:
        resp = client.post("/api/analyze", json={"path": str(tmp_path)})
        assert resp.status_code == 413
        impact_resp = client.post("/api/impact", json={"path": str(tmp_path), "file": "src/a.ts"})
        assert impact_resp.status_code == 413

    monkeypatch.delenv("IMPORTTRAIL_MAX_FILES")
    monkeypatch.setenv("IMPORTTRAIL_MAX_BYTES", "10")
    with TestClient(api_module.app) as client:
        assert client.post("/api/analyze", json={"path": str(tmp_path)}).status_code == 413

    monkeypatch.delenv("IMPORTTRAIL_MAX_BYTES")
    from importtrail.ml import dashboard as dashboard_module
    monkeypatch.setattr(dashboard_module, "MAX_CHUNKS", 1)
    with TestClient(api_module.app) as client:
        assert client.post("/api/rag/index", json={"path": str(tmp_path)}).status_code == 413


def test_hosted_mode_blocks_local_paths_on_all_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _repo(tmp_path)
    monkeypatch.setenv("IMPORTTRAIL_HOSTED", "1")
    payloads = [
        ("/api/analyze", {"path": str(tmp_path)}),
        ("/api/impact", {"path": str(tmp_path), "file": "src/a.ts"}),
        ("/api/rag/status", {"path": str(tmp_path)}),
        ("/api/rag/index", {"path": str(tmp_path)}),
        ("/api/rag/search", {"path": str(tmp_path), "query": "a"}),
        ("/api/rag/chat", {
            "path": str(tmp_path), "question": "What?",
            "provider": "ollama", "model": "fixture",
        }),
        ("/api/ml/status", {"path": str(tmp_path)}),
        ("/api/ml/index", {"path": str(tmp_path)}),
        ("/api/ml/search", {"path": str(tmp_path), "query": "a"}),
        ("/api/ml/similar", {"path": str(tmp_path)}),
        ("/api/ml/clusters", {"path": str(tmp_path)}),
        ("/api/ml/anomalies", {"path": str(tmp_path)}),
    ]
    with TestClient(api_module.app) as client:
        for endpoint, body in payloads:
            response = client.post(endpoint, json=body)
            assert response.status_code == 403, f"{endpoint} returned {response.status_code}: {response.text}"


def test_ml_and_rag_routes_hold_github_snapshot_against_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.test_github_snapshots import FixtureClient
    store = SnapshotStore(tmp_path / "cache", FixtureClient({
        "src/main.ts": b"import './lib';\nexport const m = 1;\n",
        "src/lib.ts": b"export const v = 2;\n",
    }))  # type: ignore[arg-type]
    monkeypatch.setattr(api_module, "_snapshots", store)
    session = "a" * 64
    snapshot = store.import_repository("https://github.com/example/demo", None, session)
    manifest = snapshot.root.parent / "manifest.json"
    import json

    def expire_and_cleanup() -> bool:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["created_at"] = time.time() - 8 * 86400
        manifest.write_text(json.dumps(data), encoding="utf-8")
        store.cleanup()
        return snapshot.root.is_dir()

    from importtrail.api import ml as ml_routes_module
    original_anomalies = ml_routes_module.dashboard_anomalies
    ml_still_present: list[bool] = []

    def check_ml_hold(root: Path):
        ml_still_present.append(expire_and_cleanup())
        return original_anomalies(root)

    monkeypatch.setattr(ml_routes_module, "dashboard_anomalies", check_ml_hold)
    with TestClient(api_module.app, cookies={"it_session": session}) as client:
        resp = client.post("/api/ml/anomalies", json={"path": snapshot.token})
    assert resp.status_code == 200
    assert ml_still_present == [True]
    # Restore timestamp so we can verify RAG hold next.
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["created_at"] = time.time()
    manifest.write_text(json.dumps(data), encoding="utf-8")

    original_status = api_module.index_status
    rag_still_present: list[bool] = []

    def check_rag_hold(root: Path, provider, **kwargs):
        rag_still_present.append(expire_and_cleanup())
        return original_status(root, provider, **kwargs)

    monkeypatch.setattr(api_module, "index_status", check_rag_hold)
    with TestClient(api_module.app, cookies={"it_session": session}) as client:
        rag_resp = client.post("/api/rag/status", json={"path": snapshot.token})
    assert rag_resp.status_code == 200
    assert rag_still_present == [True]


def test_sqlite_index_enables_wal_and_concurrent_reads(tmp_path: Path) -> None:
    db_path = tmp_path / "index.sqlite3"
    meta = IndexMetadata(str(tmp_path), (), "tree-sitter-0.25", "ast-chunks-1", "m", "r1")
    with SQLiteIndex(meta, db_path) as writer:
        mode = writer._connection.execute("PRAGMA journal_mode").fetchone()[0]
        timeout = writer._connection.execute("PRAGMA busy_timeout").fetchone()[0]
        assert str(mode).lower() == "wal"
        assert int(timeout) >= 5000
        with writer.transaction():
            writer.put_file(FileMetadata("src/a.ts", "a" * 64, 10, 1))
            writer.put_chunk(Chunk("src/a.ts:0-10:module", "src/a.ts", "module", None, 1, 1, "const a = 1;"))

        read_errors: list[BaseException] = []
        read_counts: list[int] = []

        def concurrent_reader() -> None:
            try:
                with SQLiteIndex(meta, db_path) as reader, reader.snapshot():
                    read_counts.append(len(reader.list_files()))
            except BaseException as error:
                read_errors.append(error)

        with writer.transaction():
            writer.put_file(FileMetadata("src/b.ts", "b" * 64, 10, 2))
            thread = threading.Thread(target=concurrent_reader)
            thread.start()
            thread.join(5)
        assert not read_errors
        assert read_counts == [1]
