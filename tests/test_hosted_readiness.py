"""Regression tests for index truth, ML/model readiness, and provider availability."""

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
from importtrail.ml.dashboard import dashboard_anomalies, dashboard_status
from importtrail.ml.embeddings import MLConfig, SentenceTransformerProvider, is_model_cached
from importtrail.ml.models import ModelIdentity
from importtrail.rag.indexing import _metadata, index_repository
from importtrail.rag.service import index_status, provider_details, provider_status
from importtrail.rag.storage import SQLiteIndex, default_index_path


class _WorkingProvider:
    identity = ModelIdentity("fixture-embed", "rev-1")

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class _FailingProvider:
    identity = ModelIdentity("fixture-embed", "rev-1")

    def encode(self, _texts: list[str]) -> list[list[float]]:
        raise RuntimeError("Install the optional ML extra: pip install importtrail[ml]")


def _make_repo(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir()
    (repo / "src").mkdir()
    (repo / "src" / "main.ts").write_text("export function hello() { return 1; }\n", encoding="utf-8")
    return repo


def test_failed_initial_index_rolls_back_and_reports_empty_not_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repo = _make_repo(tmp_path)
    provider = _FailingProvider()

    with pytest.raises(RuntimeError, match="optional ML extra"):
        index_repository(repo, provider)

    db_path = default_index_path(_metadata(repo.resolve(), (), provider))
    # Safe rollback leaves an initialized empty database rather than unlinking files.
    assert db_path.exists()
    status = index_status(repo, provider)
    assert status["indexed"] is False
    assert status["state"] == "empty"
    assert status["file_count"] == 0
    assert status["chunk_count"] == 0


def test_concurrent_success_and_failure_never_deletes_valid_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repo = _make_repo(tmp_path)
    db_path = tmp_path / "shared" / "index.sqlite3"
    good = _WorkingProvider()
    winner_committed = threading.Event()
    loser_entered = threading.Event()

    class _CoordinatedGoodProvider:
        identity = ModelIdentity("fixture-embed", "rev-1")

        def encode(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    class _WaitingFailingProvider:
        identity = ModelIdentity("fixture-embed", "rev-1")

        def encode(self, _texts: list[str]) -> list[list[float]]:
            loser_entered.set()
            raise RuntimeError("provider failed after winner committed")

    errors: list[BaseException] = []

    def _run_winner() -> None:
        index_repository(repo, _CoordinatedGoodProvider(), database_path=db_path)
        winner_committed.set()

    def _run_loser() -> None:
        assert winner_committed.wait(timeout=10)
        # Modify source so the loser enters encode() and raises a real failure.
        (repo / "src" / "main.ts").write_text("export function changed() { return 99; }\n", encoding="utf-8")
        try:
            index_repository(repo, _WaitingFailingProvider(), database_path=db_path)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    winner_thread = threading.Thread(target=_run_winner)
    loser_thread = threading.Thread(target=_run_loser)
    winner_thread.start()
    loser_thread.start()
    winner_thread.join(timeout=10)
    loser_thread.join(timeout=10)

    assert winner_committed.is_set()
    assert loser_entered.is_set()
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError)
    assert db_path.exists()
    status = index_status(repo, good, database_path=db_path)
    assert status["indexed"] is True
    assert status["state"] == "ready"
    assert status["file_count"] == 1
    assert status["chunk_count"] >= 1


def test_multiple_concurrent_indexing_threads_and_processes_preserve_wal_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repo = _make_repo(tmp_path)
    db_path = tmp_path / "concurrent" / "index.sqlite3"
    provider = _WorkingProvider()

    # Multiple threads racing from a brand-new database path.
    barrier = threading.Barrier(4)

    def _worker(_idx: int) -> None:
        barrier.wait(timeout=10)
        index_repository(repo, provider, database_path=db_path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_worker, i) for i in range(4)]
        for future in futures:
            future.result(timeout=15)

    status = index_status(repo, provider, database_path=db_path)
    assert status["indexed"] is True
    assert status["state"] == "ready"
    assert status["file_count"] == 1

    # Verify WAL mode is preserved on the database.
    conn = sqlite3.connect(db_path)
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        conn.close()
    assert str(mode).lower() == "wal"

    # Cross-process concurrent indexing (one succeeding, one failing).
    proc_db = tmp_path / "crossproc" / "index.sqlite3"
    script_ok = (
        "from pathlib import Path\n"
        "from importtrail.ml.models import ModelIdentity\n"
        "from importtrail.rag.indexing import index_repository\n"
        "class P:\n"
        "    identity = ModelIdentity('fixture-embed', 'rev-1')\n"
        "    def encode(self, texts): return [[1.0, 0.0] for _ in texts]\n"
        f"index_repository(Path({str(repo)!r}), P(), database_path=Path({str(proc_db)!r}))\n"
    )
    script_fail = (
        "from pathlib import Path\n"
        "from importtrail.ml.models import ModelIdentity\n"
        "from importtrail.rag.indexing import index_repository\n"
        "class P:\n"
        "    identity = ModelIdentity('fixture-embed', 'rev-1')\n"
        "    def encode(self, texts): raise RuntimeError('cross-process failure')\n"
        "try:\n"
        f"    index_repository(Path({str(repo)!r}), P(), database_path=Path({str(proc_db)!r}))\n"
        "except RuntimeError:\n"
        "    pass\n"
    )
    p1 = subprocess.Popen([sys.executable, "-c", script_ok])
    p2 = subprocess.Popen([sys.executable, "-c", script_fail])
    assert p1.wait(timeout=20) == 0
    assert p2.wait(timeout=20) == 0
    assert proc_db.exists()
    # A subsequent successful pass after the cross-process race always yields a valid ready DB.
    index_repository(repo, provider, database_path=proc_db)
    proc_status = index_status(repo, provider, database_path=proc_db)
    assert proc_status["indexed"] is True
    assert proc_status["state"] == "ready"
    assert proc_status["file_count"] == 1


def test_existing_empty_and_corrupt_sqlite_databases_are_not_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repo = _make_repo(tmp_path)
    provider = _WorkingProvider()
    db_path = tmp_path / "empty.sqlite3"
    with SQLiteIndex(_metadata(repo.resolve(), (), provider), db_path):
        pass  # Empty schema, zero files and chunks

    status = index_status(repo, provider, database_path=db_path)
    assert status["indexed"] is False
    assert status["state"] == "empty"
    assert status["file_count"] == 0
    assert status["chunk_count"] == 0

    corrupt = tmp_path / "corrupt.sqlite3"
    corrupt.write_bytes(b"not a sqlite database")
    failed = index_status(repo, provider, database_path=corrupt)
    assert failed["indexed"] is False
    assert failed["state"] == "failed"


def test_failed_refresh_preserves_previous_valid_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repo = _make_repo(tmp_path)
    good = _WorkingProvider()
    index_repository(repo, good)

    before = index_status(repo, good)
    assert before["indexed"] is True
    assert before["state"] == "ready"
    assert before["file_count"] == 1
    assert before["chunk_count"] >= 1

    (repo / "src" / "main.ts").write_text("export function updated() { return 2; }\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        index_repository(repo, _FailingProvider())

    after = index_status(repo, good)
    assert after["indexed"] is True
    assert after["state"] == "ready"
    assert after["file_count"] == before["file_count"]
    assert after["chunk_count"] == before["chunk_count"]


def test_ml_extra_vs_model_cache_and_hosted_409_consistency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    repo = _make_repo(tmp_path)
    real_provider = SentenceTransformerProvider(MLConfig(model="org/demo", revision="rev-abc"))

    # Case 1: ML extra missing
    monkeypatch.setattr("importtrail.rag.service.ml_extra_installed", lambda: False)
    local_missing = dashboard_status(repo, real_provider, hosted=False)
    assert local_missing["ml_extra_installed"] is False
    assert local_missing["model_cached"] is False
    assert local_missing["model_ready"] is False
    assert "pip install" in str(local_missing["availability_reason"])

    hosted_missing = dashboard_status(repo, real_provider, hosted=True)
    assert hosted_missing["model_ready"] is False
    assert "pip install" not in str(hosted_missing["availability_reason"])
    assert "hosted server" in str(hosted_missing["availability_reason"])

    # Case 2: ML extra installed, model NOT cached
    monkeypatch.setattr("importtrail.rag.service.ml_extra_installed", lambda: True)
    uncached = dashboard_status(repo, real_provider, hosted=False)
    assert uncached["ml_extra_installed"] is True
    assert uncached["model_cached"] is False
    assert uncached["model_ready"] is False
    assert "local cache" in str(uncached["availability_reason"])

    # Case 3: ML extra installed AND model cached
    snap = tmp_path / "hf" / "hub" / "models--org--demo" / "snapshots" / "rev-abc"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    assert is_model_cached("org/demo", "rev-abc") is True
    ready = dashboard_status(repo, real_provider, hosted=False)
    assert ready["model_cached"] is True
    assert ready["model_ready"] is True
    assert ready["availability_reason"] is None

    # Syntax anomalies remain usable without ML extra or model
    anomalies = dashboard_anomalies(repo)
    assert anomalies["experimental"] is True

    # Both /api/ml/index and /api/rag/index return consistent HTTP 409 in hosted mode
    # without leaking remote pip-install guidance
    monkeypatch.setenv("IMPORTTRAIL_HOSTED", "1")
    monkeypatch.setattr(api_app, "_validate_root", lambda _p, _r: repo.resolve())
    monkeypatch.setattr("importtrail.api.ml.dashboard_index",
                        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("Install the optional ML extra: pip install importtrail[ml]")))
    monkeypatch.setattr(api_app, "index_codebase_once",
                        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("Install the optional ML extra: pip install importtrail[ml]")))
    client = TestClient(api_app.app)
    ml_resp = client.post("/api/ml/index", json={"path": str(repo)})
    rag_resp = client.post("/api/rag/index", json={"path": str(repo)})
    assert ml_resp.status_code == 409
    assert rag_resp.status_code == 409
    assert "pip install" not in ml_resp.text
    assert "pip install" not in rag_resp.text


def test_provider_availability_distinguishes_ollama_and_remote_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    for var in ("GEMINI_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.setenv(var, "")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-openai-token")

    monkeypatch.setattr("importtrail.rag.service.ollama_available", lambda: False)
    assert provider_status(hosted=False)["ollama"] is False
    local_down = provider_details(hosted=False)
    assert local_down["ollama"] == {"configured": False, "available": False, "state": "unavailable"}
    assert local_down["openai"] == {"configured": True, "available": None, "state": "configured"}
    assert local_down["gemini"] == {"configured": False, "available": False, "state": "not_configured"}
    assert "fixture-openai-token" not in str(local_down)

    monkeypatch.setattr("importtrail.rag.service.ollama_available", lambda: True)
    assert provider_status(hosted=False)["ollama"] is True
    local_up = provider_details(hosted=False)
    assert local_up["ollama"] == {"configured": True, "available": True, "state": "available"}

    # Hosted mode never reports Ollama as available and never probes loopback
    monkeypatch.setattr(
        "importtrail.rag.service.ollama_available",
        lambda: (_ for _ in ()).throw(AssertionError("Must not probe Ollama in hosted mode")),
    )
    assert provider_status(hosted=True)["ollama"] is False
    hosted_details = provider_details(hosted=True)
    assert hosted_details["ollama"] == {"configured": False, "available": False, "state": "local_only"}

    client = TestClient(api_app.app)
    monkeypatch.setenv("IMPORTTRAIL_HOSTED", "1")
    resp = client.get("/api/rag/providers/status")
    assert resp.status_code == 200
    assert resp.json()["ollama"]["state"] == "local_only"
    assert "fixture-openai-token" not in resp.text


def test_rag_chat_rejects_ollama_in_hosted_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("IMPORTTRAIL_HOSTED", "1")
    repo = _make_repo(tmp_path)
    provider = _WorkingProvider()
    monkeypatch.setattr(api_app, "_validate_root", lambda _p, _r: repo.resolve())
    monkeypatch.setattr(api_app, "embedding_model", lambda *_args: provider)
    client = TestClient(api_app.app)

    # Without an index, hosted Ollama must still be rejected for being local-only.
    unindexed = client.post(
        "/api/rag/chat",
        json={"path": str(repo), "question": "hello", "provider": "ollama", "model": "llama3"},
    )
    assert unindexed.status_code == 409
    assert "local" in unindexed.json()["detail"].lower()
    assert "missing" not in unindexed.json()["detail"].lower()

    # With a valid index, hosted Ollama is rejected for the same reason.
    index_repository(repo, provider)
    indexed = client.post(
        "/api/rag/chat",
        json={"path": str(repo), "question": "hello", "provider": "ollama", "model": "llama3"},
    )
    assert indexed.status_code == 409
    assert "local" in indexed.json()["detail"].lower()
