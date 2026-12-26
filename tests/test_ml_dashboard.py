"""Stored-vector ML dashboard behavior without model downloads."""

from pathlib import Path
import threading

from fastapi.testclient import TestClient
import pytest

from importtrail.ml.dashboard import (MLBusyError, dashboard_anomalies,
                                      dashboard_clusters, dashboard_index,
                                      dashboard_search, dashboard_similar,
                                      dashboard_status)
from importtrail.ml.models import ModelIdentity


class FakeProvider:
    identity = ModelIdentity("fixture-code", "rev-1")

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] if "alpha" in text or "find alpha" in text else
                [0.0, 1.0] for text in texts]


def _repository(root: Path) -> None:
    (root / "a.ts").write_text(
        "import './b';\nexport function alpha() { return 1; }", encoding="utf-8")
    (root / "b.ts").write_text(
        "export function beta() { return 2; }", encoding="utf-8")
    (root / "c.ts").write_text(
        "export function alphaAgain() { return 1; }", encoding="utf-8")


def test_dashboard_reuses_stored_embeddings_and_reports_real_spans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _repository(tmp_path)
    provider = FakeProvider()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    first = dashboard_index(tmp_path, provider)
    assert first["chunks_embedded"] > 0
    second = dashboard_index(tmp_path, provider)
    assert second["chunks_embedded"] == 0
    assert second["embeddings_reused"] > 0
    assert dashboard_status(tmp_path, provider)["indexed"] is True

    def no_encoding(_texts: list[str]) -> list[list[float]]:
        raise AssertionError("Stored-vector operation attempted model inference")
    monkeypatch.setattr(provider, "encode", no_encoding)
    similar = dashboard_similar(tmp_path, provider, threshold=0.8)
    assert similar["pairs"]
    assert similar["model"] == "fixture-code"
    assert similar["pairs"][0]["left"]["path"] in {"a.ts", "b.ts", "c.ts"}
    clusters = dashboard_clusters(tmp_path, provider, count=2)
    assert len(clusters["clusters"]) == 2
    assert all(item in clusters["chunks"] for group in clusters["clusters"]
               for item in group["chunk_ids"])
    anomalies = dashboard_anomalies(tmp_path)
    assert anomalies["experimental"] is True
    assert isinstance(anomalies["anomalies"], list)

    monkeypatch.setattr(provider, "encode", FakeProvider().encode)
    searched = dashboard_search(tmp_path, "find alpha", provider)
    assert searched["model"] == "fixture-code"
    assert searched["hits"][0]["chunk"]["path"] in {"a.ts", "c.ts"}
    assert searched["hits"][0]["chunk"]["start_line"] >= 1


def test_duplicate_index_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _repository(tmp_path)
    entered = threading.Event()
    release = threading.Event()
    from importtrail.ml import dashboard as module
    original = module.index_codebase
    def blocked(root: Path, provider: FakeProvider, **_kwargs: object):
        entered.set()
        release.wait(5)
        return original(root, provider)
    monkeypatch.setattr(module, "index_codebase", blocked)
    failure: list[BaseException] = []
    def worker() -> None:
        try:
            dashboard_index(tmp_path, FakeProvider())
        except BaseException as error:
            failure.append(error)
    thread = threading.Thread(target=worker)
    thread.start()
    assert entered.wait(5)
    try:
        with pytest.raises(MLBusyError):
            dashboard_index(tmp_path, FakeProvider())
        other = FakeProvider()
        other.identity = ModelIdentity("other-model", "rev-2")
        with pytest.raises(MLBusyError):
            dashboard_index(tmp_path, other)
    finally:
        release.set()
        thread.join(10)
    assert not failure


def test_ml_routes_use_the_existing_path_gate_and_validators(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib
    api = importlib.import_module("importtrail.api.app")
    routes = importlib.import_module("importtrail.api.ml")
    _repository(tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setattr(routes, "embedding_model", lambda *_args: FakeProvider())
    with TestClient(api.app) as client:
        indexed = client.post("/api/ml/index", json={"path": str(tmp_path)})
        assert indexed.status_code == 200, indexed.text
        response = client.post("/api/ml/search", json={"path": str(tmp_path),
                                                       "query": "find alpha"})
        assert response.status_code == 200
        assert response.json()["hits"][0]["score"] is not None
        assert client.post("/api/ml/similar", json={"path": str(tmp_path),
                    "threshold": 2}).status_code == 422
        monkeypatch.setenv("IMPORTTRAIL_HOSTED", "1")
        assert client.post("/api/ml/anomalies", json={"path": str(tmp_path)}).status_code == 403


def test_dashboard_index_rejects_over_limit_chunks_before_embedding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from importtrail.ml import dashboard as module
    _repository(tmp_path)
    provider = FakeProvider()
    calls: list[list[str]] = []

    def record(texts: list[str]) -> list[list[float]]:
        calls.append(texts)
        return FakeProvider().encode(texts)

    monkeypatch.setattr(provider, "encode", record)
    monkeypatch.setattr(module, "MAX_CHUNKS", 2)
    with pytest.raises(module.MLLimitError, match="2 chunks"):
        dashboard_index(tmp_path, provider)
    assert calls == []


def test_lexical_dashboard_chunks_caps_per_chunk_and_covers_all_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from importtrail.ml.dashboard import lexical_dashboard_chunks
    from importtrail.rag.service import index_codebase_lexical

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    for folder, name in (("alpha", "a.ts"), ("beta", "b.ts"), ("zeta", "z.ts")):
        d = tmp_path / folder
        d.mkdir()
        body = "const x = 1;\n" * 400
        (d / name).write_text(f"export function fn_{folder}() {{\n{body}}}\n", encoding="utf-8")
    index_codebase_lexical(tmp_path)
    payload = lexical_dashboard_chunks(tmp_path, limit=100)
    assert payload["directories_covered"] == 3
    assert payload["directories_total"] == 3
    assert all(len(c["text"]) <= 4000 for c in payload["chunks"])
    assert {"alpha", "beta", "zeta"} == {c["path"].split("/")[0] for c in payload["chunks"]}


def test_lexical_dashboard_chunks_retains_top_level_cli_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from importtrail.ml.dashboard import lexical_dashboard_chunks
    from importtrail.rag.service import index_codebase_lexical

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    cli_dir = tmp_path / "bin"
    cli_dir.mkdir()
    body = "\n".join([
        "#!/usr/bin/env node",
        "function print(msg) { console.log(msg); }",
        "let size = 21;",
        "let alphabet = '';",
        "for (let i = 2; i < process.argv.length; i++) {",
        "  const arg = process.argv[i];",
        "  if (arg === '--size') { size = Number(process.argv[++i]); }",
        "  else if (arg === '--alphabet') { alphabet = process.argv[++i]; }",
        "  else if (arg === '--version') { print('1.0.0'); process.exit(0); }",
        "  else if (arg === '--help') { print('usage'); process.exit(0); }",
        "  else { print('unknown ' + arg); }",
        "}",
        "print(size + ':' + alphabet);",
    ])
    (cli_dir / "tool.js").write_text(body, encoding="utf-8")
    (tmp_path / "lib.js").write_text(
        "export function helperA() {\n  return 1;\n}\nexport function helperB() {\n  return 2;\n}\n",
        encoding="utf-8",
    )
    index_codebase_lexical(tmp_path)
    payload = lexical_dashboard_chunks(tmp_path, limit=100)
    ids = [(c["path"], c["kind"]) for c in payload["chunks"]]
    assert ("bin/tool.js", "module") in ids
    # Pure declaration library file should still exclude its redundant whole-file module chunk.
    assert ("lib.js", "module") not in ids
