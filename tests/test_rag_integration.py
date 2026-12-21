"""SDK, CLI, and HTTP integration over a real offline index."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from importtrail import answer_codebase, index_codebase, index_status, search_codebase
from importtrail.api.app import app
from importtrail.ml.models import ModelIdentity
from importtrail.sdk_cli.app import app as cli_app


class Embeddings:
    identity = ModelIdentity("integration-fixture", "r1")

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class Chat:
    name = "mock"
    model = "offline"
    is_remote = False

    def generate(self, messages):
        assert "src/main.ts" in messages[-1].content
        return '{"answer":"The function is in main [E1].","citations":["E1"]}'


def repo(tmp_path: Path, monkeypatch):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "main.ts").write_text("export function main() { return 1; }\n", encoding="utf-8")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return root


def test_public_sdk_index_search_answer_and_isolation(tmp_path, monkeypatch):
    root = repo(tmp_path, monkeypatch)
    other = tmp_path / "other"
    other.mkdir()
    embeddings = Embeddings()
    assert index_status(root, embeddings)["indexed"] is False
    assert index_status(other, embeddings)["indexed"] is False
    report = index_codebase(root, embeddings)
    assert report.added == 1
    assert index_status(root, embeddings)["file_count"] == 1
    assert index_status(other, embeddings)["indexed"] is False
    assert search_codebase(root, "main", embeddings).hits[0].chunk.path == "src/main.ts"
    answer = answer_codebase(root, "main", embeddings, Chat(), retrieval="hybrid")
    assert answer.status == "answered"
    assert answer.citations[0].path == "src/main.ts"


def test_http_endpoints_use_real_index_and_mock_chat(tmp_path, monkeypatch):
    root = repo(tmp_path, monkeypatch)
    monkeypatch.setattr("importtrail.api.app.embedding_model", lambda *_args: Embeddings())
    monkeypatch.setattr("importtrail.api.app.chat_provider", lambda *_args, **_kwargs: Chat())
    client = TestClient(app)
    path = str(root)
    assert client.post("/api/rag/status", json={"path": path}).json()["indexed"] is False
    assert client.post("/api/rag/search", json={"path": path, "query": "main"}).status_code == 409
    assert client.post("/api/rag/index", json={"path": path}).json()["added"] == 1
    assert client.post("/api/rag/status", json={"path": path}).json()["chunk_count"] > 0
    search = client.post("/api/rag/search", json={"path": path, "query": "main", "graph": True})
    assert search.status_code == 200
    assert search.json()["hits"][0]["chunk"]["path"] == "src/main.ts"
    answer = client.post("/api/rag/chat", json={"path": path, "question": "main",
                                                 "provider": "ollama", "model": "offline"})
    assert answer.status_code == 200
    assert answer.json()["citations"][0]["start_line"] == 1
    assert client.post("/api/rag/status", json={"path": "relative"}).status_code == 422


def test_remote_consent_and_key_status_never_exposes_secret(tmp_path, monkeypatch):
    root = repo(tmp_path, monkeypatch)
    index_codebase(root, Embeddings())
    monkeypatch.setattr("importtrail.api.app.embedding_model", lambda *_args: Embeddings())
    remote = Chat()
    remote.is_remote = True
    monkeypatch.setattr("importtrail.api.app.chat_provider", lambda *_args, **_kwargs: remote)
    monkeypatch.setenv("OPENAI_API_KEY", "private-token")
    client = TestClient(app)
    status = client.get("/api/rag/providers")
    assert status.json()["openai"] is True
    assert "private-token" not in status.text
    payload = {"path": str(root), "question": "main", "provider": "openai", "model": "offline"}
    assert client.post("/api/rag/chat", json=payload).status_code == 403
    payload["consent_remote_source"] = True
    assert client.post("/api/rag/chat", json=payload).json()["status"] == "answered"


def test_cli_rag_commands_do_not_download_or_call_network(tmp_path, monkeypatch):
    root = repo(tmp_path, monkeypatch)
    monkeypatch.setattr("importtrail.sdk_cli.rag.embedding_model", lambda *_args: Embeddings())
    monkeypatch.setattr("importtrail.sdk_cli.rag.chat_provider", lambda *_args: Chat())
    runner = CliRunner()
    assert "rag" in runner.invoke(cli_app, ["--help"]).stdout
    indexed = runner.invoke(cli_app, ["rag", "index", str(root)])
    assert indexed.exit_code == 0 and json.loads(indexed.stdout)["added"] == 1
    found = runner.invoke(cli_app, ["rag", "search", str(root), "main", "--graph"])
    assert found.exit_code == 0 and json.loads(found.stdout)["hits"][0]["chunk"]["path"] == "src/main.ts"
    answered = runner.invoke(cli_app, ["rag", "ask", str(root), "main", "--model", "offline"])
    assert answered.exit_code == 0 and json.loads(answered.stdout)["status"] == "answered"
