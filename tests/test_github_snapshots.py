"""Offline security and persistence tests for public GitHub snapshots."""

import base64
from hashlib import sha1
from pathlib import Path
import time

import pytest
from fastapi.testclient import TestClient

from importtrail.github.snapshots import GitHubClient, GitHubError, SnapshotStore, parse_url, safe_path, source_url
from importtrail.analysis import analyze_repository

SESSION = "a" * 64
COMMIT = "b" * 40
TREE = "c" * 40


class FixtureClient:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.calls: list[str] = []

    def get(self, path: str, limit: int = 8_000_000) -> dict[str, object]:
        self.calls.append(path)
        if path == "/repos/example/demo":
            return {"private": False, "visibility": "public", "default_branch": "main"}
        if path.startswith("/repos/example/demo/commits/"):
            return {"sha": COMMIT, "commit": {"tree": {"sha": TREE}}}
        if path == f"/repos/example/demo/git/trees/{TREE}?recursive=1":
            return {"truncated": False, "tree": [
                {"path": name, "type": "blob", "mode": "100644", "size": len(body),
                 "sha": self.sha(body)} for name, body in self.files.items()]}
        for body in self.files.values():
            digest = self.sha(body)
            if path == f"/repos/example/demo/git/blobs/{digest}":
                return {"sha": digest, "encoding": "base64",
                        "content": base64.b64encode(body).decode()}
        raise AssertionError(path)

    @staticmethod
    def sha(body: bytes) -> str:
        return sha1(b"blob " + str(len(body)).encode() + b"\0" + body).hexdigest()


def test_url_and_path_restrictions() -> None:
    assert parse_url("https://github.com/example/demo.git") == ("example", "demo")
    for url in ("http://github.com/example/demo", "https://github.com.evil.test/a/b",
                "https://github.com:bad/a/b",
                "https://user:pass@github.com/a/b", "https://github.com/a/b/tree/main"):
        with pytest.raises(GitHubError):
            parse_url(url)
    for path in ("../escape.ts", "/absolute.ts", "src/CON.ts", "src/COM¹.ts", "src/a?.ts",
                 "src/b. ", "src\\file.ts"):
        with pytest.raises(GitHubError):
            safe_path(path)


def test_import_persists_verified_snapshot_and_reuses_it(tmp_path: Path) -> None:
    client = FixtureClient({"src/main.ts": b"import './helper';\n",
                            "src/helper.ts": b"export const answer = 42;\n"})
    store = SnapshotStore(tmp_path, client)  # type: ignore[arg-type]
    first = store.import_repository("https://github.com/example/demo", None, SESSION)
    assert first.file_count == 2
    assert analyze_repository(first.root).dependencies[0].target == "src/helper.ts"
    assert store.find(first.token, SESSION).root == first.root
    with pytest.raises(GitHubError):
        store.find(first.token, "d" * 64)
    before = len(client.calls)
    second = store.import_repository("https://github.com/example/demo", None, SESSION)
    assert second.token == first.token
    assert len(client.calls) == before + 3  # repo, commit, tree; no blobs again
    branch = store.import_repository("https://github.com/example/demo", "feature/test", SESSION)
    assert branch.requested_ref == "feature/test"
    assert branch.token != first.token
    assert "/repos/example/demo/commits/feature%2Ftest" in client.calls
    pinned = store.import_repository("https://github.com/example/demo", COMMIT, SESSION)
    assert pinned.requested_ref == COMMIT
    assert source_url("example", "demo", COMMIT, "src/main.ts", 4).endswith(
        f"/blob/{COMMIT}/src/main.ts#L4")


def test_collision_integrity_and_expiration(tmp_path: Path) -> None:
    client = FixtureClient({"src/A.ts": b"export {};", "src/a.ts": b"export {};"})
    store = SnapshotStore(tmp_path, client)  # type: ignore[arg-type]
    with pytest.raises(GitHubError, match="collisions"):
        store.import_repository("https://github.com/example/demo", None, SESSION)
    client.files = {"src/a.ts": b"export {};"}
    original = client.get
    def corrupt(path: str, limit: int = 8_000_000) -> dict[str, object]:
        value = original(path, limit)
        if "/git/blobs/" in path:
            return {**value, "content": base64.b64encode(b"bad").decode()}
        return value
    client.get = corrupt  # type: ignore[method-assign]
    with pytest.raises(GitHubError, match="integrity"):
        store.import_repository("https://github.com/example/demo", None, SESSION)
    assert not any(tmp_path.glob("*/manifest.json"))
    client.get = original  # type: ignore[method-assign]
    snapshot = store.import_repository("https://github.com/example/demo", None, SESSION)
    manifest = snapshot.root.parent / "manifest.json"
    import json
    value = json.loads(manifest.read_text())
    value["created_at"] = time.time() - 8 * 86400
    manifest.write_text(json.dumps(value))
    with store.hold(snapshot.root):
        store.cleanup()
        assert snapshot.root.exists()
    store.cleanup()
    assert not snapshot.root.exists()


def test_empty_repo_import_creates_source_directory(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path, FixtureClient({"README.md": b"# Empty\n"}))  # type: ignore[arg-type]
    snapshot = store.import_repository("https://github.com/example/demo", None, SESSION)
    assert snapshot.file_count == 0
    assert snapshot.root.is_dir()
    assert store.find(snapshot.token, SESSION).root == snapshot.root


def test_import_conflict_handles_enotempty_and_cleans_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import errno
    client = FixtureClient({"src/a.ts": b"export const value = 1;\n"})
    store = SnapshotStore(tmp_path, client)  # type: ignore[arg-type]
    published = store.import_repository("https://github.com/example/demo", None, SESSION)
    original_replace = Path.replace

    def race_replace(self: Path, target: Path) -> Path:
        if self.name.startswith(".incoming-"):
            raise OSError(errno.ENOTEMPTY, "Directory not empty")
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", race_replace)
    # Force past destination.exists() check once by calling replace path with a pre-existing dir.
    original_exists = Path.exists

    def fake_exists(self: Path) -> bool:
        if self == published.root.parent:
            monkeypatch.setattr(Path, "exists", original_exists)
            return False
        return original_exists(self)

    monkeypatch.setattr(Path, "exists", fake_exists)
    reused = store.import_repository("https://github.com/example/demo", None, SESSION)
    assert reused.token == published.token
    assert published.root.is_dir()
    assert not any(tmp_path.glob(".incoming-*"))


def test_hold_snapshot_pins_resolved_snapshot_against_cleanup(tmp_path: Path) -> None:
    import json
    client = FixtureClient({"src/a.ts": b"export const value = 1;\n"})
    store = SnapshotStore(tmp_path, client)  # type: ignore[arg-type]
    snapshot = store.import_repository("https://github.com/example/demo", None, SESSION)
    with store.hold_snapshot(snapshot.token, SESSION) as held:
        assert held.root == snapshot.root
        manifest = snapshot.root.parent / "manifest.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["created_at"] = time.time() - 8 * 86400
        manifest.write_text(json.dumps(data), encoding="utf-8")
        store.cleanup()
        assert snapshot.root.is_dir()
    store.cleanup()
    assert not snapshot.root.exists()


def test_api_session_isolation_and_hosted_local_path_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib
    api = importlib.import_module("importtrail.api.app")
    store = SnapshotStore(tmp_path / "cache", FixtureClient({
        "src/main.ts": b"import './lib';", "src/lib.ts": b"export const value = 1;",
    }))  # type: ignore[arg-type]
    monkeypatch.setattr(api, "_snapshots", store)
    routes = importlib.import_module("importtrail.api.ml")
    from importtrail.ml.models import ModelIdentity
    class Provider:
        identity = ModelIdentity("fixture", "r1")
        def encode(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]
    monkeypatch.setattr(routes, "embedding_model", lambda *_args: Provider())
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "indexes"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "indexes"))
    monkeypatch.setenv("IMPORTTRAIL_HOSTED", "1")
    with TestClient(api.app, base_url="https://testserver") as owner, TestClient(
        api.app, base_url="https://testserver"
    ) as stranger:
        response = owner.post("/api/github/import", json={"url": "https://github.com/example/demo"})
        assert response.status_code == 200, response.text
        token = response.json()["repository_id"]
        report = owner.post("/api/analyze", json={"path": token})
        assert report.status_code == 200
        assert report.json()["root"] == token
        assert len(report.json()["edges"]) == 1
        assert stranger.post("/api/analyze", json={"path": token}).status_code == 404
        assert owner.post("/api/analyze", json={"path": str(tmp_path)}).status_code == 403
        impact = owner.post("/api/impact", json={"path": token, "file": "src/lib.ts"})
        assert impact.status_code == 200
        assert impact.json()["root"] == token
        assert owner.post("/api/ml/anomalies", json={"path": token}).status_code == 200
        assert owner.post("/api/ml/index", json={"path": token}).status_code == 200
        assert owner.post("/api/ml/search", json={"path": token,
                    "query": "main"}).status_code == 200
        assert stranger.post("/api/ml/status", json={"path": token}).status_code == 404


def test_rejects_truncated_and_oversized_trees(tmp_path: Path) -> None:
    client = FixtureClient({"main.ts": b"export {}"})
    original = client.get
    def truncated(path: str, limit: int = 8_000_000) -> dict[str, object]:
        value = original(path, limit)
        return {**value, "truncated": True} if "/git/trees/" in path else value
    client.get = truncated  # type: ignore[method-assign]
    store = SnapshotStore(tmp_path / "cache", client)  # type: ignore[arg-type]
    with pytest.raises(GitHubError, match="incomplete"):
        store.import_repository("https://github.com/example/demo", None, SESSION)
    client.get = original  # type: ignore[method-assign]
    client.files = {"main.ts": b"x" * 256_001}
    with pytest.raises(GitHubError, match="size limit"):
        store.import_repository("https://github.com/example/demo", None, SESSION)
    client.files = {"A/one.ts": b"export {};", "a/two.ts": b"export {};"}
    with pytest.raises(GitHubError, match="collisions"):
        store.import_repository("https://github.com/example/demo", None, SESSION)


def test_rate_limit_is_reported_without_response_body(monkeypatch: pytest.MonkeyPatch) -> None:
    from email.message import Message
    from urllib.error import HTTPError
    client = GitHubClient()
    headers = Message()
    headers["X-RateLimit-Remaining"] = "0"
    class RateLimited:
        def open(self, *_args: object, **_kwargs: object) -> None:
            raise HTTPError("https://api.github.com", 403, "limit", headers, None)
    monkeypatch.setattr(client, "_opener", RateLimited())
    with pytest.raises(GitHubError, match="rate limit") as result:
        client.get("/repos/example/demo")
    assert result.value.status == 429
