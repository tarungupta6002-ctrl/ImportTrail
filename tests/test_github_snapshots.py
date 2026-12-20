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
    assert len(client.calls) == before + 2  # confirm public visibility and resolve branch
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


def test_public_blob_cache_rechecks_visibility_and_isolates_sessions(tmp_path: Path) -> None:
    url = "https://github.com/example/demo"
    client = FixtureClient({"a.ts": b"shared", "b.ts": b"shared", "main.ts": b"original"})
    store = SnapshotStore(tmp_path, client)  # type: ignore[arg-type]
    first = store.import_repository(url, None, SESSION)
    assert len(client.calls) == 5  # metadata, commit, tree, two distinct blobs
    second = store.import_repository(url, None, "d" * 64)
    assert len(client.calls) == 8
    assert first.root != second.root and first.token != second.token
    assert (second.root / "a.ts").read_bytes() == b"shared"
    with pytest.raises(GitHubError):
        store.find(second.token, SESSION)
    original = client.get

    def private(path: str, limit: int = 8_000_000) -> dict[str, object]:
        assert path == "/repos/example/demo"
        return {"private": True, "visibility": "private"}

    client.get = private  # type: ignore[method-assign]
    with pytest.raises(GitHubError, match="Only public"):
        store.import_repository(url, None, SESSION)
    client.get = original  # type: ignore[method-assign]
    client.files["main.ts"] = b"changed"
    updated = store.import_repository(url, None, "e" * 64)
    assert len(client.calls) == 12  # three checks plus just the changed blob
    assert (updated.root / "main.ts").read_bytes() == b"changed"


def test_cache_evicts_oldest_verified_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from importtrail.github import snapshots
    monkeypatch.setattr(snapshots, "_MAX_TOTAL_BYTES", 6)
    client = FixtureClient({"a.ts": b"first"})
    store = SnapshotStore(tmp_path, client)  # type: ignore[arg-type]
    url = "https://github.com/example/demo"
    store.import_repository(url, None, SESSION)
    client.files = {"a.ts": b"second"}
    store.import_repository(url, None, "d" * 64)
    client.files = {"a.ts": b"first"}
    store.import_repository(url, None, "e" * 64)
    assert sum("/git/blobs/" in path for path in client.calls) == 3
    assert store._blob_bytes == 5


@pytest.mark.parametrize("credential", ["", "fixture.read-only"])
def test_only_dedicated_credential_on_fixed_host(
    credential: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from urllib.request import Request
    from urllib.error import URLError
    monkeypatch.setenv("GITHUB_TOKEN", "unrelated-credential")
    monkeypatch.setenv("IMPORTTRAIL_GITHUB_TOKEN", credential)
    client = GitHubClient()
    seen = []

    def inspect(request: Request, timeout: int) -> None:
        seen.append(request.full_url)
        assert request.get_header("Authorization") == (f"Bearer {credential}" if credential else None)
        assert "Authorization" not in request.headers  # never forwarded on redirects
        raise URLError("fixture.read-only")

    monkeypatch.setattr(client._opener, "open", inspect)
    with pytest.raises(GitHubError, match="unavailable") as caught:
        client.get("/repos/example/demo")
    assert "fixture.read-only" not in str(caught.value)
    with pytest.raises(GitHubError, match="Invalid GitHub API path"):
        client.get("https://other.example/repos/example/demo")
    assert seen == ["https://api.github.com/repos/example/demo"]


def test_invalid_credential_stays_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMPORTTRAIL_GITHUB_TOKEN", "fixture\r\nBad: header")
    client = GitHubClient()
    monkeypatch.setattr(client._opener, "open", lambda *_a, **_kw: pytest.fail("sent bad header"))
    with pytest.raises(GitHubError) as caught:
        client.get("/repos/example/demo")
    assert caught.value.status == 503 and "fixture" not in str(caught.value)


def test_import_reports_reset_and_stops_requests_until_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from email.message import Message
    from email.utils import formatdate
    from urllib.error import HTTPError
    from unittest.mock import Mock
    import importlib
    api = importlib.import_module("importtrail.api.app")
    monkeypatch.setenv("IMPORTTRAIL_GITHUB_TOKEN", "fixture.read-only")
    client = GitHubClient()
    monkeypatch.setattr(api, "_snapshots", SnapshotStore(tmp_path, client))
    reset = int(time.time()) + 180
    headers = Message()
    headers["X-RateLimit-Remaining"] = "0"
    headers["X-RateLimit-Reset"] = str(reset)
    opener = Mock(side_effect=HTTPError("https://api.github.com", 403, "fixture.read-only", headers, None))
    monkeypatch.setattr(client._opener, "open", opener)
    with TestClient(api.app, base_url="https://testserver") as browser:
        for _ in range(2):
            response = browser.post("/api/github/import", json={"url": "https://github.com/example/demo"})
            assert response.status_code == 429
            assert response.headers["Retry-After"] == formatdate(reset, usegmt=True)
            assert "fixture.read-only" not in response.text + str(response.headers)
        assert opener.call_count == 1
    monkeypatch.setattr(time, "time", lambda: reset + 1)
    opener.side_effect = HTTPError("https://api.github.com", 401, "fixture.read-only", Message(), None)
    with pytest.raises(GitHubError) as caught:
        client.get("/repos/example/demo")
    assert caught.value.status == 503 and "fixture.read-only" not in str(caught.value)
    assert opener.call_count == 2


def test_secondary_limit_and_untrusted_headers() -> None:
    from email.message import Message
    from importtrail.github.snapshots import _retry_time
    headers = Message()
    headers["Retry-After"] = "45"
    headers["X-RateLimit-Remaining"] = "3"
    headers["X-RateLimit-Reset"] = "5000"
    assert _retry_time(headers, 1000.25) == 1046
    headers.replace_header("X-RateLimit-Remaining", "0")
    assert _retry_time(headers, 1000.25) == 5000
    headers.replace_header("Retry-After", "invalid")
    headers.replace_header("X-RateLimit-Reset", "9" * 100)
    assert _retry_time(headers, 1000.25) is None


def test_authenticated_import_recovers_after_partial_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a rate limit, reuse verified bytes but never publish an incomplete snapshot."""
    from email.message import Message
    from io import BytesIO
    import json
    from urllib.error import HTTPError
    from urllib.request import Request
    from urllib.response import addinfourl

    monkeypatch.setenv("IMPORTTRAIL_GITHUB_TOKEN", "fixture.read-only")
    client = GitHubClient()
    store = SnapshotStore(tmp_path, client)
    fixture = FixtureClient({"a.ts": b"first", "b.ts": b"second"})
    url = "https://github.com/example/demo"
    failed = False

    def respond(request: Request, timeout: int) -> addinfourl:
        nonlocal failed
        assert request.get_header("Authorization") == "Bearer fixture.read-only"
        assert request.full_url.startswith("https://api.github.com/repos/example/demo")
        path = request.full_url.removeprefix("https://api.github.com")
        data = fixture.get(path)
        if not failed and path.endswith(fixture.sha(b"second")):
            failed = True
            headers = Message()
            headers["Retry-After"] = "60"
            raise HTTPError(request.full_url, 429, "limit", headers, None)
        return addinfourl(BytesIO(json.dumps(data).encode()), Message(), request.full_url, 200)

    monkeypatch.setattr(client._opener, "open", respond)
    with pytest.raises(GitHubError) as caught:
        store.import_repository(url, None, SESSION)
    assert caught.value.status == 429 and caught.value.headers.get("Retry-After")
    assert not list(tmp_path.iterdir())
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + 65)
    result = store.import_repository(url, None, SESSION)
    assert (result.root / "b.ts").read_bytes() == b"second"
    assert sum(p.endswith(fixture.sha(b"first")) for p in fixture.calls) == 1
    assert sum(p.endswith(fixture.sha(b"second")) for p in fixture.calls) == 2
    assert "fixture.read-only" not in json.dumps(result.to_dict())
    assert "fixture.read-only" not in (result.root.parent / "manifest.json").read_text()


def test_large_binary_assets_are_not_downloaded_and_still_resolve(tmp_path: Path) -> None:
    large_png = b"\x89PNG" + b"\x00" * 325_333  # 325,337 bytes (studio-ml-search.png size)
    files = {
        "src/main.ts": b"import logo from './assets/logo.png';\nimport './styles.css?inline';\n",
        "src/assets/logo.png": large_png,
        "src/styles.css": b"body { color: black; }\n",
        "docs/images/studio-ml-search.png": large_png,
    }
    client = FixtureClient(files)
    store = SnapshotStore(tmp_path, client)  # type: ignore[arg-type]

    snapshot = store.import_repository("https://github.com/example/demo", None, SESSION)

    assert snapshot.file_count == 1
    assert sum("/git/blobs/" in path for path in client.calls) == 1
    assert (snapshot.root / "src/assets/logo.png").read_bytes() == b""
    assert (snapshot.root / "src/styles.css").read_bytes() == b""
    assert (snapshot.root / "docs/images/studio-ml-search.png").read_bytes() == b""

    report = analyze_repository(snapshot.root)
    imports = {item.specifier: item for item in report.files[0].imports}
    assert imports["./assets/logo.png"].resolution == "asset"
    assert imports["./assets/logo.png"].target == "src/assets/logo.png"
    assert imports["./styles.css?inline"].resolution == "asset"
    assert imports["./styles.css?inline"].target == "src/styles.css"
    assert report.diagnostics == ()


def test_oversized_source_file_still_rejected_and_asset_metadata_validated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from importtrail.github import snapshots

    client = FixtureClient({"src/big.ts": b"x" * 256_001})
    store = SnapshotStore(tmp_path, client)  # type: ignore[arg-type]
    with pytest.raises(GitHubError, match="size limit") as caught:
        store.import_repository("https://github.com/example/demo", None, SESSION)
    assert caught.value.status == 413

    class BadMetaClient(FixtureClient):
        def __init__(self, tree_entries: list[dict[str, object]]) -> None:
            super().__init__({})
            self._entries = tree_entries

        def get(self, path: str, limit: int = 8_000_000) -> dict[str, object]:
            if "/git/trees/" in path:
                return {"truncated": False, "tree": self._entries}
            return super().get(path, limit)

    bad_size = SnapshotStore(tmp_path, BadMetaClient([
        {"path": "docs/img.png", "type": "blob", "mode": "100644", "size": -1, "sha": COMMIT},
    ]))  # type: ignore[arg-type]
    with pytest.raises(GitHubError, match="size metadata") as caught:
        bad_size.import_repository("https://github.com/example/demo", None, SESSION)
    assert caught.value.status == 502

    bad_sha = SnapshotStore(tmp_path, BadMetaClient([
        {"path": "docs/img.png", "type": "blob", "mode": "100644", "size": 500_000, "sha": "invalid"},
    ]))  # type: ignore[arg-type]
    with pytest.raises(GitHubError, match="blob identity") as caught:
        bad_sha.import_repository("https://github.com/example/demo", None, SESSION)
    assert caught.value.status == 502

    monkeypatch.setattr(snapshots, "_MAX_ASSET_FILES", 2)
    too_many_assets = SnapshotStore(tmp_path, FixtureClient({
        "a.png": b"1", "b.png": b"2", "c.png": b"3",
    }))  # type: ignore[arg-type]
    with pytest.raises(GitHubError, match="asset metadata budget") as caught:
        too_many_assets.import_repository("https://github.com/example/demo", None, SESSION)
    assert caught.value.status == 413


def test_large_assets_do_not_consume_source_file_or_byte_budgets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from importtrail.github import snapshots

    monkeypatch.setattr(snapshots, "_MAX_FILES", 2)
    monkeypatch.setattr(snapshots, "_MAX_TOTAL_BYTES", 100)
    big_image = b"x" * 325_337
    files = {
        "src/index.ts": b"export const ok = 1;\n",
        **{f"docs/images/shot-{i}.png": big_image for i in range(5)},
    }
    client = FixtureClient(files)
    store = SnapshotStore(tmp_path, client)  # type: ignore[arg-type]

    snapshot = store.import_repository("https://github.com/example/demo", None, SESSION)

    assert snapshot.file_count == 1
    assert sum("/git/blobs/" in path for path in client.calls) == 1
    assert analyze_repository(snapshot.root).files[0].path == "src/index.ts"


def test_asset_path_collisions_and_traversal_still_rejected(tmp_path: Path) -> None:
    collision = SnapshotStore(tmp_path, FixtureClient({
        "docs/images/A.png": b"1", "docs/images/a.png": b"2",
    }))  # type: ignore[arg-type]
    with pytest.raises(GitHubError, match="collisions"):
        collision.import_repository("https://github.com/example/demo", None, SESSION)

    traversal = SnapshotStore(tmp_path, FixtureClient({"../escape.png": b"1"}))  # type: ignore[arg-type]
    with pytest.raises(GitHubError, match="Unsafe"):
        traversal.import_repository("https://github.com/example/demo", None, SESSION)

