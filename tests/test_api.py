"""HTTP tests using real temporary source repositories."""

from pathlib import Path

from fastapi.testclient import TestClient

from importtrail.api.app import app

client = TestClient(app)


def _write(root: Path, name: str, content: str) -> None:
    """Create a source file in the temporary repository."""
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_analyze_returns_real_graph_and_diagnostics(tmp_path: Path) -> None:
    _write(tmp_path, "src/a.ts", "import './b';\nimport 'react';\nimport './missing';")
    _write(tmp_path, "src/b.ts", "import './a';")
    _write(tmp_path, "node_modules/hidden.js", "")

    response = client.post("/api/analyze", json={"path": str(tmp_path)})

    assert response.status_code == 200
    body = response.json()
    assert body["root"] == str(tmp_path.resolve())
    assert [node["id"] for node in body["nodes"]] == [
        "package:react", "src/a.ts", "src/b.ts",
    ]
    assert {(edge["source"], edge["target"]) for edge in body["edges"]} == {
        ("src/a.ts", "src/b.ts"), ("src/a.ts", "package:react"),
        ("src/b.ts", "src/a.ts"),
    }
    assert body["cycles"] == [["src/a.ts", "src/b.ts"]]
    assert body["cycles_truncated"] is False
    assert body["diagnostics"][0]["code"] == "unresolved_import"
    assert body["diagnostics"][0]["line"] == 3
    assert all(edge["target"] != "src/missing.ts" for edge in body["edges"])
    assert body["files"][0]["imports"][0]["specifier"] == "./b"


def test_api_honors_scanner_exclusions(tmp_path: Path) -> None:
    _write(tmp_path, "main.js", "import './hidden';")
    _write(tmp_path, "hidden.js", "")

    response = client.post("/api/analyze", json={"path": str(tmp_path), "exclude": ["hidden.js"]})

    assert response.status_code == 200
    body = response.json()
    assert [file["path"] for file in body["files"]] == ["main.js"]
    assert body["diagnostics"][0]["code"] == "unresolved_import"
    assert body["edges"] == []


def test_api_rejects_relative_missing_and_file_paths(tmp_path: Path) -> None:
    regular_file = tmp_path / "file.js"
    regular_file.write_text("", encoding="utf-8")

    for path in ("relative/path", str(tmp_path / "missing"), str(regular_file)):
        response = client.post("/api/analyze", json={"path": path})
        assert response.status_code == 422
        assert "detail" in response.json()


def test_api_rejects_empty_path_and_invalid_payload() -> None:
    assert client.post("/api/analyze", json={"path": ""}).status_code == 422
    assert client.post("/api/analyze", json={"path": 42}).status_code == 422
    assert client.post("/api/analyze", json={"path": "\x00"}).status_code == 422


def test_browser_isolation_headers() -> None:
    response = client.get("/api/health")
    assert response.headers["cross-origin-opener-policy"] == "same-origin"
    assert response.headers["cross-origin-embedder-policy"] == "credentialless"
