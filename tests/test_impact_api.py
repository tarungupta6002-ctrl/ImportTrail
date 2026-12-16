"""HTTP tests for the change impact endpoint."""

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from importtrail.api.app import app

client = TestClient(app)


def _write(root: Path, name: str, content: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_impact_endpoint_uses_real_reverse_graph(tmp_path: Path) -> None:
    _write(tmp_path, "base.ts", "")
    _write(tmp_path, "direct.ts", "import './base';")
    _write(tmp_path, "indirect.ts", "import './direct';")

    response = client.post("/api/impact", json={"path": str(tmp_path), "file": "base.ts"})

    assert response.status_code == 200
    body = response.json()
    assert body["changed_file"] == "base.ts"
    assert body["direct_dependents"] == ["direct.ts"]
    assert body["indirect_dependents"] == ["indirect.ts"]
    assert body["affected_files"][1]["chain"] == ["base.ts", "direct.ts", "indirect.ts"]
    assert (body["direct_count"], body["indirect_count"], body["total_count"]) == (1, 1, 2)


def test_impact_endpoint_rejects_invalid_and_unscanned_paths(tmp_path: Path) -> None:
    _write(tmp_path, "base.ts", "")
    for file in ("../outside.ts", "C:/outside.ts", "\\outside.ts"):
        assert client.post("/api/impact", json={"path": str(tmp_path), "file": file}).status_code == 422
    assert client.post("/api/impact", json={"path": str(tmp_path), "file": "missing.ts"}).status_code == 404
    assert client.post("/api/impact", json={"path": "relative", "file": "base.ts"}).status_code == 422
    assert client.post("/api/impact", json={"path": str(tmp_path), "file": ""}).status_code == 422


def test_impact_endpoint_honors_exclusions(tmp_path: Path) -> None:
    _write(tmp_path, "base.ts", "")
    _write(tmp_path, "consumer.ts", "import './base';")

    response = client.post(
        "/api/impact", json={"path": str(tmp_path), "file": "base.ts", "exclude": ["consumer.ts"]}
    )

    assert response.status_code == 200
    assert response.json()["total_count"] == 0


def test_impact_endpoint_rejects_self_referential_symlink(tmp_path: Path) -> None:
    link = tmp_path / "loop.ts"
    try:
        link.symlink_to(link.name)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"Creating symlinks is unavailable: {error}")

    response = client.post("/api/impact", json={"path": str(tmp_path), "file": link.name})
    assert response.status_code == 422


def test_impact_endpoint_maps_resolve_loop_to_422(tmp_path: Path, monkeypatch) -> None:
    original = Path.resolve

    def resolve(path: Path, strict: bool = False) -> Path:
        if path.name == "loop.ts":
            raise RuntimeError("Symlink loop")
        return original(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", resolve)
    response = client.post("/api/impact", json={"path": str(tmp_path), "file": "loop.ts"})
    assert response.status_code == 422
    assert "could not be resolved" in response.json()["detail"]
