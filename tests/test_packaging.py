"""Packaging, bundled Studio resolution, and serve --port regression tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import tarfile
import zipfile

import pytest
from fastapi.testclient import TestClient

from importtrail import __version__
from importtrail.api import app as api_app
from importtrail.api import serve as api_serve
from importtrail.rag import llm as rag_llm

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script(name: str):
    path = _REPO_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("url", ["/", "/index.html"])
def test_studio_revalidates_entry_page_after_deploy(tmp_path: Path, url: str) -> None:
    entry = tmp_path / "index.html"
    entry.write_text('<script src="/assets/app-old.js"></script>', encoding="utf-8")
    client = TestClient(api_app._StudioFiles(directory=tmp_path, html=True))
    policy = "no-cache, must-revalidate"

    first = client.get(url)
    assert first.status_code == 200
    assert first.headers["cache-control"] == policy
    assert client.head(url).headers["cache-control"] == policy

    validator = {"If-None-Match": first.headers["etag"]}
    unchanged = client.get(url, headers=validator)
    assert unchanged.status_code == 304
    assert unchanged.headers["cache-control"] == policy

    entry.write_text('<script src="/assets/app-updated.js"></script>', encoding="utf-8")
    updated = client.get(url, headers=validator)
    assert updated.status_code == 200
    assert updated.headers["cache-control"] == policy
    assert "app-updated.js" in updated.text


def test_studio_entry_cache_policy_excludes_assets(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "app-Ab123456.js").write_text("export {};", encoding="utf-8")
    client = TestClient(api_app._StudioFiles(directory=tmp_path, html=True))
    response = client.get("/assets/app-Ab123456.js")
    assert response.status_code == 200
    assert "no-cache" not in response.headers.get("cache-control", "")


def test_resolve_static_dir_prefers_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    override = tmp_path / "custom-static"
    override.mkdir()
    (override / "index.html").write_text("<!doctype html>", encoding="utf-8")

    monkeypatch.setenv("IMPORTTRAIL_STATIC_DIR", str(override))
    assert api_app._resolve_static_dir() == override


def test_resolve_static_dir_does_not_fallback_when_env_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IMPORTTRAIL_STATIC_DIR", str(tmp_path / "does-not-exist"))
    assert api_app._resolve_static_dir() is None


def test_resolve_static_dir_uses_bundled_assets_when_env_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_app_file = tmp_path / "api" / "app.py"
    bundled = tmp_path / "api" / "static"
    bundled.mkdir(parents=True)
    fake_app_file.write_text("", encoding="utf-8")
    (bundled / "index.html").write_text("<!doctype html>", encoding="utf-8")

    monkeypatch.delenv("IMPORTTRAIL_STATIC_DIR", raising=False)
    monkeypatch.setattr(api_app, "__file__", str(fake_app_file))
    assert api_app._resolve_static_dir() == bundled


def test_serve_defaults_and_port_override(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[str, str, int]] = []
    monkeypatch.setattr(
        api_serve.uvicorn,
        "run",
        lambda target, *, host, port: captured.append((target, host, port)),
    )
    monkeypatch.delenv("IMPORTTRAIL_HOST", raising=False)
    monkeypatch.delenv("IMPORTTRAIL_PORT", raising=False)
    monkeypatch.delenv("IMPORTTRAIL_WORKERS", raising=False)

    api_serve.main()
    monkeypatch.setenv("IMPORTTRAIL_PORT", "8123")
    api_serve.main()
    api_serve.main(port=9009)

    assert captured == [
        ("importtrail.api.app:app", "127.0.0.1", 8000),
        ("importtrail.api.app:app", "127.0.0.1", 8123),
        ("importtrail.api.app:app", "127.0.0.1", 9009),
    ]

    with pytest.raises(ValueError, match="1 and 65535"):
        api_serve.main(port=0)


def test_llm_user_agent_matches_package_version() -> None:
    assert rag_llm._USER_AGENT == f"ImportTrail/{__version__}"


def test_stage_frontend_validates_and_copies_assets(tmp_path: Path) -> None:
    stage = _load_script("stage_frontend.py")
    src = tmp_path / "dist"
    dst = tmp_path / "static"

    with pytest.raises(SystemExit):
        stage.stage_frontend(src, dst)

    src.mkdir()
    (src / "index.html").write_text("<!doctype html>", encoding="utf-8")
    with pytest.raises(SystemExit):
        stage.stage_frontend(src, dst)

    assets = src / "assets"
    assets.mkdir()
    (assets / "index-abc.js").write_text("console.log('ok');", encoding="utf-8")
    count = stage.stage_frontend(src, dst)

    assert count == 2
    assert (dst / "index.html").is_file()
    assert (dst / "assets" / "index-abc.js").is_file()


def test_verify_dist_accepts_valid_and_rejects_bad_archives(tmp_path: Path) -> None:
    verify = _load_script("verify_dist.py")
    dist = tmp_path / "dist"
    dist.mkdir()

    wheel = dist / "importtrail-0.6.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as zf:
        zf.writestr("importtrail/api/static/index.html", "<!doctype html>")
        zf.writestr("importtrail/api/static/assets/app.js", "export {};")

    sdist = dist / "importtrail-0.6.0.tar.gz"
    sample = tmp_path / "sample.txt"
    sample.write_text("ok", encoding="utf-8")
    with tarfile.open(sdist, "w:gz") as tf:
        tf.add(sample, arcname="importtrail-0.6.0/src/importtrail/api/static/index.html")
        tf.add(sample, arcname="importtrail-0.6.0/src/importtrail/api/static/assets/app.js")

    verify.verify_dist(dist, version="0.6.0")

    bad_wheel = tmp_path / "bad"
    bad_wheel.mkdir()
    with zipfile.ZipFile(bad_wheel / wheel.name, "w") as zf:
        zf.writestr("importtrail/api/static/index.html", "<!doctype html>")
        zf.writestr("importtrail/api/static/assets/app.js", "export {};")
        zf.writestr("importtrail/.env", "SECRET=no")
    with tarfile.open(bad_wheel / sdist.name, "w:gz") as tf:
        tf.add(sample, arcname="importtrail-0.6.0/src/importtrail/api/static/index.html")
        tf.add(sample, arcname="importtrail-0.6.0/src/importtrail/api/static/assets/app.js")

    with pytest.raises(SystemExit):
        verify.verify_dist(bad_wheel, version="0.6.0")
