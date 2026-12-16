"""Regression tests for local non-code imports."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from importtrail import analyze_repository
from importtrail.api.app import app


@pytest.mark.parametrize(
    "name", ["styles.css", "theme.scss", "icon.svg", "image.png", "data.json", "font.woff2", "module.wasm"]
)
def test_existing_assets_are_recorded_without_code_edges(tmp_path: Path, name: str) -> None:
    (tmp_path / name).write_bytes(b"asset")
    (tmp_path / "main.ts").write_text(f"import './{name}';", encoding="utf-8")

    result = analyze_repository(tmp_path)
    occurrence = result.files[0].imports[0]

    assert occurrence.specifier == f"./{name}"
    assert occurrence.source == "main.ts"
    assert occurrence.line == 1
    assert occurrence.resolution == "asset"
    assert occurrence.target == name
    assert not result.dependencies
    assert not result.diagnostics
    assert result.graph.out_degree("main.ts") == 0


def test_asset_query_preserves_original_specifier(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "main.ts").write_text("import text from './note.txt?raw';", encoding="utf-8")

    occurrence = analyze_repository(tmp_path).files[0].imports[0]

    assert occurrence.specifier == "./note.txt?raw"
    assert occurrence.resolution == "asset"
    assert occurrence.target == "note.txt"


def test_missing_or_unsupported_assets_remain_unresolved(tmp_path: Path) -> None:
    (tmp_path / "document.pdf").write_bytes(b"pdf")
    (tmp_path / "main.ts").write_text(
        "import './missing.css';\nimport './document.pdf';", encoding="utf-8"
    )

    result = analyze_repository(tmp_path)

    assert [item.resolution for item in result.files[0].imports] == ["unresolved", "unresolved"]
    assert [item.code for item in result.diagnostics] == ["unresolved_import", "unresolved_import"]
    assert not result.dependencies


def test_existing_source_import_still_creates_edge(tmp_path: Path) -> None:
    (tmp_path / "helper.ts").write_text("export const helper = true;", encoding="utf-8")
    (tmp_path / "main.ts").write_text("import './helper';", encoding="utf-8")

    result = analyze_repository(tmp_path)

    assert result.files[-1].imports[0].resolution == "local"
    assert result.graph.has_edge("main.ts", "helper.ts")


def test_api_serializes_asset_without_graph_edge(tmp_path: Path) -> None:
    (tmp_path / "styles.css").write_text("body {}", encoding="utf-8")
    (tmp_path / "main.ts").write_text("import './styles.css';", encoding="utf-8")

    response = TestClient(app).post("/api/analyze", json={"path": str(tmp_path)})

    assert response.status_code == 200
    body = response.json()
    assert body["files"][0]["imports"][0]["resolution"] == "asset"
    assert body["files"][0]["imports"][0]["target"] == "styles.css"
    assert body["edges"] == []
    assert body["diagnostics"] == []
