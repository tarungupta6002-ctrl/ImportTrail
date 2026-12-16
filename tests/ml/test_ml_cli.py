"""ML CLI stays optional and returns real AST chunks without model loading."""

import json
from pathlib import Path

from typer.testing import CliRunner

from importtrail.sdk_cli.app import app


def test_ml_help_and_cache_only_error(tmp_path: Path) -> None:
    (tmp_path / "a.js").write_text("function one() {}", encoding="utf-8")
    runner = CliRunner()
    assert "ml" in runner.invoke(app, ["--help"]).stdout
    chunks = runner.invoke(app, ["ml", "chunks", str(tmp_path), "--json"])
    assert chunks.exit_code == 0
    assert len(json.loads(chunks.stdout)["chunks"]) == 2
    search = runner.invoke(app, ["ml", "search", str(tmp_path), "find one", "--json"])
    assert search.exit_code == 2
    assert not search.stdout
    assert "optional ML extra" in search.stderr or "download requires explicit opt-in" in search.stderr


def test_ml_json_escapes_unicode_for_windows_console(tmp_path: Path) -> None:
    (tmp_path / "unicode.ts").write_text("const arrow = '→';", encoding="utf-8")
    result = CliRunner().invoke(app, ["ml", "chunks", str(tmp_path), "--json"])
    assert result.exit_code == 0
    assert "\\u2192" in result.stdout
    assert json.loads(result.stdout)["chunks"][0]["text"] == "const arrow = '→';"
