"""ML CLI stays optional and returns real AST chunks without model loading."""

import json
from io import StringIO
from pathlib import Path

from rich.console import Console
from typer.testing import CliRunner

from importtrail.ml.models import ModelIdentity
from importtrail.sdk_cli.app import app
import importtrail.sdk_cli.ml as ml_cli


def test_ml_help_and_provider_error(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "a.js").write_text("function one() {}", encoding="utf-8")
    runner = CliRunner()
    assert "ml" in runner.invoke(app, ["--help"]).stdout
    chunks = runner.invoke(app, ["ml", "chunks", str(tmp_path), "--json"])
    assert chunks.exit_code == 0
    assert len(json.loads(chunks.stdout)["chunks"]) == 2

    def unavailable_provider(*args, **kwargs):
        raise RuntimeError("Model unavailable for test")

    monkeypatch.setattr("importtrail.sdk_cli.ml._provider", unavailable_provider)
    search = runner.invoke(app, ["ml", "search", str(tmp_path), "find one", "--json"])
    assert search.exit_code == 2
    assert not search.stdout
    assert "Model unavailable for test" in search.stderr


def test_ml_json_escapes_unicode_for_windows_console(tmp_path: Path) -> None:
    (tmp_path / "unicode.ts").write_text("const arrow = '→';", encoding="utf-8")
    result = CliRunner().invoke(app, ["ml", "chunks", str(tmp_path), "--json"])
    assert result.exit_code == 0
    assert "\\u2192" in result.stdout
    assert json.loads(result.stdout)["chunks"][0]["text"] == "const arrow = '→';"


def test_ml_commands_use_real_chunks_and_one_search_scan(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "a.ts").write_text("import './b'; function alpha() { return 1; }", encoding="utf-8")
    (tmp_path / "b.ts").write_text("function beta() { return 2; }", encoding="utf-8")
    (tmp_path / "skip.ts").write_text("function skip() {}", encoding="utf-8")

    class FakeProvider:
        identity = ModelIdentity("fake-code", "r1")

        def encode(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] if "alpha" in text else [0.0, 1.0] for text in texts]

    monkeypatch.setattr(ml_cli, "_provider", lambda *args: FakeProvider())
    scan = ml_cli.scan_repository
    calls = []

    def counted_scan(root: Path, exclude):
        calls.append(tuple(exclude))
        return scan(root, exclude)

    monkeypatch.setattr(ml_cli, "scan_repository", counted_scan)
    runner = CliRunner()
    common = [str(tmp_path), "--exclude", "skip.ts", "--json"]
    searched = runner.invoke(app, ["ml", "search", str(tmp_path), "alpha", *common[1:]])
    assert searched.exit_code == 0
    search_data = json.loads(searched.stdout)
    assert calls == [("skip.ts",)]
    assert search_data["model"] == "fake-code"
    assert {hit["chunk"]["path"] for hit in search_data["hits"]} == {"a.ts", "b.ts"}
    assert next(hit for hit in search_data["hits"] if hit["chunk"]["path"] == "a.ts")["graph_context"]["imports"] == ["b.ts"]

    similar = runner.invoke(app, ["ml", "similar", *common])
    clustered = runner.invoke(app, ["ml", "cluster", *common, "--count", "2"])
    anomalies = runner.invoke(app, ["ml", "anomalies", *common])
    assert similar.exit_code == clustered.exit_code == anomalies.exit_code == 0
    assert "pairs" in json.loads(similar.stdout)
    assert len(json.loads(clustered.stdout)["clusters"]) == 2
    assert json.loads(anomalies.stdout)["experimental"] is True


def test_emit_accepts_an_arbitrary_title_with_explicit_columns(monkeypatch) -> None:
    output = StringIO()
    monkeypatch.setattr(ml_cli, "console", Console(file=output, force_terminal=False, width=80))
    ml_cli._emit({}, False, "Other", ("Value",), [("ok",)])
    assert "Other" in output.getvalue()
    assert "ok" in output.getvalue()
