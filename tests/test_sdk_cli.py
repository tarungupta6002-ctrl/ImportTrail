"""CLI contracts for human reports, JSON, errors, and legacy entry points."""

import json
from pathlib import Path

from typer.testing import CliRunner

from importtrail import __version__
from importtrail.sdk_cli.app import app

runner = CliRunner()


def _repository(root: Path) -> None:
    (root / "a.ts").write_text("import './b';\nimport 'react';", encoding="utf-8")
    (root / "b.ts").write_text("import './a';", encoding="utf-8")


def test_help_and_version() -> None:
    help_result = runner.invoke(app, ["--help"])
    assert help_result.exit_code == 0
    for command in ("scan", "analyze", "cycles", "impact", "export", "serve", "ml"):
        assert command in help_result.stdout
    assert runner.invoke(app, ["--version"]).stdout.strip() == __version__


def test_scan_and_analysis_support_plain_json_and_rich_reports(tmp_path: Path) -> None:
    _repository(tmp_path)

    scanned = runner.invoke(app, ["scan", str(tmp_path), "--json"])
    analyzed = runner.invoke(app, ["analyze", str(tmp_path), "--json"])
    rich = runner.invoke(app, ["analyze", str(tmp_path)])

    assert scanned.exit_code == analyzed.exit_code == rich.exit_code == 0
    assert json.loads(scanned.stdout) == ["a.ts", "b.ts"]
    assert json.loads(analyzed.stdout)["dependencies"][0]["target"] == "b.ts"
    assert "Resolved dependencies" in rich.stdout


def test_analysis_json_escapes_unicode_source(tmp_path: Path) -> None:
    (tmp_path / "flèche.ts").write_text("export const arrow = '→';", encoding="utf-8")
    scanned = runner.invoke(app, ["scan", str(tmp_path), "--json"])
    result = runner.invoke(app, ["analyze", str(tmp_path), "--json"])
    assert scanned.exit_code == result.exit_code == 0
    assert "\\u00e8" in scanned.stdout
    assert json.loads(scanned.stdout) == ["flèche.ts"]
    assert "\\u00e8" in result.stdout
    assert json.loads(result.stdout)["files"][0]["path"] == "flèche.ts"


def test_cycles_impact_and_exit_codes(tmp_path: Path) -> None:
    _repository(tmp_path)

    cycles = runner.invoke(app, ["cycles", str(tmp_path), "--json", "--fail-on-cycles"])
    impact = runner.invoke(app, ["impact", str(tmp_path), "a.ts", "--json"])
    invalid = runner.invoke(app, ["impact", str(tmp_path), "../outside.ts", "--json"])

    assert cycles.exit_code == 3
    assert json.loads(cycles.stdout)["cycles"] == [["a.ts", "b.ts"]]
    assert impact.exit_code == 0
    assert json.loads(impact.stdout)["direct_dependents"] == ["b.ts"]
    assert invalid.exit_code == 2
    assert "root-relative" in invalid.stderr
    assert not invalid.stdout


def test_export_formats_and_overwrite_protection(tmp_path: Path) -> None:
    _repository(tmp_path)
    output = tmp_path / "graph.graphml"

    first = runner.invoke(app, ["export", str(tmp_path), "--format", "graphml", "-o", str(output)])
    protected = runner.invoke(app, ["export", str(tmp_path), "--format", "graphml", "-o", str(output)])
    forced = runner.invoke(app, ["export", str(tmp_path), "--format", "graphml", "-o", str(output), "--force"])

    assert first.exit_code == 0 and output.exists()
    assert protected.exit_code == 2 and "already exists" in protected.stderr
    assert forced.exit_code == 0


def test_serve_reuses_loopback_backend(monkeypatch) -> None:
    calls: list[int | None] = []
    monkeypatch.setattr("importtrail.sdk_cli.app.serve_backend",
                        lambda *, port=None: calls.append(port))

    default_result = runner.invoke(app, ["serve"])
    port_result = runner.invoke(app, ["serve", "--port", "9001"])
    invalid_result = runner.invoke(app, ["serve", "--port", "70000"])

    assert default_result.exit_code == 0
    assert port_result.exit_code == 0
    assert invalid_result.exit_code != 0
    assert calls == [None, 9001]
