"""Tests for the additive analysis CLI."""

import json
from pathlib import Path

import pytest

from importtrail.analysis_cli import main


def test_analysis_cli_emits_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "main.js").write_text("import 'pkg';", encoding="utf-8")

    assert main([str(tmp_path)]) == 0
    report = json.loads(capsys.readouterr().out)

    assert report["files"][0]["path"] == "main.js"
    assert report["dependencies"][0]["target"] == "pkg"


def test_analysis_cli_reports_invalid_root(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main([str(tmp_path / "missing")])

    assert error.value.code == 2
    assert "not a directory" in capsys.readouterr().err
