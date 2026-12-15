"""Tests for the public command line entry point."""

import json
from pathlib import Path

import pytest

from importtrail.cli import main


def test_cli_prints_json_and_applies_exclusions(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "keep.js").write_text("", encoding="utf-8")
    (tmp_path / "skip.test.ts").write_text("", encoding="utf-8")

    assert main([str(tmp_path), "--exclude", "*.test.ts"]) == 0
    assert json.loads(capsys.readouterr().out) == ["keep.js"]


def test_cli_reports_invalid_root(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main([str(tmp_path / "missing")])

    assert error.value.code == 2
    assert "not a directory" in capsys.readouterr().err
