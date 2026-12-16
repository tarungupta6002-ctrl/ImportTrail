"""Behavioral tests for potential static change impact."""

import json
from pathlib import Path

import pytest

from importtrail import analyze_impact
from importtrail.impact import UnscannedFileError


def _write(root: Path, name: str, content: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_reverse_bfs_reports_direct_indirect_and_stable_shortest_chains(tmp_path: Path) -> None:
    _write(tmp_path, "base.ts", "import './utility';")
    _write(tmp_path, "utility.ts", "")
    _write(tmp_path, "a.ts", "import './base';")
    _write(tmp_path, "b.ts", "import './base';")
    _write(tmp_path, "c.ts", "import './b';\nimport './a';")
    _write(tmp_path, "d.ts", "import './c';")

    report = analyze_impact(tmp_path, "base.ts")

    assert report.direct_dependents == ("a.ts", "b.ts")
    assert report.indirect_dependents == ("c.ts", "d.ts")
    assert [(item.path, item.distance, item.chain) for item in report.affected_files] == [
        ("a.ts", 1, ("base.ts", "a.ts")),
        ("b.ts", 1, ("base.ts", "b.ts")),
        ("c.ts", 2, ("base.ts", "a.ts", "c.ts")),
        ("d.ts", 3, ("base.ts", "a.ts", "c.ts", "d.ts")),
    ]
    assert (report.direct_count, report.indirect_count, report.total_count) == (2, 2, 4)
    assert "utility.ts" not in {item.path for item in report.affected_files}
    assert json.loads(json.dumps(report.to_dict()))["affected_files"][2]["chain"] == [
        "base.ts", "a.ts", "c.ts"
    ]


def test_cycle_and_self_import_terminate_without_counting_changed_file(tmp_path: Path) -> None:
    _write(tmp_path, "a.js", "import './a';\nimport './b';")
    _write(tmp_path, "b.js", "import './a';")
    _write(tmp_path, "c.js", "import './b';")

    report = analyze_impact(tmp_path, "a.js")

    assert report.direct_dependents == ("b.js",)
    assert report.indirect_dependents == ("c.js",)
    assert report.total_count == 2


def test_external_assets_unresolved_and_ambiguous_imports_add_no_impact(tmp_path: Path) -> None:
    _write(tmp_path, "base.ts", "")
    _write(tmp_path, "main.ts", "import 'pkg';\nimport './missing';\nimport './style.css';")
    (tmp_path / "style.css").write_text("", encoding="utf-8")
    _write(tmp_path, "other.ts", "import './main';")

    assert analyze_impact(tmp_path, "base.ts").total_count == 0
    assert analyze_impact(tmp_path, "main.ts").direct_dependents == ("other.ts",)


def test_exclusion_removes_file_from_impact_inventory(tmp_path: Path) -> None:
    _write(tmp_path, "base.ts", "")
    _write(tmp_path, "consumer.ts", "import './base';")

    assert analyze_impact(tmp_path, "base.ts", exclude=["consumer.ts"]).total_count == 0
    with pytest.raises(UnscannedFileError, match="not a scanned source file"):
        analyze_impact(tmp_path, "consumer.ts", exclude=["consumer.ts"])


@pytest.mark.parametrize("file", ["../outside.ts", "/absolute.ts", "C:/outside.ts", "src\\file.ts", "a//b.ts", "a/./b.ts", ""])
def test_rejects_noncanonical_or_outside_file_paths(tmp_path: Path, file: str) -> None:
    _write(tmp_path, "valid.ts", "")

    with pytest.raises(ValueError, match="root-relative"):
        analyze_impact(tmp_path, file)


def test_rejects_unscanned_file(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("not source", encoding="utf-8")

    with pytest.raises(UnscannedFileError):
        analyze_impact(tmp_path, "note.txt")
