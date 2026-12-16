"""Tests for shared, deterministic cycle reporting."""

import json
from pathlib import Path

import pytest

from importtrail import analyze_repository, find_cycles


def test_cycles_are_local_canonical_and_json_safe(tmp_path: Path) -> None:
    (tmp_path / "z.js").write_text("import './a';\nimport 'pkg';", encoding="utf-8")
    (tmp_path / "a.js").write_text("import './z';", encoding="utf-8")

    result = find_cycles(analyze_repository(tmp_path))

    assert result.cycles == (("a.js", "z.js"),)
    assert result.truncated is False
    assert json.loads(json.dumps(result.to_dict())) == {
        "cycles": [["a.js", "z.js"]], "truncated": False,
    }


def test_cycle_limit_and_validation(tmp_path: Path) -> None:
    (tmp_path / "a.js").write_text("import './b';\nimport './c';", encoding="utf-8")
    (tmp_path / "b.js").write_text("import './a';", encoding="utf-8")
    (tmp_path / "c.js").write_text("import './a';", encoding="utf-8")
    analysis = analyze_repository(tmp_path)

    assert len(find_cycles(analysis, limit=1).cycles) == 1
    assert find_cycles(analysis, limit=1).truncated is True
    with pytest.raises(ValueError, match="positive"):
        find_cycles(analysis, limit=0)
