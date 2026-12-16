"""Real Tree-sitter chunk extraction fixtures."""

from pathlib import Path

import pytest

from importtrail.ml.chunking import chunk_repository


@pytest.mark.parametrize("suffix", [".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts"])
def test_supported_source_chunks_are_deterministic(tmp_path: Path, suffix: str) -> None:
    (tmp_path / f"example{suffix}").write_text("function hello() { return 1; }\n", encoding="utf-8")
    first = chunk_repository(tmp_path)
    assert first == chunk_repository(tmp_path)
    assert [chunk.kind for chunk in first.chunks] == ["module", "function"]
    assert first.chunks[1].start_line == first.chunks[1].end_line == 1
    assert first.chunks[1].name == "hello"


def test_classes_methods_nested_functions_and_exclusions(tmp_path: Path) -> None:
    (tmp_path / "a.ts").write_text(
        "class Box {\n  get() {\n    function inner() { return 1; }\n    return inner();\n  }\n}\n",
        encoding="utf-8",
    )
    (tmp_path / "skip.ts").write_text("function skip() {}", encoding="utf-8")
    report = chunk_repository(tmp_path, exclude=("skip.ts",))
    assert {chunk.name for chunk in report.chunks} == {None, "Box", "get", "inner"}
    assert all(chunk.path == "a.ts" for chunk in report.chunks)
    assert report.to_dict()["chunks"][0]["path"] == "a.ts"


def test_syntax_error_and_empty_file(tmp_path: Path) -> None:
    (tmp_path / "bad.ts").write_text("function broken( {", encoding="utf-8")
    (tmp_path / "empty.js").write_text("", encoding="utf-8")
    report = chunk_repository(tmp_path)
    assert any(item.code == "syntax_error" for item in report.diagnostics)
    assert all(item.path != "empty.js" for item in report.chunks)
