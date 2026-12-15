"""Behavioral tests for repository discovery."""

from pathlib import Path

import pytest

from importtrail.scanner import scan_repository


def _touch(root: Path, relative: str) -> None:
    """Create a sample file below the test repository."""
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("// test\n", encoding="utf-8")


def test_finds_supported_files_in_stable_order(tmp_path: Path) -> None:
    for name in (
        "z.tsx", "a.js", "nested/b.jsx", "nested/c.mjs", "nested/d.cjs",
        "nested/e.ts", "nested/f.mts", "nested/g.cts", "ignore.py", "nested/no.txt",
    ):
        _touch(tmp_path, name)

    assert [path.as_posix() for path in scan_repository(tmp_path)] == [
        "a.js", "nested/b.jsx", "nested/c.mjs", "nested/d.cjs",
        "nested/e.ts", "nested/f.mts", "nested/g.cts", "z.tsx",
    ]


@pytest.mark.parametrize(
    "directory", [
        ".git", ".venv", "node_modules", "dist", "build", "coverage", ".next", ".nuxt",
        ".pytest_cache", "__pycache__", ".mypy_cache", ".ruff_cache",
    ]
)
def test_skips_generated_directories_at_any_depth(tmp_path: Path, directory: str) -> None:
    _touch(tmp_path, f"nested/{directory}/hidden.ts")
    _touch(tmp_path, "nested/visible.ts")

    assert scan_repository(tmp_path) == [Path("nested/visible.ts")]


def test_user_exclusions_match_relative_paths_and_names(tmp_path: Path) -> None:
    for name in ("src/main.ts", "src/main.test.ts", "generated/api.ts", "other/api.ts"):
        _touch(tmp_path, name)

    assert scan_repository(tmp_path, ["generated", "*.test.ts"]) == [
        Path("other/api.ts"), Path("src/main.ts")
    ]


def test_file_exclusion_by_relative_path(tmp_path: Path) -> None:
    _touch(tmp_path, "src/keep.js")
    _touch(tmp_path, "src/drop.js")

    assert scan_repository(tmp_path, ["src/drop.js"]) == [Path("src/keep.js")]


def test_rejects_missing_root_and_regular_file(tmp_path: Path) -> None:
    regular_file = tmp_path / "file.ts"
    _touch(tmp_path, "file.ts")

    with pytest.raises(ValueError, match="not a directory"):
        scan_repository(tmp_path / "missing")
    with pytest.raises(ValueError, match="not a directory"):
        scan_repository(regular_file)


def test_skips_symlinked_files_and_directories(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    _touch(outside, "target.ts")
    repository = tmp_path / "repo"
    repository.mkdir()
    _touch(repository, "real.ts")
    try:
        (repository / "linked.ts").symlink_to(outside / "target.ts")
        (repository / "linked_dir").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Creating symlinks is unavailable on this system")

    assert scan_repository(repository) == [Path("real.ts")]
