"""Copy the built React Studio bundle into src/importtrail/api/static/."""

from __future__ import annotations

from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = ROOT / "frontend" / "dist"
DEFAULT_TARGET = ROOT / "src" / "importtrail" / "api" / "static"


def stage_frontend(source: Path = DEFAULT_SOURCE, target: Path = DEFAULT_TARGET) -> int:
    """Validate and mirror built frontend assets into the Python package."""
    index_file = source / "index.html"
    assets_dir = source / "assets"
    if not index_file.is_file():
        raise SystemExit(f"ERROR: Missing built frontend entrypoint: {index_file}")
    js_files = sorted(assets_dir.glob("*.js")) if assets_dir.is_dir() else []
    if not js_files:
        raise SystemExit(f"ERROR: Missing built JavaScript assets under: {assets_dir}")

    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)

    staged_files = [path for path in target.rglob("*") if path.is_file()]
    print(f"Staged {len(staged_files)} frontend files into {target}")
    return len(staged_files)


def main() -> int:
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SOURCE
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_TARGET
    stage_frontend(source, target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
