"""Verify built wheel and sdist archives include Studio assets and no secrets."""

from __future__ import annotations

from pathlib import Path
import re
import sys
import tarfile
import zipfile

FORBIDDEN_PARTS = {"node_modules", "__pycache__", ".git", ".venv", "venv"}
FORBIDDEN_SUFFIXES = {".pyc", ".pyo", ".pem", ".key", ".sqlite3", ".sqlite3-wal", ".sqlite3-shm"}


def _check_entries(label: str, entries: list[str], *, static_prefix: str) -> None:
    normalized = [entry.replace("\\", "/") for entry in entries]
    index_path = f"{static_prefix}/index.html"
    if index_path not in normalized:
        raise SystemExit(f"ERROR: {label} is missing {index_path}")
    js_pattern = re.compile(rf"^{re.escape(static_prefix)}/assets/.+\.js$")
    if not any(js_pattern.match(entry) for entry in normalized):
        raise SystemExit(f"ERROR: {label} is missing JS bundles under {static_prefix}/assets/")

    bad: list[str] = []
    for entry in normalized:
        parts = entry.split("/")
        name = parts[-1]
        if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
            bad.append(entry)
        elif any(part in FORBIDDEN_PARTS for part in parts):
            bad.append(entry)
        elif any(name.endswith(suffix) for suffix in FORBIDDEN_SUFFIXES):
            bad.append(entry)
    if bad:
        sample = ", ".join(bad[:10])
        raise SystemExit(f"ERROR: {label} contains forbidden files: {sample}")


def verify_dist(dist_dir: Path = Path("dist"), *, version: str | None = None) -> None:
    """Validate the wheel and sdist present in dist_dir."""
    wheels = sorted(dist_dir.glob(f"importtrail-{version}-*.whl" if version else "importtrail-*.whl"))
    sdists = sorted(dist_dir.glob(f"importtrail-{version}.tar.gz" if version else "importtrail-*.tar.gz"))
    if len(wheels) != 1:
        raise SystemExit(f"ERROR: Expected exactly 1 wheel in {dist_dir}, found {len(wheels)}: {wheels}")
    if len(sdists) != 1:
        raise SystemExit(f"ERROR: Expected exactly 1 sdist in {dist_dir}, found {len(sdists)}: {sdists}")

    wheel = wheels[0]
    with zipfile.ZipFile(wheel) as archive:
        wheel_entries = archive.namelist()
    _check_entries(wheel.name, wheel_entries, static_prefix="importtrail/api/static")
    print(f"Verified wheel: {wheel.name} ({len(wheel_entries)} entries, {wheel.stat().st_size:,} bytes)")

    sdist = sdists[0]
    with tarfile.open(sdist, "r:gz") as archive:
        sdist_entries = [member.name for member in archive.getmembers() if member.isfile()]
    top_dir = sdist.name.removesuffix(".tar.gz")
    _check_entries(sdist.name, sdist_entries, static_prefix=f"{top_dir}/src/importtrail/api/static")
    print(f"Verified sdist: {sdist.name} ({len(sdist_entries)} entries, {sdist.stat().st_size:,} bytes)")


def main() -> int:
    dist_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dist")
    version = sys.argv[2] if len(sys.argv) > 2 else None
    verify_dist(dist_dir, version=version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
