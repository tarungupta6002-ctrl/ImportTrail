"""Find potential change impact using the existing dependency graph."""

from collections import deque
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

from importtrail.analysis import analyze_repository
from importtrail.impact_models import AffectedFile, ImpactReport


class UnscannedFileError(ValueError):
    """The requested file is inside the repository but absent from the scan."""


def _validate_changed_file(root: Path, changed_file: str | Path) -> str:
    """Accept only canonical root-relative POSIX source paths within *root*."""
    value = changed_file.as_posix() if isinstance(changed_file, Path) else changed_file
    path = PurePosixPath(value)
    if (
        not value or path.is_absolute() or "\\" in value or ":" in value
        or "\x00" in value or value != path.as_posix()
        or any(part in (".", "..") for part in value.split("/"))
    ):
        raise ValueError("Changed file must be a root-relative source path")
    try:
        candidate = (root / value).resolve(strict=False)
    except RuntimeError as error:
        raise ValueError(f"Changed file could not be resolved: {value}") from error
    if not candidate.is_relative_to(root):
        raise ValueError("Changed file is outside the repository")
    return value


def analyze_impact(
    root: Path | str, changed_file: str | Path, exclude: Iterable[str] = ()
) -> ImpactReport:
    """Return direct and indirect source files that depend on *changed_file*.

    The graph stores importer -> dependency edges. Traversing predecessors is
    the reverse direction needed for potential impact. Breadth-first search
    yields shortest chains; sorted neighbors choose a stable chain on ties.
    """
    repository = Path(root).resolve(strict=True)
    if not repository.is_dir():
        raise ValueError(f"Repository root is not a directory: {repository}")
    changed = _validate_changed_file(repository, changed_file)
    result = analyze_repository(repository, exclude)
    if changed not in result.graph or result.graph.nodes[changed].get("kind") != "file":
        raise UnscannedFileError(f"Changed file is not a scanned source file: {changed}")

    queue = deque([changed])
    chains: dict[str, tuple[str, ...]] = {changed: (changed,)}
    while queue:
        current = queue.popleft()
        for dependent in sorted(result.graph.predecessors(current)):
            if result.graph.nodes[dependent].get("kind") != "file" or dependent in chains:
                continue
            chains[dependent] = (*chains[current], dependent)
            queue.append(dependent)

    affected = tuple(
        AffectedFile(path, len(chain) - 1, chain)
        for path, chain in sorted(
            ((path, chain) for path, chain in chains.items() if path != changed),
            key=lambda item: (len(item[1]), item[0]),
        )
    )
    return ImpactReport(
        root=str(repository),
        changed_file=changed,
        direct_dependents=tuple(item.path for item in affected if item.distance == 1),
        indirect_dependents=tuple(item.path for item in affected if item.distance > 1),
        affected_files=affected,
    )
