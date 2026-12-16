"""Typed, deterministic models for potential static change impact."""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class AffectedFile:
    """A dependent file and one shortest chain from the changed file."""

    path: str
    distance: int
    chain: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-safe file impact data."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ImpactReport:
    """Potential static dependents of one changed source file.

    Chains run from the changed file outward. Each step reverses an existing
    importer-to-dependency graph edge. The report does not claim runtime use.
    """

    root: str
    changed_file: str
    direct_dependents: tuple[str, ...]
    indirect_dependents: tuple[str, ...]
    affected_files: tuple[AffectedFile, ...]

    @property
    def direct_count(self) -> int:
        """Number of files one reverse edge away."""
        return len(self.direct_dependents)

    @property
    def indirect_count(self) -> int:
        """Number of files two or more reverse edges away."""
        return len(self.indirect_dependents)

    @property
    def total_count(self) -> int:
        """Total unique affected source files."""
        return len(self.affected_files)

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-safe report."""
        return {
            "root": self.root,
            "changed_file": self.changed_file,
            "direct_dependents": list(self.direct_dependents),
            "indirect_dependents": list(self.indirect_dependents),
            "affected_files": [item.to_dict() for item in self.affected_files],
            "direct_count": self.direct_count,
            "indirect_count": self.indirect_count,
            "total_count": self.total_count,
        }
