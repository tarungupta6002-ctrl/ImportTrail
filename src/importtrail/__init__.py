"""Public SDK for local repository scanning and dependency analysis."""

from importlib.metadata import PackageNotFoundError, version

from importtrail.analysis import analyze_repository
from importtrail.cycles import CycleReport, find_cycles
from importtrail.export import export_graph, graph_to_dict
from importtrail.impact import analyze_impact
from importtrail.impact_models import AffectedFile, ImpactReport
from importtrail.models import AnalysisResult, Dependency, Diagnostic, ExportRecord, FileRecord, ImportRecord
from importtrail.scanner import DEFAULT_EXCLUDED_DIRS, SOURCE_EXTENSIONS, scan_repository

try:
    __version__ = version("importtrail")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [
    "AffectedFile", "AnalysisResult", "CycleReport", "DEFAULT_EXCLUDED_DIRS", "Dependency",
    "Diagnostic", "ExportRecord", "FileRecord", "ImpactReport", "ImportRecord",
    "SOURCE_EXTENSIONS", "__version__", "analyze_impact", "analyze_repository",
    "export_graph", "find_cycles", "graph_to_dict", "scan_repository",
]
