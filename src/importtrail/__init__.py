"""Public API for ImportTrail repository scanning and dependency analysis."""

from importtrail.analysis import analyze_repository
from importtrail.models import AnalysisResult, Dependency, Diagnostic, ExportRecord, FileRecord, ImportRecord
from importtrail.scanner import DEFAULT_EXCLUDED_DIRS, SOURCE_EXTENSIONS, scan_repository

__all__ = [
    "AnalysisResult", "DEFAULT_EXCLUDED_DIRS", "Dependency", "Diagnostic", "ExportRecord",
    "FileRecord", "ImportRecord", "SOURCE_EXTENSIONS", "analyze_repository", "scan_repository",
]
