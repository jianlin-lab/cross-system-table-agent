"""Public API for the cross-system table engine.

The desktop service and tests should import from this module rather than
depending on internal file layout.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .diff import (
    CellChange,
    DiffEngine,
    DiffResult,
    DiffStats,
    RowChange,
    TypeChange,
    compute_diff,
)
from .date_formats import DateFormatError, normalize_date_format
from .exporter import (
    ExportError,
    ExportResult,
    ExportVerificationError,
    Exporter,
    SourceOverwriteError,
    export_dataframe,
    export_workbook,
)
from .models import ColumnSchema, SheetData, SheetSchema, WorkbookData, WorkbookSchema
from .operations import (
    OperationAudit,
    OperationError,
    OperationResult,
    OperationsEngine,
    apply_operations,
)
from .reader import (
    SpreadsheetReadError,
    SpreadsheetReader,
    UnsupportedSpreadsheetError,
)
from .schema import (
    HeaderDetection,
    HeaderDetector,
    SchemaAnalyzer,
    infer_series_type,
    scalar_kind,
    schema_signature,
)
from .validation import (
    ColumnRule,
    ValidationEngine,
    ValidationIssue,
    ValidationReport,
    ValidationSpec,
    validate_dataframe,
)


def read_workbook(path: str | Path, **kwargs: Any) -> WorkbookData:
    """Read an XLSX/XLS/CSV source without modifying it."""

    return SpreadsheetReader().read(path, **kwargs)


def analyze_schema(
    data: WorkbookData | SheetData | pd.DataFrame,
    *,
    sheet_name: str = "Sheet1",
    header_row: int | None = 0,
    header_confidence: float = 1.0,
    sample_size: int = 8,
) -> WorkbookSchema | SheetSchema:
    """Analyze either a whole workbook or a single dataframe/sheet."""

    analyzer = SchemaAnalyzer(sample_size=sample_size)
    if isinstance(data, WorkbookData):
        return analyzer.analyze(data)
    return analyzer.analyze_sheet(
        data,
        sheet_name=sheet_name,
        header_row=header_row,
        header_confidence=header_confidence,
    )


__all__ = [
    "CellChange",
    "ColumnRule",
    "ColumnSchema",
    "DiffEngine",
    "DiffResult",
    "DiffStats",
    "DateFormatError",
    "ExportError",
    "ExportResult",
    "ExportVerificationError",
    "Exporter",
    "HeaderDetection",
    "HeaderDetector",
    "OperationAudit",
    "OperationError",
    "OperationResult",
    "OperationsEngine",
    "RowChange",
    "SchemaAnalyzer",
    "SheetData",
    "SheetSchema",
    "SourceOverwriteError",
    "SpreadsheetReadError",
    "SpreadsheetReader",
    "TypeChange",
    "UnsupportedSpreadsheetError",
    "ValidationEngine",
    "ValidationIssue",
    "ValidationReport",
    "ValidationSpec",
    "WorkbookData",
    "WorkbookSchema",
    "analyze_schema",
    "apply_operations",
    "compute_diff",
    "export_dataframe",
    "export_workbook",
    "infer_series_type",
    "normalize_date_format",
    "read_workbook",
    "scalar_kind",
    "schema_signature",
    "validate_dataframe",
]
