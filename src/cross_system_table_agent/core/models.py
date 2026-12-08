"""Core data models shared by the spreadsheet engine.

The models deliberately avoid GUI or LLM dependencies.  They are small,
serialisable records that can be persisted by the workflow layer and consumed
by a desktop UI without holding an Excel file handle open.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd


def _json_value(value: Any) -> Any:
    """Convert common dataframe scalar values to JSON-friendly values."""

    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_value(item) for item in value]
    if value is None or value is pd.NA:
        return None
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    return value


@dataclass(slots=True)
class SheetData:
    """A logical table read from one workbook sheet (or a CSV file)."""

    name: str
    dataframe: pd.DataFrame
    header_row: int | None
    header_confidence: float
    original_headers: list[Any] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def row_count(self) -> int:
        return len(self.dataframe)

    @property
    def column_count(self) -> int:
        return len(self.dataframe.columns)

    def copy(self, *, deep: bool = True) -> "SheetData":
        return SheetData(
            name=self.name,
            dataframe=self.dataframe.copy(deep=deep),
            header_row=self.header_row,
            header_confidence=self.header_confidence,
            original_headers=list(self.original_headers),
            warnings=list(self.warnings),
        )

    def to_dict(self, *, include_data: bool = False, max_rows: int = 100) -> dict[str, Any]:
        result: dict[str, Any] = {
            "name": self.name,
            "header_row": self.header_row,
            "header_confidence": self.header_confidence,
            "original_headers": [_json_value(value) for value in self.original_headers],
            "row_count": self.row_count,
            "column_count": self.column_count,
            "columns": [str(column) for column in self.dataframe.columns],
            "warnings": list(self.warnings),
        }
        if include_data:
            result["records"] = [
                {str(key): _json_value(value) for key, value in row.items()}
                for row in self.dataframe.head(max_rows).to_dict(orient="records")
            ]
            result["truncated"] = len(self.dataframe) > max_rows
        return result


@dataclass(slots=True)
class WorkbookData:
    """An in-memory, detached representation of a source file.

    ``source_path`` is informational and is also used by :class:`Exporter` to
    make overwriting the original file impossible.
    """

    source_path: Path
    file_format: str
    sheets: "OrderedDict[str, SheetData]"
    encoding: str | None = None
    delimiter: str | None = None
    file_size: int = 0
    sha256: str = ""
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.source_path = Path(self.source_path).resolve()

    def get_sheet(self, name: str | None = None) -> SheetData:
        if not self.sheets:
            raise KeyError("Workbook contains no sheets")
        if name is None:
            return next(iter(self.sheets.values()))
        try:
            return self.sheets[name]
        except KeyError as exc:
            raise KeyError(f"Unknown sheet {name!r}; available: {list(self.sheets)}") from exc

    def frames(self, *, copy: bool = True) -> "OrderedDict[str, pd.DataFrame]":
        return OrderedDict(
            (name, sheet.dataframe.copy(deep=True) if copy else sheet.dataframe)
            for name, sheet in self.sheets.items()
        )

    def to_dict(self, *, include_data: bool = False, max_rows: int = 100) -> dict[str, Any]:
        return {
            "source_path": str(self.source_path),
            "file_format": self.file_format,
            "encoding": self.encoding,
            "delimiter": self.delimiter,
            "file_size": self.file_size,
            "sha256": self.sha256,
            "warnings": list(self.warnings),
            "sheets": {
                name: sheet.to_dict(include_data=include_data, max_rows=max_rows)
                for name, sheet in self.sheets.items()
            },
        }


@dataclass(slots=True)
class ColumnSchema:
    name: str
    position: int
    inferred_type: str
    pandas_dtype: str
    nullable: bool
    null_count: int
    null_ratio: float
    unique_count: int
    unique_ratio: float
    sample_values: list[Any]
    type_distribution: dict[str, float]
    inference_confidence: float

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["sample_values"] = [_json_value(value) for value in self.sample_values]
        return result


@dataclass(slots=True)
class SheetSchema:
    sheet_name: str
    header_row: int | None
    header_confidence: float
    row_count: int
    column_count: int
    columns: list[ColumnSchema]
    duplicate_header_names: list[str] = field(default_factory=list)
    empty_header_positions: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def column_names(self) -> list[str]:
        return [column.name for column in self.columns]

    def get_column(self, name: str) -> ColumnSchema:
        for column in self.columns:
            if column.name == name:
                return column
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet_name": self.sheet_name,
            "header_row": self.header_row,
            "header_confidence": self.header_confidence,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "columns": [column.to_dict() for column in self.columns],
            "duplicate_header_names": list(self.duplicate_header_names),
            "empty_header_positions": list(self.empty_header_positions),
            "warnings": list(self.warnings),
        }


@dataclass(slots=True)
class WorkbookSchema:
    source_path: Path
    file_format: str
    sheets: "OrderedDict[str, SheetSchema]"
    sha256: str = ""

    def get_sheet(self, name: str | None = None) -> SheetSchema:
        if not self.sheets:
            raise KeyError("Workbook schema contains no sheets")
        if name is None:
            return next(iter(self.sheets.values()))
        return self.sheets[name]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": str(self.source_path),
            "file_format": self.file_format,
            "sha256": self.sha256,
            "sheets": {name: schema.to_dict() for name, schema in self.sheets.items()},
        }


def coerce_frames(
    data: WorkbookData | SheetData | pd.DataFrame | Mapping[str, pd.DataFrame],
    *,
    default_sheet_name: str = "Sheet1",
) -> "OrderedDict[str, pd.DataFrame]":
    """Normalise supported tabular inputs into an ordered dataframe mapping."""

    if isinstance(data, WorkbookData):
        return data.frames(copy=True)
    if isinstance(data, SheetData):
        return OrderedDict([(data.name, data.dataframe.copy(deep=True))])
    if isinstance(data, pd.DataFrame):
        return OrderedDict([(default_sheet_name, data.copy(deep=True))])
    if isinstance(data, Mapping):
        frames: "OrderedDict[str, pd.DataFrame]" = OrderedDict()
        for name, frame in data.items():
            if not isinstance(frame, pd.DataFrame):
                raise TypeError(f"Sheet {name!r} is not a pandas DataFrame")
            frames[str(name)] = frame.copy(deep=True)
        if not frames:
            raise ValueError("At least one sheet is required")
        return frames
    raise TypeError(f"Unsupported tabular input type: {type(data).__name__}")


def normalise_columns(columns: Iterable[Any]) -> tuple[list[str], list[int], list[str]]:
    """Return safe, unique display names without discarding original columns.

    The second and third return values contain positions of empty headers and
    duplicate base names respectively.
    """

    result: list[str] = []
    empty_positions: list[int] = []
    duplicates: list[str] = []
    counts: dict[str, int] = {}
    for position, value in enumerate(columns):
        if value is None or (isinstance(value, float) and pd.isna(value)):
            base = f"Column_{position + 1}"
            empty_positions.append(position)
        else:
            base = str(value).strip()
            if not base or base.lower().startswith("unnamed:"):
                base = f"Column_{position + 1}"
                empty_positions.append(position)
        count = counts.get(base, 0) + 1
        counts[base] = count
        if count > 1:
            duplicates.append(base)
            name = f"{base}__{count}"
        else:
            name = base
        result.append(name)
    return result, empty_positions, sorted(set(duplicates))
