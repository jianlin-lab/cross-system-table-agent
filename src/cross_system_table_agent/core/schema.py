"""Schema analysis and robust header-row detection."""

from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
from datetime import date, datetime
import logging
import math
import re
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .models import (
    ColumnSchema,
    SheetData,
    SheetSchema,
    WorkbookData,
    WorkbookSchema,
    normalise_columns,
)


_LOGGER = logging.getLogger(__name__)
_TRUE_TEXT = {"true", "yes", "y", "是", "真"}
_FALSE_TEXT = {"false", "no", "n", "否", "假"}
_DATE_HINT_RE = re.compile(
    r"^(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})"
    r"(?:[ T]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?(?:Z|[+-]\d{2}:?\d{2})?$"
)
_NUMERIC_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def is_null(value: Any) -> bool:
    if value is None or value is pd.NA:
        return True
    if isinstance(value, str):
        # Codes such as "NA", "NULL" and "None" are legitimate enterprise
        # values in regions, statuses and identifiers.  Only genuinely blank
        # text is normalised as missing; semantic cleanup belongs in an
        # explicit, auditable transformation operation.
        return not value.strip()
    try:
        result = pd.isna(value)
        return bool(result) if not isinstance(result, (np.ndarray, pd.Series)) else False
    except (TypeError, ValueError):
        return False


def scalar_kind(value: Any) -> str:
    """Classify one non-null scalar without aggressively guessing dates."""

    if is_null(value):
        return "null"
    if isinstance(value, (pd.Timestamp, datetime, date, np.datetime64)):
        return "datetime"
    if isinstance(value, (bool, np.bool_)):
        return "boolean"
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return "integer"
    if isinstance(value, (float, np.floating)):
        if math.isfinite(float(value)) and float(value).is_integer():
            return "integer"
        return "float"
    if isinstance(value, str):
        text = value.strip()
        lowered = text.lower()
        if lowered in _TRUE_TEXT | _FALSE_TEXT:
            return "boolean"
        if _NUMERIC_RE.fullmatch(text.replace(",", "")):
            numeric = text.replace(",", "")
            try:
                number = float(numeric)
                return "integer" if number.is_integer() and "." not in numeric and "e" not in lowered else "float"
            except ValueError:
                pass
        if _DATE_HINT_RE.fullmatch(text):
            parsed = pd.to_datetime(pd.Series([text]), errors="coerce", format="mixed").iloc[0]
            if not pd.isna(parsed):
                return "datetime"
        return "string"
    return "string"


def infer_series_type(series: pd.Series) -> tuple[str, dict[str, float], float]:
    """Infer a semantic type and confidence for a potentially mixed column."""

    non_null = series[~series.map(is_null)]
    if non_null.empty:
        return "empty", {}, 1.0

    counts = Counter(scalar_kind(value) for value in non_null.tolist())
    total = sum(counts.values())
    distribution = {kind: round(count / total, 6) for kind, count in sorted(counts.items())}

    numeric_count = counts.get("integer", 0) + counts.get("float", 0)
    if numeric_count == total:
        inferred = "float" if counts.get("float", 0) else "integer"
        return inferred, distribution, 1.0
    if counts.get("datetime", 0) == total:
        return "datetime", distribution, 1.0
    if counts.get("boolean", 0) == total:
        return "boolean", distribution, 1.0
    if counts.get("string", 0) == total:
        return "string", distribution, 1.0

    dominant, dominant_count = counts.most_common(1)[0]
    confidence = dominant_count / total
    # Treat integer/float as one compatible numeric family.
    if dominant in {"integer", "float"} and numeric_count / total >= 0.8:
        inferred = "float" if counts.get("float", 0) else "integer"
        return inferred, distribution, round(numeric_count / total, 6)
    return "mixed", distribution, round(confidence, 6)


@dataclass(slots=True)
class HeaderDetection:
    row: int | None
    confidence: float
    scores: list[float]
    reason: str


class HeaderDetector:
    """Heuristic detector for title rows, blank padding and missing headers."""

    def __init__(self, *, scan_rows: int = 25, minimum_confidence: float = 0.43) -> None:
        self.scan_rows = max(1, scan_rows)
        self.minimum_confidence = minimum_confidence

    def detect(self, raw: pd.DataFrame) -> HeaderDetection:
        if raw.empty or raw.shape[1] == 0:
            return HeaderDetection(None, 0.0, [], "empty sheet")
        limit = min(len(raw), self.scan_rows)
        scores = [self._score_row(raw, position) for position in range(limit)]
        best = max(range(limit), key=scores.__getitem__)
        confidence = max(0.0, min(1.0, scores[best]))
        if self._is_ambiguous_all_string_table(raw, best):
            # There is no defensible structural distinction between
            # ``Name, Department`` and a first data row such as
            # ``Alice, Sales`` when every populated row has the same all-text
            # profile.  Prefer preserving data and request an explicit header
            # override rather than irreversibly dropping the first record.
            conservative_confidence = min(confidence, self.minimum_confidence - 0.01)
            return HeaderDetection(
                None,
                round(max(0.0, conservative_confidence), 6),
                scores,
                "ambiguous all-text rows; generated columns preserve the first row",
            )
        values = [value for value in raw.iloc[best].tolist() if not is_null(value)]
        # A one-cell title across a wide table is not a plausible header.
        coverage = len(values) / max(1, raw.shape[1])
        text_ratio = (
            sum(scalar_kind(value) == "string" for value in values) / len(values)
            if values
            else 0.0
        )
        # A row containing only numeric/date values is data, not a reliable
        # header.  Numeric year headings can still be supplied by the user via
        # an explicit header override in a future import configuration.
        if (
            confidence < self.minimum_confidence
            or (raw.shape[1] > 2 and coverage < 0.35)
            or text_ratio == 0.0
        ):
            return HeaderDetection(
                None,
                round(confidence, 6),
                scores,
                "no sufficiently reliable header; generated column names",
            )
        return HeaderDetection(best, round(confidence, 6), scores, "highest structural header score")

    @staticmethod
    def _is_ambiguous_all_string_table(raw: pd.DataFrame, best: int) -> bool:
        populated = raw.loc[raw.map(is_null).apply(lambda row: not row.all(), axis=1)]
        if len(populated) < 2 or best != 0:
            return False
        width = max(1, raw.shape[1])
        coverages: list[float] = []
        for row in populated.itertuples(index=False, name=None):
            values = [value for value in row if not is_null(value)]
            if not values or any(scalar_kind(value) != "string" for value in values):
                return False
            coverages.append(len(values) / width)
        return max(coverages) - min(coverages) <= 0.10

    def _score_row(self, raw: pd.DataFrame, position: int) -> float:
        row = raw.iloc[position].tolist()
        values = [value for value in row if not is_null(value)]
        width = max(1, raw.shape[1])
        if not values:
            return 0.0
        coverage = len(values) / width
        text_values = [value for value in values if scalar_kind(value) == "string"]
        text_ratio = len(text_values) / len(values)
        normalised = [str(value).strip().casefold() for value in values]
        uniqueness = len(set(normalised)) / len(normalised)
        length_quality = sum(1 for value in normalised if 0 < len(value) <= 80) / len(values)

        # Headers usually precede a denser row with a different type profile.
        below = raw.iloc[position + 1 : min(len(raw), position + 6)]
        below_non_empty = 0.0
        transition = 0.0
        if not below.empty:
            below_non_empty = float((~below.map(is_null)).sum(axis=1).mean() / width)
            kinds = [
                scalar_kind(value)
                for value in below.to_numpy().ravel().tolist()
                if not is_null(value)
            ]
            if kinds:
                transition = sum(kind != "string" for kind in kinds) / len(kinds)

        score = (
            0.30 * coverage
            + 0.24 * text_ratio
            + 0.17 * uniqueness
            + 0.09 * length_quality
            + 0.12 * min(1.0, below_non_empty)
            + 0.08 * transition
        )
        # Earlier equally plausible rows are preferred, but blank/title padding
        # is still tolerated because coverage dominates this small penalty.
        score -= min(position, 20) * 0.002
        return float(max(0.0, min(1.0, score)))


class SchemaAnalyzer:
    def __init__(self, *, sample_size: int = 8) -> None:
        self.sample_size = max(1, sample_size)

    def analyze(self, workbook: WorkbookData) -> WorkbookSchema:
        _LOGGER.info("Analyzing workbook schema sheets=%d", len(workbook.sheets))
        sheets: "OrderedDict[str, SheetSchema]" = OrderedDict()
        for name, sheet in workbook.sheets.items():
            sheets[name] = self.analyze_sheet(sheet)
        return WorkbookSchema(
            source_path=workbook.source_path,
            file_format=workbook.file_format,
            sheets=sheets,
            sha256=workbook.sha256,
        )

    def analyze_sheet(
        self,
        sheet: SheetData | pd.DataFrame,
        *,
        sheet_name: str = "Sheet1",
        header_row: int | None = 0,
        header_confidence: float = 1.0,
    ) -> SheetSchema:
        if isinstance(sheet, SheetData):
            frame = sheet.dataframe
            name = sheet.name
            header_row = sheet.header_row
            header_confidence = sheet.header_confidence
            original_headers = sheet.original_headers
            warnings = list(sheet.warnings)
        else:
            frame = sheet
            name = sheet_name
            original_headers = list(frame.columns)
            warnings = []

        _, empty_positions, duplicate_names = normalise_columns(original_headers)
        row_count = len(frame)
        columns: list[ColumnSchema] = []
        for position, name_value in enumerate(frame.columns):
            series = frame.iloc[:, position]
            null_mask = series.map(is_null)
            null_count = int(null_mask.sum())
            non_null = series[~null_mask]
            inferred, distribution, confidence = infer_series_type(series)
            unique_count = int(non_null.astype("string").nunique(dropna=True)) if len(non_null) else 0
            samples: list[Any] = []
            seen: set[str] = set()
            for value in non_null.tolist():
                marker = repr(value)
                if marker in seen:
                    continue
                seen.add(marker)
                samples.append(value)
                if len(samples) >= self.sample_size:
                    break
            columns.append(
                ColumnSchema(
                    name=str(name_value),
                    position=position,
                    inferred_type=inferred,
                    pandas_dtype=str(series.dtype),
                    nullable=bool(null_count),
                    null_count=null_count,
                    null_ratio=round(null_count / row_count, 6) if row_count else 0.0,
                    unique_count=unique_count,
                    unique_ratio=round(unique_count / len(non_null), 6) if len(non_null) else 0.0,
                    sample_values=samples,
                    type_distribution=distribution,
                    inference_confidence=confidence,
                )
            )
        if header_row is None:
            warnings.append("No reliable header row was detected; generated column names are in use")
        if duplicate_names:
            warnings.append(f"Duplicate headers were disambiguated: {duplicate_names}")
        if empty_positions:
            warnings.append(f"Empty headers were generated at zero-based positions: {empty_positions}")
        return SheetSchema(
            sheet_name=name,
            header_row=header_row,
            header_confidence=header_confidence,
            row_count=row_count,
            column_count=len(frame.columns),
            columns=columns,
            duplicate_header_names=duplicate_names,
            empty_header_positions=empty_positions,
            warnings=warnings,
        )


def schema_signature(schema: SheetSchema) -> str:
    """Stable, content-independent signature used by workflow similarity logic."""

    import hashlib
    import json

    payload = [
        {"name": column.name.casefold(), "type": column.inferred_type, "position": column.position}
        for column in schema.columns
    ]
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
