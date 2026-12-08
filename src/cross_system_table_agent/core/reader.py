"""Read-only spreadsheet ingestion for XLSX, XLS and CSV files."""

from __future__ import annotations

from collections import OrderedDict
import csv
import hashlib
import logging
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from .models import SheetData, WorkbookData, normalise_columns
from .schema import HeaderDetector, is_null


_LOGGER = logging.getLogger(__name__)


class SpreadsheetReadError(RuntimeError):
    pass


class UnsupportedSpreadsheetError(SpreadsheetReadError):
    pass


class SpreadsheetReader:
    """Load spreadsheet content without ever opening the source for writing."""

    SUPPORTED_EXTENSIONS = {".xlsx", ".xls", ".csv"}

    def __init__(self, *, header_detector: HeaderDetector | None = None) -> None:
        self.header_detector = header_detector or HeaderDetector()

    def read(
        self,
        path: str | Path,
        *,
        encoding: str | None = None,
        delimiter: str | None = None,
        sheet_names: list[str] | None = None,
        header_row: int | None | Mapping[str, int | None] | str = "auto",
    ) -> WorkbookData:
        source = Path(path).expanduser().resolve(strict=True)
        if not source.is_file():
            raise SpreadsheetReadError(f"Not a file: {source}")
        extension = source.suffix.lower()
        if extension not in self.SUPPORTED_EXTENSIONS:
            raise UnsupportedSpreadsheetError(
                f"Unsupported extension {extension!r}; expected .xlsx, .xls or .csv"
            )

        size_before = source.stat().st_size
        sha_before = self._sha256(source)
        _LOGGER.info(
            "Spreadsheet read started file=%s format=%s size_bytes=%d",
            source.name,
            extension.lstrip("."),
            size_before,
        )
        try:
            if extension == ".csv":
                frames, actual_encoding, actual_delimiter, warnings = self._read_csv(
                    source, encoding=encoding, delimiter=delimiter
                )
            else:
                frames = self._read_excel(source, sheet_names=sheet_names)
                actual_encoding = None
                actual_delimiter = None
                warnings = []
            sheets: "OrderedDict[str, SheetData]" = OrderedDict()
            for name, raw in frames.items():
                selected_header: int | None | str
                if isinstance(header_row, Mapping):
                    selected_header = header_row.get(str(name), "auto")
                else:
                    selected_header = header_row
                sheets[name] = self._build_sheet(
                    str(name), raw, header_row=selected_header
                )
            if not sheets:
                raise SpreadsheetReadError("No readable sheets were found")
            size_after = source.stat().st_size
            sha_after = self._sha256(source)
            if size_after != size_before or sha_after != sha_before:
                raise SpreadsheetReadError(
                    "The spreadsheet changed while it was being read; retry after the file is stable"
                )
            workbook = WorkbookData(
                source_path=source,
                file_format=extension.lstrip("."),
                sheets=sheets,
                encoding=actual_encoding,
                delimiter=actual_delimiter,
                file_size=size_before,
                sha256=sha_before,
                warnings=warnings,
            )
            _LOGGER.info(
                "Spreadsheet read complete format=%s sheets=%d rows=%d",
                workbook.file_format,
                len(workbook.sheets),
                sum(len(sheet.dataframe) for sheet in workbook.sheets.values()),
            )
            return workbook
        except (SpreadsheetReadError, UnsupportedSpreadsheetError):
            _LOGGER.error("Spreadsheet read failed file=%s", source.name)
            raise
        except Exception as exc:
            _LOGGER.error("Spreadsheet read failed file=%s", source.name)
            raise SpreadsheetReadError(f"Failed to read {source.name}: {exc}") from exc

    def _read_excel(
        self, source: Path, *, sheet_names: list[str] | None
    ) -> "OrderedDict[str, pd.DataFrame]":
        engine = "openpyxl" if source.suffix.lower() == ".xlsx" else "xlrd"
        with pd.ExcelFile(source, engine=engine) as excel:
            available = list(excel.sheet_names)
            selected = available if sheet_names is None else sheet_names
            unknown = [name for name in selected if name not in available]
            if unknown:
                raise SpreadsheetReadError(
                    f"Unknown sheet(s) {unknown}; available sheets: {available}"
                )
            result: "OrderedDict[str, pd.DataFrame]" = OrderedDict()
            for name in selected:
                result[name] = excel.parse(
                    sheet_name=name,
                    header=None,
                    dtype=object,
                    keep_default_na=False,
                )
            return result

    def _read_csv(
        self,
        source: Path,
        *,
        encoding: str | None,
        delimiter: str | None,
    ) -> tuple["OrderedDict[str, pd.DataFrame]", str, str, list[str]]:
        sample = source.read_bytes()[:262_144]
        actual_encoding, confidence = self._detect_encoding(sample, requested=encoding)
        try:
            decoded = sample.decode(actual_encoding, errors="strict")
        except UnicodeDecodeError as exc:
            raise SpreadsheetReadError(
                f"CSV cannot be decoded as {actual_encoding}: {exc}"
            ) from exc
        actual_delimiter = delimiter or self._detect_delimiter(decoded)
        def parse(candidate_encoding: str) -> pd.DataFrame:
            try:
                with source.open(
                    "r", encoding=candidate_encoding, errors="strict", newline=""
                ) as stream:
                    records = list(
                        csv.reader(stream, delimiter=actual_delimiter, strict=True)
                    )
            except csv.Error as exc:
                raise SpreadsheetReadError(f"Malformed CSV structure: {exc}") from exc
            width = max((len(record) for record in records), default=0)
            if not width:
                return pd.DataFrame(dtype=object)
            padded = [record + [""] * (width - len(record)) for record in records]
            return pd.DataFrame(padded, dtype=object)

        try:
            frame = parse(actual_encoding)
        except UnicodeDecodeError:
            # A detector can be uncertain on tiny mostly-ASCII samples.  Retry
            # the two enterprise encodings explicitly and report what worked.
            retry_errors: list[str] = []
            for fallback in ("utf-8-sig", "gb18030"):
                if fallback.casefold() == actual_encoding.casefold():
                    continue
                try:
                    frame = parse(fallback)
                    actual_encoding = fallback
                    confidence = 0.5
                    break
                except UnicodeError as retry_exc:
                    retry_errors.append(str(retry_exc))
            else:
                raise SpreadsheetReadError("CSV encoding detection failed: " + "; ".join(retry_errors))
        warnings = []
        if confidence < 0.6:
            warnings.append(
                f"CSV encoding confidence is low ({confidence:.2f}); detected {actual_encoding}"
            )
        return OrderedDict([("Sheet1", frame)]), actual_encoding, actual_delimiter, warnings

    @staticmethod
    def _detect_encoding(sample: bytes, *, requested: str | None) -> tuple[str, float]:
        if requested:
            return requested, 1.0
        if sample.startswith(b"\xef\xbb\xbf"):
            return "utf-8-sig", 1.0
        if sample.startswith((b"\xff\xfe", b"\xfe\xff")):
            return "utf-16", 1.0
        try:
            sample.decode("utf-8", errors="strict")
            return "utf-8", 0.99
        except UnicodeDecodeError:
            pass
        try:
            from charset_normalizer import from_bytes

            detected = from_bytes(sample).best()
            candidate = (detected.encoding if detected is not None else "") or ""
            candidate = candidate.strip()
            confidence = (
                max(0.0, min(1.0, float(detected.percent_coherence) / 100.0))
                if detected is not None
                else 0.0
            )
            aliases = {
                "gb2312": "gb18030",
                "gbk": "gb18030",
                "gb18030": "gb18030",
                "ascii": "utf-8",
            }
            if candidate:
                normalised = aliases.get(candidate.casefold(), candidate)
                if normalised.casefold() == "gb18030":
                    return normalised, max(confidence, 0.6)
                # GB18030 is the required mainland-China fallback and is a
                # superset of GBK/GB2312. Prefer it over an uncertain nearby
                # legacy-CJK guess.
                if confidence < 0.8:
                    try:
                        sample.decode("gb18030", errors="strict")
                        return "gb18030", 0.6
                    except UnicodeDecodeError:
                        pass
                return normalised, confidence
        except ImportError:
            pass
        return "gb18030", 0.3

    @staticmethod
    def _detect_delimiter(decoded_sample: str) -> str:
        clean_lines = [line for line in decoded_sample.splitlines()[:50] if line.strip()]
        sample = "\n".join(clean_lines)
        if not sample:
            return ","
        try:
            return csv.Sniffer().sniff(sample, delimiters=",\t;|").delimiter
        except csv.Error:
            counts = {candidate: sample.count(candidate) for candidate in [",", "\t", ";", "|"]}
            return max(counts, key=counts.get) if max(counts.values()) else ","

    def _build_sheet(
        self,
        name: str,
        raw: pd.DataFrame,
        *,
        header_row: int | None | str = "auto",
    ) -> SheetData:
        raw = self._trim_raw(raw)
        if header_row == "auto":
            detection = self.header_detector.detect(raw)
        elif header_row is None:
            from .schema import HeaderDetection

            detection = HeaderDetection(None, 1.0, [], "explicitly configured as headerless")
        elif isinstance(header_row, int) and not isinstance(header_row, bool):
            if header_row < 0 or header_row >= len(raw):
                raise SpreadsheetReadError(
                    f"Header row {header_row} is outside sheet {name!r} with {len(raw)} row(s)"
                )
            from .schema import HeaderDetection

            detection = HeaderDetection(header_row, 1.0, [], "explicit header row")
        else:
            raise SpreadsheetReadError(
                "header_row must be 'auto', a zero-based integer, None, or a sheet mapping"
            )
        warnings: list[str] = []
        if detection.row is None:
            width = raw.shape[1]
            columns = [f"Column_{position + 1}" for position in range(width)]
            data = raw.copy(deep=True)
            originals: list[Any] = [None] * width
            warnings.append(detection.reason)
        else:
            originals = raw.iloc[detection.row].tolist()
            columns, empty_positions, duplicates = normalise_columns(originals)
            data = raw.iloc[detection.row + 1 :].copy(deep=True)
            if empty_positions:
                warnings.append(f"Generated names for empty headers at positions {empty_positions}")
            if duplicates:
                warnings.append(f"Disambiguated duplicate headers: {duplicates}")
        data.columns = columns
        data.reset_index(drop=True, inplace=True)
        # Empty strings are genuine enterprise nulls.  Normalising them to NA
        # keeps null metrics and transformations consistent across CSV/Excel.
        data = data.map(lambda value: pd.NA if is_null(value) else value)
        return SheetData(
            name=name,
            dataframe=data,
            header_row=detection.row,
            header_confidence=detection.confidence,
            original_headers=originals,
            warnings=warnings,
        )

    @staticmethod
    def _trim_raw(raw: pd.DataFrame) -> pd.DataFrame:
        if raw.empty:
            return raw.copy(deep=True)
        non_empty = ~raw.map(is_null)
        used_rows = non_empty.any(axis=1)
        used_columns = non_empty.any(axis=0)
        if not used_rows.any() or not used_columns.any():
            return pd.DataFrame()
        last_row = max(position for position, used in enumerate(used_rows.tolist()) if used)
        last_column = max(position for position, used in enumerate(used_columns.tolist()) if used)
        return raw.iloc[: last_row + 1, : last_column + 1].copy(deep=True)

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
