"""Safe, atomic export to XLSX, XLS and CSV."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from copy import copy
import csv
import hashlib
import io
import json
import logging
import math
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping
from uuid import uuid4

import numpy as np
import pandas as pd

from .models import SheetData, WorkbookData, coerce_frames, normalise_columns


_LOGGER = logging.getLogger(__name__)


class ExportError(RuntimeError):
    pass


class SourceOverwriteError(ExportError):
    pass


class ExportVerificationError(ExportError):
    pass


@dataclass(slots=True)
class ExportResult:
    path: Path
    file_format: str
    sheet_names: list[str]
    row_counts: dict[str, int]
    verified: bool
    size_bytes: int
    sha256: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["path"] = str(self.path)
        return result


class Exporter:
    SUPPORTED_EXTENSIONS = {".xlsx", ".xls", ".csv"}
    _INVALID_SHEET_CHARS = re.compile(r"[\\/*?:\[\]]")
    _ILLEGAL_EXCEL_CHARACTERS = re.compile(
        r"[\x00-\x08]|[\x0b-\x0c]|[\x0e-\x1f]"
    )
    _EXCEL_MAX_CELL_CHARACTERS = 32_767

    def export(
        self,
        data: WorkbookData | SheetData | pd.DataFrame | Mapping[str, pd.DataFrame],
        output_path: str | Path,
        *,
        source_paths: Iterable[str | Path] | None = None,
        overwrite: bool = False,
        encoding: str = "utf-8-sig",
        delimiter: str = ",",
        include_header: bool = True,
        verify: bool = True,
        default_sheet_name: str = "Sheet1",
    ) -> ExportResult:
        output = Path(output_path).expanduser().resolve(strict=False)
        extension = output.suffix.lower()
        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ExportError(
                f"Unsupported output extension {extension!r}; expected .xlsx, .xls or .csv"
            )
        protected = {
            Path(path).expanduser().resolve(strict=False)
            for path in (source_paths or [])
        }
        if isinstance(data, WorkbookData):
            protected.add(data.source_path.resolve(strict=False))
        if output in protected:
            raise SourceOverwriteError(f"Refusing to overwrite source file: {output}")
        if output.exists() and not overwrite:
            raise FileExistsError(f"Output already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)

        frames = coerce_frames(data, default_sheet_name=default_sheet_name)
        if extension == ".csv" and len(frames) != 1:
            raise ExportError("CSV export supports exactly one sheet")
        if extension == ".csv" and (not isinstance(delimiter, str) or len(delimiter) != 1):
            raise ExportError("CSV delimiter must be exactly one character")
        sheet_names = self._normalise_sheet_names(frames.keys()) if extension != ".csv" else list(frames)
        exported_frames = {
            sheet_names[index]: frame
            for index, frame in enumerate(frames.values())
        }
        if extension in {".xlsx", ".xls"}:
            self._preflight_excel_frames(
                exported_frames, include_header=include_header
            )
        temporary = output.with_name(
            f".{output.stem}.{uuid4().hex}.tmp{extension}"
        )
        warnings: list[str] = []
        _LOGGER.info(
            "Export started format=%s sheets=%d output=%s",
            extension.lstrip("."),
            len(exported_frames),
            output.name,
        )
        try:
            if extension == ".xlsx":
                self._write_xlsx(
                    exported_frames, temporary, warnings, include_header=include_header
                )
            elif extension == ".xls":
                self._write_xls(
                    exported_frames, temporary, include_header=include_header
                )
            else:
                next(iter(exported_frames.values())).to_csv(
                    temporary,
                    index=False,
                    encoding=encoding,
                    sep=delimiter,
                    lineterminator="\n",
                    header=include_header,
                )
            if not temporary.exists() or temporary.stat().st_size == 0:
                raise ExportError("Exporter produced an empty file")
            if verify:
                self._verify(
                    temporary,
                    extension,
                    exported_frames,
                    encoding=encoding,
                    delimiter=delimiter,
                    include_header=include_header,
                )
            os.replace(temporary, output)
        except Exception:
            _LOGGER.error("Export failed format=%s output=%s", extension.lstrip("."), output.name)
            self._cleanup_temporary(temporary)
            raise
        result = ExportResult(
            path=output,
            file_format=extension.lstrip("."),
            sheet_names=list(exported_frames),
            row_counts={name: len(frame) for name, frame in exported_frames.items()},
            verified=verify,
            size_bytes=output.stat().st_size,
            sha256=self._file_sha256(output),
            warnings=warnings,
        )
        _LOGGER.info(
            "Export complete format=%s sheets=%d size_bytes=%d",
            result.file_format,
            len(result.sheet_names),
            result.size_bytes,
        )
        return result

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def export_to_xlsx_template(
        self,
        dataframe: pd.DataFrame,
        template_path: str | Path,
        output_path: str | Path,
        *,
        sheet_name: str,
        header_row: int | None = 0,
        source_paths: Iterable[str | Path] | None = None,
        overwrite: bool = False,
        verify: bool = True,
    ) -> ExportResult:
        """Write one transformed frame into an existing XLSX template.

        The target template is opened read-only from the caller's perspective:
        this method saves a modified copy to an atomic sibling temporary file,
        then replaces only ``output_path``.  Preamble rows, other worksheets,
        workbook metadata and existing base cell styles are preserved.
        ``header_row`` is zero-based, matching :class:`SpreadsheetReader`;
        ``None`` writes a physical headerless template from row 1.
        """

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame")
        if header_row is not None and (
            not isinstance(header_row, int)
            or isinstance(header_row, bool)
            or header_row < 0
        ):
            raise ExportError(
                "template header_row must be None or a non-negative zero-based integer"
            )
        template = Path(template_path).expanduser().resolve(strict=True)
        if not template.is_file() or template.suffix.lower() != ".xlsx":
            raise ExportError("template_path must be an existing .xlsx file")
        output = Path(output_path).expanduser().resolve(strict=False)
        if output.suffix.lower() != ".xlsx":
            raise ExportError("XLSX template export requires an .xlsx output path")
        protected = {
            Path(path).expanduser().resolve(strict=False)
            for path in (source_paths or [])
        }
        protected.add(template.resolve(strict=False))
        if output in protected:
            raise SourceOverwriteError(f"Refusing to overwrite source/template file: {output}")
        if output.exists() and not overwrite:
            raise FileExistsError(f"Output already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        self._preflight_excel_frames(
            {sheet_name: dataframe}, include_header=False
        )

        from openpyxl import load_workbook
        from openpyxl.cell.cell import MergedCell
        from openpyxl.utils.cell import get_column_letter, range_boundaries

        temporary = output.with_name(f".{output.stem}.{uuid4().hex}.tmp.xlsx")
        warnings: list[str] = []
        workbook = None
        template_sheet_names: list[str] = []
        _LOGGER.info(
            "Template export started sheet=%s rows=%d columns=%d output=%s",
            sheet_name,
            len(dataframe),
            len(dataframe.columns),
            output.name,
        )
        try:
            workbook = load_workbook(template, data_only=False, keep_links=True)
            template_sheet_names = list(workbook.sheetnames)
            if sheet_name not in workbook.sheetnames:
                raise ExportError(
                    f"Template sheet {sheet_name!r} does not exist; available: {workbook.sheetnames}"
                )
            worksheet = workbook[sheet_name]
            excel_header_row = header_row + 1 if header_row is not None else 0
            if header_row is not None and excel_header_row > worksheet.max_row:
                raise ExportError(
                    f"Template header row {header_row} is outside sheet {sheet_name!r}"
                )
            width = len(dataframe.columns)
            if width == 0:
                raise ExportError("Cannot export a dataframe with no columns into a template")
            if header_row is not None:
                raw_headers = [
                    worksheet.cell(excel_header_row, column).value
                    for column in range(1, width + 1)
                ]
                normalised_headers, _, _ = normalise_columns(raw_headers)
                expected_headers = [str(column) for column in dataframe.columns]
                if normalised_headers != expected_headers:
                    raise ExportError(
                        "Transformed columns do not match the selected template header row"
                    )
                extra_headers = [
                    worksheet.cell(excel_header_row, column).value
                    for column in range(width + 1, worksheet.max_column + 1)
                ]
                if any(value is not None and str(value).strip() for value in extra_headers):
                    raise ExportError("Template header row contains additional target columns")

            data_start = excel_header_row + 1 if header_row is not None else 1
            original_max_row = worksheet.max_row
            original_max_column = max(worksheet.max_column, width)
            matching_tables = []
            for table in worksheet.tables.values() if header_row is not None else []:
                min_column, min_row, max_column, max_row = range_boundaries(table.ref)
                if (
                    min_row == excel_header_row
                    and min_column == 1
                    and max_column == width
                ):
                    matching_tables.append((table, max_row))
            if len(matching_tables) > 1:
                raise ExportError("Multiple Excel Tables match the selected template header")
            matched_table = matching_tables[0][0] if matching_tables else None
            if matched_table is not None and (
                bool(getattr(matched_table, "totalsRowShown", False))
                or bool(getattr(matched_table, "totalsRowCount", 0))
            ):
                raise ExportError("Excel Tables with totals rows are not supported safely")

            def row_has_content(row_number: int) -> bool:
                return any(
                    worksheet.cell(row_number, column).value is not None
                    for column in range(1, original_max_column + 1)
                )

            footer_start: int | None = None
            if matched_table is not None:
                data_end = matching_tables[0][1]
                footer_start = next(
                    (
                        row
                        for row in range(data_end + 1, original_max_row + 1)
                        if row_has_content(row)
                    ),
                    None,
                )
            else:
                # Without a table boundary, only a contiguous block directly
                # below the header can safely be identified as sample data.
                # A blank row ends that block; later populated rows are treated
                # as a footer and are never cleared.
                data_end = excel_header_row
                separator_seen = False
                for row in range(data_start, original_max_row + 1):
                    populated = row_has_content(row)
                    if not separator_seen and populated:
                        data_end = row
                    elif not separator_seen:
                        separator_seen = True
                    elif populated:
                        footer_start = row
                        break

            output_end = data_start + len(dataframe) - 1 if len(dataframe) else data_start - 1
            if footer_start is not None:
                # A non-table region needs its obvious blank separator kept.
                # An Excel Table has an explicit boundary, so merely avoiding
                # the first footer row is sufficient.
                required_gap = 0 if matched_table is not None else 1
                if output_end + required_gap >= footer_start:
                    raise ExportError(
                        "Transformed rows would overlap a preserved template footer; "
                        "use a template with more space or no footer"
                    )

            affected_end = max(data_end, output_end)
            for merged in worksheet.merged_cells.ranges:
                if (
                    merged.max_row >= data_start
                    and merged.min_row <= affected_end
                    and merged.min_col <= width
                    and merged.max_col >= 1
                ):
                    raise ExportError(
                        f"Merged range {merged} intersects the template data region"
                    )

            preserved_cells: list[tuple[int, int, Any]] = []
            preserved_ranges = (
                [(1, excel_header_row - 1)] if header_row is not None else []
            )
            if footer_start is not None:
                preserved_ranges.append((footer_start, original_max_row))
            for first_row, last_row in preserved_ranges:
                if first_row > last_row:
                    continue
                for row in range(first_row, last_row + 1):
                    for column in range(1, original_max_column + 1):
                        value = worksheet.cell(row, column).value
                        if value is not None:
                            preserved_cells.append((row, column, value))

            style_row = data_start if data_start <= original_max_row else None
            style_templates = []
            if style_row is not None:
                for column in range(1, width + 1):
                    template_cell = worksheet.cell(style_row, column)
                    style_templates.append(copy(template_cell._style))
            else:
                style_templates = [None] * width
            style_row_height = (
                worksheet.row_dimensions[style_row].height if style_row is not None else None
            )

            # Clear only the identified sample-data block.  Rows below a blank
            # separator (or below an explicit Table boundary) are preserved.
            if data_end >= data_start:
                for row in worksheet.iter_rows(
                    min_row=data_start,
                    max_row=data_end,
                    min_col=1,
                    max_col=original_max_column,
                ):
                    for cell in row:
                        if isinstance(cell, MergedCell):
                            continue
                        cell.value = None
                        cell.hyperlink = None
                        cell.comment = None

            for row_offset, values in enumerate(
                dataframe.itertuples(index=False, name=None), start=0
            ):
                excel_row = data_start + row_offset
                if style_row_height is not None and excel_row > data_end:
                    worksheet.row_dimensions[excel_row].height = style_row_height
                for column, raw_value in enumerate(values, start=1):
                    cell = worksheet.cell(excel_row, column)
                    style = style_templates[column - 1]
                    if style is not None and excel_row > data_end:
                        cell._style = copy(style)
                    value = self._excel_value(raw_value)
                    cell.value = value
                    if isinstance(value, str) and value.startswith("="):
                        cell.data_type = "s"
            expected_table_refs: dict[str, str] = {}
            if matched_table is not None:
                table_end = max(excel_header_row, output_end)
                updated_ref = (
                    f"A{excel_header_row}:"
                    f"{get_column_letter(width)}{table_end}"
                )
                matched_table.ref = updated_ref
                if matched_table.autoFilter is not None:
                    matched_table.autoFilter.ref = updated_ref
                expected_table_refs[matched_table.name] = updated_ref
            workbook.save(temporary)
            self._close_resource_best_effort(workbook)
            workbook = None
            if not temporary.exists() or temporary.stat().st_size == 0:
                raise ExportError("Template exporter produced an empty file")
            if verify:
                self._verify_xlsx_template(
                    temporary,
                    dataframe,
                    sheet_name=sheet_name,
                    header_row=header_row,
                    expected_sheet_names=template_sheet_names,
                    cleared_data_end=data_end,
                    preserved_cells=preserved_cells,
                    expected_table_refs=expected_table_refs,
                )
            os.replace(temporary, output)
        except Exception:
            _LOGGER.error("Template export failed sheet=%s output=%s", sheet_name, output.name)
            if workbook is not None:
                self._close_resource_best_effort(workbook)
            self._cleanup_temporary(temporary)
            raise

        result = ExportResult(
            path=output,
            file_format="xlsx",
            sheet_names=template_sheet_names,
            row_counts={sheet_name: len(dataframe)},
            verified=verify,
            size_bytes=output.stat().st_size,
            sha256=self._file_sha256(output),
            warnings=warnings,
        )
        _LOGGER.info(
            "Template export complete sheet=%s rows=%d size_bytes=%d",
            sheet_name,
            len(dataframe),
            result.size_bytes,
        )
        return result

    @classmethod
    def _preflight_excel_frames(
        cls,
        frames: Mapping[str, pd.DataFrame],
        *,
        include_header: bool,
    ) -> None:
        """Reject values Excel cannot represent before any workbook is written.

        Error messages intentionally contain only structural coordinates, never
        the offending enterprise value.
        """

        for sheet_name, frame in frames.items():
            if include_header:
                for column_position, raw_value in enumerate(frame.columns, start=1):
                    cls._validate_excel_value(
                        raw_value,
                        sheet_name=sheet_name,
                        row=1,
                        column=column_position,
                    )
            row_offset = 2 if include_header else 1
            for row_position, values in enumerate(
                frame.itertuples(index=False, name=None), start=row_offset
            ):
                for column_position, raw_value in enumerate(values, start=1):
                    cls._validate_excel_value(
                        raw_value,
                        sheet_name=sheet_name,
                        row=row_position,
                        column=column_position,
                    )

    @staticmethod
    def _cleanup_temporary(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            # Cleanup must never replace the original export/verification
            # exception.  In particular, Windows can retain a transient lock
            # on an XLSX ZIP member after a failed read-only iteration.
            _LOGGER.warning(
                "Temporary export cleanup failed file=%s", path.name
            )

    @staticmethod
    def _close_resource_best_effort(resource: Any, method: str = "close") -> None:
        try:
            closer = getattr(resource, method, None)
            if callable(closer):
                closer()
        except Exception:
            _LOGGER.warning("Export resource cleanup failed type=%s", type(resource).__name__)

    @classmethod
    def _validate_excel_value(
        cls,
        raw_value: Any,
        *,
        sheet_name: str,
        row: int,
        column: int,
    ) -> None:
        value = cls._excel_value(raw_value)
        if isinstance(value, str) and cls._ILLEGAL_EXCEL_CHARACTERS.search(value):
            raise ExportError(
                f"Excel cell in sheet {sheet_name!r} at row {row}, column {column} "
                "contains an illegal control character"
            )
        if isinstance(value, str) and len(value) > cls._EXCEL_MAX_CELL_CHARACTERS:
            raise ExportError(
                f"Excel cell in sheet {sheet_name!r} at row {row}, column {column} "
                f"exceeds {cls._EXCEL_MAX_CELL_CHARACTERS} characters"
            )
        if isinstance(value, float) and not math.isfinite(value):
            # NaN has already been normalized to None by _excel_value.  Only
            # positive/negative infinity can reach this branch.
            raise ExportError(
                f"Excel cell in sheet {sheet_name!r} at row {row}, column {column} "
                "contains a non-finite number"
            )

    def export_to_csv_template(
        self,
        dataframe: pd.DataFrame,
        template_path: str | Path,
        output_path: str | Path,
        *,
        header_row: int | None,
        template_encoding: str,
        template_delimiter: str,
        encoding: str | None = None,
        delimiter: str | None = None,
        source_paths: Iterable[str | Path] | None = None,
        overwrite: bool = False,
        verify: bool = True,
        sheet_name: str = "Sheet1",
    ) -> ExportResult:
        """Atomically populate a CSV target template.

        CSV has no workbook object capable of retaining a preamble.  The
        template is therefore parsed as logical CSV records: records before
        the selected zero-based ``header_row`` and the physical target header
        are retained, while all following sample records are discarded.  An
        explicit ``header_row=None`` produces a headerless output.
        """

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame")
        if header_row is not None and (
            not isinstance(header_row, int)
            or isinstance(header_row, bool)
            or header_row < 0
        ):
            raise ExportError("CSV template header_row must be None or a non-negative integer")
        template = Path(template_path).expanduser().resolve(strict=True)
        if not template.is_file() or template.suffix.casefold() != ".csv":
            raise ExportError("template_path must be an existing .csv file")
        output = Path(output_path).expanduser().resolve(strict=False)
        if output.suffix.casefold() != ".csv":
            raise ExportError("CSV template export requires a .csv output path")
        output_encoding = encoding or template_encoding
        output_delimiter = delimiter or template_delimiter
        for label, candidate in (
            ("template delimiter", template_delimiter),
            ("output delimiter", output_delimiter),
        ):
            if not isinstance(candidate, str) or len(candidate) != 1:
                raise ExportError(f"CSV {label} must be exactly one character")
        protected = {
            Path(path).expanduser().resolve(strict=False)
            for path in (source_paths or [])
        }
        protected.add(template.resolve(strict=False))
        if output in protected:
            raise SourceOverwriteError(f"Refusing to overwrite source/template file: {output}")
        if output.exists() and not overwrite:
            raise FileExistsError(f"Output already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)

        try:
            with template.open("r", encoding=template_encoding, newline="") as stream:
                template_records = list(csv.reader(stream, delimiter=template_delimiter))
        except Exception as exc:
            raise ExportError(f"CSV template cannot be read with its selected format: {exc}") from exc

        prefix_records: list[list[str]] = []
        if header_row is not None:
            if header_row >= len(template_records):
                raise ExportError(
                    f"CSV template header row {header_row} is outside the template"
                )
            raw_header = template_records[header_row]
            normalised_headers, _, _ = normalise_columns(raw_header)
            if normalised_headers != [str(column) for column in dataframe.columns]:
                raise ExportError(
                    "Transformed columns do not match the selected CSV template header row"
                )
            prefix_records = [list(row) for row in template_records[: header_row + 1]]

        output_records = [
            [self._csv_value(value) for value in row]
            for row in dataframe.itertuples(index=False, name=None)
        ]
        temporary = output.with_name(f".{output.stem}.{uuid4().hex}.tmp.csv")
        _LOGGER.info(
            "CSV template export started header_row=%s rows=%d columns=%d output=%s",
            header_row,
            len(dataframe),
            len(dataframe.columns),
            output.name,
        )
        try:
            with temporary.open("w", encoding=output_encoding, newline="") as stream:
                writer = csv.writer(
                    stream,
                    delimiter=output_delimiter,
                    lineterminator="\n",
                    quoting=csv.QUOTE_MINIMAL,
                )
                writer.writerows(prefix_records)
                writer.writerows(output_records)
            if not temporary.exists() or temporary.stat().st_size == 0:
                raise ExportError("CSV template exporter produced an empty file")
            if verify:
                self._verify_csv_template(
                    temporary,
                    prefix_records=prefix_records,
                    output_records=output_records,
                    encoding=output_encoding,
                    delimiter=output_delimiter,
                )
            os.replace(temporary, output)
        except Exception:
            _LOGGER.error("CSV template export failed output=%s", output.name)
            self._cleanup_temporary(temporary)
            raise

        result = ExportResult(
            path=output,
            file_format="csv",
            sheet_names=[sheet_name],
            row_counts={sheet_name: len(dataframe)},
            verified=verify,
            size_bytes=output.stat().st_size,
            sha256=self._file_sha256(output),
        )
        _LOGGER.info(
            "CSV template export complete rows=%d size_bytes=%d",
            len(dataframe),
            result.size_bytes,
        )
        return result

    def _write_xlsx(
        self,
        frames: Mapping[str, pd.DataFrame],
        path: Path,
        warnings: list[str],
        *,
        include_header: bool,
    ) -> None:
        from openpyxl import Workbook
        from openpyxl.cell import WriteOnlyCell

        workbook = Workbook(write_only=True)
        for name, frame in frames.items():
            worksheet = workbook.create_sheet(title=name)
            if include_header:
                worksheet.freeze_panes = "A2"
                worksheet.append([self._excel_value(column) for column in frame.columns])
            for row in frame.itertuples(index=False, name=None):
                cells = []
                for raw_value in row:
                    value = self._excel_value(raw_value)
                    cell = WriteOnlyCell(worksheet, value=value)
                    # openpyxl treats a leading '=' as a formula by default.
                    # Enterprise source text must remain text unless an explicit
                    # future operation creates a formula value type.
                    if isinstance(value, str) and value.startswith("="):
                        cell.data_type = "s"
                    cells.append(cell)
                worksheet.append(cells)
        workbook.save(path)

    def _write_xls(
        self,
        frames: Mapping[str, pd.DataFrame],
        path: Path,
        *,
        include_header: bool,
    ) -> None:
        try:
            import xlwt
        except ImportError as exc:
            raise ExportError(".xls export requires the xlwt package") from exc
        workbook = xlwt.Workbook(encoding="utf-8")
        date_style = xlwt.easyxf(num_format_str="YYYY-MM-DD hh:mm:ss")
        for name, frame in frames.items():
            header_rows = 1 if include_header else 0
            if len(frame) + header_rows > 65_536:
                raise ExportError(f".xls sheet {name!r} exceeds the 65,536 row limit")
            if len(frame.columns) > 256:
                raise ExportError(f".xls sheet {name!r} exceeds the 256 column limit")
            worksheet = workbook.add_sheet(name)
            if include_header:
                for column_position, column in enumerate(frame.columns):
                    worksheet.write(0, column_position, str(column))
            for row_position, row in enumerate(
                frame.itertuples(index=False, name=None), start=header_rows
            ):
                for column_position, raw_value in enumerate(row):
                    value = self._excel_value(raw_value)
                    if value is None:
                        continue
                    if isinstance(value, datetime):
                        worksheet.write(row_position, column_position, value, date_style)
                    else:
                        if isinstance(value, str) and len(value) > 32_767:
                            raise ExportError(
                                f".xls cell ({row_position + 1}, {column_position + 1}) "
                                "exceeds the 32,767 character limit"
                            )
                        worksheet.write(row_position, column_position, value)
        workbook.save(str(path))

    @classmethod
    def _excel_value(cls, value: Any) -> Any:
        if value is None or value is pd.NA:
            return None
        try:
            if bool(pd.isna(value)):
                return None
        except (TypeError, ValueError):
            pass
        if isinstance(value, pd.Timestamp):
            result = value.to_pydatetime()
            if result.tzinfo is not None:
                result = result.replace(tzinfo=None)
            return result
        if isinstance(value, np.datetime64):
            return pd.Timestamp(value).to_pydatetime()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, (dict, list, tuple, set)):
            serialisable = list(value) if isinstance(value, set) else value
            return json.dumps(serialisable, ensure_ascii=False, default=str)
        if isinstance(value, (str, int, float, bool, datetime, date)):
            return value
        return str(value)

    @classmethod
    def _csv_value(cls, value: Any) -> str:
        converted = cls._excel_value(value)
        if converted is None:
            return ""
        if isinstance(converted, datetime):
            return converted.isoformat(sep=" ")
        if isinstance(converted, date):
            return converted.isoformat()
        return str(converted)

    @classmethod
    def _normalise_sheet_names(cls, names: Iterable[str]) -> list[str]:
        result: list[str] = []
        used: set[str] = set()
        for position, raw_name in enumerate(names, start=1):
            base = cls._INVALID_SHEET_CHARS.sub("_", str(raw_name)).strip("'")[:31]
            if not base:
                base = f"Sheet{position}"
            candidate = base
            suffix = 2
            while candidate.casefold() in used:
                tail = f"_{suffix}"
                candidate = f"{base[: 31 - len(tail)]}{tail}"
                suffix += 1
            used.add(candidate.casefold())
            result.append(candidate)
        return result

    @classmethod
    def _verify(
        cls,
        path: Path,
        extension: str,
        frames: Mapping[str, pd.DataFrame],
        *,
        encoding: str,
        delimiter: str,
        include_header: bool,
    ) -> None:
        try:
            if extension == ".xlsx":
                from openpyxl import load_workbook

                workbook = None
                try:
                    workbook = load_workbook(path, read_only=True, data_only=False)
                    if workbook.sheetnames != list(frames):
                        raise ExportVerificationError(
                            f"Sheet names changed during export: {workbook.sheetnames}"
                        )
                    for name, expected in frames.items():
                        worksheet = workbook[name]
                        rows = worksheet.iter_rows(values_only=True)
                        try:
                            if include_header:
                                header = next(rows, tuple())
                                if len(header) > len(expected.columns):
                                    raise ExportVerificationError(
                                        f"Sheet {name!r} column count changed during export"
                                    )
                                header = (*header, *([None] * len(expected.columns)))[
                                    : len(expected.columns)
                                ]
                                for column, (expected_value, actual_value) in enumerate(
                                    zip(expected.columns, header), start=1
                                ):
                                    if not cls._export_values_equal(
                                        expected_value, actual_value
                                    ):
                                        raise ExportVerificationError(
                                            f"XLSX header verification failed in sheet {name!r} "
                                            f"at column {column}"
                                        )
                            for row_number, expected_values in enumerate(
                                expected.itertuples(index=False, name=None), start=1
                            ):
                                try:
                                    actual_values = next(rows)
                                except StopIteration as exc:
                                    raise ExportVerificationError(
                                        f"XLSX row count changed in sheet {name!r}"
                                    ) from exc
                                if len(actual_values) > len(expected_values):
                                    raise ExportVerificationError(
                                        f"Sheet {name!r} column count changed during export"
                                    )
                                actual_values = (
                                    *actual_values,
                                    *([None] * len(expected_values)),
                                )[: len(expected_values)]
                                for column, (expected_value, actual_value) in enumerate(
                                    zip(expected_values, actual_values), start=1
                                ):
                                    if not cls._export_values_equal(
                                        expected_value, actual_value
                                    ):
                                        raise ExportVerificationError(
                                            f"XLSX value verification failed in sheet {name!r} "
                                            f"at row {row_number}, column {column}"
                                        )
                            if next(rows, None) is not None:
                                raise ExportVerificationError(
                                    f"XLSX row count changed in sheet {name!r}"
                                )
                        finally:
                            close_rows = getattr(rows, "close", None)
                            if callable(close_rows):
                                close_rows()
                finally:
                    if workbook is not None:
                        cls._close_resource_best_effort(workbook)
            elif extension == ".xls":
                import xlrd

                workbook = None
                try:
                    workbook = xlrd.open_workbook(path, on_demand=True)
                    if workbook.sheet_names() != list(frames):
                        raise ExportVerificationError(".xls sheet names changed during export")
                    for name, expected in frames.items():
                        worksheet = workbook.sheet_by_name(name)
                        expected_rows = len(expected) + (1 if include_header else 0)
                        if (
                            worksheet.nrows != expected_rows
                            or worksheet.ncols != len(expected.columns)
                        ):
                            raise ExportVerificationError(
                                f".xls sheet {name!r} dimensions changed during export"
                            )
                        data_offset = 1 if include_header else 0
                        if include_header:
                            for column, expected_value in enumerate(expected.columns):
                                actual_value = cls._xls_cell_value(
                                    worksheet.cell(0, column), workbook.datemode
                                )
                                if not cls._export_values_equal(
                                    str(expected_value), actual_value
                                ):
                                    raise ExportVerificationError(
                                        f"XLS header verification failed in sheet {name!r} "
                                        f"at column {column + 1}"
                                    )
                        for row, expected_values in enumerate(
                            expected.itertuples(index=False, name=None)
                        ):
                            for column, expected_value in enumerate(expected_values):
                                actual_value = cls._xls_cell_value(
                                    worksheet.cell(row + data_offset, column),
                                    workbook.datemode,
                                )
                                if not cls._export_values_equal(
                                    expected_value, actual_value
                                ):
                                    raise ExportVerificationError(
                                        f"XLS value verification failed in sheet {name!r} "
                                        f"at row {row + 1}, column {column + 1}"
                                    )
                finally:
                    if workbook is not None:
                        cls._close_resource_best_effort(
                            workbook, method="release_resources"
                        )
            else:
                expected = next(iter(frames.values()))
                buffer = io.StringIO(newline="")
                expected.to_csv(
                    buffer,
                    index=False,
                    sep=delimiter,
                    lineterminator="\n",
                    header=include_header,
                )
                expected_records = list(
                    csv.reader(io.StringIO(buffer.getvalue()), delimiter=delimiter)
                )
                with path.open("r", encoding=encoding, newline="") as stream:
                    actual_records = list(csv.reader(stream, delimiter=delimiter))
                if len(actual_records) != len(expected_records):
                    raise ExportVerificationError(
                        "CSV record count changed during export verification"
                    )
                for row, (expected_record, actual_record) in enumerate(
                    zip(expected_records, actual_records), start=1
                ):
                    if len(expected_record) != len(actual_record):
                        raise ExportVerificationError(
                            f"CSV field count changed at record {row}"
                        )
                    for column, (expected_value, actual_value) in enumerate(
                        zip(expected_record, actual_record), start=1
                    ):
                        if expected_value != actual_value:
                            raise ExportVerificationError(
                                f"CSV value verification failed at record {row}, field {column}"
                            )
        except ExportVerificationError:
            raise
        except Exception as exc:
            raise ExportVerificationError(f"Exported file cannot be reopened: {exc}") from exc

    @classmethod
    def _verify_xlsx_template(
        cls,
        path: Path,
        expected: pd.DataFrame,
        *,
        sheet_name: str,
        header_row: int | None,
        expected_sheet_names: list[str],
        cleared_data_end: int,
        preserved_cells: list[tuple[int, int, Any]],
        expected_table_refs: Mapping[str, str],
    ) -> None:
        from openpyxl import load_workbook

        workbook = None
        try:
            workbook = load_workbook(path, read_only=False, data_only=False, keep_links=True)
            if workbook.sheetnames != expected_sheet_names:
                raise ExportVerificationError("Template worksheet names changed during export")
            worksheet = workbook[sheet_name]
            excel_header_row = header_row + 1 if header_row is not None else 0
            if header_row is not None:
                raw_headers = [
                    worksheet.cell(excel_header_row, column).value
                    for column in range(1, len(expected.columns) + 1)
                ]
                normalised_headers, _, _ = normalise_columns(raw_headers)
                if normalised_headers != [str(column) for column in expected.columns]:
                    raise ExportVerificationError("Template header changed during export")
            data_start = excel_header_row + 1 if header_row is not None else 1
            for row_offset, expected_values in enumerate(
                expected.itertuples(index=False, name=None), start=0
            ):
                excel_row = data_start + row_offset
                for column, expected_value in enumerate(expected_values, start=1):
                    actual_value = worksheet.cell(excel_row, column).value
                    if not cls._export_values_equal(expected_value, actual_value):
                        raise ExportVerificationError(
                            f"Template data verification failed at row {excel_row}, column {column}"
                        )
            # Only the original sample-data block is expected to be empty.
            # A verified footer below that block is deliberately retained.
            trailing_start = data_start + len(expected)
            if trailing_start <= cleared_data_end:
                for row in worksheet.iter_rows(
                    min_row=trailing_start,
                    max_row=cleared_data_end,
                    min_col=1,
                    max_col=len(expected.columns),
                    values_only=True,
                ):
                    if any(value is not None for value in row):
                        raise ExportVerificationError(
                            "Template contains stale sample data after transformed output"
                        )
            for row, column, expected_value in preserved_cells:
                if worksheet.cell(row, column).value != expected_value:
                    raise ExportVerificationError(
                        f"Preserved template cell changed at row {row}, column {column}"
                    )
            for table_name, expected_ref in expected_table_refs.items():
                table = worksheet.tables.get(table_name)
                if table is None or table.ref != expected_ref:
                    raise ExportVerificationError(
                        f"Excel Table {table_name!r} range changed during verification"
                    )
        except ExportVerificationError:
            raise
        except Exception as exc:
            raise ExportVerificationError(
                f"Template-exported file cannot be reopened: {exc}"
            ) from exc
        finally:
            if workbook is not None:
                cls._close_resource_best_effort(workbook)

    @staticmethod
    def _verify_csv_template(
        path: Path,
        *,
        prefix_records: list[list[str]],
        output_records: list[list[str]],
        encoding: str,
        delimiter: str,
    ) -> None:
        try:
            with path.open("r", encoding=encoding, newline="") as stream:
                reopened = list(csv.reader(stream, delimiter=delimiter))
        except Exception as exc:
            raise ExportVerificationError(
                f"CSV template export cannot be reopened: {exc}"
            ) from exc
        expected = [*prefix_records, *output_records]
        if reopened != expected:
            # Do not include row contents in the error; enterprise cell values
            # must not leak into logs or persisted exception messages.
            raise ExportVerificationError(
                "CSV template records changed during export verification"
            )

    @staticmethod
    def _xls_cell_value(cell: Any, datemode: int) -> Any:
        import xlrd

        if cell.ctype in {xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK}:
            return None
        if cell.ctype == xlrd.XL_CELL_DATE:
            return xlrd.xldate.xldate_as_datetime(cell.value, datemode)
        return cell.value

    @classmethod
    def _export_values_equal(cls, expected: Any, actual: Any) -> bool:
        expected_value = cls._excel_value(expected)
        if expected_value is None:
            return actual is None or (
                isinstance(actual, float) and math.isnan(actual)
            )
        # Both Excel formats represent an empty string as a blank cell after a
        # reopen, so this is a format-preserving equality rather than a Python
        # object identity check.
        if expected_value == "" and actual is None:
            return True
        if isinstance(expected_value, (datetime, date)) and isinstance(
            actual, (datetime, date)
        ):
            return pd.Timestamp(expected_value) == pd.Timestamp(actual)
        if isinstance(expected_value, float) and isinstance(actual, (int, float)):
            return math.isclose(expected_value, float(actual), rel_tol=1e-12, abs_tol=1e-12)
        return expected_value == actual


def export_dataframe(
    dataframe: pd.DataFrame,
    output_path: str | Path,
    *,
    source_paths: Iterable[str | Path] | None = None,
    overwrite: bool = False,
    sheet_name: str = "Sheet1",
    encoding: str = "utf-8-sig",
    delimiter: str = ",",
    verify: bool = True,
) -> Path:
    result = Exporter().export(
        dataframe,
        output_path,
        source_paths=source_paths,
        overwrite=overwrite,
        default_sheet_name=sheet_name,
        encoding=encoding,
        delimiter=delimiter,
        verify=verify,
    )
    return result.path


def export_workbook(
    workbook: WorkbookData | Mapping[str, pd.DataFrame],
    output_path: str | Path,
    **kwargs: Any,
) -> Path:
    return Exporter().export(workbook, output_path, **kwargs).path
