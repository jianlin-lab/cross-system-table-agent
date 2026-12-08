from __future__ import annotations

from datetime import datetime
import hashlib
from pathlib import Path

import pandas as pd
import pytest

from cross_system_table_agent.core import (
    HeaderDetector,
    SpreadsheetReadError,
    UnsupportedSpreadsheetError,
    analyze_schema,
    infer_series_type,
    read_workbook,
)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_read_xlsx_multiple_sheets_abnormal_header_and_source_unchanged(tmp_path: Path) -> None:
    from openpyxl import Workbook

    source = tmp_path / "enterprise.xlsx"
    workbook = Workbook()
    first = workbook.active
    first.title = "Orders"
    first.append(["ACME 2026 Order Export", None, None])
    first.merge_cells("A1:C1")
    first.append([None, None, None])
    first.append(["Order ID", "Order Date", "Amount"])
    first.append([1001, datetime(2026, 1, 2), 12.5])
    first.append([1002, "not-a-date", None])
    second = workbook.create_sheet("People")
    second.append(["Name", "Department"])
    second.append(["Alice", "Finance"])
    workbook.save(source)
    before = _digest(source)

    loaded = read_workbook(source, header_row={"Orders": "auto", "People": 0})

    assert list(loaded.sheets) == ["Orders", "People"]
    orders = loaded.get_sheet("Orders")
    assert orders.header_row == 2
    assert orders.header_confidence > 0.7
    assert orders.dataframe.columns.tolist() == ["Order ID", "Order Date", "Amount"]
    assert orders.dataframe.shape == (2, 3)
    assert loaded.get_sheet("People").header_row == 0
    assert loaded.sha256 == before
    assert _digest(source) == before

    schema = analyze_schema(loaded)
    order_schema = schema.get_sheet("Orders")
    assert order_schema.header_row == 2
    assert order_schema.get_column("Order ID").inferred_type == "integer"
    assert order_schema.get_column("Amount").null_ratio == 0.5
    assert order_schema.get_column("Order ID").unique_ratio == 1.0
    assert schema.to_dict()["sheets"]["Orders"]["columns"][0]["sample_values"] == [1001, 1002]


def test_read_legacy_xls_and_recover_title_row(tmp_path: Path) -> None:
    import xlwt

    source = tmp_path / "legacy.xls"
    workbook = xlwt.Workbook()
    sheet = workbook.add_sheet("Data")
    sheet.write(0, 0, "Legacy Inventory")
    sheet.write(2, 0, "SKU")
    sheet.write(2, 1, "Qty")
    sheet.write(3, 0, "A-01")
    sheet.write(3, 1, 8)
    workbook.save(str(source))

    loaded = read_workbook(source)

    assert loaded.file_format == "xls"
    assert loaded.get_sheet().header_row == 2
    assert loaded.get_sheet().dataframe.to_dict(orient="records") == [{"SKU": "A-01", "Qty": 8}]


@pytest.mark.parametrize(
    ("encoding", "expected_encoding"),
    [("gb18030", "gb18030"), ("utf-8-sig", "utf-8-sig")],
)
def test_csv_encoding_delimiter_null_and_mixed_values(
    tmp_path: Path, encoding: str, expected_encoding: str
) -> None:
    source = tmp_path / f"records-{encoding}.csv"
    text = "编号;日期;金额;备注\n001;2026-08-01;12.50;\n002;异常日期;N/A;中文\n"
    source.write_bytes(text.encode(encoding))

    loaded = read_workbook(source)
    frame = loaded.get_sheet().dataframe

    assert loaded.delimiter == ";"
    assert loaded.encoding.casefold() == expected_encoding.casefold()
    assert frame.columns.tolist() == ["编号", "日期", "金额", "备注"]
    assert pd.isna(frame.loc[0, "备注"])
    assert frame.loc[1, "金额"] == "N/A"
    schema = analyze_schema(loaded).get_sheet()
    assert schema.get_column("日期").inferred_type == "mixed"
    assert schema.get_column("金额").inferred_type == "mixed"


def test_duplicate_and_empty_headers_are_preserved_with_safe_names(tmp_path: Path) -> None:
    source = tmp_path / "odd.csv"
    source.write_text("ID,,ID\n1,x,2\n", encoding="utf-8")

    sheet = read_workbook(source).get_sheet()

    assert sheet.dataframe.columns.tolist() == ["ID", "Column_2", "ID__2"]
    assert sheet.original_headers == ["ID", "", "ID"]
    assert any("empty headers" in warning for warning in sheet.warnings)
    assert any("duplicate headers" in warning for warning in sheet.warnings)
    schema = analyze_schema(sheet)
    assert schema.empty_header_positions == [1]
    assert schema.duplicate_header_names == ["ID"]


def test_all_numeric_table_is_treated_as_headerless() -> None:
    raw = pd.DataFrame([[1, 2], [3, 4], [5, 6]])
    detection = HeaderDetector().detect(raw)
    assert detection.row is None


def test_ambiguous_all_string_table_preserves_first_record_as_headerless(tmp_path: Path) -> None:
    source = tmp_path / "people-without-header.csv"
    source.write_text("Alice,Sales\nBob,Finance\nCarol,IT\n", encoding="utf-8")

    sheet = read_workbook(source).get_sheet()

    assert sheet.header_row is None
    assert sheet.dataframe.columns.tolist() == ["Column_1", "Column_2"]
    assert sheet.dataframe.to_dict(orient="records")[0] == {
        "Column_1": "Alice",
        "Column_2": "Sales",
    }
    assert any("ambiguous all-text" in warning for warning in sheet.warnings)


def test_null_like_business_codes_are_preserved_and_only_blanks_are_null(tmp_path: Path) -> None:
    source = tmp_path / "codes.csv"
    source.write_text(
        "Code,Value\nNA,North America\nN/A,not applicable\nNULL,literal\n"
        "None,literal\nnan,literal\nNaT,literal\n,blank\n   ,spaces\n",
        encoding="utf-8",
    )

    frame = read_workbook(source, header_row=0).get_sheet().dataframe

    assert frame["Code"].iloc[:6].tolist() == ["NA", "N/A", "NULL", "None", "nan", "NaT"]
    assert pd.isna(frame.loc[6, "Code"])
    assert pd.isna(frame.loc[7, "Code"])


def test_explicit_header_override_supports_headerless_and_per_sheet(tmp_path: Path) -> None:
    source = tmp_path / "numeric.csv"
    source.write_text("1,2\n3,4\n", encoding="utf-8")

    headerless = read_workbook(source, header_row=None).get_sheet()
    assert headerless.dataframe.columns.tolist() == ["Column_1", "Column_2"]
    assert headerless.dataframe.shape == (2, 2)

    explicit = read_workbook(source, header_row=0).get_sheet()
    assert explicit.dataframe.columns.tolist() == ["1", "2"]
    assert explicit.dataframe.to_dict(orient="records") == [{"1": "3", "2": "4"}]


@pytest.mark.parametrize("encoding", ["utf-8", "gb18030"])
def test_ragged_csv_preamble_and_quoted_newline_are_read_as_logical_records(
    tmp_path: Path, encoding: str
) -> None:
    source = tmp_path / f"ragged-{encoding}.csv"
    source.write_bytes(
        '导出报表\n姓名,年龄,备注\n张三,30,"第一行\n第二行"\n'.encode(encoding)
    )

    sheet = read_workbook(source, header_row=1).get_sheet()

    assert sheet.header_row == 1
    assert sheet.dataframe.columns.tolist() == ["姓名", "年龄", "备注"]
    assert sheet.dataframe.to_dict(orient="records") == [
        {"姓名": "张三", "年龄": "30", "备注": "第一行\n第二行"}
    ]


def test_schema_infers_empty_boolean_datetime_numeric_and_mixed() -> None:
    frame = pd.DataFrame(
        {
            "empty": [None, pd.NA, ""],
            "flag": ["yes", "no", None],
            "date": ["2026-01-01", "2026/02/03", None],
            "number": ["1", "2.5", None],
            "mixed": ["hello", 2, datetime(2026, 1, 1)],
        }
    )
    schema = analyze_schema(frame)

    assert schema.get_column("empty").inferred_type == "empty"
    assert schema.get_column("flag").inferred_type == "boolean"
    assert schema.get_column("date").inferred_type == "datetime"
    assert schema.get_column("number").inferred_type == "float"
    assert schema.get_column("mixed").inferred_type == "mixed"
    assert schema.get_column("empty").null_ratio == 1.0


def test_invalid_paths_and_extensions_report_clear_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_workbook(tmp_path / "missing.xlsx")
    text = tmp_path / "data.txt"
    text.write_text("a,b\n1,2", encoding="utf-8")
    with pytest.raises(UnsupportedSpreadsheetError):
        read_workbook(text)
