from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from cross_system_table_agent.core import (
    ExportError,
    ExportVerificationError,
    Exporter,
    SourceOverwriteError,
    export_dataframe,
    read_workbook,
)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("extension", [".xlsx", ".xls", ".csv"])
def test_export_formats_are_verified_and_reopenable(tmp_path: Path, extension: str) -> None:
    frame = pd.DataFrame(
        {
            "ID": [1, 2],
            "Date": [pd.Timestamp("2026-01-02"), pd.NaT],
            "Amount": [1.5, None],
            "Text": ["中文", "=1+1"],
        }
    )
    output = tmp_path / f"output{extension}"

    result = Exporter().export(frame, output)

    assert result.path == output.resolve()
    assert result.verified
    assert result.size_bytes > 0
    assert result.sha256 == _digest(output)
    reopened = read_workbook(output).get_sheet().dataframe
    assert reopened.shape == frame.shape
    assert reopened.columns.tolist() == frame.columns.tolist()
    assert reopened.loc[1, "Text"] == "=1+1"


def test_export_multiple_xlsx_sheets_and_safe_sheet_names(tmp_path: Path) -> None:
    output = tmp_path / "multi.xlsx"
    result = Exporter().export(
        {
            "Orders/2026": pd.DataFrame({"ID": [1]}),
            "orders:2026": pd.DataFrame({"ID": [2]}),
        },
        output,
    )
    assert result.sheet_names == ["Orders_2026", "orders_2026_2"]
    assert list(read_workbook(output).sheets) == result.sheet_names


def test_csv_rejects_multiple_sheets(tmp_path: Path) -> None:
    with pytest.raises(ExportError, match="exactly one sheet"):
        Exporter().export(
            {"A": pd.DataFrame({"x": [1]}), "B": pd.DataFrame({"x": [2]})},
            tmp_path / "multi.csv",
        )


def test_csv_custom_delimiter_round_trip(tmp_path: Path) -> None:
    output = tmp_path / "semicolon.csv"
    Exporter().export(pd.DataFrame({"ID": [1], "Text": ["a,b"]}), output, delimiter=";")
    assert ";" in output.read_text(encoding="utf-8-sig").splitlines()[0]
    reopened = read_workbook(output)
    assert reopened.delimiter == ";"
    assert reopened.get_sheet().dataframe.loc[0, "Text"] == "a,b"


def test_export_never_overwrites_source_even_when_overwrite_true(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    source.write_text("ID,Value\n1,A\n", encoding="utf-8")
    before = _digest(source)
    workbook = read_workbook(source)

    with pytest.raises(SourceOverwriteError):
        Exporter().export(workbook, source, overwrite=True)
    with pytest.raises(SourceOverwriteError):
        export_dataframe(
            pd.DataFrame({"ID": [2]}),
            source,
            source_paths=[source],
            overwrite=True,
        )
    assert _digest(source) == before


def test_existing_unrelated_output_requires_explicit_overwrite(tmp_path: Path) -> None:
    output = tmp_path / "result.csv"
    output.write_text("old", encoding="utf-8")
    with pytest.raises(FileExistsError):
        Exporter().export(pd.DataFrame({"x": [1]}), output)
    Exporter().export(pd.DataFrame({"x": [2]}), output, overwrite=True)
    # CSV ingestion intentionally preserves lexical values (for example IDs
    # with leading zeroes); schema inference still identifies numeric content.
    assert read_workbook(output).get_sheet().dataframe["x"].tolist() == ["2"]


def test_export_failure_does_not_leave_partial_output(tmp_path: Path) -> None:
    output = tmp_path / "too-wide.xls"
    frame = pd.DataFrame(columns=[f"c{i}" for i in range(257)])
    with pytest.raises(ExportError, match="256 column"):
        Exporter().export(frame, output)
    assert not output.exists()
    assert not list(tmp_path.glob("*.tmp.xls"))


@pytest.mark.parametrize("extension", [".xlsx", ".xls", ".csv"])
def test_generic_reopen_verification_detects_same_shape_value_corruption_without_leak(
    tmp_path: Path, extension: str
) -> None:
    output = tmp_path / f"corrupt{extension}"
    expected = pd.DataFrame({"ID": [1], "Value": ["TOP_SECRET_EXPECTED"]})
    actual = pd.DataFrame({"ID": [1], "Value": ["TOP_SECRET_CORRUPT"]})
    Exporter().export(actual, output, verify=False)

    with pytest.raises(ExportVerificationError) as caught:
        Exporter._verify(
            output,
            extension,
            {"Sheet1": expected},
            encoding="utf-8-sig",
            delimiter=",",
            include_header=True,
        )

    message = str(caught.value)
    assert "TOP_SECRET_EXPECTED" not in message
    assert "TOP_SECRET_CORRUPT" not in message


@pytest.mark.parametrize("bad_value", [float("inf"), float("-inf")])
def test_xlsx_preflight_rejects_non_finite_numbers_atomically(
    tmp_path: Path, bad_value: float
) -> None:
    output = tmp_path / "existing.xlsx"
    output.write_bytes(b"existing-output")

    with pytest.raises(ExportError, match="non-finite number"):
        Exporter().export(
            pd.DataFrame({"Value": [bad_value]}),
            output,
            overwrite=True,
        )

    assert output.read_bytes() == b"existing-output"
    assert not list(tmp_path.glob(".*.tmp.xlsx"))


def test_xlsx_preflight_rejects_oversized_text_without_leaking_it(tmp_path: Path) -> None:
    output = tmp_path / "existing.xlsx"
    output.write_bytes(b"existing-output")
    secret = "DO_NOT_LEAK_" + ("x" * 32_756)

    with pytest.raises(ExportError, match="exceeds 32767 characters") as caught:
        Exporter().export(
            pd.DataFrame({"Value": [secret]}),
            output,
            overwrite=True,
        )

    assert secret not in str(caught.value)
    assert output.read_bytes() == b"existing-output"
    assert not list(tmp_path.glob(".*.tmp.xlsx"))


def test_xlsx_preflight_rejects_illegal_control_character_atomically(tmp_path: Path) -> None:
    output = tmp_path / "existing.xlsx"
    output.write_bytes(b"existing-output")
    secret = "abc\x01def"

    with pytest.raises(ExportError, match="illegal control character") as caught:
        Exporter().export(
            pd.DataFrame({"Value": [secret]}),
            output,
            overwrite=True,
        )

    assert secret not in str(caught.value)
    assert "abc" not in str(caught.value)
    assert output.read_bytes() == b"existing-output"
    assert not list(tmp_path.glob(".*.tmp.xlsx"))


@pytest.mark.parametrize("extension", [".xlsx", ".xls"])
def test_excel_large_integer_precision_loss_keeps_old_output_and_original_error(
    tmp_path: Path, extension: str
) -> None:
    output = tmp_path / f"existing{extension}"
    output.write_bytes(b"existing-output")
    unsafe_integer = 9_007_199_254_740_993

    with pytest.raises(ExportVerificationError) as caught:
        Exporter().export(
            pd.DataFrame({"Value": [unsafe_integer]}),
            output,
            overwrite=True,
        )

    assert str(unsafe_integer) not in str(caught.value)
    assert output.read_bytes() == b"existing-output"
    assert not list(tmp_path.glob(f".*.tmp{extension}"))


def test_xlsx_preflight_accepts_nan_as_blank_and_exact_character_limit(tmp_path: Path) -> None:
    from openpyxl import load_workbook

    output = tmp_path / "valid.xlsx"
    Exporter().export(
        pd.DataFrame({"Text": ["x" * 32_767], "Missing": [float("nan")]}),
        output,
    )

    workbook = load_workbook(output, read_only=True)
    assert len(workbook.active["A2"].value) == 32_767
    assert workbook.active["B2"].value is None
    workbook.close()


@pytest.mark.parametrize(
    "bad_value",
    [
        pytest.param(float("inf"), id="infinity"),
        pytest.param("SENSITIVE_" + ("x" * 32_758), id="oversized-text"),
        pytest.param("abc\x01def", id="illegal-control-character"),
    ],
)
def test_xlsx_template_preflight_fails_before_touching_existing_output(
    tmp_path: Path, bad_value: object
) -> None:
    from openpyxl import Workbook

    template = tmp_path / "template.xlsx"
    workbook = Workbook()
    workbook.active.append(["Value"])
    workbook.active.append(["sample"])
    workbook.save(template)
    output = tmp_path / "result.xlsx"
    output.write_bytes(b"existing-output")

    with pytest.raises(ExportError) as caught:
        Exporter().export_to_xlsx_template(
            pd.DataFrame({"Value": [bad_value]}),
            template,
            output,
            sheet_name="Sheet",
            header_row=0,
            overwrite=True,
        )

    assert "SENSITIVE_" not in str(caught.value)
    assert "abc" not in str(caught.value)
    assert output.read_bytes() == b"existing-output"
    assert not list(tmp_path.glob(".*.tmp.xlsx"))


def test_headerless_xlsx_template_writes_and_verifies_without_generated_header(
    tmp_path: Path,
) -> None:
    from openpyxl import Workbook, load_workbook

    template = tmp_path / "headerless-template.xlsx"
    workbook = Workbook()
    workbook.active.append(["sample", "row"])
    workbook.active.append(["stale", "data"])
    workbook.save(template)
    output = tmp_path / "headerless-result.xlsx"

    result = Exporter().export_to_xlsx_template(
        pd.DataFrame({"Column_1": ["A", "B"], "Column_2": [1, 2]}),
        template,
        output,
        sheet_name="Sheet",
        header_row=None,
    )

    assert result.verified
    reopened = load_workbook(output, read_only=True)
    assert list(reopened.active.values) == [("A", 1), ("B", 2)]
    reopened.close()


def test_xlsx_template_export_preserves_preamble_other_sheets_and_styles(tmp_path: Path) -> None:
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import PatternFill

    template = tmp_path / "target-template.xlsx"
    output = tmp_path / "result.xlsx"
    workbook = Workbook()
    target = workbook.active
    target.title = "Import"
    target["A1"] = "Enterprise Import Template"
    target["A3"] = "ID"
    target["B3"] = "Name"
    target["A4"] = 999
    target["B4"] = "sample"
    target["A4"].fill = PatternFill(fill_type="solid", fgColor="FFF2CC")
    target["B4"].fill = PatternFill(fill_type="solid", fgColor="FFF2CC")
    target["A5"] = 998
    target["B5"] = "stale"
    lookup = workbook.create_sheet("Lookup")
    lookup["A1"] = "DO NOT CHANGE"
    lookup.sheet_state = "hidden"
    workbook.save(template)
    before = _digest(template)

    result = Exporter().export_to_xlsx_template(
        pd.DataFrame({"ID": [1, 2, 3], "Name": ["Alice", "Bob", "=literal"]}),
        template,
        output,
        sheet_name="Import",
        header_row=2,
        source_paths=[template],
    )

    assert result.verified
    assert result.sheet_names == ["Import", "Lookup"]
    assert _digest(template) == before
    reopened = load_workbook(output, data_only=False)
    assert reopened["Import"]["A1"].value == "Enterprise Import Template"
    assert [reopened["Import"].cell(3, column).value for column in (1, 2)] == ["ID", "Name"]
    assert [reopened["Import"].cell(row, 1).value for row in (4, 5, 6)] == [1, 2, 3]
    assert reopened["Import"]["B6"].value == "=literal"
    assert reopened["Import"]["B6"].data_type == "s"
    assert reopened["Import"]["A6"].fill.fgColor.rgb == "00FFF2CC"
    assert reopened["Lookup"]["A1"].value == "DO NOT CHANGE"
    assert reopened["Lookup"].sheet_state == "hidden"
    reopened.close()


def test_xlsx_template_export_refuses_template_overwrite_and_column_mismatch(tmp_path: Path) -> None:
    from openpyxl import Workbook

    template = tmp_path / "target.xlsx"
    workbook = Workbook()
    workbook.active.append(["ID", "Name"])
    workbook.save(template)

    with pytest.raises(SourceOverwriteError):
        Exporter().export_to_xlsx_template(
            pd.DataFrame({"ID": [1], "Name": ["A"]}),
            template,
            template,
            sheet_name="Sheet",
        )
    with pytest.raises(ExportError, match="do not match"):
        Exporter().export_to_xlsx_template(
            pd.DataFrame({"Wrong": [1]}),
            template,
            tmp_path / "mismatch.xlsx",
            sheet_name="Sheet",
        )


def test_csv_template_export_preserves_preamble_format_and_discards_samples(tmp_path: Path) -> None:
    import csv

    template = tmp_path / "target.csv"
    output = tmp_path / "result.csv"
    template.write_bytes(
        "导入说明;\n版本;1\n编号;名称\n示例;模板\n过期;数据\n".encode("gb18030")
    )
    before = _digest(template)

    result = Exporter().export_to_csv_template(
        pd.DataFrame({"编号": ["001", "002"], "名称": ["张三", "a;b"]}),
        template,
        output,
        header_row=2,
        template_encoding="gb18030",
        template_delimiter=";",
        source_paths=[template],
    )

    assert result.verified
    assert _digest(template) == before
    with output.open("r", encoding="gb18030", newline="") as stream:
        records = list(csv.reader(stream, delimiter=";"))
    assert records == [
        ["导入说明", ""],
        ["版本", "1"],
        ["编号", "名称"],
        ["001", "张三"],
        ["002", "a;b"],
    ]


def test_headerless_csv_template_export_emits_no_generated_header(tmp_path: Path) -> None:
    template = tmp_path / "headerless.csv"
    output = tmp_path / "result.csv"
    template.write_text("sample,record\nstale,data\n", encoding="utf-8")

    Exporter().export_to_csv_template(
        pd.DataFrame({"Column_1": ["A", "B"], "Column_2": ["1", "2"]}),
        template,
        output,
        header_row=None,
        template_encoding="utf-8",
        template_delimiter=",",
    )

    assert output.read_text(encoding="utf-8") == "A,1\nB,2\n"


def test_csv_template_failure_keeps_existing_output_atomic(tmp_path: Path) -> None:
    template = tmp_path / "template.csv"
    output = tmp_path / "result.csv"
    template.write_text("Name\nsample\n", encoding="utf-8")
    output.write_bytes(b"existing-output")

    with pytest.raises(UnicodeEncodeError):
        Exporter().export_to_csv_template(
            pd.DataFrame({"Name": ["中文"]}),
            template,
            output,
            header_row=0,
            template_encoding="utf-8",
            template_delimiter=",",
            encoding="ascii",
            overwrite=True,
        )

    assert output.read_bytes() == b"existing-output"
    assert not list(tmp_path.glob(".*.tmp.csv"))


def test_xlsx_template_preserves_obvious_footer_and_refuses_overlap(tmp_path: Path) -> None:
    from openpyxl import Workbook, load_workbook

    template = tmp_path / "footer-template.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet["A1"] = "Preamble"
    sheet["A3"] = "ID"
    sheet["B3"] = "Name"
    sheet.append([1, "sample"])
    sheet.append([2, "stale"])
    sheet.merge_cells("A7:B7")
    sheet["A7"] = "FOOTER - KEEP"
    workbook.save(template)

    output = tmp_path / "footer-result.xlsx"
    Exporter().export_to_xlsx_template(
        pd.DataFrame({"ID": [10, 11], "Name": ["A", "B"]}),
        template,
        output,
        sheet_name="Sheet",
        header_row=2,
    )
    reopened = load_workbook(output)
    assert reopened["Sheet"]["A7"].value == "FOOTER - KEEP"
    assert reopened["Sheet"].merged_cells.ranges
    reopened.close()

    with pytest.raises(ExportError, match="overlap a preserved template footer"):
        Exporter().export_to_xlsx_template(
            pd.DataFrame({"ID": [10, 11, 12], "Name": ["A", "B", "C"]}),
            template,
            tmp_path / "overlap.xlsx",
            sheet_name="Sheet",
            header_row=2,
        )
    assert not (tmp_path / "overlap.xlsx").exists()


def test_xlsx_template_updates_matching_excel_table_ref_and_keeps_footer(tmp_path: Path) -> None:
    from openpyxl import Workbook, load_workbook
    from openpyxl.worksheet.table import Table, TableStyleInfo

    template = tmp_path / "table-template.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Import"
    sheet.append(["Preamble"])
    sheet.append([])
    sheet.append(["ID", "Name"])
    sheet.append([1, "sample"])
    sheet.append([2, "stale"])
    table = Table(displayName="ImportTable", ref="A3:B5")
    table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    sheet.add_table(table)
    sheet["A7"] = "FOOTER"
    workbook.save(template)

    output = tmp_path / "table-result.xlsx"
    Exporter().export_to_xlsx_template(
        pd.DataFrame({"ID": [10, 11, 12], "Name": ["A", "B", "C"]}),
        template,
        output,
        sheet_name="Import",
        header_row=2,
    )

    reopened = load_workbook(output)
    assert reopened["Import"].tables["ImportTable"].ref == "A3:B6"
    assert reopened["Import"].tables["ImportTable"].autoFilter.ref == "A3:B6"
    assert reopened["Import"]["A7"].value == "FOOTER"
    reopened.close()
