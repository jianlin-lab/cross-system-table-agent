from __future__ import annotations

import pandas as pd
import pytest
from time import perf_counter

from cross_system_table_agent.core import (
    DateFormatError,
    OperationError,
    OperationsEngine,
    apply_operations,
    normalize_date_format,
)


def test_full_structured_operations_pipeline_and_audit() -> None:
    source = pd.DataFrame(
        {
            "record_id": [1, 2, 2, 3],
            "full_name": [" Alice ", " Bob ", " Bob ", " Carol "],
            "region_code": ["CN-BJ", "US-NY", "US-NY", "CN-SH"],
            "date": ["2026/01/02", "2026-02-03", "2026-02-03", "invalid"],
            "status": ["ACTIVE", "disabled", "disabled", "ACTIVE"],
            "amount": ["12.5", "7", "7", None],
            "note": [" Tel: 123 ", None, None, " Tel: 456 "],
        }
    )
    operations = [
        {"op": "Filter", "column": "record_id", "operator": "gte", "value": 2},
        {"op": "Trim", "columns": ["full_name", "note"]},
        {"op": "RegexReplace", "column": "note", "pattern": r"Tel:\s*", "replacement": ""},
        {"op": "FillNull", "columns": ["amount", "note"], "value": "0"},
        {"op": "FormatDate", "column": "date", "output_format": "%Y-%m-%d"},
        {
            "op": "MapEnum",
            "column": "status",
            "mapping": {"active": "1", "disabled": "0"},
            "case_sensitive": False,
        },
        {"op": "Split", "column": "region_code", "into": ["country", "region"], "delimiter": "-"},
        {
            "op": "Merge",
            "columns": ["country", "region"],
            "into": "region_label",
            "separator": "/",
            "keep_original": False,
        },
        {"op": "Rename", "mapping": {"record_id": "id", "full_name": "name"}},
        {"op": "Cast", "types": {"id": "integer", "amount": "float"}, "errors": "coerce"},
        {"op": "DropDuplicates", "subset": ["id"], "keep": "first"},
        {
            "op": "ReorderColumns",
            "columns": ["id", "name", "date", "status", "amount", "region_label", "note"],
            "append_unlisted": False,
            "drop_unlisted": True,
        },
    ]

    result = OperationsEngine().execute(source, operations)
    output = result.dataframe

    assert source.columns.tolist()[0] == "record_id"
    assert len(source) == 4  # input is never mutated
    assert output.columns.tolist() == ["id", "name", "date", "status", "amount", "region_label", "note"]
    assert output["id"].tolist() == [2, 3]
    assert output["name"].tolist() == ["Bob", "Carol"]
    assert output["status"].tolist() == ["0", "1"]
    assert output["region_label"].tolist() == ["US/NY", "CN/SH"]
    assert output.loc[3, "date"] is pd.NA or pd.isna(output.loc[3, "date"])
    assert str(output["id"].dtype) == "Int64"
    assert str(output["amount"].dtype) == "Float64"
    assert len(result.audits) == len(operations)
    assert result.audits[0].rows_before == 4
    assert result.audits[0].rows_after == 3
    assert result.audits[-1].columns_after == output.columns.tolist()
    assert result.to_dict()["row_count"] == 2


@pytest.mark.parametrize(
    ("operator", "value", "expected"),
    [
        ("contains", "LPH", [1]),
        ("startswith", "AL", [1]),
        ("endswith", "TA", [2]),
        ("regex", "^a.*a$", [1]),
        ("in", ["ALPHA", "Gamma"], [1]),
        ("not_in", ["ALPHA", "Gamma"], [2, 3]),
        ("is_null", None, [3]),
        ("not_null", None, [1, 2]),
    ],
)
def test_filter_operators(operator: str, value: object, expected: list[int]) -> None:
    frame = pd.DataFrame({"id": [1, 2, 3], "text": ["Alpha", "beta", None]})
    operation = {
        "op": "Filter",
        "column": "text",
        "operator": operator,
        "value": value,
        "case_sensitive": False,
    }
    assert apply_operations(frame, [operation])["id"].tolist() == expected


def test_filter_multiple_conditions_any_and_negate() -> None:
    frame = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    result = apply_operations(
        frame,
        [
            {
                "type": "filter",
                "params": {
                    "conditions": [
                        {"column": "a", "operator": "eq", "value": 1},
                        {"column": "b", "operator": "eq", "value": "z"},
                    ],
                    "logic": "any",
                    "negate": True,
                },
            }
        ],
    )
    assert result["a"].tolist() == [2]


def test_filter_symbol_operator_and_case_insensitive_equality() -> None:
    frame = pd.DataFrame({"number": [1, 2, 3], "text": ["Alpha", "ALPHA", "Beta"]})
    output = apply_operations(
        frame,
        [
            {
                "op": "Filter",
                "conditions": [
                    {"column": "number", "operator": ">=", "value": 2},
                    {"column": "text", "operator": "==", "value": "alpha"},
                ],
                "case_sensitive": False,
            }
        ],
    )
    assert output["number"].tolist() == [2]


def test_split_regex_more_or_fewer_parts_and_keep_original() -> None:
    frame = pd.DataFrame({"value": ["a  b  c", "x", None]})
    output = apply_operations(
        frame,
        [
            {
                "op": "Split",
                "column": "value",
                "into": ["one", "rest"],
                "regex_pattern": r"\s+",
                "keep_original": True,
            }
        ],
    )
    assert output.columns.tolist() == ["value", "one", "rest"]
    assert output.loc[0, "rest"] == "b  c"
    assert pd.isna(output.loc[1, "rest"])


def test_split_regex_catastrophic_backtracking_fails_with_bounded_timeout() -> None:
    frame = pd.DataFrame({"value": ["a" * 100_000 + "!"]})
    started = perf_counter()

    with pytest.raises(OperationError, match="per-cell safety timeout"):
        apply_operations(
            frame,
            [
                {
                    "op": "Split",
                    "column": "value",
                    "into": ["left", "right"],
                    "regex_pattern": r"(a|aa)+$",
                }
            ],
        )

    assert perf_counter() - started < 2.0


def test_split_regex_enforces_pattern_and_cell_length_limits() -> None:
    with pytest.raises(OperationError, match="pattern exceeds"):
        apply_operations(
            pd.DataFrame({"value": ["safe"]}),
            [
                {
                    "op": "Split",
                    "column": "value",
                    "into": ["left", "right"],
                    "regex_pattern": "a" * 513,
                }
            ],
        )
    with pytest.raises(OperationError, match="input cell exceeds"):
        apply_operations(
            pd.DataFrame({"value": ["a" * 1_000_001]}),
            [
                {
                    "op": "Split",
                    "column": "value",
                    "into": ["left", "right"],
                    "regex_pattern": r"\s+",
                }
            ],
        )


def test_fill_forward_map_default_and_cast_ignore() -> None:
    frame = pd.DataFrame({"group": ["A", None, "B"], "value": ["1", "bad", "3"]})
    output = apply_operations(
        frame,
        [
            {"op": "FillNull", "column": "group", "method": "ffill"},
            {
                "op": "MapEnum",
                "column": "group",
                "mapping": {"A": "Alpha"},
                "default": "Other",
            },
            {"op": "Cast", "column": "value", "dtype": "integer", "errors": "ignore"},
        ],
    )
    assert output["group"].tolist() == ["Alpha", "Alpha", "Other"]
    assert output["value"].tolist() == ["1", "bad", "3"]


def test_operation_failure_is_contextual_and_input_is_unchanged() -> None:
    frame = pd.DataFrame({"a": [1], "b": [2]})
    original = frame.copy(deep=True)
    with pytest.raises(OperationError, match=r"operation\[1\].*Rename"):
        OperationsEngine().execute(
            frame,
            [
                {"op": "FillNull", "column": "a", "value": 0},
                {"op": "Rename", "mapping": {"missing": "x"}},
            ],
        )
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize(
    ("date_format", "expected"),
    [
        ("YYYYMMDD", "20260829"),
        ("YYYY-MM-DD", "2026-08-29"),
        ("YYYY/MM/DD", "2026/08/29"),
        ("DD/MM/YYYY", "29/08/2026"),
        ("MM/DD/YYYY", "08/29/2026"),
        ("YYYY-MM-DD HH:mm:ss", "2026-08-29 13:14:15"),
    ],
)
def test_format_date_normalizes_common_agent_tokens(date_format: str, expected: str) -> None:
    frame = pd.DataFrame({"date": ["2026-08-29 13:14:15"]})

    output = apply_operations(
        frame,
        [{"op": "FormatDate", "column": "date", "output_format": date_format}],
    )

    assert output.loc[0, "date"] == expected


def test_unknown_plain_date_format_fails_closed() -> None:
    with pytest.raises(DateFormatError, match="Unsupported date format"):
        normalize_date_format("YEAR-MONTH-DAY")
    with pytest.raises(OperationError, match="Unsupported date format"):
        apply_operations(
            pd.DataFrame({"date": ["2026-08-29"]}),
            [{"op": "FormatDate", "column": "date", "output_format": "YEAR"}],
        )


def test_format_date_normalizes_common_input_token() -> None:
    output = apply_operations(
        pd.DataFrame({"date": ["20260829"]}),
        [
            {
                "op": "FormatDate",
                "column": "date",
                "input_format": "YYYYMMDD",
                "output_format": "DD/MM/YYYY",
            }
        ],
    )

    assert output.loc[0, "date"] == "29/08/2026"


@pytest.mark.parametrize(
    "operation",
    [
        {"op": "Unknown"},
        {"op": "Rename", "mapping": {"a": "b"}},
        {"op": "ReorderColumns", "columns": ["a"], "append_unlisted": False},
        {"op": "Cast", "column": "a", "dtype": "exotic"},
    ],
)
def test_invalid_operation_plans_fail_closed(operation: dict[str, object]) -> None:
    frame = pd.DataFrame({"a": [1], "b": [2]})
    with pytest.raises(OperationError):
        OperationsEngine().execute(frame, [operation])
