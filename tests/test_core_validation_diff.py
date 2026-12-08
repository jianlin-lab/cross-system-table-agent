from __future__ import annotations

import pandas as pd

from cross_system_table_agent.core import compute_diff, validate_dataframe


def _target_contract() -> dict[str, object]:
    return {
        "expected_columns": ["ID", "Date", "Status", "Amount"],
        "strict_order": True,
        "allow_extra_columns": False,
        "id_columns": ["ID"],
        "columns": {
            "ID": {"type": "integer", "required": True, "unique": True},
            "Date": {"type": "date", "date_format": "%Y-%m-%d", "required": True},
            "Status": {"type": "string", "enum": ["active", "disabled"], "required": True},
            "Amount": {"type": "float", "nullable": False},
        },
    }


def test_validation_accepts_valid_target_data() -> None:
    frame = pd.DataFrame(
        {
            "ID": [1, 2],
            "Date": ["2026-01-02", "2026-02-03"],
            "Status": ["active", "disabled"],
            "Amount": [1.2, 3],
        }
    )
    report = validate_dataframe(frame, _target_contract())
    assert report.is_valid
    assert report.error_count == 0
    assert report.checked_rules >= 10
    assert report.to_dict()["is_valid"] is True


def test_validation_reports_fields_order_types_dates_required_enum_and_duplicates() -> None:
    frame = pd.DataFrame(
        {
            "Date": ["2026/1/2", None, "2026-03-01"],
            "ID": [1, 1, "bad"],
            "Status": ["active", "unknown", "disabled"],
            "Extra": [1, 2, 3],
        },
        index=[10, 11, 12],
    )
    report = validate_dataframe(frame, _target_contract())
    codes = {issue.code for issue in report.issues}

    assert not report.is_valid
    assert {
        "missing_fields",
        "unexpected_fields",
        "column_order",
        "type_mismatch",
        "required_null",
        "date_format",
        "enum_violation",
        "duplicate_value",
        "duplicate_id",
    } <= codes
    type_issue = next(issue for issue in report.issues if issue.code == "type_mismatch")
    assert 12 in type_issue.row_indices


def test_validation_detects_unexpected_row_and_value_loss_with_mapping() -> None:
    source = pd.DataFrame({"legacy_id": [1, 2, 3], "legacy_name": ["A", "B", "C"]})
    target = pd.DataFrame({"ID": [1, 2], "Name": ["A", None]})
    contract = {
        "expected_columns": ["ID", "Name"],
        "allow_row_loss": False,
        "observed_removed_row_count": 1,
        "removed_row_non_null_counts": {"legacy_id": 1, "legacy_name": 1},
        "source_to_target_mapping": {"legacy_id": "ID", "legacy_name": "Name"},
        "columns": {"ID": "integer", "Name": "string"},
    }
    report = validate_dataframe(target, contract, source_dataframe=source)
    codes = [issue.code for issue in report.issues]
    assert "unexpected_row_loss" in codes
    # One removed row explains one absent value in each mapped column.  The
    # additional null introduced in Name is the only unexplained value loss.
    assert codes.count("unexpected_value_loss") == 1


def test_validation_can_explicitly_allow_intentional_loss() -> None:
    source = pd.DataFrame({"ID": [1, 2, 3]})
    target = pd.DataFrame({"ID": [1, 2]})
    report = validate_dataframe(
        target,
        {
            "expected_columns": ["ID"],
            "columns": {"ID": "integer"},
            "allow_row_loss": True,
            "max_row_loss_ratio": 0.5,
            "max_data_loss_ratio": 0.5,
        },
        source_dataframe=source,
    )
    assert report.is_valid


def test_validation_row_loss_limit_is_enforced_even_when_loss_is_allowed() -> None:
    source = pd.DataFrame({"ID": list(range(100)), "Value": [f"v{i}" for i in range(100)]})
    target = source.iloc[:10].copy()

    report = validate_dataframe(
        target,
        {
            "expected_columns": ["ID", "Value"],
            "columns": {"ID": "integer", "Value": "string"},
            "allow_row_loss": True,
            "max_row_loss_ratio": 0.05,
            "removed_row_non_null_counts": {"ID": 90, "Value": 90},
        },
        source_dataframe=source,
    )

    codes = [issue.code for issue in report.issues]
    assert "unexpected_row_loss" in codes
    assert "unexpected_value_loss" not in codes


def test_validation_combines_plan_ratio_with_exact_confirmed_row_allowance() -> None:
    source = pd.DataFrame({"ID": list(range(100))})
    accepted = source.iloc[:85].copy()
    rejected = source.iloc[:84].copy()
    contract = {
        "expected_columns": ["ID"],
        "columns": {"ID": "integer"},
        "allow_row_loss": True,
        "max_row_loss_ratio": 0.10,
        "allowed_row_loss_count": 5,
        "removed_row_non_null_counts": {"ID": 16},
    }

    accepted_report = validate_dataframe(
        accepted, contract, source_dataframe=source
    )
    rejected_report = validate_dataframe(
        rejected, contract, source_dataframe=source
    )

    assert accepted_report.is_valid
    row_issues = [
        issue for issue in rejected_report.issues if issue.code == "unexpected_row_loss"
    ]
    assert len(row_issues) == 1
    assert row_issues[0].count == 11


def test_added_rows_cannot_hide_removed_original_rows_by_net_count() -> None:
    source = pd.DataFrame({"ID": [1, 2]})
    replacement_rows = pd.DataFrame({"ID": [3, 4]})
    report = validate_dataframe(
        replacement_rows,
        {
            "expected_columns": ["ID"],
            "columns": {"ID": "integer"},
            "observed_removed_row_count": 2,
            "removed_row_non_null_counts": {"ID": 2},
        },
        source_dataframe=source,
    )

    issue = next(item for item in report.issues if item.code == "unexpected_row_loss")
    assert issue.count == 2


def test_validation_intentional_filter_does_not_double_count_value_loss() -> None:
    source = pd.DataFrame({"ID": [1, 2, 3], "Value": ["A", "B", "C"]})
    target = source.loc[source["ID"] >= 2].copy()

    report = validate_dataframe(
        target,
        {
            "expected_columns": ["ID", "Value"],
            "columns": {"ID": "integer", "Value": "string"},
            "allow_row_loss": True,
            "max_row_loss_ratio": 0.5,
            "max_data_loss_ratio": 0.0,
            "removed_row_non_null_counts": {"ID": 1, "Value": 1},
        },
        source_dataframe=source,
    )

    assert report.is_valid
    assert not any(issue.code == "unexpected_value_loss" for issue in report.issues)


def test_row_loss_cannot_mask_a_cleared_value_from_a_different_row() -> None:
    source = pd.DataFrame({"Value": [None, "x"]})
    target = pd.DataFrame({"Value": [None]}, index=[1])
    report = validate_dataframe(
        target,
        {
            "expected_columns": ["Value"],
            "columns": {"Value": {"type": "string", "nullable": True}},
            "allow_row_loss": True,
            "max_row_loss_ratio": 0.5,
            "removed_row_non_null_counts": {"Value": 0},
        },
        source_dataframe=source,
    )

    assert any(issue.code == "unexpected_value_loss" for issue in report.issues)


def test_validation_allows_only_the_explicitly_confirmed_cell_loss_count() -> None:
    source = pd.DataFrame({"Value": ["A", "B", "C"]})
    one_confirmed_loss = pd.DataFrame({"Value": ["A", None, "C"]})
    extra_unconfirmed_loss = pd.DataFrame({"Value": ["A", None, None]})
    contract = {
        "expected_columns": ["Value"],
        "columns": {"Value": {"type": "string", "nullable": True}},
        "source_to_target_mapping": {"Value": "Value"},
        "allowed_value_loss_counts": {"Value": 1},
        "max_data_loss_ratio": 0.0,
    }

    accepted = validate_dataframe(
        one_confirmed_loss, contract, source_dataframe=source
    )
    rejected = validate_dataframe(
        extra_unconfirmed_loss, contract, source_dataframe=source
    )

    assert accepted.is_valid
    unexpected = [
        issue for issue in rejected.issues if issue.code == "unexpected_value_loss"
    ]
    assert len(unexpected) == 1
    assert unexpected[0].count == 1


def test_exact_row_aligned_loss_cannot_be_hidden_by_a_value_added_elsewhere() -> None:
    source = pd.DataFrame({"Value": ["original", None]})
    target = pd.DataFrame({"Value": [None, "replacement"]})

    report = validate_dataframe(
        target,
        {
            "expected_columns": ["Value"],
            "columns": {"Value": {"type": "string", "nullable": True}},
            "source_to_target_mapping": {"Value": "Value"},
            "observed_value_loss_counts": {"Value": 1},
            "max_data_loss_ratio": 0.0,
        },
        source_dataframe=source,
    )

    issue = next(item for item in report.issues if item.code == "unexpected_value_loss")
    assert issue.count == 1


def test_exact_row_aligned_zero_loss_overrides_ambiguous_aggregate_counts() -> None:
    source = pd.DataFrame({"Value": ["kept", "removed"]})
    target = pd.DataFrame({"Value": ["kept"]})

    report = validate_dataframe(
        target,
        {
            "expected_columns": ["Value"],
            "columns": {"Value": {"type": "string", "nullable": True}},
            "source_to_target_mapping": {"Value": "Value"},
            "observed_removed_row_count": 1,
            "allowed_row_loss_count": 1,
            "removed_row_non_null_counts": {"Value": 1},
            "observed_value_loss_counts": {},
        },
        source_dataframe=source,
    )

    assert report.is_valid
    assert not any(issue.code == "unexpected_value_loss" for issue in report.issues)


def test_validation_normalizes_date_tokens_and_rejects_literal_or_native_dates() -> None:
    valid = validate_dataframe(
        pd.DataFrame({"Date": ["20260829"]}),
        {"expected_columns": ["Date"], "columns": {"Date": {"date_format": "YYYYMMDD"}}},
    )
    literal = validate_dataframe(
        pd.DataFrame({"Date": ["YYYYMMDD"]}),
        {"expected_columns": ["Date"], "columns": {"Date": {"date_format": "YYYYMMDD"}}},
    )
    native = validate_dataframe(
        pd.DataFrame({"Date": [pd.Timestamp("2026-08-29")]}),
        {"expected_columns": ["Date"], "columns": {"Date": {"date_format": "YYYYMMDD"}}},
    )

    assert valid.is_valid
    assert any(issue.code == "date_format" for issue in literal.issues)
    assert any(issue.code == "date_format" for issue in native.issues)


def test_diff_covers_cells_rows_fields_types_and_statistics() -> None:
    before = pd.DataFrame(
        {
            "ID": [1, 2, 3],
            "Name": ["A", "B", "C"],
            "Amount": [10, 20, 30],
            "Legacy": ["x", "y", "z"],
        }
    )
    after = pd.DataFrame(
        {
            "ID": [1, 3, 4],
            "Name": ["A", "Changed", "D"],
            "Amount": pd.Series(["10", "31", "40"], dtype="string"),
            "NewField": [True, False, True],
        }
    )
    result = compute_diff(before, after, key_columns=["ID"])

    assert result.has_changes
    assert result.added_columns == ["NewField"]
    assert result.deleted_columns == ["Legacy"]
    assert result.stats.added_rows == 1
    assert result.stats.deleted_rows == 1
    assert result.stats.modified_rows == 2
    assert result.stats.modified_cells == 3
    assert result.stats.added_fields == 1
    assert result.stats.deleted_fields == 1
    assert result.stats.type_changes >= 1
    assert result.deleted_rows[0].row_key == 2
    assert result.added_rows[0].row_key == 4
    assert any(change.column == "Name" and change.row_key == 3 for change in result.cell_changes)
    payload = result.to_dict()
    assert payload["stats"]["modified_cells"] == 3


def test_diff_uses_preserved_index_when_no_key_and_limits_details() -> None:
    before = pd.DataFrame({"value": [1, 2, 3]}, index=[10, 11, 12])
    after = pd.DataFrame({"value": [1, 4]}, index=[10, 12])
    result = compute_diff(before, after, max_details=1)

    assert result.stats.deleted_rows == 1
    assert result.stats.modified_cells == 1
    assert result.details_truncated
    assert len(result.cell_changes) + len(result.deleted_rows) == 1
