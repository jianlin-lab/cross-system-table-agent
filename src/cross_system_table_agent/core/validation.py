"""Validation of transformed data against a target-system contract."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
import logging
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .models import SheetSchema
from .date_formats import normalize_date_format
from .schema import infer_series_type, is_null, scalar_kind


_LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class ColumnRule:
    dtype: str | None = None
    required: bool = False
    nullable: bool = True
    date_format: str | None = None
    enum: list[Any] | None = None
    unique: bool = False

    @classmethod
    def from_value(cls, value: "ColumnRule | Mapping[str, Any] | str") -> "ColumnRule":
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(dtype=value)
        if not isinstance(value, Mapping):
            raise TypeError("column rule must be a ColumnRule, dtype string or mapping")
        enum = value.get("enum", value.get("allowed_values"))
        return cls(
            dtype=value.get("dtype", value.get("type")),
            required=bool(value.get("required", False)),
            nullable=bool(value.get("nullable", not value.get("required", False))),
            date_format=value.get("date_format"),
            enum=list(enum) if enum is not None else None,
            unique=bool(value.get("unique", False)),
        )


@dataclass(slots=True)
class ValidationSpec:
    expected_columns: list[str] = field(default_factory=list)
    column_rules: dict[str, ColumnRule] = field(default_factory=dict)
    enforce_column_order: bool = True
    allow_extra_columns: bool = False
    id_columns: list[str] = field(default_factory=list)
    allow_row_loss: bool = False
    max_row_loss_ratio: float = 0.0
    allowed_row_loss_count: int = 0
    observed_removed_row_count: int | None = None
    max_data_loss_ratio: float = 0.0
    source_to_target_mapping: dict[str, str] = field(default_factory=dict)
    allowed_value_loss_counts: dict[str, int] = field(default_factory=dict)
    removed_row_non_null_counts: dict[str, int] = field(default_factory=dict)
    # When the caller can retain stable row identity across the conversion,
    # this records exact non-null -> null transitions for retained source
    # rows.  ``None`` means that only aggregate counts are available; an
    # empty dict means exact comparison was performed and found no loss.
    observed_value_loss_counts: dict[str, int] | None = None

    @classmethod
    def from_schema(cls, schema: SheetSchema) -> "ValidationSpec":
        rules: dict[str, ColumnRule] = {}
        for column in schema.columns:
            dtype = None if column.inferred_type == "empty" else column.inferred_type
            rules[column.name] = ColumnRule(dtype=dtype)
        return cls(expected_columns=schema.column_names, column_rules=rules)

    @classmethod
    def from_value(
        cls,
        value: "ValidationSpec | SheetSchema | Mapping[str, Any] | Sequence[str] | None",
    ) -> "ValidationSpec":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, SheetSchema):
            return cls.from_schema(value)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return cls(expected_columns=[str(column) for column in value])
        if not isinstance(value, Mapping):
            raise TypeError("target schema must be ValidationSpec, SheetSchema, mapping or column list")
        raw_rules = value.get("column_rules", value.get("columns", {}))
        rules: dict[str, ColumnRule] = {}
        if isinstance(raw_rules, Mapping):
            rules = {str(name): ColumnRule.from_value(rule) for name, rule in raw_rules.items()}
        elif isinstance(raw_rules, Sequence) and not isinstance(raw_rules, (str, bytes)):
            for item in raw_rules:
                if not isinstance(item, Mapping) or "name" not in item:
                    raise TypeError("columns list entries must contain a name")
                name = str(item["name"])
                rules[name] = ColumnRule.from_value(item)
        else:
            raise TypeError("columns/column_rules must be an object or list")
        expected = value.get("expected_columns", value.get("column_order"))
        if expected is None:
            expected = list(rules)
        return cls(
            expected_columns=[str(column) for column in expected],
            column_rules=rules,
            enforce_column_order=bool(value.get("enforce_column_order", value.get("strict_order", True))),
            allow_extra_columns=bool(value.get("allow_extra_columns", False)),
            id_columns=[str(column) for column in value.get("id_columns", [])],
            allow_row_loss=bool(value.get("allow_row_loss", False)),
            max_row_loss_ratio=float(value.get("max_row_loss_ratio", 0.0)),
            allowed_row_loss_count=max(0, int(value.get("allowed_row_loss_count", 0))),
            observed_removed_row_count=(
                max(0, int(value["observed_removed_row_count"]))
                if value.get("observed_removed_row_count") is not None
                else None
            ),
            max_data_loss_ratio=float(value.get("max_data_loss_ratio", 0.0)),
            source_to_target_mapping={
                str(source): str(target)
                for source, target in value.get("source_to_target_mapping", {}).items()
            },
            allowed_value_loss_counts={
                str(source): max(0, int(count))
                for source, count in value.get("allowed_value_loss_counts", {}).items()
            },
            removed_row_non_null_counts={
                str(source): max(0, int(count))
                for source, count in value.get("removed_row_non_null_counts", {}).items()
            },
            observed_value_loss_counts=(
                {
                    str(source): max(0, int(count))
                    for source, count in value["observed_value_loss_counts"].items()
                }
                if isinstance(value.get("observed_value_loss_counts"), Mapping)
                else None
            ),
        )


@dataclass(slots=True)
class ValidationIssue:
    code: str
    severity: str
    message: str
    confidence: float = 1.0
    column: str | None = None
    row_indices: list[Any] = field(default_factory=list)
    count: int = 0
    samples: list[Any] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["row_indices"] = [_serialise(value) for value in self.row_indices]
        result["samples"] = [_serialise(value) for value in self.samples]
        return result


@dataclass(slots=True)
class ValidationReport:
    issues: list[ValidationIssue]
    row_count: int
    columns: list[str]
    checked_rules: int

    @property
    def is_valid(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)

    @property
    def error_count(self) -> int:
        return sum(issue.severity == "error" for issue in self.issues)

    @property
    def warning_count(self) -> int:
        return sum(issue.severity == "warning" for issue in self.issues)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "row_count": self.row_count,
            "columns": list(self.columns),
            "checked_rules": self.checked_rules,
            "issues": [issue.to_dict() for issue in self.issues],
        }


def _serialise(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _serialise(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_serialise(item) for item in value]
    if value is None or value is pd.NA:
        return None
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    return value


class ValidationEngine:
    def validate(
        self,
        dataframe: pd.DataFrame,
        target_schema: ValidationSpec | SheetSchema | Mapping[str, Any] | Sequence[str] | None,
        *,
        source_dataframe: pd.DataFrame | None = None,
    ) -> ValidationReport:
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame")
        spec = ValidationSpec.from_value(target_schema)
        issues: list[ValidationIssue] = []
        checked = 0
        actual = [str(column) for column in dataframe.columns]
        expected = spec.expected_columns or list(spec.column_rules)

        if expected:
            checked += 1
            missing = [column for column in expected if column not in actual]
            if missing:
                issues.append(
                    ValidationIssue(
                        code="missing_fields",
                        severity="error",
                        message=f"Missing target field(s): {missing}",
                        count=len(missing),
                        samples=missing[:20],
                    )
                )
            extras = [column for column in actual if column not in expected]
            if extras and not spec.allow_extra_columns:
                issues.append(
                    ValidationIssue(
                        code="unexpected_fields",
                        severity="error",
                        message=f"Unexpected field(s): {extras}",
                        count=len(extras),
                        samples=extras[:20],
                    )
                )
            if spec.enforce_column_order:
                checked += 1
                projected = [column for column in actual if column in expected]
                expected_present = [column for column in expected if column in actual]
                if projected != expected_present:
                    issues.append(
                        ValidationIssue(
                            code="column_order",
                            severity="error",
                            message=f"Column order {actual} does not match target order {expected}",
                        )
                    )

        for column, rule in spec.column_rules.items():
            if column not in dataframe.columns:
                continue
            series = dataframe[column]
            null_mask = series.map(is_null)
            if rule.required or not rule.nullable:
                checked += 1
                blank_mask = series.map(lambda value: isinstance(value, str) and not value.strip())
                bad = null_mask | blank_mask
                if bad.any():
                    issues.append(
                        self._row_issue(
                            "required_null",
                            f"Required field {column!r} contains null/blank values",
                            column,
                            series,
                            bad,
                        )
                    )
            if rule.dtype:
                checked += 1
                valid = self._type_valid_mask(series, rule.dtype) | null_mask
                invalid = ~valid
                if invalid.any():
                    inferred, _, _ = infer_series_type(series)
                    issues.append(
                        self._row_issue(
                            "type_mismatch",
                            f"Field {column!r} must be {rule.dtype}; inferred {inferred}",
                            column,
                            series,
                            invalid,
                        )
                    )
            if rule.date_format:
                checked += 1
                normalised_date_format = normalize_date_format(rule.date_format)
                invalid = ~series.map(
                    lambda value: self._matches_date_format(value, normalised_date_format)
                ) & ~null_mask
                if invalid.any():
                    issues.append(
                        self._row_issue(
                            "date_format",
                            f"Field {column!r} does not match date format {rule.date_format!r}",
                            column,
                            series,
                            invalid,
                        )
                    )
            if rule.enum is not None:
                checked += 1
                invalid = ~series.isin(rule.enum) & ~null_mask
                if invalid.any():
                    issues.append(
                        self._row_issue(
                            "enum_violation",
                            f"Field {column!r} contains values outside {rule.enum!r}",
                            column,
                            series,
                            invalid,
                        )
                    )
            if rule.unique:
                checked += 1
                duplicate = series.duplicated(keep=False) & ~null_mask
                if duplicate.any():
                    issues.append(
                        self._row_issue(
                            "duplicate_value",
                            f"Field {column!r} must be unique",
                            column,
                            series,
                            duplicate,
                        )
                    )

        if spec.id_columns:
            checked += 1
            missing_ids = [column for column in spec.id_columns if column not in dataframe.columns]
            if missing_ids:
                issues.append(
                    ValidationIssue(
                        code="missing_id_fields",
                        severity="error",
                        message=f"Duplicate-ID check cannot run; fields missing: {missing_ids}",
                        count=len(missing_ids),
                        samples=missing_ids,
                    )
                )
            else:
                all_null = dataframe[spec.id_columns].map(is_null).all(axis=1)
                duplicate = dataframe.duplicated(subset=spec.id_columns, keep=False) & ~all_null
                if duplicate.any():
                    keys = dataframe.loc[duplicate, spec.id_columns].head(20).to_dict(orient="records")
                    issues.append(
                        ValidationIssue(
                            code="duplicate_id",
                            severity="error",
                            message=f"Duplicate ID found for key fields {spec.id_columns}",
                            row_indices=[_serialise(index) for index in dataframe.index[duplicate][:100]],
                            count=int(duplicate.sum()),
                            samples=keys,
                        )
                    )

        if source_dataframe is not None:
            checked += self._validate_data_loss(dataframe, source_dataframe, spec, issues)

        report = ValidationReport(
            issues=issues,
            row_count=len(dataframe),
            columns=actual,
            checked_rules=checked,
        )
        _LOGGER.info(
            "Validation complete rows=%d columns=%d checked_rules=%d errors=%d warnings=%d",
            report.row_count,
            len(report.columns),
            report.checked_rules,
            report.error_count,
            report.warning_count,
        )
        return report

    @staticmethod
    def _row_issue(
        code: str,
        message: str,
        column: str,
        series: pd.Series,
        mask: pd.Series,
    ) -> ValidationIssue:
        bad = series[mask]
        return ValidationIssue(
            code=code,
            severity="error",
            message=message,
            column=column,
            row_indices=[_serialise(index) for index in bad.index[:100]],
            count=len(bad),
            samples=[_serialise(value) for value in bad.head(20).tolist()],
        )

    @staticmethod
    def _type_valid_mask(series: pd.Series, dtype: str) -> pd.Series:
        key = "".join(character for character in dtype.casefold() if character.isalnum())
        if key in {"string", "str", "text", "object"}:
            return series.map(lambda value: isinstance(value, str))
        if key in {"integer", "int", "int64", "nullableinteger"}:
            numeric = pd.to_numeric(series, errors="coerce")
            return numeric.notna() & (numeric % 1 == 0)
        if key in {"float", "float64", "number", "numeric", "decimal"}:
            return pd.to_numeric(series, errors="coerce").notna()
        if key in {"boolean", "bool"}:
            return series.map(
                lambda value: scalar_kind(value) == "boolean"
                or (isinstance(value, (int, float, np.integer, np.floating)) and value in {0, 1})
                or (isinstance(value, str) and value.strip() in {"0", "1"})
            )
        if key in {"datetime", "timestamp", "date"}:
            return pd.to_datetime(series, errors="coerce", format="mixed").notna()
        if key in {"mixed", "any"}:
            return pd.Series(True, index=series.index)
        if key == "empty":
            return series.map(is_null)
        raise ValueError(f"Unsupported validation dtype: {dtype!r}")

    @staticmethod
    def _matches_date_format(value: Any, date_format: str) -> bool:
        if is_null(value):
            return True
        # A date_format contract describes the serialized representation.  A
        # native datetime has no such textual representation yet and must be
        # explicitly formatted before it can satisfy the target contract.
        if isinstance(value, (pd.Timestamp, datetime, np.datetime64)):
            return False
        text = str(value)
        try:
            parsed = datetime.strptime(text, date_format)
        except ValueError:
            return False
        return parsed.strftime(date_format) == text

    @staticmethod
    def _validate_data_loss(
        target: pd.DataFrame,
        source: pd.DataFrame,
        spec: ValidationSpec,
        issues: list[ValidationIssue],
    ) -> int:
        checked = 1
        lost_rows = (
            max(0, int(spec.observed_removed_row_count))
            if spec.observed_removed_row_count is not None
            else max(0, len(source) - len(target))
        )
        if len(source):
            confirmed_rows = min(lost_rows, max(0, int(spec.allowed_row_loss_count)))
            unconfirmed_rows = lost_rows - confirmed_rows
            ratio = unconfirmed_rows / len(source)
            permitted_row_loss = spec.max_row_loss_ratio if spec.allow_row_loss else 0.0
            if unconfirmed_rows and ratio > permitted_row_loss:
                issues.append(
                    ValidationIssue(
                        code="unexpected_row_loss",
                        severity="error",
                        message=(
                            f"Output lost {unconfirmed_rows} unconfirmed row(s) of "
                            f"{len(source)} ({ratio:.2%}), above allowed "
                            f"{permitted_row_loss:.2%}; {confirmed_rows} row loss(es) "
                            "were explicitly approved"
                        ),
                        count=unconfirmed_rows,
                    )
                )
        mapping = spec.source_to_target_mapping or {
            str(column): str(column)
            for column in source.columns
            if str(column) in target.columns
        }
        for source_column, target_column in mapping.items():
            if source_column not in source.columns or target_column not in target.columns:
                continue
            checked += 1
            source_series = source[source_column]
            source_non_null = int((~source_series.map(is_null)).sum())
            if not source_non_null:
                continue
            if spec.observed_value_loss_counts is not None:
                # Exact token-aligned evidence catches a cleared value even if
                # another row gains a value and aggregate non-null counts stay
                # unchanged.
                loss = max(
                    0,
                    int(spec.observed_value_loss_counts.get(source_column, 0)),
                )
            else:
                target_non_null = int((~target[target_column].map(is_null)).sum())
                if target_non_null >= source_non_null:
                    continue
                # Row loss and cell-value loss are separate controls.  A caller
                # with stable row identity can state exactly how many non-null
                # values disappeared because their rows were removed.  Without
                # that evidence we subtract nothing: blindly subtracting the total
                # lost-row count can hide a cleared value when a different removed
                # row was null in this column.
                removed_non_null = min(
                    source_non_null,
                    max(0, int(spec.removed_row_non_null_counts.get(source_column, 0))),
                )
                loss = max(0, source_non_null - target_non_null - removed_non_null)
            if not loss:
                continue
            confirmed_loss = min(
                loss,
                max(0, int(spec.allowed_value_loss_counts.get(source_column, 0))),
            )
            unconfirmed_loss = loss - confirmed_loss
            if not unconfirmed_loss:
                continue
            ratio = unconfirmed_loss / source_non_null
            if ratio > spec.max_data_loss_ratio:
                issues.append(
                    ValidationIssue(
                        code="unexpected_value_loss",
                        severity="error",
                        message=(
                            f"Field mapping {source_column!r}->{target_column!r} lost "
                            f"{unconfirmed_loss} unconfirmed non-null value(s) "
                            f"({ratio:.2%}); {confirmed_loss} loss(es) were explicitly approved"
                        ),
                        column=target_column,
                        count=unconfirmed_loss,
                    )
                )
        return checked


def validate_dataframe(
    dataframe: pd.DataFrame,
    target_schema: ValidationSpec | SheetSchema | Mapping[str, Any] | Sequence[str] | None,
    *,
    source_dataframe: pd.DataFrame | None = None,
    rules: Mapping[str, Any] | None = None,
) -> ValidationReport:
    """Convenience validation entry point used by the service layer.

    ``rules`` can augment a schema mapping.  It is intended for caller code
    that receives target schema and runtime validation options separately.
    """

    if rules:
        if isinstance(target_schema, Mapping):
            merged = dict(target_schema)
            merged.update(rules)
            target_schema = merged
        elif target_schema is None:
            target_schema = rules
        else:
            raise TypeError("rules can only augment a mapping target_schema or None")
    return ValidationEngine().validate(
        dataframe, target_schema, source_dataframe=source_dataframe
    )
