"""Cell, row, column and type-level dataframe differences."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import logging
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from .schema import infer_series_type, is_null


_LOGGER = logging.getLogger(__name__)


def _serialise(value: Any) -> Any:
    if isinstance(value, dict):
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
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    return value


def _equal(left: Any, right: Any) -> bool:
    if is_null(left) and is_null(right):
        return True
    if is_null(left) != is_null(right):
        return False
    if isinstance(left, (pd.Timestamp, np.datetime64)) or isinstance(
        right, (pd.Timestamp, np.datetime64)
    ):
        try:
            return pd.Timestamp(left) == pd.Timestamp(right)
        except (TypeError, ValueError):
            return False
    try:
        result = left == right
        return bool(result) if not isinstance(result, (pd.Series, np.ndarray)) else False
    except (TypeError, ValueError):
        return False


@dataclass(slots=True)
class CellChange:
    row_key: Any
    column: str
    before: Any
    after: Any

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_key": _serialise(self.row_key),
            "column": self.column,
            "before": _serialise(self.before),
            "after": _serialise(self.after),
        }


@dataclass(slots=True)
class RowChange:
    row_key: Any
    values: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_key": _serialise(self.row_key),
            "values": {key: _serialise(value) for key, value in self.values.items()},
        }


@dataclass(slots=True)
class TypeChange:
    column: str
    before_type: str
    after_type: str
    before_dtype: str
    after_dtype: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DiffStats:
    before_rows: int
    after_rows: int
    added_rows: int
    deleted_rows: int
    modified_rows: int
    modified_cells: int
    added_fields: int
    deleted_fields: int
    type_changes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DiffResult:
    key_columns: list[str]
    added_columns: list[str]
    deleted_columns: list[str]
    type_changes: list[TypeChange]
    cell_changes: list[CellChange]
    added_rows: list[RowChange]
    deleted_rows: list[RowChange]
    stats: DiffStats
    details_truncated: bool = False

    @property
    def has_changes(self) -> bool:
        return any(
            [
                self.stats.added_rows,
                self.stats.deleted_rows,
                self.stats.modified_cells,
                self.stats.added_fields,
                self.stats.deleted_fields,
                self.stats.type_changes,
            ]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_changes": self.has_changes,
            "key_columns": list(self.key_columns),
            "added_columns": list(self.added_columns),
            "deleted_columns": list(self.deleted_columns),
            "type_changes": [change.to_dict() for change in self.type_changes],
            "cell_changes": [change.to_dict() for change in self.cell_changes],
            "added_rows": [change.to_dict() for change in self.added_rows],
            "deleted_rows": [change.to_dict() for change in self.deleted_rows],
            "stats": self.stats.to_dict(),
            "details_truncated": self.details_truncated,
        }


class DiffEngine:
    def compare(
        self,
        before: pd.DataFrame,
        after: pd.DataFrame,
        *,
        key_columns: Sequence[str] | None = None,
        max_details: int = 10_000,
    ) -> DiffResult:
        if not isinstance(before, pd.DataFrame) or not isinstance(after, pd.DataFrame):
            raise TypeError("before and after must be pandas DataFrames")
        keys = [str(column) for column in (key_columns or [])]
        missing = [
            column
            for column in keys
            if column not in before.columns or column not in after.columns
        ]
        if missing:
            raise KeyError(f"Diff key columns missing from before or after: {missing}")
        if max_details < 0:
            raise ValueError("max_details cannot be negative")

        before_columns = [str(column) for column in before.columns]
        after_columns = [str(column) for column in after.columns]
        added_columns = [column for column in after_columns if column not in before_columns]
        deleted_columns = [column for column in before_columns if column not in after_columns]
        common_columns = [column for column in before_columns if column in after_columns]

        type_changes: list[TypeChange] = []
        for column in common_columns:
            before_type, _, _ = infer_series_type(before[column])
            after_type, _, _ = infer_series_type(after[column])
            before_dtype = str(before[column].dtype)
            after_dtype = str(after[column].dtype)
            if before_type != after_type or before_dtype != after_dtype:
                type_changes.append(
                    TypeChange(
                        column=column,
                        before_type=before_type,
                        after_type=after_type,
                        before_dtype=before_dtype,
                        after_dtype=after_dtype,
                    )
                )

        before_rows = self._row_map(before, keys)
        after_rows = self._row_map(after, keys)
        before_ids = list(before_rows)
        after_ids = list(after_rows)
        deleted_ids = [identity for identity in before_ids if identity not in after_rows]
        added_ids = [identity for identity in after_ids if identity not in before_rows]
        common_ids = [identity for identity in before_ids if identity in after_rows]

        cell_changes: list[CellChange] = []
        modified_row_ids: set[Any] = set()
        modified_cells_total = 0
        details_used = 0
        for identity in common_ids:
            before_position, before_key = before_rows[identity]
            after_position, _ = after_rows[identity]
            for column in common_columns:
                left = before.iloc[before_position][column]
                right = after.iloc[after_position][column]
                if _equal(left, right):
                    continue
                modified_cells_total += 1
                modified_row_ids.add(identity)
                if details_used < max_details:
                    cell_changes.append(
                        CellChange(
                            row_key=before_key,
                            column=column,
                            before=left,
                            after=right,
                        )
                    )
                    details_used += 1

        deleted_rows: list[RowChange] = []
        for identity in deleted_ids:
            position, display_key = before_rows[identity]
            if details_used < max_details:
                deleted_rows.append(
                    RowChange(
                        row_key=display_key,
                        values=before.iloc[position].to_dict(),
                    )
                )
                details_used += 1
        added_rows: list[RowChange] = []
        for identity in added_ids:
            position, display_key = after_rows[identity]
            if details_used < max_details:
                added_rows.append(
                    RowChange(
                        row_key=display_key,
                        values=after.iloc[position].to_dict(),
                    )
                )
                details_used += 1

        total_details = modified_cells_total + len(deleted_ids) + len(added_ids)
        stats = DiffStats(
            before_rows=len(before),
            after_rows=len(after),
            added_rows=len(added_ids),
            deleted_rows=len(deleted_ids),
            modified_rows=len(modified_row_ids),
            modified_cells=modified_cells_total,
            added_fields=len(added_columns),
            deleted_fields=len(deleted_columns),
            type_changes=len(type_changes),
        )
        result = DiffResult(
            key_columns=keys,
            added_columns=added_columns,
            deleted_columns=deleted_columns,
            type_changes=type_changes,
            cell_changes=cell_changes,
            added_rows=added_rows,
            deleted_rows=deleted_rows,
            stats=stats,
            details_truncated=total_details > max_details,
        )
        _LOGGER.info(
            "Diff complete before_rows=%d after_rows=%d added_rows=%d deleted_rows=%d "
            "modified_cells=%d added_fields=%d deleted_fields=%d type_changes=%d",
            stats.before_rows,
            stats.after_rows,
            stats.added_rows,
            stats.deleted_rows,
            stats.modified_cells,
            stats.added_fields,
            stats.deleted_fields,
            stats.type_changes,
        )
        return result

    @staticmethod
    def _row_map(
        frame: pd.DataFrame, keys: Sequence[str]
    ) -> dict[tuple[Any, int], tuple[int, Any]]:
        result: dict[tuple[Any, int], tuple[int, Any]] = {}
        occurrences: Counter[Any] = Counter()
        for position in range(len(frame)):
            if keys:
                values = tuple(_serialise(frame.iloc[position][column]) for column in keys)
                display_key: Any = values[0] if len(values) == 1 else dict(zip(keys, values))
                base = tuple((type(value).__name__, repr(value)) for value in values)
            else:
                value = _serialise(frame.index[position])
                display_key = value
                base = ((type(value).__name__, repr(value)),)
            occurrence = occurrences[base]
            occurrences[base] += 1
            result[(base, occurrence)] = (position, display_key)
        return result


def compute_diff(
    before: pd.DataFrame,
    after: pd.DataFrame,
    *,
    key_columns: Sequence[str] | None = None,
    max_details: int = 10_000,
) -> DiffResult:
    return DiffEngine().compare(
        before, after, key_columns=key_columns, max_details=max_details
    )
