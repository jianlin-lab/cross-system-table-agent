"""SQLite-backed workflow memory, version history, and recoverable task runs."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import unicodedata
import uuid
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from platformdirs import user_data_dir


JsonObject = dict[str, Any]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _json_default(value: Any) -> Any:
    if isinstance(value, (datetime, Path)):
        return str(value)
    if isinstance(value, set):
        return sorted(value, key=str)
    item = getattr(value, "item", None)
    if callable(item):
        return item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _json_dumps(value: Any) -> str:
    return json.dumps(
        value if value is not None else {},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
    )


_OMITTED_EXECUTION_KEYS = {
    "preview",
    "dataframe",
    "full_dataframe",
    "result_dataframe",
    "transformed_dataframe",
}


def _compact_execution_payload(value: Any) -> Any:
    """Remove bulky/in-memory tabular results before durable persistence."""

    if isinstance(value, Mapping):
        return {
            str(key): _compact_execution_payload(item)
            for key, item in value.items()
            if str(key).casefold() not in _OMITTED_EXECUTION_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_compact_execution_payload(item) for item in value]
    if isinstance(value, set):
        return sorted((_compact_execution_payload(item) for item in value), key=str)
    module = type(value).__module__.split(".", 1)[0]
    if module in {"pandas", "polars"} and hasattr(value, "shape"):
        shape = getattr(value, "shape", None)
        columns = getattr(value, "columns", None)
        return {
            "omitted_from_sqlite": True,
            "type": type(value).__name__,
            "shape": list(shape) if shape is not None else None,
            "columns": [str(column) for column in columns] if columns is not None else None,
        }
    return value


def _json_loads(value: str | bytes | None, default: Any = None) -> Any:
    if not value:
        return {} if default is None else default
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return {} if default is None else default


def _normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold().strip()
    text = re.sub(r"[^\w\u4e00-\u9fff]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def _column_descriptor(
    value: Any, *, sheet: str = "", position: int = 0
) -> JsonObject | None:
    if isinstance(value, str):
        name, data_type = value, "unknown"
        required = False
    elif isinstance(value, Mapping):
        name = next(
            (
                value[key]
                for key in ("name", "column", "column_name", "field", "header", "title")
                if value.get(key) not in (None, "")
            ),
            None,
        )
        if name is None:
            return None
        data_type = next(
            (
                value[key]
                for key in ("type", "dtype", "data_type", "inferred_type")
                if value.get(key) not in (None, "")
            ),
            "unknown",
        )
        required = bool(value.get("required", value.get("nullable") is False))
        nullable = bool(value.get("nullable", not required))
        unique = bool(value.get("unique", False))
        date_format = _normalize_text(value.get("date_format") or value.get("format") or "")
        raw_enum = value.get("allowed_values", value.get("enum", []))
        enum = (
            sorted({_normalize_text(item) for item in raw_enum if _normalize_text(item)})
            if isinstance(raw_enum, (list, tuple, set))
            else []
        )
    else:
        return None
    if isinstance(value, str):
        nullable, unique, date_format, enum = True, False, "", []
    normalized_name = _normalize_text(name)
    if not normalized_name:
        return None
    return {
        "sheet": _normalize_text(sheet),
        "position": int(position),
        "name": normalized_name,
        "type": _normalize_text(data_type) or "unknown",
        "required": required,
        "nullable": nullable,
        "unique": unique,
        "date_format": date_format,
        "enum": enum,
    }


def _extract_columns(schema: Any, *, sheet: str = "") -> list[JsonObject]:
    """Extract column descriptors from common Agent schema response shapes."""

    result: list[JsonObject] = []
    if isinstance(schema, Mapping):
        if isinstance(schema.get("columns"), Sequence) and not isinstance(
            schema.get("columns"), (str, bytes)
        ):
            for position, item in enumerate(schema["columns"]):
                descriptor = _column_descriptor(item, sheet=sheet, position=position)
                if descriptor:
                    result.append(descriptor)
            return result

        sheets = schema.get("sheets")
        if isinstance(sheets, Mapping):
            for name, value in sheets.items():
                result.extend(_extract_columns(value, sheet=str(name)))
            return result
        if isinstance(sheets, Sequence) and not isinstance(sheets, (str, bytes)):
            for index, value in enumerate(sheets):
                if isinstance(value, Mapping):
                    name = value.get("name") or value.get("sheet_name") or f"sheet_{index + 1}"
                    result.extend(_extract_columns(value, sheet=str(name)))
            return result

        # A mapping of column name -> type is also a useful schema form.
        ignored = {
            "name",
            "sheet_name",
            "row_count",
            "header_row",
            "encoding",
            "format",
            "warnings",
            "metadata",
        }
        scalar_items = [
            (key, value)
            for key, value in schema.items()
            if key not in ignored and isinstance(value, (str, int, float, bool, type(None)))
        ]
        if scalar_items:
            for position, (name, data_type) in enumerate(scalar_items):
                descriptor = _column_descriptor(
                    {"name": name, "type": data_type or "unknown"},
                    sheet=sheet,
                    position=position,
                )
                if descriptor:
                    result.append(descriptor)
            return result

        for value in schema.values():
            if isinstance(value, (Mapping, list, tuple)):
                result.extend(_extract_columns(value, sheet=sheet))
        return result

    if isinstance(schema, Sequence) and not isinstance(schema, (str, bytes)):
        for position, item in enumerate(schema):
            descriptor = _column_descriptor(item, sheet=sheet, position=position)
            if descriptor:
                result.append(descriptor)
            elif isinstance(item, (Mapping, list, tuple)):
                result.extend(_extract_columns(item, sheet=sheet))
    return result


def canonicalize_schema(schema: Any) -> JsonObject:
    """Return a stable, privacy-conscious structural representation.

    Samples and cell values are intentionally omitted.  A fingerprint describes
    the sheet/column/type shape, not the enterprise data contained in the file.
    """

    columns = _extract_columns(schema)
    # Column and sheet order are part of an import contract, especially for
    # legacy ERP templates.  Similarity remains order-tolerant, but an exact
    # fingerprint must change when a target template reorders its columns.
    sheet_names = list(dict.fromkeys(item["sheet"] for item in columns if item["sheet"]))
    return {"columns": columns, "sheet_names": sheet_names, "column_count": len(columns)}


def schema_fingerprint(schema: Any) -> str:
    canonical = canonicalize_schema(schema)
    payload = _json_dumps(canonical).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _fuzzy_name_score(left: list[str], right: list[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    remaining = set(range(len(right)))
    scores: list[float] = []
    for name in left:
        candidates = [
            (SequenceMatcher(None, name, right[index]).ratio(), index) for index in remaining
        ]
        if not candidates:
            scores.append(0.0)
            continue
        score, index = max(candidates)
        if score >= 0.55:
            remaining.remove(index)
            scores.append(score)
        else:
            scores.append(0.0)
    denominator = max(len(left), len(right))
    return sum(scores) / denominator if denominator else 1.0


def schema_similarity(left: Any, right: Any) -> float:
    """Score two schemas from 0..1 using names, types, sheets, and shape."""

    left_canonical = canonicalize_schema(left)
    right_canonical = canonicalize_schema(right)
    if left_canonical == right_canonical:
        return 1.0
    left_columns = left_canonical["columns"]
    right_columns = right_canonical["columns"]
    if not left_columns or not right_columns:
        return 0.0

    left_names = [item["name"] for item in left_columns]
    right_names = [item["name"] for item in right_columns]
    exact_names = _jaccard(set(left_names), set(right_names))
    fuzzy_names = _fuzzy_name_score(left_names, right_names)
    name_score = max(exact_names, fuzzy_names)

    left_types = Counter(item["type"] for item in left_columns)
    right_types = Counter(item["type"] for item in right_columns)
    all_types = set(left_types) | set(right_types)
    type_intersection = sum(min(left_types[key], right_types[key]) for key in all_types)
    type_union = sum(max(left_types[key], right_types[key]) for key in all_types)
    type_score = type_intersection / type_union if type_union else 1.0

    count_score = min(len(left_columns), len(right_columns)) / max(
        len(left_columns), len(right_columns)
    )
    sheet_score = _jaccard(
        set(left_canonical["sheet_names"]), set(right_canonical["sheet_names"])
    )
    order_score = SequenceMatcher(None, left_names, right_names).ratio()
    left_constraints = {
        (item["sheet"], item["name"]): item for item in left_columns
    }
    right_constraints = {
        (item["sheet"], item["name"]): item for item in right_columns
    }
    common_constraint_keys = set(left_constraints) & set(right_constraints)
    constraint_scores: list[float] = []
    for key in common_constraint_keys:
        left_item = left_constraints[key]
        right_item = right_constraints[key]
        enum_score = _jaccard(set(left_item["enum"]), set(right_item["enum"]))
        flags = sum(
            float(left_item[field] == right_item[field])
            for field in ("required", "nullable", "unique", "date_format")
        )
        constraint_scores.append((flags + enum_score) / 5.0)
    constraint_score = (
        sum(constraint_scores) / len(constraint_scores)
        if constraint_scores
        else 0.0
    )
    score = (
        0.47 * name_score
        + 0.16 * type_score
        + 0.12 * count_score
        + 0.05 * sheet_score
        + 0.10 * order_score
        + 0.10 * constraint_score
    )
    return round(max(0.0, min(1.0, score)), 6)


@dataclass(frozen=True, slots=True)
class WorkflowVersionRecord:
    workflow_id: str
    name: str
    version: int
    source_schema: JsonObject
    target_schema: JsonObject
    instruction: str
    mappings: Any
    operations: Any
    validation_rules: Any
    dynamic_code: str
    agent_metadata: Any
    status: str
    created_at: str


@dataclass(frozen=True, slots=True)
class WorkflowRecommendation:
    workflow_id: str
    name: str
    version: int
    similarity: float
    source_similarity: float
    target_similarity: float
    exact_source_fingerprint: bool
    exact_target_fingerprint: bool


@dataclass(frozen=True, slots=True)
class RunRecord:
    id: str
    workflow_id: str | None
    workflow_version: int | None
    source_path: str
    target_path: str
    output_path: str | None
    instruction: str
    status: str
    current_stage: str
    progress: float
    error: Any
    recovery: Any
    analysis: Any
    execution: Any
    validation: Any
    diff: Any
    created_at: str
    updated_at: str
    finished_at: str | None


_MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS workflows (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        source_schema_fingerprint TEXT NOT NULL,
        target_schema_fingerprint TEXT NOT NULL,
        source_schema_json TEXT NOT NULL,
        target_schema_json TEXT NOT NULL,
        instruction TEXT NOT NULL DEFAULT '',
        active_version INTEGER NOT NULL DEFAULT 1 CHECK (active_version > 0),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS workflow_versions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        workflow_id TEXT NOT NULL REFERENCES workflows(id) ON DELETE CASCADE,
        version INTEGER NOT NULL CHECK (version > 0),
        mappings_json TEXT NOT NULL,
        operations_json TEXT NOT NULL,
        validation_rules_json TEXT NOT NULL,
        agent_metadata_json TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'active',
        created_at TEXT NOT NULL,
        UNIQUE(workflow_id, version)
    );
    CREATE TABLE IF NOT EXISTS runs (
        id TEXT PRIMARY KEY,
        workflow_id TEXT REFERENCES workflows(id) ON DELETE SET NULL,
        workflow_version INTEGER,
        source_path TEXT NOT NULL,
        target_path TEXT NOT NULL,
        output_path TEXT,
        instruction TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL,
        current_stage TEXT NOT NULL,
        progress REAL NOT NULL DEFAULT 0 CHECK (progress >= 0 AND progress <= 1),
        error_json TEXT NOT NULL DEFAULT '{}',
        recovery_json TEXT NOT NULL DEFAULT '{}',
        analysis_json TEXT NOT NULL DEFAULT '{}',
        execution_json TEXT NOT NULL DEFAULT '{}',
        validation_json TEXT NOT NULL DEFAULT '{}',
        diff_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        finished_at TEXT
    );
    CREATE TABLE IF NOT EXISTS app_settings (
        key TEXT PRIMARY KEY,
        value_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS run_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
        level TEXT NOT NULL,
        stage TEXT NOT NULL,
        message TEXT NOT NULL,
        details_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_workflows_source_fingerprint
        ON workflows(source_schema_fingerprint);
    CREATE INDEX IF NOT EXISTS idx_workflows_target_fingerprint
        ON workflows(target_schema_fingerprint);
    CREATE INDEX IF NOT EXISTS idx_workflow_versions_lookup
        ON workflow_versions(workflow_id, version DESC);
    CREATE INDEX IF NOT EXISTS idx_runs_updated_at ON runs(updated_at DESC);
    CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status, updated_at DESC);
    CREATE INDEX IF NOT EXISTS idx_run_events_run ON run_events(run_id, id);
    """,
    """
    ALTER TABLE workflow_versions
        ADD COLUMN dynamic_code TEXT NOT NULL DEFAULT '';
    """,
)


_RUN_STATUSES = {
    "queued",
    "analyzing",
    "awaiting_confirmation",
    "planned",
    "running",
    "validating",
    "ready_to_export",
    "exporting",
    "completed",
    "failed",
    "cancelled",
    "interrupted",
}

_TERMINAL_STATUSES = {"completed", "cancelled"}

_SENSITIVE_SETTING_TERMS = ("api_key", "apikey", "secret", "password", "token", "credential")


class WorkflowRepository:
    """Thread-safe repository using one short-lived SQLite connection per unit of work."""

    def __init__(self, database_path: str | Path | None = None) -> None:
        if database_path is None:
            database_path = Path(
                user_data_dir("CrossSystemTableAgent", "CrossSystemTableAgent")
            ) / "workflow_memory.sqlite3"
        self.path = Path(database_path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._migration_lock = threading.RLock()
        self._migrate()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.path,
            timeout=30.0,
            isolation_level=None,
            detect_types=sqlite3.PARSE_DECLTYPES,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = NORMAL")
        return connection

    @contextmanager
    def transaction(self, *, immediate: bool = True) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a read connection and always release its Windows file handle."""

        connection = self._connect()
        try:
            yield connection
        finally:
            connection.close()

    def _migrate(self) -> None:
        with self._migration_lock:
            connection = self._connect()
            try:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS schema_migrations (
                        version INTEGER PRIMARY KEY,
                        applied_at TEXT NOT NULL
                    )
                    """
                )
                applied = {
                    int(row["version"])
                    for row in connection.execute("SELECT version FROM schema_migrations")
                }
                connection.close()
                for version, sql in enumerate(_MIGRATIONS, start=1):
                    if version in applied:
                        continue
                    connection = self._connect()
                    try:
                        migration_sql = sql
                        if version == 4:
                            existing_columns = {
                                str(row["name"])
                                for row in connection.execute(
                                    "PRAGMA table_info(workflow_versions)"
                                )
                            }
                            if "dynamic_code" in existing_columns:
                                # A previously interrupted/manual migration can
                                # leave the column present without its version row.
                                migration_sql = ""
                        script = (
                            "BEGIN IMMEDIATE;\n"
                            + migration_sql
                            + "\nINSERT INTO schema_migrations(version, applied_at) VALUES ("
                            + str(version)
                            + ", '"
                            + _utc_now().replace("'", "''")
                            + "');\nPRAGMA user_version = "
                            + str(version)
                            + ";\nCOMMIT;"
                        )
                        connection.executescript(script)
                    except BaseException:
                        try:
                            connection.rollback()
                        finally:
                            connection.close()
                        raise
                    else:
                        connection.close()
            finally:
                try:
                    connection.close()
                except Exception:
                    pass
            self._refresh_schema_fingerprints()

    def _refresh_schema_fingerprints(self) -> None:
        """Upgrade stored canonical schemas when fingerprint semantics evolve."""

        with self.transaction() as connection:
            rows = connection.execute(
                """
                SELECT id, source_schema_fingerprint, target_schema_fingerprint,
                       source_schema_json, target_schema_json
                FROM workflows
                """
            ).fetchall()
            for row in rows:
                source = canonicalize_schema(_json_loads(row["source_schema_json"]))
                target = canonicalize_schema(_json_loads(row["target_schema_json"]))
                source_fingerprint = schema_fingerprint(source)
                target_fingerprint = schema_fingerprint(target)
                source_json = _json_dumps(source)
                target_json = _json_dumps(target)
                if (
                    row["source_schema_fingerprint"] == source_fingerprint
                    and row["target_schema_fingerprint"] == target_fingerprint
                    and row["source_schema_json"] == source_json
                    and row["target_schema_json"] == target_json
                ):
                    continue
                connection.execute(
                    """
                    UPDATE workflows
                    SET source_schema_fingerprint = ?, target_schema_fingerprint = ?,
                        source_schema_json = ?, target_schema_json = ?
                    WHERE id = ?
                    """,
                    (
                        source_fingerprint,
                        target_fingerprint,
                        source_json,
                        target_json,
                        row["id"],
                    ),
                )

    @property
    def schema_version(self) -> int:
        with self.connection() as connection:
            row = connection.execute("SELECT COALESCE(MAX(version), 0) AS version FROM schema_migrations").fetchone()
            return int(row["version"])

    def create_workflow(
        self,
        *,
        name: str,
        source_schema: Any,
        target_schema: Any,
        mappings: Any,
        operations: Any,
        validation_rules: Any = None,
        dynamic_code: str | None = None,
        instruction: str = "",
        agent_metadata: Any = None,
        workflow_id: str | None = None,
    ) -> WorkflowVersionRecord:
        if not name.strip():
            raise ValueError("Workflow name cannot be empty")
        workflow_id = workflow_id or str(uuid.uuid4())
        timestamp = _utc_now()
        source_canonical = canonicalize_schema(source_schema)
        target_canonical = canonicalize_schema(target_schema)
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO workflows(
                    id, name, source_schema_fingerprint, target_schema_fingerprint,
                    source_schema_json, target_schema_json, instruction,
                    active_version, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    workflow_id,
                    name.strip(),
                    schema_fingerprint(source_schema),
                    schema_fingerprint(target_schema),
                    _json_dumps(source_canonical),
                    _json_dumps(target_canonical),
                    instruction,
                    timestamp,
                    timestamp,
                ),
            )
            connection.execute(
                """
                INSERT INTO workflow_versions(
                    workflow_id, version, mappings_json, operations_json,
                    validation_rules_json, dynamic_code, agent_metadata_json,
                    status, created_at
                ) VALUES (?, 1, ?, ?, ?, ?, ?, 'active', ?)
                """,
                (
                    workflow_id,
                    _json_dumps(mappings),
                    _json_dumps(operations),
                    _json_dumps(validation_rules),
                    str(dynamic_code or ""),
                    _json_dumps(agent_metadata),
                    timestamp,
                ),
            )
        return self.get_workflow(workflow_id, version=1)

    def add_workflow_version(
        self,
        workflow_id: str,
        *,
        mappings: Any,
        operations: Any,
        validation_rules: Any = None,
        dynamic_code: str | None = None,
        agent_metadata: Any = None,
        source_schema: Any | None = None,
        target_schema: Any | None = None,
        instruction: str | None = None,
    ) -> WorkflowVersionRecord:
        timestamp = _utc_now()
        with self.transaction() as connection:
            workflow = connection.execute(
                "SELECT * FROM workflows WHERE id = ?", (workflow_id,)
            ).fetchone()
            if workflow is None:
                raise KeyError(f"Unknown workflow: {workflow_id}")
            version = int(workflow["active_version"]) + 1
            connection.execute(
                "UPDATE workflow_versions SET status = 'superseded' WHERE workflow_id = ? AND status = 'active'",
                (workflow_id,),
            )
            connection.execute(
                """
                INSERT INTO workflow_versions(
                    workflow_id, version, mappings_json, operations_json,
                    validation_rules_json, dynamic_code, agent_metadata_json,
                    status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?)
                """,
                (
                    workflow_id,
                    version,
                    _json_dumps(mappings),
                    _json_dumps(operations),
                    _json_dumps(validation_rules),
                    str(dynamic_code or ""),
                    _json_dumps(agent_metadata),
                    timestamp,
                ),
            )
            updates = ["active_version = ?", "updated_at = ?"]
            params: list[Any] = [version, timestamp]
            if source_schema is not None:
                updates.extend(["source_schema_fingerprint = ?", "source_schema_json = ?"])
                params.extend(
                    [schema_fingerprint(source_schema), _json_dumps(canonicalize_schema(source_schema))]
                )
            if target_schema is not None:
                updates.extend(["target_schema_fingerprint = ?", "target_schema_json = ?"])
                params.extend(
                    [schema_fingerprint(target_schema), _json_dumps(canonicalize_schema(target_schema))]
                )
            if instruction is not None:
                updates.append("instruction = ?")
                params.append(instruction)
            params.append(workflow_id)
            connection.execute(
                f"UPDATE workflows SET {', '.join(updates)} WHERE id = ?", params
            )
        return self.get_workflow(workflow_id, version=version)

    def get_workflow(self, workflow_id: str, *, version: int | None = None) -> WorkflowVersionRecord:
        with self.connection() as connection:
            if version is None:
                row = connection.execute(
                    """
                    SELECT w.*, v.version, v.mappings_json, v.operations_json,
                           v.validation_rules_json, v.dynamic_code, v.agent_metadata_json,
                           v.status AS version_status, v.created_at AS version_created_at
                    FROM workflows w
                    JOIN workflow_versions v
                      ON v.workflow_id = w.id AND v.version = w.active_version
                    WHERE w.id = ?
                    """,
                    (workflow_id,),
                ).fetchone()
            else:
                row = connection.execute(
                    """
                    SELECT w.*, v.version, v.mappings_json, v.operations_json,
                           v.validation_rules_json, v.dynamic_code, v.agent_metadata_json,
                           v.status AS version_status, v.created_at AS version_created_at
                    FROM workflows w
                    JOIN workflow_versions v ON v.workflow_id = w.id
                    WHERE w.id = ? AND v.version = ?
                    """,
                    (workflow_id, version),
                ).fetchone()
        if row is None:
            raise KeyError(f"Unknown workflow/version: {workflow_id}/{version or 'active'}")
        return self._workflow_from_row(row)

    def list_workflow_versions(self, workflow_id: str) -> list[WorkflowVersionRecord]:
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT w.*, v.version, v.mappings_json, v.operations_json,
                       v.validation_rules_json, v.dynamic_code, v.agent_metadata_json,
                       v.status AS version_status, v.created_at AS version_created_at
                FROM workflows w
                JOIN workflow_versions v ON v.workflow_id = w.id
                WHERE w.id = ? ORDER BY v.version DESC
                """,
                (workflow_id,),
            ).fetchall()
        return [self._workflow_from_row(row) for row in rows]

    @staticmethod
    def _workflow_from_row(row: sqlite3.Row) -> WorkflowVersionRecord:
        return WorkflowVersionRecord(
            workflow_id=row["id"],
            name=row["name"],
            version=int(row["version"]),
            source_schema=_json_loads(row["source_schema_json"]),
            target_schema=_json_loads(row["target_schema_json"]),
            instruction=row["instruction"],
            mappings=_json_loads(row["mappings_json"], []),
            operations=_json_loads(row["operations_json"], []),
            validation_rules=_json_loads(row["validation_rules_json"], []),
            dynamic_code=str(row["dynamic_code"] or ""),
            agent_metadata=_json_loads(row["agent_metadata_json"]),
            status=row["version_status"],
            created_at=row["version_created_at"],
        )

    def recommend_workflows(
        self,
        source_schema: Any,
        target_schema: Any,
        *,
        limit: int = 5,
        min_similarity: float = 0.45,
    ) -> list[WorkflowRecommendation]:
        if limit <= 0:
            return []
        source_fp = schema_fingerprint(source_schema)
        target_fp = schema_fingerprint(target_schema)
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT * FROM workflows ORDER BY updated_at DESC"
            ).fetchall()
        recommendations: list[WorkflowRecommendation] = []
        for row in rows:
            source_score = (
                1.0
                if row["source_schema_fingerprint"] == source_fp
                else schema_similarity(source_schema, _json_loads(row["source_schema_json"]))
            )
            target_score = (
                1.0
                if row["target_schema_fingerprint"] == target_fp
                else schema_similarity(target_schema, _json_loads(row["target_schema_json"]))
            )
            # Target compatibility is slightly more important: the saved workflow
            # must produce the same import contract, while a related source may vary.
            similarity = round(0.45 * source_score + 0.55 * target_score, 6)
            if similarity < min_similarity:
                continue
            recommendations.append(
                WorkflowRecommendation(
                    workflow_id=row["id"],
                    name=row["name"],
                    version=int(row["active_version"]),
                    similarity=similarity,
                    source_similarity=source_score,
                    target_similarity=target_score,
                    exact_source_fingerprint=row["source_schema_fingerprint"] == source_fp,
                    exact_target_fingerprint=row["target_schema_fingerprint"] == target_fp,
                )
            )
        recommendations.sort(
            key=lambda item: (item.similarity, item.target_similarity, item.source_similarity),
            reverse=True,
        )
        return recommendations[:limit]

    def create_run(
        self,
        *,
        source_path: str | Path,
        target_path: str | Path,
        instruction: str,
        status: str = "queued",
        current_stage: str = "queued",
        workflow_id: str | None = None,
        workflow_version: int | None = None,
        recovery: Any = None,
        run_id: str | None = None,
    ) -> RunRecord:
        self._validate_status(status)
        run_id = run_id or str(uuid.uuid4())
        timestamp = _utc_now()
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO runs(
                    id, workflow_id, workflow_version, source_path, target_path,
                    instruction, status, current_stage, progress, recovery_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    run_id,
                    workflow_id,
                    workflow_version,
                    str(Path(source_path).expanduser().resolve()),
                    str(Path(target_path).expanduser().resolve()),
                    instruction,
                    status,
                    current_stage,
                    _json_dumps(_compact_execution_payload(recovery)),
                    timestamp,
                    timestamp,
                ),
            )
            self._insert_event(
                connection,
                run_id,
                level="info",
                stage=current_stage,
                message=f"Task created with status {status}",
                details={"status": status},
            )
        return self.get_run(run_id)

    def update_run(
        self,
        run_id: str,
        *,
        status: str | None = None,
        current_stage: str | None = None,
        progress: float | None = None,
        output_path: str | Path | None = None,
        error: Any | None = None,
        recovery: Any | None = None,
        analysis: Any | None = None,
        execution: Any | None = None,
        validation: Any | None = None,
        diff: Any | None = None,
        workflow_id: str | None = None,
        workflow_version: int | None = None,
        event_message: str | None = None,
    ) -> RunRecord:
        if status is not None:
            self._validate_status(status)
        if progress is not None and (not math.isfinite(progress) or not 0 <= progress <= 1):
            raise ValueError("Run progress must be a finite value between 0 and 1")
        timestamp = _utc_now()
        with self.transaction() as connection:
            existing = connection.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if existing is None:
                raise KeyError(f"Unknown run: {run_id}")
            updates = ["updated_at = ?"]
            params: list[Any] = [timestamp]
            values = {
                "status": status,
                "current_stage": current_stage,
                "progress": progress,
                "output_path": (
                    str(Path(output_path).expanduser().resolve()) if output_path is not None else None
                ),
                "error_json": _json_dumps(error) if error is not None else None,
                "recovery_json": (
                    _json_dumps(_compact_execution_payload(recovery))
                    if recovery is not None
                    else None
                ),
                "analysis_json": _json_dumps(analysis) if analysis is not None else None,
                "execution_json": (
                    _json_dumps(_compact_execution_payload(execution))
                    if execution is not None
                    else None
                ),
                "validation_json": _json_dumps(validation) if validation is not None else None,
                "diff_json": _json_dumps(diff) if diff is not None else None,
                "workflow_id": workflow_id,
                "workflow_version": workflow_version,
            }
            for column, value in values.items():
                if value is not None:
                    updates.append(f"{column} = ?")
                    params.append(value)
            next_status = status or existing["status"]
            if next_status in _TERMINAL_STATUSES or status in {"failed", "interrupted"}:
                updates.append("finished_at = ?")
                params.append(timestamp)
            elif status is not None:
                updates.append("finished_at = NULL")
            params.append(run_id)
            connection.execute(f"UPDATE runs SET {', '.join(updates)} WHERE id = ?", params)
            stage = current_stage or existing["current_stage"]
            message = event_message or (
                f"Status changed to {status}" if status else f"Task data updated at {stage}"
            )
            self._insert_event(
                connection,
                run_id,
                level="error" if status == "failed" else "info",
                stage=stage,
                message=message,
                details={"status": next_status, "progress": progress},
            )
        return self.get_run(run_id)

    def retry_run(self, run_id: str, *, stage: str | None = None) -> RunRecord:
        current = self.get_run(run_id)
        if current.status not in {"failed", "interrupted", "cancelled"}:
            raise ValueError(f"Run {run_id} is not recoverable from status {current.status}")
        recovery_stage = stage or str(current.recovery.get("stage") or "analyzing")
        return self.update_run(
            run_id,
            status="queued",
            current_stage=recovery_stage,
            progress=0.0,
            error={},
            event_message=f"Task queued for recovery from stage {recovery_stage}",
        )

    def reconcile_incomplete_runs(self) -> list[str]:
        """Mark work left mid-operation by a prior process as recoverable."""

        active_statuses = ("analyzing", "running", "validating", "exporting")
        timestamp = _utc_now()
        interrupted_ids: list[str] = []
        with self.transaction() as connection:
            rows = connection.execute(
                """
                SELECT id, status, current_stage, recovery_json
                FROM runs
                WHERE status IN (?, ?, ?, ?)
                """,
                active_statuses,
            ).fetchall()
            for row in rows:
                recovery = _json_loads(row["recovery_json"])
                if not isinstance(recovery, dict):
                    recovery = {}
                recovery.update(
                    {
                        "can_retry": True,
                        "stage": recovery.get("stage") or row["current_stage"],
                        "interrupted_status": row["status"],
                        "interrupted_at": timestamp,
                    }
                )
                connection.execute(
                    """
                    UPDATE runs
                    SET status = 'interrupted', current_stage = 'interrupted',
                        recovery_json = ?, updated_at = ?, finished_at = ?
                    WHERE id = ?
                    """,
                    (_json_dumps(_compact_execution_payload(recovery)), timestamp, timestamp, row["id"]),
                )
                self._insert_event(
                    connection,
                    row["id"],
                    level="warning",
                    stage="interrupted",
                    message=(
                        f"Previous process ended while status was {row['status']}; "
                        "task is available for safe recovery"
                    ),
                    details={"previous_stage": row["current_stage"]},
                )
                interrupted_ids.append(str(row["id"]))
        return interrupted_ids

    def get_run(self, run_id: str) -> RunRecord:
        with self.connection() as connection:
            row = connection.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown run: {run_id}")
        return self._run_from_row(row)

    def list_runs(self, *, limit: int = 100, status: str | None = None) -> list[RunRecord]:
        if limit <= 0:
            return []
        with self.connection() as connection:
            if status is None:
                rows = connection.execute(
                    "SELECT * FROM runs ORDER BY updated_at DESC LIMIT ?", (limit,)
                ).fetchall()
            else:
                self._validate_status(status)
                rows = connection.execute(
                    "SELECT * FROM runs WHERE status = ? ORDER BY updated_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
        return [self._run_from_row(row) for row in rows]

    @staticmethod
    def _run_from_row(row: sqlite3.Row) -> RunRecord:
        return RunRecord(
            id=row["id"],
            workflow_id=row["workflow_id"],
            workflow_version=row["workflow_version"],
            source_path=row["source_path"],
            target_path=row["target_path"],
            output_path=row["output_path"],
            instruction=row["instruction"],
            status=row["status"],
            current_stage=row["current_stage"],
            progress=float(row["progress"]),
            error=_json_loads(row["error_json"]),
            recovery=_json_loads(row["recovery_json"]),
            analysis=_json_loads(row["analysis_json"]),
            execution=_json_loads(row["execution_json"]),
            validation=_json_loads(row["validation_json"]),
            diff=_json_loads(row["diff_json"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            finished_at=row["finished_at"],
        )

    def add_run_event(
        self,
        run_id: str,
        *,
        level: str,
        stage: str,
        message: str,
        details: Any = None,
    ) -> None:
        with self.transaction() as connection:
            if connection.execute("SELECT 1 FROM runs WHERE id = ?", (run_id,)).fetchone() is None:
                raise KeyError(f"Unknown run: {run_id}")
            self._insert_event(
                connection,
                run_id,
                level=level,
                stage=stage,
                message=message,
                details=details,
            )

    @staticmethod
    def _insert_event(
        connection: sqlite3.Connection,
        run_id: str,
        *,
        level: str,
        stage: str,
        message: str,
        details: Any,
    ) -> None:
        connection.execute(
            """
            INSERT INTO run_events(run_id, level, stage, message, details_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (run_id, level, stage, message, _json_dumps(details), _utc_now()),
        )

    def list_run_events(self, run_id: str) -> list[JsonObject]:
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT * FROM run_events WHERE run_id = ? ORDER BY id", (run_id,)
            ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "level": row["level"],
                "stage": row["stage"],
                "message": row["message"],
                "details": _json_loads(row["details_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def set_setting(self, key: str, value: Any) -> None:
        normalized = key.strip().casefold()
        if not normalized:
            raise ValueError("Setting key cannot be empty")
        if any(term in normalized for term in _SENSITIVE_SETTING_TERMS):
            raise ValueError("Sensitive credentials must be stored with SecretStore, not SQLite")
        timestamp = _utc_now()
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO app_settings(key, value_json, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json,
                                               updated_at = excluded.updated_at
                """,
                (key.strip(), _json_dumps(value), timestamp),
            )

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self.connection() as connection:
            row = connection.execute(
                "SELECT value_json FROM app_settings WHERE key = ?", (key.strip(),)
            ).fetchone()
        return default if row is None else _json_loads(row["value_json"], default)

    def list_settings(self) -> JsonObject:
        with self.connection() as connection:
            rows = connection.execute("SELECT key, value_json FROM app_settings ORDER BY key").fetchall()
        return {row["key"]: _json_loads(row["value_json"]) for row in rows}

    @staticmethod
    def _validate_status(status: str) -> None:
        if status not in _RUN_STATUSES:
            raise ValueError(f"Unsupported run status: {status}")

    def close(self) -> None:
        """Compatibility no-op: repository connections are deliberately short-lived."""


__all__ = [
    "RunRecord",
    "WorkflowRecommendation",
    "WorkflowRepository",
    "WorkflowVersionRecord",
    "canonicalize_schema",
    "schema_fingerprint",
    "schema_similarity",
]
