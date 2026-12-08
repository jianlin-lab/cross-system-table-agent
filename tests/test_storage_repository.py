from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3

import pytest

from cross_system_table_agent.storage import (
    WorkflowRepository,
    canonicalize_schema,
    schema_fingerprint,
    schema_similarity,
)


def sample_schema(*names: str) -> dict:
    return {
        "sheets": [
            {
                "name": "Data",
                "columns": [
                    {"name": name, "type": "string" if index == 0 else "number"}
                    for index, name in enumerate(names)
                ],
            }
        ]
    }


def test_migrations_settings_and_transaction_rollback(tmp_path: Path) -> None:
    database = tmp_path / "state.sqlite3"
    repository = WorkflowRepository(database)

    assert repository.schema_version == 4
    repository.set_setting("llm_model", "model-a")
    repository.set_setting("llm_timeout", 45)
    assert repository.get_setting("llm_model") == "model-a"
    assert repository.list_settings()["llm_timeout"] == 45
    with pytest.raises(ValueError, match="SecretStore"):
        repository.set_setting("api_key", "must-not-be-stored")

    with pytest.raises(RuntimeError):
        with repository.transaction() as connection:
            connection.execute(
                "INSERT INTO app_settings(key, value_json, updated_at) VALUES ('rolled_back', '1', 'now')"
            )
            raise RuntimeError("rollback")
    assert repository.get_setting("rolled_back") is None

    # All read connections are explicitly closed, which matters on Windows.
    renamed = tmp_path / "renamed.sqlite3"
    database.rename(renamed)
    assert renamed.exists()


def test_existing_database_is_migrated_forward(tmp_path: Path) -> None:
    database = tmp_path / "upgrade.sqlite3"
    WorkflowRepository(database)
    connection = sqlite3.connect(database)
    try:
        connection.execute("DROP TABLE run_events")
        connection.execute("DELETE FROM schema_migrations WHERE version >= 2")
        connection.execute("PRAGMA user_version = 1")
        connection.commit()
    finally:
        connection.close()

    upgraded = WorkflowRepository(database)
    assert upgraded.schema_version == 4
    run = upgraded.create_run(source_path="a.csv", target_path="b.csv", instruction="upgrade")
    upgraded.add_run_event(
        run.id, level="info", stage="migration", message="run_events restored"
    )
    assert upgraded.list_run_events(run.id)[-1]["message"] == "run_events restored"


def test_v3_database_adds_dynamic_code_column(tmp_path: Path) -> None:
    database = tmp_path / "v3-upgrade.sqlite3"
    repository = WorkflowRepository(database)
    workflow = repository.create_workflow(
        name="legacy workflow",
        source_schema=sample_schema("a"),
        target_schema=sample_schema("b"),
        mappings=[],
        operations=[],
    )
    connection = sqlite3.connect(database)
    try:
        connection.execute("ALTER TABLE workflow_versions DROP COLUMN dynamic_code")
        connection.execute("DELETE FROM schema_migrations WHERE version = 4")
        connection.execute("PRAGMA user_version = 3")
        connection.commit()
    finally:
        connection.close()

    upgraded = WorkflowRepository(database)
    assert upgraded.schema_version == 4
    assert upgraded.get_workflow(workflow.workflow_id).dynamic_code == ""


def test_schema_fingerprint_is_stable_and_similarity_is_structural() -> None:
    first = sample_schema("Employee Name", "Amount")
    reordered = {
        "sheets": {
            "Data": {
                "columns": [
                    {"dtype": "number", "column": "Amount"},
                    {"dtype": "string", "column": "Employee Name"},
                ]
            }
        }
    }
    related = sample_schema("employee_name", "amount_total")
    unrelated = sample_schema("城市", "合同状态", "入职日期", "备注")

    assert canonicalize_schema(first)["column_count"] == 2
    assert schema_fingerprint(first) != schema_fingerprint(reordered)
    assert 0.85 <= schema_similarity(first, reordered) < 1.0
    assert schema_similarity(first, related) > schema_similarity(first, unrelated)
    assert schema_similarity({}, first) == 0.0

    date_ymd = {
        "columns": [{"name": "date", "type": "date", "date_format": "YYYYMMDD"}]
    }
    date_iso = {
        "columns": [{"name": "date", "type": "date", "date_format": "YYYY-MM-DD"}]
    }
    enum_a = {
        "columns": [{"name": "status", "type": "string", "allowed_values": ["A", "B"]}]
    }
    enum_b = {
        "columns": [{"name": "status", "type": "string", "allowed_values": ["A", "C"]}]
    }
    assert schema_fingerprint(date_ymd) != schema_fingerprint(date_iso)
    assert schema_fingerprint(enum_a) != schema_fingerprint(enum_b)
    assert schema_similarity(date_ymd, date_iso) < 1.0


def test_workflow_versions_and_similarity_recommendation(tmp_path: Path) -> None:
    repository = WorkflowRepository(tmp_path / "memory.sqlite3")
    source = sample_schema("姓名", "金额")
    target = sample_schema("employee_name", "amount")
    created = repository.create_workflow(
        name="ERP 员工导入",
        source_schema=source,
        target_schema=target,
        mappings=[{"source": "姓名", "target": "employee_name", "confidence": 0.92}],
        operations=[{"operation": "Rename", "mapping": {"姓名": "employee_name"}}],
        validation_rules=[{"rule": "required", "column": "employee_name"}],
        dynamic_code="result = df.copy()",
        instruction="转换为 ERP 模板",
    )
    second = repository.add_workflow_version(
        created.workflow_id,
        mappings=[{"source": "姓名", "target": "employee_name", "confidence": 1.0}],
        operations=[{"operation": "Trim", "columns": ["姓名"]}],
        validation_rules=[],
        dynamic_code="result = df.drop_duplicates()",
        agent_metadata={"verified": True},
    )

    assert second.version == 2
    versions = repository.list_workflow_versions(created.workflow_id)
    assert [item.version for item in versions] == [2, 1]
    assert versions[0].status == "active"
    assert versions[0].dynamic_code == "result = df.drop_duplicates()"
    assert versions[1].status == "superseded"
    assert versions[1].dynamic_code == "result = df.copy()"

    recommendations = repository.recommend_workflows(source, target)
    assert recommendations[0].workflow_id == created.workflow_id
    assert recommendations[0].version == 2
    assert recommendations[0].similarity == 1.0
    assert recommendations[0].exact_source_fingerprint
    assert recommendations[0].exact_target_fingerprint


def test_run_history_error_recovery_events_and_concurrency(tmp_path: Path) -> None:
    repository = WorkflowRepository(tmp_path / "runs.sqlite3")
    source = tmp_path / "source.xlsx"
    target = tmp_path / "target.xlsx"
    source.touch()
    target.touch()
    run = repository.create_run(
        source_path=source,
        target_path=target,
        instruction="convert",
        status="analyzing",
        current_stage="schema",
    )
    repository.update_run(
        run.id,
        status="failed",
        current_stage="agent",
        progress=0.4,
        error={"type": "Timeout", "message": "LLM timeout"},
        recovery={"stage": "analysis", "can_retry": True},
    )
    failed = repository.get_run(run.id)
    assert failed.status == "failed"
    assert failed.error["type"] == "Timeout"
    assert failed.recovery["can_retry"] is True
    assert failed.finished_at
    assert len(repository.list_run_events(run.id)) >= 2

    retried = repository.retry_run(run.id)
    assert retried.status == "queued"
    assert retried.current_stage == "analysis"
    assert retried.finished_at is None

    def create(index: int) -> str:
        return repository.create_run(
            source_path=source,
            target_path=target,
            instruction=f"run {index}",
        ).id

    with ThreadPoolExecutor(max_workers=6) as pool:
        ids = list(pool.map(create, range(18)))
    assert len(set(ids)) == 18
    assert len(repository.list_runs(limit=100)) == 19


def test_progress_and_status_validation(tmp_path: Path) -> None:
    repository = WorkflowRepository(tmp_path / "validation.sqlite3")
    with pytest.raises(ValueError, match="Unsupported"):
        repository.create_run(source_path="a", target_path="b", instruction="", status="unknown")
    run = repository.create_run(source_path="a", target_path="b", instruction="")
    with pytest.raises(ValueError, match="between 0 and 1"):
        repository.update_run(run.id, progress=1.5)


def test_execution_preview_and_dataframe_are_not_persisted(tmp_path: Path) -> None:
    repository = WorkflowRepository(tmp_path / "compact.sqlite3")
    run = repository.create_run(source_path="a.csv", target_path="b.csv", instruction="x")
    repository.update_run(
        run.id,
        execution={
            "success": True,
            "preview": [{"sensitive": "must-not-persist"}],
            "full_dataframe": [{"sensitive": "must-not-persist"}],
            "validation": {"passed": True},
        },
        recovery={
            "stage": "export",
            "execution": {"preview": [{"sensitive": "must-not-persist"}]},
        },
    )
    stored = repository.get_run(run.id)
    assert "preview" not in stored.execution
    assert "full_dataframe" not in stored.execution
    assert "preview" not in stored.recovery["execution"]
    assert stored.execution["validation"]["passed"] is True
    assert b"must-not-persist" not in repository.path.read_bytes()


def test_startup_reconciliation_marks_active_runs_recoverable(tmp_path: Path) -> None:
    repository = WorkflowRepository(tmp_path / "recovery.sqlite3")
    running = repository.create_run(
        source_path="a.csv",
        target_path="b.csv",
        instruction="x",
        status="running",
        current_stage="sandbox",
        recovery={"analysis": {"session_id": "old"}},
    )
    waiting = repository.create_run(
        source_path="a.csv",
        target_path="b.csv",
        instruction="x",
        status="awaiting_confirmation",
        current_stage="human_confirmation",
    )
    assert repository.reconcile_incomplete_runs() == [running.id]
    interrupted = repository.get_run(running.id)
    assert interrupted.status == "interrupted"
    assert interrupted.recovery["stage"] == "sandbox"
    assert interrupted.recovery["interrupted_status"] == "running"
    assert repository.get_run(waiting.id).status == "awaiting_confirmation"
    assert repository.list_run_events(running.id)[-1]["level"] == "warning"
