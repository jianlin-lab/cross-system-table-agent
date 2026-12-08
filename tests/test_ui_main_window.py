from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox

from cross_system_table_agent.storage import SecretStorageStatus, WorkflowRepository
from cross_system_table_agent.services import compute_plan_digest
from cross_system_table_agent.ui import MainWindow


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class FakeSecrets:
    status = SecretStorageStatus(
        backend="test credential vault", persistent=True, secure=True
    )

    def __init__(self) -> None:
        self.key: str | None = None

    def has_api_key(self) -> bool:
        return bool(self.key)

    def get_api_key(self) -> str | None:
        return self.key

    def set_api_key(self, value: str) -> None:
        self.key = value

    def delete_api_key(self) -> None:
        self.key = None


class FakeService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def test_connection(self, settings: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("test_connection", settings))
        return {"success": True, "model": settings["model"], "latency_ms": 12}

    def analyze(
        self,
        source_path: str,
        target_path: str,
        instruction: str,
        *,
        source_sheet: str | None = None,
        target_sheet: str | None = None,
    ) -> dict[str, Any]:
        self.calls.append(("analyze", (source_path, target_path, instruction)))
        return {
            "source_schema": {
                "columns": [
                    {"name": "姓名", "type": "string"},
                    {"name": "入职日期", "type": "mixed"},
                ]
            },
            "target_schema": {
                "columns": [
                    {"name": "employee_name", "type": "string", "required": True},
                    {"name": "join_date", "type": "date", "required": True},
                ]
            },
            "mappings": [
                {
                    "source": "姓名",
                    "target": "employee_name",
                    "confidence": 0.96,
                    "reason": "semantic match",
                },
                {
                    "source": "入职日期",
                    "target": "join_date",
                    "confidence": 0.61,
                    "reason": "mixed date values",
                },
            ],
            "operations": [
                {"operation": "Trim", "columns": ["姓名"]},
                {"operation": "FormatDate", "column": "入职日期", "format": "%Y%m%d"},
            ],
            "validation_rules": [{"rule": "required", "column": "employee_name"}],
            "dynamic_code": "result = df.copy()",
            "issues": [
                {
                    "id": "issue-1",
                    "row": 8,
                    "column": "入职日期",
                    "error": "ambiguous date",
                    "suggested_action": "use YYYY-MM-DD",
                    "confidence": 0.52,
                }
            ],
            "requires_confirmation": True,
            "recommendations": [],
        }

    def execute(
        self,
        analysis: dict[str, Any],
        *,
        mapping_overrides: dict[str, str] | None = None,
        issue_decisions: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        assert analysis["confirmation"]["approved"] is True
        assert analysis["requires_confirmation"] is False
        assert analysis["mappings"][1]["source"] == "入职日期"
        assert mapping_overrides == {"join_date": "备用日期"}
        assert analysis["confirmation"]["mapping_overrides"] == mapping_overrides
        assert issue_decisions == {"issue-1": "acknowledge"}
        assert analysis["confirmation"]["plan_digest"] == compute_plan_digest(analysis)
        assert len(analysis["confirmation"]["dynamic_code_sha256"]) == 64
        assert analysis["confirmation"]["confirmed_mapping_targets"] == ["join_date"]
        self.calls.append(("execute", analysis["confirmation"]))
        effective_mappings = [dict(item) for item in analysis["mappings"]]
        effective_mappings[1]["source"] = "备用日期"
        return {
            "preview": [{"employee_name": "Lin", "join_date": "20260102"}],
            "validation": {
                "passed": True,
                "checks": [{"name": "required fields", "passed": True}],
            },
            "diff": {
                "summary": {"modified_cells": 2, "deleted_rows": 0},
                "type_changes": [{"column": "join_date", "from": "mixed", "to": "date"}],
            },
            "success": True,
            "run_id": "service-run-1",
            "effective_plan": {
                "mappings": effective_mappings,
                "operations": [
                    {"operation": "Trim", "columns": ["姓名"]},
                    {
                        "operation": "FormatDate",
                        "column": "备用日期",
                        "format": "%Y%m%d",
                    },
                ],
                "validation_rules": analysis["validation_rules"],
                "dynamic_code": analysis["dynamic_code"],
            },
        }

    def export(
        self,
        execution: dict[str, Any],
        output_path: str,
        *,
        encoding: str = "utf-8-sig",
        overwrite: bool = False,
    ) -> str:
        Path(output_path).write_text("employee_name,join_date\nLin,20260102\n", encoding="utf-8")
        self.calls.append(("export", (output_path, encoding)))
        return output_path


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def drain_workers(qapp: QApplication, window: MainWindow, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while window.worker_manager.has_active_tasks and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.005)
    qapp.processEvents()
    assert not window.worker_manager.has_active_tasks


def build_window(tmp_path: Path) -> tuple[MainWindow, FakeService, FakeSecrets]:
    service = FakeService()
    secrets = FakeSecrets()
    repository = WorkflowRepository(tmp_path / "ui.sqlite3")
    return MainWindow(service, repository, secrets), service, secrets


def test_main_window_has_real_workflow_controls(qapp: QApplication, tmp_path: Path) -> None:
    window, _, _ = build_window(tmp_path)
    assert window.main_tabs.count() == 3
    assert window.source_browse_button.objectName() == "source_browse_button"
    assert window.analyze_button.objectName() == "analyze_button"
    assert window.execute_button.objectName() == "execute_button"
    assert window.export_button.objectName() == "export_button"
    assert window.test_connection_button.objectName() == "test_connection_button"
    assert window.mapping_table.columnCount() == 5
    assert window.validation_plan_view.objectName() == "validation_plan_view"
    assert window.validation_table.columnCount() == 4
    window.close()
    qapp.processEvents()


def test_zero_legacy_threshold_is_clamped_to_safe_review_minimum(
    qapp: QApplication, tmp_path: Path
) -> None:
    service = FakeService()
    secrets = FakeSecrets()
    repository = WorkflowRepository(tmp_path / "threshold.sqlite3")
    repository.set_setting("confidence_threshold", 0.0)

    window = MainWindow(service, repository, secrets)
    assert window.confidence_threshold_spin.minimum() == pytest.approx(0.5)
    assert window.confidence_threshold_spin.value() == pytest.approx(0.5)
    assert window._effective_confidence_threshold() == pytest.approx(0.5)
    window.close()
    qapp.processEvents()


def test_low_confidence_confirmation_execute_validate_diff_and_export(
    qapp: QApplication, tmp_path: Path
) -> None:
    window, service, _ = build_window(tmp_path)
    source = tmp_path / "source.csv"
    target = tmp_path / "target.csv"
    output = tmp_path / "result.csv"
    source.write_text("姓名,入职日期\nLin,2026-01-02\n", encoding="utf-8")
    target.write_text("employee_name,join_date\n", encoding="utf-8")
    window.source_path_edit.setText(str(source))
    window.target_path_edit.setText(str(target))
    window.instruction_edit.setPlainText("对齐目标字段，日期输出 YYYYMMDD")

    window.start_analysis()
    drain_workers(qapp, window)
    assert window.mapping_table.rowCount() == 2
    assert window.issues_table.rowCount() == 1
    assert window.dynamic_code_view.toPlainText() == "result = df.copy()"
    validation_plan = window.validation_plan_view.toPlainText()
    assert '"validation_rules"' in validation_plan
    assert '"required"' in validation_plan
    assert "Validation Plan" in window.plan_confirm_checkbox.text()
    assert len(window.dynamic_code_sha_label.text().split("：", 1)[1]) == 64
    assert window.output_encoding_combo.currentData() == "target"
    assert window.output_delimiter_combo.currentData() == "target"
    assert not window.execute_button.isEnabled()
    assert window.repository.get_run(window.current_run_id).status == "awaiting_confirmation"

    low_confidence_checkbox = window.mapping_table.cellWidget(1, 4)
    assert isinstance(low_confidence_checkbox, QCheckBox)
    assert low_confidence_checkbox.isEnabled()
    window.mapping_table.item(1, 0).setText("备用日期")
    low_confidence_checkbox.setChecked(True)
    decision = window.issues_table.cellWidget(0, 4)
    assert isinstance(decision, QComboBox)
    decision.setCurrentIndex(decision.findData("reject"))
    window.plan_confirm_checkbox.setChecked(True)
    qapp.processEvents()
    assert not window.execute_button.isEnabled()
    decision.setCurrentIndex(decision.findData("acknowledge"))
    qapp.processEvents()
    assert window.execute_button.isEnabled()

    window.start_execution()
    drain_workers(qapp, window)
    assert window.current_execution["success"] is True
    assert window.validation_table.rowCount() >= 1
    assert window.diff_tree.topLevelItemCount() == 1
    assert window.preview_table.rowCount() == 1
    assert window.repository.get_run(window.current_run_id).status == "ready_to_export"
    assert "preview" not in window.repository.get_run(window.current_run_id).execution

    workflow = window.save_current_workflow("日期导入流程")
    assert workflow.version == 1
    assert workflow.dynamic_code == "result = df.copy()"
    assert workflow.validation_rules == [{"rule": "required", "column": "employee_name"}]
    assert workflow.mappings[0]["reason"] == "semantic match"
    assert window.repository.recommend_workflows(
        window.current_analysis["source_schema"], window.current_analysis["target_schema"]
    )

    window.output_path_edit.setText(str(output))
    qapp.processEvents()
    assert window.export_button.isEnabled()
    window.start_export()
    drain_workers(qapp, window)
    assert output.is_file()
    assert window.repository.get_run(window.current_run_id).status == "completed"
    assert [name for name, _ in service.calls].count("analyze") == 1
    assert [name for name, _ in service.calls].count("execute") == 1
    assert [name for name, _ in service.calls].count("export") == 1
    window.close()
    qapp.processEvents()


def test_settings_use_secure_store_and_real_connection_worker(
    qapp: QApplication, tmp_path: Path
) -> None:
    window, service, secrets = build_window(tmp_path)
    window.api_key_edit.setText("sk-test-key")
    window.base_url_edit.setText("https://llm.example/v1")
    window.model_edit.setText("enterprise-model")
    window.timeout_spin.setValue(75)
    window.confidence_threshold_spin.setValue(0.8)
    assert window.save_settings()
    assert secrets.key == "sk-test-key"
    assert window.repository.get_setting("llm_base_url") == "https://llm.example/v1"
    assert window.repository.get_setting("llm_model") == "enterprise-model"
    assert window.repository.get_setting("llm_timeout") == 75
    assert window.repository.get_setting("confidence_threshold") == 0.8
    assert "api_key" not in window.repository.list_settings()

    window.start_connection_test()
    drain_workers(qapp, window)
    assert "latency_ms" in window.connection_result_view.toPlainText()
    assert any(name == "test_connection" for name, _ in service.calls)
    window.close()
    qapp.processEvents()


def test_header_rows_are_converted_from_ui_one_based_and_forwarded(
    qapp: QApplication, tmp_path: Path
) -> None:
    class HeaderAwareService(FakeService):
        def __init__(self) -> None:
            super().__init__()
            self.header_rows: tuple[Any, Any] | None = None

        def analyze(
            self,
            source_path: str,
            target_path: str,
            instruction: str,
            *,
            source_sheet: str | None = None,
            target_sheet: str | None = None,
            source_header_row: str | int | None = "auto",
            target_header_row: str | int | None = "auto",
        ) -> dict[str, Any]:
            self.header_rows = (source_header_row, target_header_row)
            return super().analyze(
                source_path,
                target_path,
                instruction,
                source_sheet=source_sheet,
                target_sheet=target_sheet,
            )

    source = tmp_path / "header-source.csv"
    target = tmp_path / "header-target.csv"
    source.write_text("title\na,b\n1,2\n", encoding="utf-8")
    target.write_text("a,b\n", encoding="utf-8")
    service = HeaderAwareService()
    window = MainWindow(
        service, WorkflowRepository(tmp_path / "headers.sqlite3"), FakeSecrets()
    )
    window.source_path_edit.setText(str(source))
    window.target_path_edit.setText(str(target))
    window.instruction_edit.setPlainText("convert")
    window.source_header_row_combo.setCurrentText("2")
    window.target_header_row_combo.setCurrentText("none")
    window.start_analysis()
    drain_workers(qapp, window)
    assert service.header_rows == (1, None)
    assert window.current_analysis["source_header_row"] == 1
    assert window.current_analysis["target_header_row"] is None
    window.close()
    qapp.processEvents()


def test_workflow_round_trip_replaces_complete_plan_and_preserves_multi_source_mapping(
    qapp: QApplication, tmp_path: Path
) -> None:
    window, _, _ = build_window(tmp_path)
    source_schema = {
        "columns": [
            {"name": "first", "type": "string"},
            {"name": "last", "type": "string"},
        ]
    }
    target_schema = {
        "columns": [{"name": "full_name", "type": "string", "required": True}]
    }
    saved_plan = {
        "source_schema": source_schema,
        "target_schema": target_schema,
        "mappings": [
            {
                "source": ["first", "last"],
                "target": "full_name",
                "confidence": 0.88,
                "reason": "merge two source fields",
                "transforms": [{"operation": "Merge", "separator": " "}],
            }
        ],
        "operations": [
            {"operation": "Merge", "columns": ["first", "last"], "target": "full_name"}
        ],
        "validation_rules": [{"rule": "required", "column": "full_name"}],
        "dynamic_code": "result = df.copy()\nresult['full_name'] = result['full_name'].str.title()",
        "issues": [],
        "requires_confirmation": False,
    }
    window.current_analysis = saved_plan
    window.current_execution = {"success": True, "run_id": "save-run"}
    window._render_analysis(saved_plan)
    workflow = window.save_current_workflow("multi-source")
    assert workflow.mappings[0]["source"] == ["first", "last"]
    assert workflow.mappings[0]["transforms"][0]["operation"] == "Merge"
    assert workflow.mappings[0]["reason"] == "merge two source fields"

    window.current_analysis = {
        **saved_plan,
        "mappings": [{"source": "wrong", "target": "full_name", "confidence": 1.0}],
        "operations": [{"operation": "Trim", "columns": ["wrong"]}],
        "validation_rules": [{"rule": "wrong"}],
        "dynamic_code": "result = df.iloc[0:0]",
        "issues": [{"id": "stale", "error": "must be removed"}],
    }
    window.current_execution = {"success": True}
    window._render_analysis(window.current_analysis)
    window._load_workflow_recommendations()
    window.recommendations_table.selectRow(0)
    window.apply_selected_workflow()
    assert window.current_analysis["mappings"] == workflow.mappings
    assert window.current_analysis["operations"] == workflow.operations
    assert window.current_analysis["validation_rules"] == workflow.validation_rules
    assert window.current_analysis["dynamic_code"] == workflow.dynamic_code
    assert len(window.current_analysis["issues"]) == 1
    assert window.current_analysis["issues"][0]["id"].startswith("workflow-reuse:")
    assert window.current_execution is None
    assert window.dynamic_code_view.toPlainText() == workflow.dynamic_code
    checkbox = window.mapping_table.cellWidget(0, 4)
    assert isinstance(checkbox, QCheckBox) and checkbox.isEnabled() and not checkbox.isChecked()
    assert not window.execute_button.isEnabled()
    window.close()
    qapp.processEvents()


def test_service_failure_is_persisted_with_recovery_metadata(
    qapp: QApplication, tmp_path: Path
) -> None:
    class FailingService(FakeService):
        def analyze(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("LLM unavailable")

    source = tmp_path / "source.xlsx"
    target = tmp_path / "target.xlsx"
    source.touch()
    target.touch()
    repository = WorkflowRepository(tmp_path / "failure.sqlite3")
    window = MainWindow(FailingService(), repository, FakeSecrets())
    window.source_path_edit.setText(str(source))
    window.target_path_edit.setText(str(target))
    window.instruction_edit.setPlainText("convert")
    window.start_analysis()
    drain_workers(qapp, window)

    failed = repository.get_run(window.current_run_id)
    assert failed.status == "failed"
    assert failed.error["message"] == "LLM unavailable"
    assert failed.recovery["stage"] == "analysis"
    window.close()
    qapp.processEvents()


def test_sheet_selection_change_invalidates_analyzed_plan(
    qapp: QApplication, tmp_path: Path
) -> None:
    window, _, _ = build_window(tmp_path)
    source = tmp_path / "source.csv"
    target = tmp_path / "target.csv"
    source.write_text("姓名,入职日期\nLin,2026-01-02\n", encoding="utf-8")
    target.write_text("employee_name,join_date\n", encoding="utf-8")
    window.source_path_edit.setText(str(source))
    window.target_path_edit.setText(str(target))
    window.instruction_edit.setPlainText("convert")
    window.start_analysis()
    drain_workers(qapp, window)
    assert window.current_analysis is not None

    window.source_sheet_edit.setText("Another sheet")
    qapp.processEvents()
    assert window.current_analysis is None
    assert not window.execute_button.isEnabled()
    assert "重新分析" in window.task_status_label.text()
    window.close()
    qapp.processEvents()


def test_unresolved_high_confidence_mapping_still_requires_row_confirmation(
    qapp: QApplication, tmp_path: Path
) -> None:
    window, _, _ = build_window(tmp_path)
    window._render_mappings(
        [
            {
                "source": None,
                "target": "employee_id",
                "confidence": 0.99,
                "reason": "Agent could not find a physical source field",
            }
        ]
    )
    checkbox = window.mapping_table.cellWidget(0, 4)
    assert isinstance(checkbox, QCheckBox)
    assert checkbox.property("confirmation_required") is True
    assert checkbox.isEnabled()
    assert not checkbox.isChecked()
    assert not window._mapping_confirmations_complete()
    window.close()
    qapp.processEvents()


def test_history_resume_restores_selected_sheet_names(
    qapp: QApplication, tmp_path: Path
) -> None:
    window, _, _ = build_window(tmp_path)
    run = window.repository.create_run(
        source_path="C:/data/source.xlsx",
        target_path="C:/data/target.xlsx",
        instruction="convert selected sheets",
        status="awaiting_confirmation",
        current_stage="human_confirmation",
    )
    window.repository.update_run(
        run.id,
        analysis={
            "source_schema": {"columns": []},
            "target_schema": {"columns": []},
            "mappings": [],
            "operations": [],
            "issues": [],
            "selected_source_sheet": "源数据 2026",
            "selected_target_sheet": "导入模板",
        },
    )
    window.refresh_history()
    window.history_table.selectRow(0)
    window.resume_selected_run()
    assert window.source_sheet_edit.text() == "源数据 2026"
    assert window.target_sheet_edit.text() == "导入模板"
    window.close()
    qapp.processEvents()
