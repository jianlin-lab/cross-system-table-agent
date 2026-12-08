from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import time
from typing import Any

from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox

from cross_system_table_agent.services import ConversionService
from cross_system_table_agent.storage import SecretStorageStatus, SecretStore, WorkflowRepository
from cross_system_table_agent.ui import MainWindow


class _Backend:
    status = SecretStorageStatus(backend="test vault", persistent=True, secure=True)

    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    def get(self, account: str) -> str | None:
        return self.values.get(account)

    def set(self, account: str, value: str) -> None:
        self.values[account] = value

    def delete(self, account: str) -> None:
        self.values.pop(account, None)


class _Client:
    def __init__(self, settings: Any) -> None:
        self.settings = settings

    def close(self) -> None:
        return None


class _Planner:
    def __init__(self, *_: Any, **__: Any) -> None:
        pass

    def plan(self, *_: Any) -> dict[str, Any]:
        return deepcopy(
            {
                "source_analysis": {"columns": [{"name": "A"}, {"name": "B"}]},
                "target_analysis": {
                    "columns": [
                        {
                            "name": "T",
                            "inferred_type": "string",
                            "nullable": True,
                            "required": False,
                        }
                    ],
                    "key_candidates": [],
                },
                "mappings": [
                    {
                        "source": "A",
                        "target": "T",
                        "confidence": 0.4,
                        "reason": "ambiguous candidate",
                        "transforms": [],
                    }
                ],
                "operations": [
                    {"operation": "Trim", "parameters": {"column": "A"}, "confidence": 0.99},
                    {
                        "operation": "Rename",
                        "parameters": {"mapping": {"A": "T"}},
                        "confidence": 0.99,
                    },
                    {
                        "operation": "ReorderColumns",
                        "parameters": {
                            "columns": ["T"],
                            "append_unlisted": False,
                            "drop_unlisted": True,
                        },
                        "confidence": 0.99,
                    },
                ],
                "issues": [
                    {
                        "id": "mapping-review",
                        "kind": "low_mapping_confidence",
                        "message": "Choose the correct source field",
                        "confidence": 0.4,
                        "blocking": True,
                        "related_fields": ["A", "B", "T"],
                    }
                ],
                "dynamic_code": None,
                "validation_rules": [],
                "confidence": 0.9,
                "requires_confirmation": True,
                "status": "awaiting_confirmation",
            }
        )


def _drain(application: QApplication, window: MainWindow, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while window.worker_manager.has_active_tasks and time.monotonic() < deadline:
        application.processEvents()
        time.sleep(0.01)
    application.processEvents()
    assert not window.worker_manager.has_active_tasks


def test_gui_mapping_override_reaches_real_service_and_rewrites_operations(tmp_path: Path) -> None:
    application = QApplication.instance() or QApplication([])
    source = tmp_path / "source.csv"
    target = tmp_path / "target.csv"
    source.write_text("A,B\nwrong,  chosen  \n", encoding="utf-8")
    target.write_text("T\n", encoding="utf-8")
    repository = WorkflowRepository(tmp_path / "ui-real.sqlite3")
    secrets = SecretStore(backend=_Backend(), data_dir=tmp_path)
    secrets.set_api_key("offline-test-key")
    service = ConversionService(
        repository=repository,
        secret_store=secrets,
        planner_factory=_Planner,
        client_factory=_Client,
    )
    window = MainWindow(service, repository, secrets)
    window.source_path_edit.setText(str(source))
    window.target_path_edit.setText(str(target))
    window.source_header_row_combo.setCurrentText("1")
    window.target_header_row_combo.setCurrentText("1")
    window.instruction_edit.setPlainText("Use B for target T")

    window.start_analysis()
    _drain(application, window)
    assert window.mapping_table.rowCount() == 1
    window.mapping_table.item(0, 0).setText("B")
    confirmation = window.mapping_table.cellWidget(0, 4)
    assert isinstance(confirmation, QCheckBox)
    confirmation.setChecked(True)
    decision = window.issues_table.cellWidget(0, 4)
    assert isinstance(decision, QComboBox)
    decision.setCurrentIndex(decision.findData("acknowledge"))
    window.plan_confirm_checkbox.setChecked(True)
    application.processEvents()
    assert window.execute_button.isEnabled()

    # A mapping edit is first promoted into a new service-owned candidate so
    # operations and cell anomalies can be re-scanned.  It must be reviewed a
    # second time before execution is allowed.
    window.start_execution()
    _drain(application, window)
    assert window.current_execution is None
    assert window.current_analysis["mappings"][0]["source"] == "B"
    for row in range(window.mapping_table.rowCount()):
        mapping_confirmation = window.mapping_table.cellWidget(row, 4)
        assert isinstance(mapping_confirmation, QCheckBox)
        mapping_confirmation.setChecked(True)
    for row in range(window.issues_table.rowCount()):
        refreshed_decision = window.issues_table.cellWidget(row, 4)
        assert isinstance(refreshed_decision, QComboBox)
        acknowledge = refreshed_decision.findData("acknowledge")
        assert acknowledge >= 0
        refreshed_decision.setCurrentIndex(acknowledge)
    window.plan_confirm_checkbox.setChecked(True)
    application.processEvents()
    assert window.execute_button.isEnabled()

    window.start_execution()
    _drain(application, window)
    assert window.current_execution is not None
    assert window.current_execution["success"] is True
    assert window.current_execution["preview"]["records"] == [{"T": "chosen"}]
    effective = window.current_execution["effective_plan"]
    assert effective["mappings"][0]["source"] == "B"
    assert effective["operations"][1]["parameters"]["mapping"] == {"B": "T"}
    stored_run = repository.get_run(window.current_run_id)
    assert "preview" not in stored_run.execution
    window.close()
    application.processEvents()
