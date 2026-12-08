from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from cross_system_table_agent.services import ConversionService, compute_plan_digest
from cross_system_table_agent.storage import SecretStore, WorkflowRepository


class _MemorySecrets:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    def get(self, account: str) -> str | None:
        return self.values.get(account)

    def set(self, account: str, value: str) -> None:
        self.values[account] = value

    def delete(self, account: str) -> None:
        self.values.pop(account, None)


class _OfflineClient:
    def __init__(self, settings: Any) -> None:
        self.settings = settings

    def close(self) -> None:
        return None


class _DeterministicPlanner:
    """LLM boundary test double; the production service still uses the real planner."""

    def __init__(self, client: Any, *, confidence_threshold: float) -> None:
        self.client = client
        self.confidence_threshold = confidence_threshold

    def plan(
        self,
        source_schema: dict[str, Any],
        target_schema: dict[str, Any],
        instruction: str,
        memory: list[dict[str, Any]],
    ) -> dict[str, Any]:
        source_names = [column["name"] for column in source_schema["columns"]]
        if "员工编号" in source_names:
            rename = {
                "员工编号": "employee_id",
                "姓名": "employee_name",
                "入职日期": "join_date",
                "状态": "status_code",
            }
        else:
            rename = {
                "工号": "employee_id",
                "人员名称": "employee_name",
                "报到时间": "join_date",
                "在职状态": "status_code",
            }
        mappings = [
            {
                "source": source,
                "target": target,
                "confidence": 0.99,
                "reason": "semantic match supplied by the test LLM response",
                "transforms": [],
            }
            for source, target in rename.items()
        ]
        target_columns = [
            {
                "name": "employee_id",
                "semantic_role": "employee identifier",
                "inferred_type": "integer",
                "nullable": False,
                "required": True,
                "unique": True,
                "confidence": 0.99,
            },
            {
                "name": "employee_name",
                "semantic_role": "employee name",
                "inferred_type": "string",
                "nullable": False,
                "required": True,
                "confidence": 0.99,
            },
            {
                "name": "join_date",
                "semantic_role": "join date",
                "inferred_type": "string",
                "date_format": "%Y%m%d",
                "nullable": False,
                "required": True,
                "confidence": 0.99,
            },
            {
                "name": "status_code",
                "semantic_role": "employment status",
                "inferred_type": "string",
                "allowed_values": ["A", "I"],
                "nullable": False,
                "required": True,
                "confidence": 0.99,
            },
        ]
        operations = [
            {
                "operation": "Rename",
                "parameters": {"mapping": rename},
                "confidence": 0.99,
                "reason": "semantic mapping",
            },
            {
                "operation": "FormatDate",
                "parameters": {"column": "join_date", "output_format": "%Y%m%d"},
                "confidence": 0.99,
                "reason": "target date format",
            },
            {
                "operation": "MapEnum",
                "parameters": {
                    "column": "status_code",
                    "mapping": {
                        "在职": "A",
                        "离职": "I",
                        "Active": "A",
                        "Inactive": "I",
                    },
                    "preserve_unmapped": False,
                },
                "confidence": 0.99,
                "reason": "target enum",
            },
            {
                "operation": "ReorderColumns",
                "parameters": {
                    "columns": [
                        "employee_id",
                        "employee_name",
                        "join_date",
                        "status_code",
                    ],
                    "append_unlisted": False,
                    "drop_unlisted": True,
                },
                "confidence": 0.99,
                "reason": "target column order",
            },
        ]
        return {
            "source_analysis": {
                "columns": source_schema["columns"],
                "key_candidates": [next(iter(rename))],
                "confidence": 0.99,
            },
            "target_analysis": {
                "columns": target_columns,
                "key_candidates": ["employee_id"],
                "confidence": 0.99,
            },
            "mappings": mappings,
            "operations": operations,
            "issues": [],
            "dynamic_code": None,
            "validation_rules": [],
            "confidence": 0.99,
            "requires_confirmation": True,
            "status": "awaiting_confirmation",
            "planner_version": "test-double",
            "prompt_version": "test-double",
        }


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _approve(analysis: dict[str, Any]) -> dict[str, Any]:
    approved = dict(analysis)
    approved["confirmation"] = {
        "approved": True,
        "reviewer_note": "pytest approval",
        "plan_digest": compute_plan_digest(approved),
        "dynamic_code_sha256": approved.get("dynamic_code_sha256"),
        "mapping_overrides": {},
        "issue_decisions": {},
        "confirmed_mapping_targets": [],
    }
    approved["requires_confirmation"] = False
    approved["status"] = "approved"
    return approved


def test_two_different_enterprise_schemas_convert_to_one_target(tmp_path):
    source_one = tmp_path / "source-a.xlsx"
    source_two = tmp_path / "source-b.xlsx"
    target = tmp_path / "target-template.xlsx"
    output_one = tmp_path / "converted-a.xlsx"
    output_two = tmp_path / "converted-b.xlsx"

    pd.DataFrame(
        {
            "员工编号": [1001, 1002],
            "姓名": [" 张三 ", "李四"],
            "入职日期": ["2024-01-02", "2023/11/09"],
            "状态": ["在职", "离职"],
            "源系统备注": ["x", "y"],
        }
    ).to_excel(source_one, index=False)
    pd.DataFrame(
        {
            "工号": [2001, 2002],
            "人员名称": ["Alice", "Bob"],
            "报到时间": [pd.Timestamp("2022-05-06"), pd.Timestamp("2021-07-08")],
            "在职状态": ["Active", "Inactive"],
            "无关列": [1, 2],
        }
    ).to_excel(source_two, index=False)
    pd.DataFrame(
        columns=["employee_id", "employee_name", "join_date", "status_code"]
    ).to_excel(target, index=False)
    original_hashes = {path: _hash(path) for path in (source_one, source_two, target)}

    repository = WorkflowRepository(tmp_path / "memory.sqlite3")
    secret_store = SecretStore(backend=_MemorySecrets(), data_dir=tmp_path)
    secret_store.set_api_key("test-key-is-never-sent")
    service = ConversionService(
        repository=repository,
        secret_store=secret_store,
        planner_factory=_DeterministicPlanner,
        client_factory=_OfflineClient,
    )

    first_analysis = service.analyze(
        str(source_one),
        str(target),
        "映射为目标人事系统格式，日期转 YYYYMMDD，状态转 A/I。",
    )
    first_execution = service.execute(_approve(first_analysis))
    assert first_execution["success"] is True
    assert first_execution["diff"]["stats"]["modified_cells"] > 0
    assert first_execution["diff"]["aligned_mappings"]
    assert service.export(first_execution, str(output_one)) == str(output_one.resolve())

    second_analysis = service.analyze(
        str(source_two),
        str(target),
        "把这份完全不同的导出表转换为同一目标系统格式。",
    )
    assert second_analysis["recommendations"]
    second_execution = service.execute(_approve(second_analysis))
    assert second_execution["success"] is True
    service.export(second_execution, str(output_two))

    first = pd.read_excel(output_one, dtype=object)
    second = pd.read_excel(output_two, dtype=object)
    expected_columns = ["employee_id", "employee_name", "join_date", "status_code"]
    assert first.columns.tolist() == expected_columns
    assert second.columns.tolist() == expected_columns
    assert first["join_date"].astype(str).tolist() == ["20240102", "20231109"]
    assert second["join_date"].astype(str).tolist() == ["20220506", "20210708"]
    assert first["status_code"].tolist() == ["A", "I"]
    assert second["status_code"].tolist() == ["A", "I"]
    assert all(_hash(path) == digest for path, digest in original_hashes.items())
    assert len(repository.list_runs()) == 2
    assert all(run.status == "completed" for run in repository.list_runs())
