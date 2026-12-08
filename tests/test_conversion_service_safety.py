from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import pytest

import cross_system_table_agent.services.conversion as conversion_module

from cross_system_table_agent.services import (
    ConfirmationRequiredError,
    ConversionService,
    ConversionServiceError,
    compute_plan_digest,
)
from cross_system_table_agent.storage import SecretStore, WorkflowRepository


class _Secrets:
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
    def __init__(self, builder: Callable[..., dict[str, Any]]) -> None:
        self.builder = builder

    def plan(self, source: dict[str, Any], target: dict[str, Any], instruction: str, memory: list[Any]) -> dict[str, Any]:
        return deepcopy(self.builder(source, target, instruction, memory))


def _service(tmp_path: Path, builder: Callable[..., dict[str, Any]]) -> ConversionService:
    secrets = SecretStore(backend=_Secrets(), data_dir=tmp_path)
    secrets.set_api_key("offline-test-key")
    return ConversionService(
        repository=WorkflowRepository(tmp_path / "state.sqlite3"),
        secret_store=secrets,
        client_factory=_Client,
        planner_factory=lambda client, confidence_threshold: _Planner(builder),
    )


def _plan(*, confidence: float = 0.99, issues: list[dict[str, Any]] | None = None, validation_rules: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "source_analysis": {"columns": [{"name": "A"}, {"name": "B"}]},
        "target_analysis": {
            "columns": [
                {
                    "name": "T",
                    "inferred_type": "string",
                    "nullable": True,
                    "required": False,
                    "confidence": 0.99,
                }
            ],
            "key_candidates": [],
        },
        "mappings": [
            {
                "source": "A",
                "target": "T",
                "confidence": confidence,
                "reason": "candidate",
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
        "issues": issues or [],
        "dynamic_code": None,
        "validation_rules": validation_rules or [],
        "confidence": 0.99,
        "requires_confirmation": True,
        "status": "awaiting_confirmation",
    }


def _confirm(
    analysis: dict[str, Any],
    *,
    overrides: dict[str, str] | None = None,
    decisions: dict[str, Any] | None = None,
    confirmed_targets: list[str] | None = None,
) -> dict[str, Any]:
    reviewed = deepcopy(analysis)
    reviewed["confirmation"] = {
        "approved": True,
        "plan_digest": compute_plan_digest(reviewed),
        "dynamic_code_sha256": reviewed.get("dynamic_code_sha256"),
        "mapping_overrides": overrides or {},
        "issue_decisions": decisions or {},
        "confirmed_mapping_targets": confirmed_targets or [],
    }
    return reviewed


def _files(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "source.csv"
    target = tmp_path / "target.csv"
    source.write_text("A,B\nwrong,  chosen  \n", encoding="utf-8")
    target.write_text("T\n", encoding="utf-8")
    return source, target


def test_mapping_override_rewrites_operations_and_changes_output(tmp_path: Path) -> None:
    source, target = _files(tmp_path)
    issue = {
        "id": "mapping-review",
        "kind": "low_mapping_confidence",
        "message": "review",
        "confidence": 0.4,
        "blocking": True,
        "related_fields": ["A", "T"],
    }
    service = _service(tmp_path, lambda *_: _plan(confidence=0.4, issues=[issue]))
    analysis = service.analyze(
        str(source), str(target), "Use B for T", source_header_row=0, target_header_row=0
    )
    decisions = {"mapping-review": "acknowledge"}
    overrides = {"T": "B"}
    execution = service.execute(
        _confirm(
            analysis,
            overrides=overrides,
            decisions=decisions,
            confirmed_targets=["T"],
        ),
        mapping_overrides=overrides,
        issue_decisions=decisions,
    )

    assert execution["success"] is True, execution["validation"]
    assert execution["preview"]["records"] == [{"T": "chosen"}]
    assert execution["mapping_override_audits"][0]["confirmed_source"] == "B"


def test_confirmation_cannot_be_bypassed_or_reused_after_plan_mutation(tmp_path: Path) -> None:
    source, target = _files(tmp_path)
    service = _service(tmp_path, lambda *_: _plan())
    analysis = service.analyze(
        str(source), str(target), "Convert", source_header_row=0, target_header_row=0
    )
    with pytest.raises(ConfirmationRequiredError):
        service.execute(analysis, issue_decisions={"approved": True})

    reviewed = _confirm(analysis)
    reviewed["operations"][0]["parameters"]["column"] = "B"
    with pytest.raises(ConfirmationRequiredError, match="no longer matches"):
        service.execute(reviewed)

    constraint_tamper = deepcopy(analysis)
    constraint_tamper["target_analysis"]["columns"][0]["required"] = True
    with pytest.raises(ConfirmationRequiredError, match="server-owned"):
        service.execute(_confirm(constraint_tamper))


def test_ambiguous_auto_header_requires_explicit_reanalysis(tmp_path: Path) -> None:
    source = tmp_path / "all-text.csv"
    target = tmp_path / "target.csv"
    source.write_text("Name,Dept\nAlice,Sales\n", encoding="utf-8")
    target.write_text("T\n", encoding="utf-8")
    service = _service(tmp_path, lambda *_: _plan())

    ambiguous = service.analyze(
        str(source), str(target), "Convert", target_header_row=0
    )
    header_issue = next(
        issue for issue in ambiguous["issues"]
        if issue["kind"] == "ambiguous_header_detection"
    )
    assert header_issue["id"] == "schema-header:source"
    assert header_issue["requires_plan_revision"] is True
    assert ambiguous["source_header_row"] is None
    with pytest.raises(ConfirmationRequiredError, match="analyzed again"):
        service.execute(
            _confirm(
                ambiguous,
                decisions={header_issue["id"]: "acknowledge"},
            ),
            issue_decisions={header_issue["id"]: "acknowledge"},
        )

    explicit = service.analyze(
        str(source), str(target), "Convert", source_header_row=0, target_header_row=0
    )
    assert not any(
        issue["kind"] == "ambiguous_header_detection"
        for issue in explicit["issues"]
    )


def test_zero_stored_confidence_threshold_cannot_disable_mapping_review(
    tmp_path: Path,
) -> None:
    source, target = _files(tmp_path)
    service = _service(tmp_path, lambda *_: _plan(confidence=0.1))
    service.repository.set_setting("confidence_threshold", 0.0)
    analysis = service.analyze(
        str(source), str(target), "Convert", source_header_row=0, target_header_row=0
    )

    with pytest.raises(ConfirmationRequiredError, match="row-level confirmation"):
        service.execute(_confirm(analysis))


def test_agent_required_validation_rule_is_enforced(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    target = tmp_path / "target.csv"
    source.write_text('A,B\n,"unused"\n', encoding="utf-8")
    target.write_text("T\n", encoding="utf-8")
    service = _service(
        tmp_path,
        lambda *_: _plan(
            validation_rules=[
                {"rule": "Required", "parameters": {"column": "T"}}
            ]
        ),
    )
    analysis = service.analyze(
        str(source), str(target), "T is required", source_header_row=0, target_header_row=0
    )
    execution = service.execute(_confirm(analysis))

    assert execution["success"] is False
    assert any(
        issue["code"] in {"required_null", "null_not_allowed"}
        for issue in execution["validation"]["issues"]
    )


def test_row_issue_fill_null_decision_changes_the_executed_data(tmp_path: Path) -> None:
    source, target = _files(tmp_path)
    issue = {
        "id": "cell-review",
        "kind": "anomaly",
        "message": "user decides whether this cell is retained",
        "confidence": 0.5,
        "blocking": True,
        "row": 0,
        "column": "A",
        "related_fields": ["A"],
    }
    def builder(*_: Any) -> dict[str, Any]:
        plan = _plan(issues=[issue])
        plan["operations"].insert(
            1,
            {
                "operation": "FillNull",
                "parameters": {"columns": ["A"], "value": "agent-fallback"},
                "confidence": 0.99,
            },
        )
        return plan

    service = _service(tmp_path, builder)
    analysis = service.analyze(
        str(source), str(target), "Clear the reviewed cell", source_header_row=0, target_header_row=0
    )
    decisions = {"cell-review": "fill_null"}
    execution = service.execute(
        _confirm(analysis, decisions=decisions), issue_decisions=decisions
    )

    assert execution["success"] is True
    assert execution["preview"]["records"] == [{"T": None}]
    assert execution["issue_decision_audits"] == [
        {
            "issue_id": "cell-review",
            "action": "fill_null",
            "applied": True,
            "row": 0,
            "column": "A",
        }
    ]
    assert execution["validation_allowances"] == {
        "confirmed_drop_rows": 0,
        "confirmed_value_loss_counts": {"A": 1},
    }


def test_service_exports_into_real_xlsx_template_without_losing_layout(tmp_path: Path) -> None:
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import PatternFill

    source = tmp_path / "source.csv"
    source.write_text("A,B\n value ,unused\n", encoding="utf-8")
    target = tmp_path / "template.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Import"
    sheet["A1"] = "DO NOT DELETE - target system preamble"
    sheet["A3"] = "T"
    sheet["A4"] = "sample row"
    sheet["A4"].fill = PatternFill(fill_type="solid", fgColor="FFF2CC")
    notes = workbook.create_sheet("Instructions")
    notes["A1"] = "Keep this sheet"
    workbook.save(target)
    source_hash = source.read_bytes()
    target_hash = target.read_bytes()

    service = _service(tmp_path, lambda *_: _plan())
    analysis = service.analyze(
        str(source),
        str(target),
        "Populate the Import sheet",
        source_header_row=0,
        target_header_row=2,
        target_sheet="Import",
    )
    execution = service.execute(_confirm(analysis))
    assert execution["success"] is True, execution["validation"]
    output = tmp_path / "result.xlsx"
    service.export(execution, str(output))

    reopened = load_workbook(output)
    assert reopened.sheetnames == ["Import", "Instructions"]
    assert reopened["Import"]["A1"].value == "DO NOT DELETE - target system preamble"
    assert reopened["Import"]["A3"].value == "T"
    assert reopened["Import"]["A4"].value == "value"
    assert reopened["Import"]["A4"].fill.fgColor.rgb == "00FFF2CC"
    assert reopened["Instructions"]["A1"].value == "Keep this sheet"
    reopened.close()
    assert source.read_bytes() == source_hash
    assert target.read_bytes() == target_hash


def test_service_exports_headerless_xlsx_template_without_inserting_header(tmp_path: Path) -> None:
    from openpyxl import Workbook, load_workbook

    source = tmp_path / "source.csv"
    source.write_text("A\nvalue\n", encoding="utf-8")
    target = tmp_path / "headerless-template.xlsx"
    workbook = Workbook()
    workbook.active.append(["sample"])
    workbook.active.append(["stale"])
    workbook.save(target)

    def builder(*_: Any) -> dict[str, Any]:
        plan = _plan()
        plan["target_analysis"]["columns"][0]["name"] = "Column_1"
        plan["mappings"][0]["target"] = "Column_1"
        plan["operations"] = [
            {
                "operation": "Rename",
                "parameters": {"mapping": {"A": "Column_1"}},
                "confidence": 0.99,
            },
            {
                "operation": "ReorderColumns",
                "parameters": {
                    "columns": ["Column_1"],
                    "append_unlisted": False,
                    "drop_unlisted": True,
                },
                "confidence": 0.99,
            },
        ]
        return plan

    service = _service(tmp_path, builder)
    analysis = service.analyze(
        str(source),
        str(target),
        "Export without a physical header",
        source_header_row=0,
        target_header_row=None,
    )
    execution = service.execute(_confirm(analysis))
    assert execution["success"] is True, execution["validation"]
    output = tmp_path / "headerless-result.xlsx"
    service.export(execution, str(output))

    reopened = load_workbook(output, read_only=True)
    values = list(reopened.active.values)
    assert values[0] == ("value",)
    assert all(all(cell is None for cell in row) for row in values[1:])
    reopened.close()


def test_service_preserves_target_csv_encoding_and_delimiter(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    target = tmp_path / "target.csv"
    source.write_text("A,B\n001,张三\n", encoding="utf-8")
    target.write_bytes(
        "导入说明;\n版本;1\n编号;名称\n示例;模板\n过期;数据\n".encode("gb18030")
    )

    def builder(*_: Any) -> dict[str, Any]:
        plan = _plan()
        plan["target_analysis"] = {
            "columns": [
                {"name": "编号", "inferred_type": "string", "nullable": True},
                {"name": "名称", "inferred_type": "string", "nullable": True},
            ],
            "key_candidates": [],
        }
        plan["mappings"] = [
            {"source": "A", "target": "编号", "confidence": 0.99, "reason": "id", "transforms": []},
            {"source": "B", "target": "名称", "confidence": 0.99, "reason": "name", "transforms": []},
        ]
        plan["operations"] = [
            {
                "operation": "Rename",
                "parameters": {"mapping": {"A": "编号", "B": "名称"}},
                "confidence": 0.99,
            },
            {
                "operation": "ReorderColumns",
                "parameters": {"columns": ["编号", "名称"]},
                "confidence": 0.99,
            },
        ]
        return plan

    service = _service(tmp_path, builder)
    analysis = service.analyze(
        str(source), str(target), "Match the target CSV", source_header_row=0, target_header_row=2
    )
    assert analysis["selected_target_schema"]["encoding"].casefold() == "gb18030"
    assert analysis["selected_target_schema"]["delimiter"] == ";"
    execution = service.execute(_confirm(analysis))
    assert execution["success"] is True, execution["validation"]
    output = tmp_path / "result.csv"
    service.export(execution, str(output))

    raw = output.read_bytes()
    with pytest.raises(UnicodeDecodeError):
        raw.decode("utf-8")
    decoded = raw.decode("gb18030")
    assert decoded.startswith("导入说明;\n版本;1\n编号;名称\n")
    assert "示例;模板" not in decoded
    assert "过期;数据" not in decoded
    reopened = pd.read_csv(output, sep=";", encoding="gb18030", dtype=str, header=2)
    assert reopened.to_dict(orient="records") == [{"编号": "001", "名称": "张三"}]


def test_mapping_override_rewrites_cast_type_mapping(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    target = tmp_path / "target.csv"
    source.write_text("A,B\nfalse,yes\n", encoding="utf-8")
    target.write_text("T\n", encoding="utf-8")
    issue = {"id": "review", "message": "choose", "confidence": 0.4, "blocking": True}

    def builder(*_: Any) -> dict[str, Any]:
        plan = _plan(confidence=0.4, issues=[issue])
        plan["target_analysis"]["columns"][0]["inferred_type"] = "boolean"
        plan["operations"] = [
            {
                "operation": "Cast",
                "parameters": {"types": {"A": "boolean"}},
                "confidence": 0.99,
            },
            {"operation": "Rename", "parameters": {"mapping": {"A": "T"}}, "confidence": 0.99},
            {
                "operation": "ReorderColumns",
                "parameters": {"columns": ["T"], "append_unlisted": False, "drop_unlisted": True},
                "confidence": 0.99,
            },
        ]
        return plan

    service = _service(tmp_path, builder)
    analysis = service.analyze(
        str(source), str(target), "Use B", source_header_row=0, target_header_row=0
    )
    overrides = {"T": "B"}
    decisions = {"review": "acknowledge"}
    execution = service.execute(
        _confirm(analysis, overrides=overrides, decisions=decisions, confirmed_targets=["T"]),
        mapping_overrides=overrides,
        issue_decisions=decisions,
    )
    assert execution["success"] is True, execution["validation"]
    assert execution["preview"]["records"] == [{"T": True}]
    assert execution["effective_plan"]["operations"][0]["parameters"]["types"] == {
        "B": "boolean"
    }


def test_mapping_override_rewrites_fillnull_per_column_values(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    target = tmp_path / "target.csv"
    source.write_text("A,B\noriginal,\n", encoding="utf-8")
    target.write_text("T\n", encoding="utf-8")
    issue = {"id": "review", "message": "choose", "confidence": 0.4, "blocking": True}

    def builder(*_: Any) -> dict[str, Any]:
        plan = _plan(confidence=0.4, issues=[issue])
        plan["operations"] = [
            {
                "operation": "FillNull",
                "parameters": {"columns": ["A"], "value": {"A": "fallback"}},
                "confidence": 0.99,
            },
            {"operation": "Rename", "parameters": {"mapping": {"A": "T"}}, "confidence": 0.99},
            {
                "operation": "ReorderColumns",
                "parameters": {"columns": ["T"], "append_unlisted": False, "drop_unlisted": True},
                "confidence": 0.99,
            },
        ]
        return plan

    service = _service(tmp_path, builder)
    analysis = service.analyze(
        str(source), str(target), "Use B", source_header_row=0, target_header_row=0
    )
    overrides = {"T": "B"}
    decisions = {"review": "acknowledge"}
    execution = service.execute(
        _confirm(analysis, overrides=overrides, decisions=decisions, confirmed_targets=["T"]),
        mapping_overrides=overrides,
        issue_decisions=decisions,
    )
    assert execution["success"] is True, execution["validation"]
    assert execution["preview"]["records"] == [{"T": "fallback"}]
    fill = execution["effective_plan"]["operations"][0]["parameters"]
    assert fill == {"columns": ["B"], "value": {"B": "fallback"}}


def test_real_source_cell_anomalies_are_located_before_confirmation(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    target = tmp_path / "target.csv"
    source.write_text(
        "raw_date,status\nnot-a-date,UNKNOWN\n2026-08-01,OK\n",
        encoding="utf-8",
    )
    target.write_text("date_out,status_out\n", encoding="utf-8")

    def builder(*_: Any) -> dict[str, Any]:
        return {
            "source_analysis": {
                "columns": [{"name": "raw_date"}, {"name": "status"}]
            },
            "target_analysis": {
                "columns": [
                    {
                        "name": "date_out",
                        "inferred_type": "string",
                        "nullable": True,
                        "required": False,
                    },
                    {
                        "name": "status_out",
                        "inferred_type": "string",
                        "nullable": True,
                        "required": False,
                    },
                ],
                "key_candidates": [],
            },
            "mappings": [
                {
                    "source": "raw_date",
                    "target": "date_out",
                    "confidence": 0.99,
                    "reason": "date",
                    "transforms": [],
                },
                {
                    "source": "status",
                    "target": "status_out",
                    "confidence": 0.99,
                    "reason": "status",
                    "transforms": [],
                },
            ],
            "operations": [
                {
                    "operation": "FormatDate",
                    "parameters": {
                        "columns": ["raw_date"],
                        "output_format": "%Y%m%d",
                        "errors": "coerce",
                    },
                    "confidence": 0.99,
                },
                {
                    "operation": "MapEnum",
                    "parameters": {
                        "columns": ["status"],
                        "mapping": {"OK": "1"},
                        "preserve_unmapped": False,
                    },
                    "confidence": 0.99,
                },
                {
                    "operation": "Rename",
                    "parameters": {
                        "mapping": {"raw_date": "date_out", "status": "status_out"}
                    },
                    "confidence": 0.99,
                },
                {
                    "operation": "ReorderColumns",
                    "parameters": {
                        "columns": ["date_out", "status_out"],
                        "drop_unlisted": True,
                    },
                    "confidence": 0.99,
                },
            ],
            "issues": [],
            "dynamic_code": None,
            "validation_rules": [
                {"rule": "MaxDataLoss", "parameters": {"max_ratio": 1.0}}
            ],
            "confidence": 0.99,
            "requires_confirmation": True,
            "status": "awaiting_confirmation",
        }

    service = _service(tmp_path, builder)
    analysis = service.analyze(
        str(source), str(target), "Normalize date and status", source_header_row=0, target_header_row=0
    )

    anomalies = {
        issue["kind"]: issue
        for issue in analysis["issues"]
        if issue["kind"] in {"unparseable_date", "unmapped_enum_value"}
    }
    assert set(anomalies) == {"unparseable_date", "unmapped_enum_value"}
    assert {issue["row"] for issue in anomalies.values()} == {0}
    assert {issue["column"] for issue in anomalies.values()} == {"raw_date", "status"}
    assert all(issue["scope"] == "cell" for issue in anomalies.values())
    assert all(issue["confidence"] == pytest.approx(0.99) for issue in anomalies.values())
    assert all("not-a-date" not in issue["message"] for issue in anomalies.values())
    assert all("UNKNOWN" not in issue["message"] for issue in anomalies.values())

    decisions = {
        anomalies["unparseable_date"]["id"]: "keep_original",
        anomalies["unmapped_enum_value"]["id"]: "fill_null",
    }
    execution = service.execute(
        _confirm(analysis, decisions=decisions), issue_decisions=decisions
    )
    assert execution["success"] is True, execution["validation"]
    assert execution["preview"]["records"][0] == {
        "date_out": "not-a-date",
        "status_out": None,
    }


@pytest.mark.parametrize("rule", ["Required", "DuplicateID", "ColumnOrder"])
def test_validation_rules_without_columns_fail_closed(tmp_path: Path, rule: str) -> None:
    source, target = _files(tmp_path)
    service = _service(
        tmp_path,
        lambda *_: _plan(validation_rules=[{"rule": rule, "parameters": {}}]),
    )
    analysis = service.analyze(
        str(source), str(target), "Convert", source_header_row=0, target_header_row=0
    )
    with pytest.raises(ConversionServiceError, match="requires at least one target column"):
        service.execute(_confirm(analysis))


@pytest.mark.parametrize(
    "rule, expected",
    [
        ({"rule": "AllowRowLoss", "parameters": {}}, "requires explicit max_ratio"),
        ({"rule": "MaxDataLoss", "parameters": {}}, "requires explicit max_ratio"),
        (
            {"rule": "AllowExtraColumns", "parameters": {}},
            "requires explicit boolean allowed",
        ),
    ],
)
def test_loss_and_extra_column_rules_require_explicit_limits(
    tmp_path: Path, rule: dict[str, Any], expected: str
) -> None:
    source, target = _files(tmp_path)
    service = _service(tmp_path, lambda *_: _plan(validation_rules=[rule]))
    analysis = service.analyze(
        str(source), str(target), "Convert", source_header_row=0, target_header_row=0
    )
    with pytest.raises(ConversionServiceError, match=expected):
        service.execute(_confirm(analysis))


def test_confirmed_duplicate_drop_row_actions_remove_one_row_and_are_audited(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.csv"
    target = tmp_path / "target.csv"
    source.write_text("A,B\nfirst,x\nsecond,y\n", encoding="utf-8")
    target.write_text("T\n", encoding="utf-8")
    issues = [
        {
            "id": "bad-a",
            "kind": "anomaly",
            "message": "first anomaly on the record",
            "confidence": 0.99,
            "blocking": True,
            "row": 0,
            "column": "A",
        },
        {
            "id": "bad-b",
            "kind": "anomaly",
            "message": "second anomaly on the same record",
            "confidence": 0.99,
            "blocking": True,
            "row": 0,
            "column": "B",
        },
    ]
    service = _service(tmp_path, lambda *_: _plan(issues=issues))
    analysis = service.analyze(
        str(source), str(target), "Drop the bad record", source_header_row=0, target_header_row=0
    )
    decisions = {"bad-a": "drop_row", "bad-b": "drop_row"}
    execution = service.execute(
        _confirm(analysis, decisions=decisions), issue_decisions=decisions
    )

    assert execution["success"] is True, execution["validation"]
    assert execution["preview"]["records"] == [{"T": "second"}]
    assert execution["validation_allowances"]["confirmed_drop_rows"] == 1
    assert execution["issue_decision_audits"][1]["duplicate_action"] is True


def test_confirmed_drop_row_does_not_hide_additional_operation_row_loss(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.csv"
    target = tmp_path / "target.csv"
    source.write_text("A,B\nfirst,x\nsecond,y\nthird,z\n", encoding="utf-8")
    target.write_text("T\n", encoding="utf-8")
    issue = {
        "id": "bad-row",
        "kind": "anomaly",
        "message": "drop only this record",
        "confidence": 0.99,
        "blocking": True,
        "row": 0,
        "column": "A",
    }

    def builder(*_: Any) -> dict[str, Any]:
        plan = _plan(issues=[issue])
        plan["operations"] = [
            {
                "operation": "Filter",
                "parameters": {
                    "conditions": [{"column": "A", "operator": "ne", "value": "second"}]
                },
                "confidence": 0.99,
            },
            {"operation": "Rename", "parameters": {"mapping": {"A": "T"}}, "confidence": 0.99},
            {
                "operation": "ReorderColumns",
                "parameters": {"columns": ["T"], "drop_unlisted": True},
                "confidence": 0.99,
            },
        ]
        return plan

    service = _service(tmp_path, builder)
    analysis = service.analyze(
        str(source), str(target), "Drop one reviewed row only", source_header_row=0, target_header_row=0
    )
    decisions = {"bad-row": "drop_row"}
    execution = service.execute(
        _confirm(analysis, decisions=decisions), issue_decisions=decisions
    )
    assert execution["success"] is False
    assert any(
        issue["code"] == "unexpected_row_loss"
        for issue in execution["validation"]["issues"]
    )


def test_row_aligned_value_loss_is_not_hidden_by_fill_on_another_row(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.csv"
    target = tmp_path / "target.csv"
    source.write_text("A,B\noriginal,x\n,y\n", encoding="utf-8")
    target.write_text("T\n", encoding="utf-8")

    def builder(*_: Any) -> dict[str, Any]:
        plan = _plan()
        plan["operations"] = [
            {
                "operation": "FillNull",
                "parameters": {"columns": ["A"], "value": "replacement"},
                "confidence": 0.99,
            },
            {
                "operation": "RegexReplace",
                "parameters": {
                    "columns": ["A"],
                    "pattern": "^original$",
                    "replacement": "",
                },
                "confidence": 0.99,
            },
            {
                "operation": "Rename",
                "parameters": {"mapping": {"A": "T"}},
                "confidence": 0.99,
            },
            {
                "operation": "ReorderColumns",
                "parameters": {"columns": ["T"], "drop_unlisted": True},
                "confidence": 0.99,
            },
        ]
        return plan

    service = _service(tmp_path, builder)
    analysis = service.analyze(
        str(source), str(target), "Convert", source_header_row=0, target_header_row=0
    )
    execution = service.execute(_confirm(analysis))

    assert execution["success"] is False
    value_loss = [
        issue for issue in execution["validation"]["issues"]
        if issue["code"] == "unexpected_value_loss"
    ]
    assert len(value_loss) == 1
    assert value_loss[0]["count"] == 1


def test_source_hash_is_rechecked_after_execution_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, target = _files(tmp_path)
    service = _service(tmp_path, lambda *_: _plan())
    analysis = service.analyze(
        str(source), str(target), "Convert", source_header_row=0, target_header_row=0
    )
    original_hash = conversion_module._sha256
    source_checks = 0

    def staged_hash(path: Path) -> str:
        nonlocal source_checks
        if Path(path).resolve() == source.resolve():
            source_checks += 1
            if source_checks > 1:
                return "changed-during-execution"
        return original_hash(path)

    monkeypatch.setattr(conversion_module, "_sha256", staged_hash)
    with pytest.raises(ConversionServiceError, match="changed during execution"):
        service.execute(_confirm(analysis))
    assert service.repository.get_run(analysis["run_id"]).status == "failed"


def test_source_hash_is_rechecked_after_export_before_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, target = _files(tmp_path)
    service = _service(tmp_path, lambda *_: _plan())
    analysis = service.analyze(
        str(source), str(target), "Convert", source_header_row=0, target_header_row=0
    )
    execution = service.execute(_confirm(analysis))
    assert execution["success"] is True
    original_hash = conversion_module._sha256
    source_checks = 0

    def staged_hash(path: Path) -> str:
        nonlocal source_checks
        if Path(path).resolve() == source.resolve():
            source_checks += 1
            if source_checks > 1:
                return "changed-during-export"
        return original_hash(path)

    monkeypatch.setattr(conversion_module, "_sha256", staged_hash)
    output = tmp_path / "untrusted.csv"
    with pytest.raises(ConversionServiceError, match="changed during export"):
        service.export(execution, str(output))
    assert not output.exists()
    assert not list(tmp_path.glob("*.service-stage.csv"))
    assert service.repository.get_run(analysis["run_id"]).status == "failed"


def test_input_drift_after_commit_rolls_back_existing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, target = _files(tmp_path)
    service = _service(tmp_path, lambda *_: _plan())
    analysis = service.analyze(
        str(source), str(target), "Convert", source_header_row=0, target_header_row=0
    )
    execution = service.execute(_confirm(analysis))
    output = tmp_path / "existing.csv"
    old_bytes = b"previous trusted output\r\n"
    output.write_bytes(old_bytes)
    original_hash = conversion_module._sha256
    source_checks = 0

    def staged_hash(path: Path) -> str:
        nonlocal source_checks
        if Path(path).resolve() == source.resolve():
            source_checks += 1
            if source_checks > 2:
                return "changed-after-commit"
        return original_hash(path)

    monkeypatch.setattr(conversion_module, "_sha256", staged_hash)
    with pytest.raises(ConversionServiceError, match="verified output was committed"):
        service.export(execution, str(output), overwrite=True)

    assert output.read_bytes() == old_bytes
    assert not list(tmp_path.glob("*.service-stage.csv"))
    assert not list(tmp_path.glob("*.service-backup"))


def test_preflight_scans_coercion_after_prior_regex_transformation(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.csv"
    target = tmp_path / "target.csv"
    source.write_text("raw_date\n2026-08-29\n", encoding="utf-8")
    target.write_text("date_out\n", encoding="utf-8")

    def builder(*_: Any) -> dict[str, Any]:
        return {
            "source_analysis": {"columns": [{"name": "raw_date"}]},
            "target_analysis": {
                "columns": [
                    {
                        "name": "date_out",
                        "inferred_type": "string",
                        "nullable": True,
                        "required": False,
                        "date_format": "%Y-%m-%d",
                        "confidence": 0.99,
                    }
                ],
                "key_candidates": [],
            },
            "mappings": [
                {
                    "source": "raw_date",
                    "target": "date_out",
                    "confidence": 0.99,
                    "reason": "date mapping",
                    "transforms": [],
                }
            ],
            "operations": [
                {
                    "operation": "RegexReplace",
                    "parameters": {
                        "columns": ["raw_date"],
                        "pattern": ".+",
                        "replacement": "BAD",
                    },
                    "confidence": 0.99,
                },
                {
                    "operation": "FormatDate",
                    "parameters": {
                        "columns": ["raw_date"],
                        "input_format": "%Y-%m-%d",
                        "output_format": "%Y-%m-%d",
                        "errors": "coerce",
                    },
                    "confidence": 0.99,
                },
                {
                    "operation": "Rename",
                    "parameters": {"mapping": {"raw_date": "date_out"}},
                    "confidence": 0.99,
                },
            ],
            "issues": [],
            "dynamic_code": None,
            "validation_rules": [],
            "confidence": 0.99,
            "requires_confirmation": True,
        }

    service = _service(tmp_path, builder)
    analysis = service.analyze(
        str(source), str(target), "Normalize date", source_header_row=0, target_header_row=0
    )

    anomaly = next(
        issue for issue in analysis["issues"] if issue["kind"] == "unparseable_date"
    )
    assert anomaly["row"] == 0
    assert anomaly["column"] == "raw_date"


def test_truncated_preflight_anomalies_cannot_be_bulk_acknowledged(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.csv"
    target = tmp_path / "target.csv"
    source.write_text("A\nbad-one\nbad-two\n", encoding="utf-8")
    target.write_text("T\n", encoding="utf-8")

    def builder(*_: Any) -> dict[str, Any]:
        plan = _plan()
        plan["operations"] = [
            {
                "operation": "FormatDate",
                "parameters": {
                    "columns": ["A"],
                    "input_format": "%Y-%m-%d",
                    "output_format": "%Y-%m-%d",
                    "errors": "coerce",
                },
                "confidence": 0.99,
            },
            {
                "operation": "Rename",
                "parameters": {"mapping": {"A": "T"}},
                "confidence": 0.99,
            },
        ]
        return plan

    service = _service(tmp_path, builder)
    service.repository.set_setting("max_preflight_issues", 1)
    analysis = service.analyze(
        str(source), str(target), "Normalize date", source_header_row=0, target_header_row=0
    )
    overflow = next(
        issue for issue in analysis["issues"]
        if issue["kind"] == "data_anomaly_limit_reached"
    )
    decisions = {
        str(issue["id"]): "acknowledge"
        for issue in analysis["issues"]
    }
    assert overflow["requires_plan_revision"] is True
    with pytest.raises(ConfirmationRequiredError, match="analyzed again"):
        service.execute(
            _confirm(analysis, decisions=decisions), issue_decisions=decisions
        )


def test_mapping_override_must_be_refreshed_before_new_cell_anomalies_can_run(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.csv"
    target = tmp_path / "target.csv"
    source.write_text("A,B\n2026-08-29,not-a-date\n", encoding="utf-8")
    target.write_text("T\n", encoding="utf-8")

    def builder(*_: Any) -> dict[str, Any]:
        plan = _plan()
        plan["operations"] = [
            {
                "operation": "FormatDate",
                "parameters": {
                    "columns": ["A"],
                    "input_format": "%Y-%m-%d",
                    "output_format": "%Y-%m-%d",
                    "errors": "coerce",
                },
                "confidence": 0.99,
            },
            {
                "operation": "Rename",
                "parameters": {"mapping": {"A": "T"}},
                "confidence": 0.99,
            },
        ]
        return plan

    service = _service(tmp_path, builder)
    analysis = service.analyze(
        str(source), str(target), "Normalize date", source_header_row=0, target_header_row=0
    )
    overrides = {"T": "B"}
    with pytest.raises(ConfirmationRequiredError, match="new data anomalies"):
        service.execute(
            _confirm(analysis, overrides=overrides),
            mapping_overrides=overrides,
        )

    refreshed = service.refresh_plan_for_mapping_overrides(analysis, overrides)
    assert refreshed["mappings"][0]["source"] == "B"
    assert any(
        issue["kind"] == "unparseable_date" and issue["column"] == "B"
        for issue in refreshed["issues"]
    )
    assert "confirmation" not in refreshed


def test_workflow_reuse_is_server_refreshed_and_rescans_current_cells(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.csv"
    target = tmp_path / "target.csv"
    source.write_text("A,B\n2026-08-29,not-a-date\n", encoding="utf-8")
    target.write_text("T\n", encoding="utf-8")
    service = _service(tmp_path, lambda *_: _plan())
    analysis = service.analyze(
        str(source), str(target), "Normalize date", source_header_row=0, target_header_row=0
    )
    workflow_plan = {
        "name": "Historical date flow",
        "mappings": [
            {
                "source": "B",
                "target": "T",
                "confidence": 1.0,
                "reason": "stored",
                "transforms": [],
            }
        ],
        "operations": [
            {
                "operation": "FormatDate",
                "parameters": {
                    "columns": ["B"],
                    "input_format": "%Y-%m-%d",
                    "output_format": "%Y-%m-%d",
                    "errors": "coerce",
                },
                "confidence": 1.0,
            },
            {
                "operation": "Rename",
                "parameters": {"mapping": {"B": "T"}},
                "confidence": 1.0,
            },
        ],
        "validation_rules": [],
        "dynamic_code": None,
    }
    stored = service.repository.create_workflow(
        name=workflow_plan["name"],
        source_schema=analysis["source_schema"],
        target_schema=analysis["target_schema"],
        mappings=workflow_plan["mappings"],
        operations=workflow_plan["operations"],
        validation_rules=[],
    )
    workflow_plan["workflow_id"] = stored.workflow_id
    workflow_plan["version"] = stored.version

    refreshed = service.refresh_plan_for_workflow(analysis, workflow_plan)

    assert refreshed["workflow_reuse"] == {
        "workflow_id": stored.workflow_id,
        "version": 1,
        "name": "Historical date flow",
    }
    assert refreshed["mappings"][0]["confidence"] == 0.0
    assert any(issue["kind"] == "workflow_reuse_review" for issue in refreshed["issues"])
    assert any(
        issue["kind"] == "unparseable_date" and issue["column"] == "B"
        for issue in refreshed["issues"]
    )
    assert "confirmation" not in refreshed


def test_duplicate_agent_issue_ids_are_made_unique_for_decision_binding(
    tmp_path: Path,
) -> None:
    source, target = _files(tmp_path)
    duplicated = {
        "id": "same-id",
        "kind": "review",
        "message": "review independently",
        "confidence": 0.6,
        "blocking": True,
        "related_fields": ["A"],
    }
    service = _service(
        tmp_path, lambda *_: _plan(issues=[duplicated, deepcopy(duplicated)])
    )
    analysis = service.analyze(
        str(source), str(target), "Convert", source_header_row=0, target_header_row=0
    )

    ids = [issue["id"] for issue in analysis["issues"]]
    assert ids == ["same-id", "same-id:2"]
    assert analysis["issues"][1]["source_issue_id"] == "same-id"


@pytest.mark.parametrize("invalid_row", [True, 0.0])
def test_non_integer_issue_rows_cannot_target_a_cell(
    tmp_path: Path, invalid_row: Any
) -> None:
    source, target = _files(tmp_path)
    issue = {
        "id": "invalid-row",
        "kind": "cell-review",
        "message": "invalid row locator",
        "confidence": 0.5,
        "blocking": True,
        "row": invalid_row,
        "column": "A",
    }
    service = _service(tmp_path, lambda *_: _plan(issues=[issue]))
    analysis = service.analyze(
        str(source), str(target), "Convert", source_header_row=0, target_header_row=0
    )
    decisions = {"invalid-row": "fill_null"}

    with pytest.raises(ConversionServiceError, match="valid row and column"):
        service.execute(
            _confirm(analysis, decisions=decisions), issue_decisions=decisions
        )


def test_sandbox_reorder_preserves_lineage_for_exact_cell_restore(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    target = tmp_path / "target.csv"
    source.write_text("A\nfirst\nsecond\n", encoding="utf-8")
    target.write_text("T\n", encoding="utf-8")
    issue = {
        "id": "keep-first",
        "kind": "cell-review",
        "message": "keep exact source cell",
        "confidence": 0.5,
        "blocking": True,
        "row": 0,
        "column": "A",
    }

    def builder(*_: Any) -> dict[str, Any]:
        plan = _plan(issues=[issue])
        plan["operations"] = [
            {
                "operation": "RegexReplace",
                "parameters": {
                    "columns": ["A"],
                    "pattern": ".+",
                    "replacement": "mutated",
                },
                "confidence": 0.99,
            },
            {
                "operation": "Rename",
                "parameters": {"mapping": {"A": "T"}},
                "confidence": 0.99,
            },
        ]
        plan["dynamic_code"] = "result_df = df.iloc[::-1].copy()"
        return plan

    service = _service(tmp_path, builder)
    analysis = service.analyze(
        str(source), str(target), "Reorder", source_header_row=0, target_header_row=0
    )
    decisions = {"keep-first": "keep_original"}
    execution = service.execute(
        _confirm(analysis, decisions=decisions), issue_decisions=decisions
    )

    assert execution["success"] is True, execution["validation"]
    assert execution["preview"]["records"] == [
        {"T": "mutated"},
        {"T": "first"},
    ]


def test_sandbox_reset_index_fails_closed_when_exact_cell_restore_is_required(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.csv"
    target = tmp_path / "target.csv"
    source.write_text("A\nfirst\nsecond\n", encoding="utf-8")
    target.write_text("T\n", encoding="utf-8")
    issue = {
        "id": "keep-first",
        "kind": "cell-review",
        "message": "keep exact source cell",
        "confidence": 0.5,
        "blocking": True,
        "row": 0,
        "column": "A",
    }

    def builder(*_: Any) -> dict[str, Any]:
        plan = _plan(issues=[issue])
        plan["operations"] = [
            {
                "operation": "Rename",
                "parameters": {"mapping": {"A": "T"}},
                "confidence": 0.99,
            }
        ]
        plan["dynamic_code"] = "result_df = df.reset_index(drop=True)"
        return plan

    service = _service(tmp_path, builder)
    analysis = service.analyze(
        str(source), str(target), "Reset", source_header_row=0, target_header_row=0
    )
    decisions = {"keep-first": "keep_original"}
    with pytest.raises(ConversionServiceError, match="stable row identity"):
        service.execute(
            _confirm(analysis, decisions=decisions), issue_decisions=decisions
        )
