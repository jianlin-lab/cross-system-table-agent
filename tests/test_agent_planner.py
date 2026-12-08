from __future__ import annotations

from copy import deepcopy

import pandas as pd
import pytest

from cross_system_table_agent.agent import AgentPlanner, AgentPlanningError, confirm_plan
from cross_system_table_agent.agent.prompts import SUPPORTED_OPERATIONS
from cross_system_table_agent.core.operations import OperationsEngine


class FakeStructuredClient:
    def __init__(self, responses: list[dict]) -> None:
        self.responses = deepcopy(responses)
        self.calls: list[list[dict[str, str]]] = []

    def chat_json(self, messages, *, validation=None, parse_retries=2, max_tokens=None):
        self.calls.append(messages)
        value = self.responses.pop(0)
        if validation:
            validation(value)
        return deepcopy(value)


def _schema_response(name: str, *, required: bool = False) -> dict:
    return {
        "summary": f"one {name} column",
        "columns": [
            {
                "name": name,
                "semantic_role": "customer identifier",
                "inferred_type": "string",
                "nullable": not required,
                "required": required,
                "examples": [" C001 "],
                "confidence": 0.98,
            }
        ],
        "key_candidates": [name],
        "header_assessment": {"valid": True},
        "warnings": [],
        "confidence": 0.98,
    }


def test_supported_operations_exactly_match_core_engine() -> None:
    assert list(SUPPORTED_OPERATIONS) == OperationsEngine().supported_operations


def test_planner_runs_four_stages_and_returns_engine_executable_plan() -> None:
    client = FakeStructuredClient(
        [
            _schema_response("客户编号"),
            _schema_response("customer_id", required=True),
            {
                "mappings": [
                    {
                        "source": "客户编号",
                        "target": "customer_id",
                        "confidence": 0.97,
                        "reason": "both are unique customer identifiers",
                        "transforms": ["trim"],
                    }
                ],
                "issues": [],
            },
            {
                "operations": [
                    {
                        "operation": "Trim",
                        "parameters": {"columns": ["客户编号"]},
                        "confidence": 0.98,
                        "reason": "remove surrounding whitespace",
                    },
                    {
                        "operation": "Rename",
                        "parameters": {"mapping": {"客户编号": "customer_id"}},
                        "confidence": 0.99,
                        "reason": "confirmed semantic mapping",
                    },
                    {
                        "operation": "ReorderColumns",
                        "parameters": {"columns": ["customer_id"], "append_unlisted": False, "drop_unlisted": True},
                        "confidence": 0.99,
                        "reason": "target order",
                    },
                ],
                "issues": [],
                "dynamic_code": None,
                "validation_rules": [
                    {
                        "rule": "Required",
                        "parameters": {"column": "customer_id"},
                        "severity": "error",
                        "reason": "target required",
                    }
                ],
                "confidence": 0.97,
            },
        ]
    )
    planner = AgentPlanner(client)  # type: ignore[arg-type]
    plan = planner.plan(
        {"columns": [{"name": "客户编号", "examples": [" C001 "]}]},
        {"columns": [{"name": "customer_id", "required": True}]},
        "导出目标模板，去掉客户编号首尾空格",
    )
    assert len(client.calls) == 4
    assert plan["requires_confirmation"] is True
    assert plan["status"] == "awaiting_confirmation"
    assert plan["mappings"][0]["confidence"] == 0.97
    assert plan["dynamic_code"] is None

    frame = pd.DataFrame({"客户编号": [" C001 ", "C002"]})
    transformed = OperationsEngine().execute(frame, plan["operations"]).dataframe
    assert transformed.columns.tolist() == ["customer_id"]
    assert transformed["customer_id"].tolist() == ["C001", "C002"]
    assert frame.columns.tolist() == ["客户编号"]


def test_low_confidence_and_unresolved_mapping_become_blocking_hitl_issues() -> None:
    client = FakeStructuredClient(
        [
            _schema_response("unknown"),
            _schema_response("customer_id", required=True),
            {
                "mappings": [
                    {
                        "source": None,
                        "target": "customer_id",
                        "confidence": 0.31,
                        "reason": "no semantic evidence",
                        "transforms": [],
                    }
                ],
                "issues": [],
            },
            {
                "operations": [],
                "issues": [],
                "dynamic_code": None,
                "validation_rules": [],
                "confidence": 0.31,
            },
        ]
    )
    plan = AgentPlanner(client, confidence_threshold=0.75).plan(  # type: ignore[arg-type]
        {"columns": [{"name": "unknown"}]},
        {"columns": [{"name": "customer_id"}]},
        "map when certain",
    )
    kinds = {issue["kind"] for issue in plan["issues"]}
    assert "unresolved_mapping" in kinds
    assert all(issue["blocking"] for issue in plan["issues"] if issue["kind"] == "unresolved_mapping")


def test_unsupported_operation_is_never_passed_to_engine() -> None:
    client = FakeStructuredClient(
        [
            _schema_response("a"),
            _schema_response("a"),
            {
                "mappings": [
                    {"source": "a", "target": "a", "confidence": 1, "reason": "same", "transforms": []}
                ],
                "issues": [],
            },
            {
                "operations": [
                    {
                        "operation": "RunShell",
                        "parameters": {"command": "whoami"},
                        "confidence": 1,
                        "reason": "bad",
                    }
                ],
                "issues": [],
                "dynamic_code": None,
                "validation_rules": [],
                "confidence": 1,
            },
        ]
    )
    result = AgentPlanner(client).plan(  # type: ignore[arg-type]
        {"columns": [{"name": "a"}]}, {"columns": [{"name": "a"}]}, "copy"
    )
    assert result["operations"] == []
    assert any(issue["kind"] == "unsupported_operation" for issue in result["issues"])


def test_hallucinated_source_and_omitted_target_are_blocked() -> None:
    target = _schema_response("target_a")
    target["columns"].append(
        {
            "name": "target_b",
            "semantic_role": "required code",
            "inferred_type": "string",
            "nullable": False,
            "required": True,
            "examples": [],
            "confidence": 1.0,
        }
    )
    client = FakeStructuredClient(
        [
            _schema_response("real_source"),
            target,
            {
                "mappings": [
                    {
                        "source": "hallucinated_source",
                        "target": "target_a",
                        "confidence": 0.99,
                        "reason": "incorrect",
                        "transforms": [],
                    }
                ],
                "issues": [],
            },
            {
                "operations": [],
                "issues": [],
                "dynamic_code": None,
                "validation_rules": [],
                "confidence": 0.8,
            },
        ]
    )
    result = AgentPlanner(client).plan(  # type: ignore[arg-type]
        {"columns": [{"name": "real_source"}]},
        {"columns": [{"name": "target_a"}, {"name": "target_b"}]},
        "convert",
    )
    kinds = {issue["kind"] for issue in result["issues"]}
    assert {"unknown_source_field", "missing_target_mapping"} <= kinds
    missing = next(item for item in result["mappings"] if item["target"] == "target_b")
    assert missing["source"] is None
    assert missing["confidence"] == 0.0


def test_schema_stage_hallucinations_are_reconciled_to_physical_columns() -> None:
    client = FakeStructuredClient(
        [
            _schema_response("invented_source"),
            _schema_response("target_a"),
            {
                "mappings": [
                    {
                        "source": "invented_source",
                        "target": "target_a",
                        "confidence": 0.99,
                        "reason": "hallucinated at the schema stage",
                        "transforms": [],
                    }
                ],
                "issues": [],
            },
            {
                "operations": [],
                "issues": [],
                "dynamic_code": None,
                "validation_rules": [],
                "confidence": 0.8,
            },
        ]
    )
    result = AgentPlanner(client).plan(  # type: ignore[arg-type]
        {"columns": [{"name": "real_source", "inferred_type": "string"}]},
        {
            "columns": [
                {"name": "target_a", "inferred_type": "string"},
                {"name": "target_b", "inferred_type": "string", "required": True},
            ]
        },
        "convert",
    )

    assert [item["name"] for item in result["source_analysis"]["columns"]] == ["real_source"]
    assert [item["name"] for item in result["target_analysis"]["columns"]] == [
        "target_a",
        "target_b",
    ]
    kinds = {issue["kind"] for issue in result["issues"]}
    assert {
        "source_schema_hallucinated_fields",
        "source_schema_omitted_fields",
        "target_schema_omitted_fields",
        "unknown_source_field",
        "missing_target_mapping",
    } <= kinds
    target_b = next(item for item in result["mappings"] if item["target"] == "target_b")
    assert target_b["source"] is None


def test_dynamic_code_must_pass_same_ast_guard_as_executor() -> None:
    client = FakeStructuredClient(
        [
            _schema_response("a"),
            _schema_response("a"),
            {
                "mappings": [
                    {"source": "a", "target": "a", "confidence": 1, "reason": "same", "transforms": []}
                ],
                "issues": [],
            },
            {
                "operations": [],
                "issues": [],
                "dynamic_code": "import os\nresult_df = df",
                "validation_rules": [],
                "confidence": 1,
            },
        ]
    )
    with pytest.raises(AgentPlanningError, match="unsafe"):
        AgentPlanner(client).plan(  # type: ignore[arg-type]
            {"columns": [{"name": "a"}]}, {"columns": [{"name": "a"}]}, "copy"
        )


def test_confirm_plan_is_auditable_and_does_not_mutate_candidate() -> None:
    candidate = {
        "mappings": [{"source": "a", "target": "b", "confidence": 0.5}],
        "requires_confirmation": True,
        "status": "awaiting_confirmation",
    }
    reviewed = confirm_plan(
        candidate,
        approved=True,
        reviewer_note="manually checked",
        mapping_overrides=[{"source": "c", "target": "b", "confidence": 1.0}],
    )
    assert candidate["status"] == "awaiting_confirmation"
    assert reviewed["status"] == "approved"
    assert reviewed["requires_confirmation"] is False
    assert reviewed["mappings"][0]["source"] == "c"


@pytest.mark.parametrize(
    "invalid_rule, expected",
    [
        ({"rule": "Required", "parameters": {}}, "requires column or columns"),
        ({"rule": "DuplicateID", "parameters": {}}, "requires column or columns"),
        ({"rule": "AllowRowLoss", "parameters": {}}, "requires numeric max_ratio"),
        (
            {"rule": "AllowExtraColumns", "parameters": {}},
            "requires boolean allowed",
        ),
        ({"rule": "UnknownRule", "parameters": {}}, "unsupported validation rule"),
        (
            {
                "rule": "DateFormat",
                "parameters": {"column": "a", "format": "made-up-date"},
            },
            "invalid date format",
        ),
    ],
)
def test_malformed_validation_rule_fails_agent_plan_contract(
    invalid_rule: dict, expected: str
) -> None:
    client = FakeStructuredClient(
        [
            _schema_response("a"),
            _schema_response("a"),
            {
                "mappings": [
                    {
                        "source": "a",
                        "target": "a",
                        "confidence": 1,
                        "reason": "same",
                        "transforms": [],
                    }
                ],
                "issues": [],
            },
            {
                "operations": [],
                "issues": [],
                "dynamic_code": None,
                "validation_rules": [invalid_rule],
                "confidence": 1,
            },
        ]
    )
    with pytest.raises(AgentPlanningError, match=expected):
        AgentPlanner(client).plan(  # type: ignore[arg-type]
            {"columns": [{"name": "a"}]},
            {"columns": [{"name": "a"}]},
            "copy",
        )


@pytest.mark.parametrize(
    "mutation, expected",
    [
        (lambda response: response["columns"].append("not-an-object"), "must be an object"),
        (lambda response: response["columns"][0].pop("confidence"), "confidence must"),
        (lambda response: response["columns"][0].pop("semantic_role"), "semantic_role"),
    ],
)
def test_malformed_schema_stage_contract_fails_closed(mutation, expected: str) -> None:
    malformed = _schema_response("a")
    mutation(malformed)
    client = FakeStructuredClient([malformed])

    with pytest.raises(AgentPlanningError, match=expected):
        AgentPlanner(client).plan(  # type: ignore[arg-type]
            {"columns": [{"name": "a"}]},
            {"columns": [{"name": "a"}]},
            "copy",
        )


@pytest.mark.parametrize(
    "mapping_response, expected",
    [
        ({"mappings": []}, "issues array"),
        (
            {
                "mappings": [
                    {
                        "source": "a",
                        "target": "a",
                        "confidence": 1,
                        "transforms": [],
                    }
                ],
                "issues": [],
            },
            "non-empty reason",
        ),
    ],
)
def test_malformed_mapping_stage_contract_fails_closed(
    mapping_response: dict, expected: str
) -> None:
    client = FakeStructuredClient(
        [_schema_response("a"), _schema_response("a"), mapping_response]
    )

    with pytest.raises(AgentPlanningError, match=expected):
        AgentPlanner(client).plan(  # type: ignore[arg-type]
            {"columns": [{"name": "a"}]},
            {"columns": [{"name": "a"}]},
            "copy",
        )
