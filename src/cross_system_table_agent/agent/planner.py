"""Prompt-driven schema mapping and transformation planning agent."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from typing import Any

from cross_system_table_agent.core import normalize_date_format
from cross_system_table_agent.sandbox import ASTGuard, SandboxSecurityError

from .client import OpenAICompatibleClient
from .models import AgentPlanningError
from .prompts import (
    PROMPT_VERSION,
    SUPPORTED_OPERATIONS,
    mapping_messages,
    plan_messages,
    schema_messages,
)


PLANNER_VERSION = "1.0"

_VALIDATION_RULES = {
    "required",
    "nullable",
    "enum",
    "allowedvalues",
    "dateformat",
    "unique",
    "type",
    "dtype",
    "columnorder",
    "duplicateid",
    "allowrowloss",
    "maxdataloss",
    "allowextracolumns",
}
_COLUMN_VALIDATION_RULES = {
    "required",
    "nullable",
    "enum",
    "allowedvalues",
    "dateformat",
    "unique",
    "type",
    "dtype",
    "columnorder",
    "duplicateid",
}


def _confidence(value: Any, *, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return max(0.0, min(1.0, result))


def _validate_confidence(value: Any, location: str) -> None:
    if isinstance(value, bool):
        raise ValueError(f"{location} confidence must be a number from 0 to 1")
    try:
        confidence = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{location} confidence must be a number from 0 to 1") from exc
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError(f"{location} confidence must be a number from 0 to 1")


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if item is not None and str(item).strip()]
    return [str(value)]


def _normalise_issue(value: Any, *, default_kind: str = "agent_issue") -> dict[str, Any]:
    item = value if isinstance(value, Mapping) else {"message": str(value)}
    message = str(item.get("message") or item.get("reason") or "Unspecified agent issue").strip()
    result = {
        "kind": str(item.get("kind") or default_kind),
        "message": message,
        "confidence": _confidence(item.get("confidence"), default=0.5),
        "blocking": bool(item.get("blocking", False)),
        "related_fields": _string_list(item.get("related_fields") or item.get("fields")),
    }
    for key in ("id", "issue_id", "row", "row_index", "column", "field", "scope"):
        if key in item and item.get(key) is not None:
            result[key] = copy.deepcopy(item.get(key))
    suggestion = item.get(
        "suggested_action", item.get("suggestion", item.get("recommended_action"))
    )
    if suggestion is not None and suggestion != "":
        result["suggested_action"] = str(suggestion)
    if isinstance(item.get("options"), list):
        result["options"] = copy.deepcopy(item["options"])
    return result


def _validate_schema_response(value: dict[str, Any]) -> None:
    columns = value.get("columns")
    if not isinstance(columns, list):
        raise ValueError("schema response requires a columns array")
    if not isinstance(value.get("summary"), str):
        raise ValueError("schema summary must be a string")
    seen: set[str] = set()
    for index, column in enumerate(columns):
        location = f"columns[{index}]"
        if not isinstance(column, Mapping):
            raise ValueError(f"{location} must be an object")
        name = column.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{location} requires a non-empty name")
        if name in seen:
            raise ValueError(f"schema response contains duplicate column {name!r}")
        seen.add(name)
        if not isinstance(column.get("semantic_role"), str):
            raise ValueError(f"{location} semantic_role must be a string")
        inferred_type = column.get("inferred_type", column.get("type"))
        if not isinstance(inferred_type, str) or not inferred_type.strip():
            raise ValueError(f"{location} requires inferred_type")
        for field in ("nullable", "required"):
            if not isinstance(column.get(field), bool):
                raise ValueError(f"{location} {field} must be boolean")
        _validate_confidence(column.get("confidence"), location)
        for field in ("examples", "allowed_values"):
            if field in column and not isinstance(column[field], list):
                raise ValueError(f"{location} {field} must be an array")
        if column.get("date_format") is not None and not isinstance(
            column.get("date_format"), str
        ):
            raise ValueError(f"{location} date_format must be a string or null")
        if "unique" in column and not isinstance(column["unique"], bool):
            raise ValueError(f"{location} unique must be boolean")
    if "key_candidates" in value and not isinstance(value["key_candidates"], list):
        raise ValueError("schema key_candidates must be an array")
    if "header_assessment" in value and not isinstance(value["header_assessment"], Mapping):
        raise ValueError("schema header_assessment must be an object")
    if "warnings" in value and not isinstance(value["warnings"], list):
        raise ValueError("schema warnings must be an array")
    _validate_confidence(value.get("confidence"), "schema response")


def _normalise_schema(value: dict[str, Any], role: str) -> dict[str, Any]:
    columns: list[dict[str, Any]] = []
    for raw in value.get("columns", []):
        if not isinstance(raw, Mapping) or not raw.get("name"):
            continue
        columns.append(
            {
                "name": str(raw["name"]),
                "semantic_role": str(raw.get("semantic_role") or "unknown"),
                "inferred_type": str(raw.get("inferred_type") or raw.get("type") or "unknown"),
                "nullable": bool(raw.get("nullable", True)),
                "required": bool(raw.get("required", False)),
                "examples": list(raw.get("examples", []))[:20]
                if isinstance(raw.get("examples", []), list)
                else [],
                "allowed_values": list(raw.get("allowed_values", raw.get("enum", [])))[:1000]
                if isinstance(raw.get("allowed_values", raw.get("enum", [])), list)
                else [],
                "date_format": str(raw.get("date_format") or "") or None,
                "unique": bool(raw.get("unique", False)),
                "confidence": _confidence(raw.get("confidence"), default=0.5),
                "notes": str(raw.get("notes") or ""),
            }
        )
    return {
        "role": role,
        "summary": str(value.get("summary") or ""),
        "columns": columns,
        "key_candidates": _string_list(value.get("key_candidates")),
        "header_assessment": value.get("header_assessment", {}),
        "warnings": _string_list(value.get("warnings")),
        "confidence": _confidence(value.get("confidence"), default=0.5),
    }


def _physical_columns(schema: Mapping[str, Any]) -> list[dict[str, Any]]:
    columns = schema.get("columns", [])
    return [dict(item) for item in columns if isinstance(item, Mapping) and item.get("name")]


def _reconcile_schema_analysis(
    analysis: dict[str, Any],
    physical_schema: Mapping[str, Any],
    *,
    role: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Anchor LLM semantics to the profiler's exact physical column set."""

    physical = _physical_columns(physical_schema)
    physical_names = [str(item["name"]) for item in physical]
    physical_set = set(physical_names)
    analysed = [
        dict(item)
        for item in analysis.get("columns", [])
        if isinstance(item, Mapping) and item.get("name")
    ]
    by_name = {str(item["name"]): item for item in analysed if str(item["name"]) in physical_set}
    analysed_names = {str(item["name"]) for item in analysed}
    unknown = sorted(analysed_names - physical_set)
    missing = [name for name in physical_names if name not in analysed_names]
    issues: list[dict[str, Any]] = []
    if unknown:
        issues.append(
            {
                "kind": f"{role}_schema_hallucinated_fields",
                "message": f"{role.title()} schema analysis invented field(s) absent from the physical file: {unknown}",
                "confidence": 1.0,
                "blocking": True,
                "related_fields": unknown,
            }
        )
    if missing:
        issues.append(
            {
                "kind": f"{role}_schema_omitted_fields",
                "message": f"{role.title()} schema analysis omitted physical field(s): {missing}",
                "confidence": 1.0,
                "blocking": True,
                "related_fields": missing,
            }
        )
    reconciled_columns: list[dict[str, Any]] = []
    for physical_item in physical:
        name = str(physical_item["name"])
        if name in by_name:
            reconciled_columns.append(by_name[name])
            continue
        reconciled_columns.append(
            {
                "name": name,
                "semantic_role": "unknown",
                "inferred_type": str(
                    physical_item.get("inferred_type") or physical_item.get("type") or "unknown"
                ),
                "nullable": bool(physical_item.get("nullable", True)),
                "required": bool(physical_item.get("required", False)),
                "examples": list(physical_item.get("sample_values", []))[:20],
                "allowed_values": [],
                "date_format": None,
                "unique": False,
                "confidence": 0.0,
                "notes": "Restored from the physical profiler after the LLM omitted this field",
            }
        )
    result = copy.deepcopy(analysis)
    result["columns"] = reconciled_columns
    warnings = list(result.get("warnings", []))
    if unknown or missing:
        warnings.append("LLM schema field coverage differed from the physical profiler")
    result["warnings"] = warnings
    return result, issues


def _validate_mapping_response(value: dict[str, Any]) -> None:
    if not isinstance(value.get("mappings"), list):
        raise ValueError("mapping response requires a mappings array")
    if not isinstance(value.get("issues"), list):
        raise ValueError("mapping response requires an issues array")
    for index, mapping in enumerate(value["mappings"]):
        if not isinstance(mapping, Mapping):
            raise ValueError(f"mappings[{index}] must be an object")
        location = f"mappings[{index}]"
        if "source" not in mapping:
            raise ValueError(f"{location} requires source (string, array, or null)")
        source = mapping.get("source")
        if not (
            source is None
            or isinstance(source, str) and bool(source.strip())
            or isinstance(source, list)
            and bool(source)
            and all(isinstance(item, str) and item.strip() for item in source)
        ):
            raise ValueError(f"{location} source must be a string, non-empty string array, or null")
        target = mapping.get("target")
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"{location} requires target")
        _validate_confidence(mapping.get("confidence"), location)
        if not isinstance(mapping.get("reason"), str) or not mapping["reason"].strip():
            raise ValueError(f"{location} requires a non-empty reason")
        if not isinstance(mapping.get("transforms"), list):
            raise ValueError(f"{location} transforms must be an array")
    for index, issue in enumerate(value["issues"]):
        location = f"issues[{index}]"
        if not isinstance(issue, Mapping):
            raise ValueError(f"{location} must be an object")
        for field in ("kind", "message"):
            if not isinstance(issue.get(field), str) or not issue[field].strip():
                raise ValueError(f"{location} requires non-empty {field}")
        _validate_confidence(issue.get("confidence"), location)
        if not isinstance(issue.get("blocking"), bool):
            raise ValueError(f"{location} blocking must be boolean")
        if not isinstance(issue.get("related_fields"), list):
            raise ValueError(f"{location} related_fields must be an array")


def _normalise_mappings(
    value: dict[str, Any],
    confidence_threshold: float,
    source_columns: set[str],
    target_columns: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    mappings: list[dict[str, Any]] = []
    issues = [_normalise_issue(issue) for issue in value.get("issues", [])]
    seen_targets: set[str] = set()
    target_column_set = set(target_columns)
    for raw in value.get("mappings", []):
        if not isinstance(raw, Mapping):
            continue
        target = str(raw.get("target") or raw.get("target_field") or "").strip()
        if not target:
            continue
        source_value = raw.get("source", raw.get("source_fields"))
        if isinstance(source_value, str):
            source: str | list[str] | None = source_value.strip() or None
        elif isinstance(source_value, (list, tuple)):
            source_list = _string_list(source_value)
            source = source_list or None
        else:
            source = None
        confidence = _confidence(raw.get("confidence"), default=0.0)
        transforms = raw.get("transforms", raw.get("transformation", []))
        if transforms is None:
            transforms = []
        elif not isinstance(transforms, list):
            transforms = [transforms]
        mapping = {
            "source": source,
            "target": target,
            "confidence": confidence,
            "reason": str(raw.get("reason") or "No reason supplied"),
            "transforms": copy.deepcopy(transforms),
        }
        mappings.append(mapping)
        related = _string_list(source) + [target]
        unknown_sources = [name for name in _string_list(source) if name not in source_columns]
        if unknown_sources:
            issues.append(
                {
                    "kind": "unknown_source_field",
                    "message": f"Mapping references source field(s) absent from the analysed schema: {unknown_sources}",
                    "confidence": 1.0,
                    "blocking": True,
                    "related_fields": unknown_sources + [target],
                }
            )
        if target_column_set and target not in target_column_set:
            issues.append(
                {
                    "kind": "unknown_target_field",
                    "message": f"Mapping references target field {target!r} absent from the analysed schema",
                    "confidence": 1.0,
                    "blocking": True,
                    "related_fields": [target],
                }
            )
        if target in seen_targets:
            issues.append(
                {
                    "kind": "duplicate_target_mapping",
                    "message": f"Target field {target!r} appears more than once in the mapping",
                    "confidence": 1.0,
                    "blocking": True,
                    "related_fields": related,
                }
            )
        seen_targets.add(target)
        if source is None:
            issues.append(
                {
                    "kind": "unresolved_mapping",
                    "message": f"No source field was identified for target {target!r}",
                    "confidence": confidence,
                    "blocking": True,
                    "related_fields": [target],
                }
            )
        elif confidence < confidence_threshold:
            issues.append(
                {
                    "kind": "low_mapping_confidence",
                    "message": (
                        f"Mapping to {target!r} has confidence {confidence:.2f}, below the "
                        f"{confidence_threshold:.2f} review threshold"
                    ),
                    "confidence": confidence,
                    "blocking": True,
                    "related_fields": related,
                }
            )
    for target in target_columns:
        if target in seen_targets:
            continue
        mappings.append(
            {
                "source": None,
                "target": target,
                "confidence": 0.0,
                "reason": "The Agent omitted this target field; user resolution is required",
                "transforms": [],
            }
        )
        issues.append(
            {
                "kind": "missing_target_mapping",
                "message": f"Agent did not provide a mapping decision for target {target!r}",
                "confidence": 1.0,
                "blocking": True,
                "related_fields": [target],
            }
        )
    return mappings, issues


def _validate_plan_response(value: dict[str, Any], guard: ASTGuard) -> None:
    if not isinstance(value.get("operations", []), list):
        raise ValueError("plan response operations must be an array")
    raw_rules = value.get("validation_rules", [])
    if not isinstance(raw_rules, list):
        raise ValueError("plan response validation_rules must be an array")
    for index, raw_rule in enumerate(raw_rules):
        if not isinstance(raw_rule, Mapping):
            raise ValueError(f"validation rule at index {index} must be an object")
        raw_name = str(raw_rule.get("rule") or raw_rule.get("type") or "").strip()
        name = "".join(character for character in raw_name.casefold() if character.isalnum())
        if name not in _VALIDATION_RULES:
            raise ValueError(f"unsupported validation rule {raw_name!r}")
        nested = raw_rule.get("parameters", raw_rule.get("params", {}))
        if not isinstance(nested, Mapping):
            raise ValueError(f"validation rule {raw_name!r} parameters must be an object")
        parameters = {
            **{
                str(key): item
                for key, item in raw_rule.items()
                if key not in {"rule", "type", "parameters", "params", "severity", "reason"}
            },
            **dict(nested),
        }
        raw_columns = parameters.get("columns", parameters.get("column"))
        columns = _string_list(raw_columns)
        if name in _COLUMN_VALIDATION_RULES:
            if not columns:
                raise ValueError(
                    f"validation rule {raw_name!r} requires column or columns"
                )
            if len(columns) != len(set(columns)):
                raise ValueError(
                    f"validation rule {raw_name!r} contains duplicate columns"
                )
        if name in {"enum", "allowedvalues"}:
            allowed = parameters.get(
                "values", parameters.get("allowed_values", parameters.get("enum"))
            )
            if not isinstance(allowed, list) or not allowed:
                raise ValueError(
                    f"validation rule {raw_name!r} requires a non-empty values array"
                )
        elif name == "dateformat":
            date_format = parameters.get("format", parameters.get("date_format"))
            if not isinstance(date_format, str) or not date_format.strip():
                raise ValueError(f"validation rule {raw_name!r} requires format")
            try:
                normalize_date_format(date_format)
            except ValueError as exc:
                raise ValueError(
                    f"validation rule {raw_name!r} has an invalid date format: {exc}"
                ) from exc
        elif name in {"type", "dtype"}:
            dtype = parameters.get("dtype", parameters.get("type"))
            if not isinstance(dtype, str) or not dtype.strip():
                raise ValueError(f"validation rule {raw_name!r} requires dtype")
        elif name in {"allowrowloss", "maxdataloss"}:
            try:
                ratio = float(parameters["max_ratio"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"validation rule {raw_name!r} requires numeric max_ratio"
                ) from exc
            if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
                raise ValueError(
                    f"validation rule {raw_name!r} max_ratio must be between 0 and 1"
                )
        elif name == "allowextracolumns":
            if not isinstance(parameters.get("allowed"), bool):
                raise ValueError(
                    f"validation rule {raw_name!r} requires boolean allowed"
                )
    code = value.get("dynamic_code")
    if code not in {None, ""}:
        if not isinstance(code, str):
            raise ValueError("dynamic_code must be a string or null")
        try:
            guard.validate(code)
        except SandboxSecurityError as exc:
            raise ValueError(f"dynamic_code is unsafe: {exc}") from exc


def _normalise_operations(
    raw_operations: Any, confidence_threshold: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not isinstance(raw_operations, list):
        return [], []
    supported = {name.casefold(): name for name in SUPPORTED_OPERATIONS}
    result: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_operations):
        if not isinstance(raw, Mapping):
            issues.append(
                {
                    "kind": "invalid_operation",
                    "message": f"Operation at index {index} is not an object",
                    "confidence": 1.0,
                    "blocking": True,
                    "related_fields": [],
                }
            )
            continue
        requested = str(raw.get("operation") or raw.get("type") or "").strip()
        operation = supported.get(requested.casefold())
        if operation is None:
            issues.append(
                {
                    "kind": "unsupported_operation",
                    "message": f"Agent proposed unsupported structured operation {requested!r}",
                    "confidence": 1.0,
                    "blocking": True,
                    "related_fields": [],
                }
            )
            continue
        parameters = raw.get("parameters", raw.get("params", {}))
        if not isinstance(parameters, Mapping):
            issues.append(
                {
                    "kind": "invalid_operation_parameters",
                    "message": f"{operation} parameters must be an object",
                    "confidence": 1.0,
                    "blocking": True,
                    "related_fields": [],
                }
            )
            continue
        confidence = _confidence(raw.get("confidence"), default=0.0)
        item = {
            "operation": operation,
            "parameters": copy.deepcopy(dict(parameters)),
            "confidence": confidence,
            "reason": str(raw.get("reason") or "No reason supplied"),
        }
        result.append(item)
        if confidence < confidence_threshold:
            issues.append(
                {
                    "kind": "low_operation_confidence",
                    "message": (
                        f"{operation} has confidence {confidence:.2f}, below the "
                        f"{confidence_threshold:.2f} review threshold"
                    ),
                    "confidence": confidence,
                    "blocking": True,
                    "related_fields": _string_list(parameters.get("column"))
                    + _string_list(parameters.get("columns")),
                }
            )
    return result, issues


def _normalise_validation_rules(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError("validation_rules must be an array")
    result: list[dict[str, Any]] = []
    for index, raw in enumerate(value):
        if not isinstance(raw, Mapping):
            raise ValueError(f"validation rule at index {index} must be an object")
        rule = str(raw.get("rule") or raw.get("type") or "").strip()
        if not rule:
            raise ValueError(f"validation rule at index {index} requires a rule name")
        parameters = raw.get("parameters", raw.get("params", {}))
        if not isinstance(parameters, Mapping):
            raise ValueError(f"validation rule {rule!r} parameters must be an object")
        direct_parameters = {
            str(key): item
            for key, item in raw.items()
            if key not in {"rule", "type", "parameters", "params", "severity", "reason"}
        }
        result.append(
            {
                "rule": rule,
                "parameters": copy.deepcopy({**direct_parameters, **dict(parameters)}),
                "severity": str(raw.get("severity") or "error"),
                "reason": str(raw.get("reason") or ""),
            }
        )
    return result


class AgentPlanner:
    """Run Source -> Target -> Mapping -> Plan reasoning using a real LLM client.

    The return value is intentionally a plain dictionary so the ConversionService,
    SQLite history layer and GUI worker can consume it without depending on agent
    internals.
    """

    def __init__(
        self,
        client: OpenAICompatibleClient,
        *,
        confidence_threshold: float = 0.75,
        ast_guard: ASTGuard | None = None,
        parse_retries: int = 2,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        self.client = client
        self.confidence_threshold = confidence_threshold
        self.ast_guard = ast_guard or ASTGuard()
        self.parse_retries = parse_retries

    def analyse_source(self, source_schema: dict[str, Any], instruction: str) -> dict[str, Any]:
        value = self.client.chat_json(
            schema_messages(source_schema, instruction, "source"),
            validation=_validate_schema_response,
            parse_retries=self.parse_retries,
        )
        return _normalise_schema(value, "source")

    # US spelling alias for callers outside the original UI.
    analyze_source = analyse_source

    def analyse_target(self, target_schema: dict[str, Any], instruction: str) -> dict[str, Any]:
        value = self.client.chat_json(
            schema_messages(target_schema, instruction, "target"),
            validation=_validate_schema_response,
            parse_retries=self.parse_retries,
        )
        return _normalise_schema(value, "target")

    analyze_target = analyse_target

    def map_fields(
        self,
        source_analysis: dict[str, Any],
        target_analysis: dict[str, Any],
        instruction: str,
        memory: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        value = self.client.chat_json(
            mapping_messages(source_analysis, target_analysis, instruction, memory),
            validation=_validate_mapping_response,
            parse_retries=self.parse_retries,
        )
        source_columns = {
            str(item["name"])
            for item in source_analysis.get("columns", [])
            if isinstance(item, Mapping) and item.get("name")
        }
        target_columns = [
            str(item["name"])
            for item in target_analysis.get("columns", [])
            if isinstance(item, Mapping) and item.get("name")
        ]
        mappings, issues = _normalise_mappings(
            value, self.confidence_threshold, source_columns, target_columns
        )
        return {"mappings": mappings, "issues": issues}

    def make_transformation_plan(
        self,
        source_analysis: dict[str, Any],
        target_analysis: dict[str, Any],
        mappings: list[dict[str, Any]],
        mapping_issues: list[dict[str, Any]],
        instruction: str,
    ) -> dict[str, Any]:
        value = self.client.chat_json(
            plan_messages(
                source_analysis,
                target_analysis,
                mappings,
                mapping_issues,
                instruction,
            ),
            validation=lambda result: _validate_plan_response(result, self.ast_guard),
            parse_retries=self.parse_retries,
        )
        operations, operation_issues = _normalise_operations(
            value.get("operations", []), self.confidence_threshold
        )
        issues = [_normalise_issue(issue) for issue in value.get("issues", [])]
        issues.extend(operation_issues)
        dynamic_code = value.get("dynamic_code") or None
        if dynamic_code:
            issues.append(
                {
                    "kind": "dynamic_code_review",
                    "message": "Plan contains AST-approved dynamic Pandas code and requires explicit review",
                    "confidence": _confidence(value.get("confidence"), default=0.5),
                    "blocking": True,
                    "related_fields": [],
                }
            )
        return {
            "operations": operations,
            "issues": issues,
            "dynamic_code": dynamic_code,
            "validation_rules": _normalise_validation_rules(value.get("validation_rules", [])),
            "confidence": _confidence(value.get("confidence"), default=0.0),
        }

    def plan(
        self,
        source_schema: dict[str, Any],
        target_schema: dict[str, Any],
        instruction: str,
        memory: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Return a complete candidate plan, always gated on user confirmation."""

        if not isinstance(source_schema, dict) or not isinstance(target_schema, dict):
            raise TypeError("source_schema and target_schema must be dictionaries")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must not be empty")
        if memory is not None and not isinstance(memory, list):
            raise TypeError("memory must be a list or None")
        try:
            source_analysis = self.analyse_source(source_schema, instruction)
            target_analysis = self.analyse_target(target_schema, instruction)
            source_analysis, source_schema_issues = _reconcile_schema_analysis(
                source_analysis, source_schema, role="source"
            )
            target_analysis, target_schema_issues = _reconcile_schema_analysis(
                target_analysis, target_schema, role="target"
            )
            mapping_result = self.map_fields(
                source_analysis, target_analysis, instruction, memory
            )
            plan_result = self.make_transformation_plan(
                source_analysis,
                target_analysis,
                mapping_result["mappings"],
                mapping_result["issues"],
                instruction,
            )
        except (TypeError, ValueError) as exc:
            # LLM/network exceptions already carry safe messages; this wraps only
            # malformed stage contracts with workflow context.
            raise AgentPlanningError(f"Agent planning failed: {exc}") from exc

        issues = (
            source_schema_issues
            + target_schema_issues
            + mapping_result["issues"]
            + plan_result["issues"]
        )
        # A plan is always a candidate. The explicit confirmation records the exact
        # mapping and operations the user saw; low confidence and dynamic code add
        # blocking review issues but do not silently disappear.
        return {
            "source_analysis": source_analysis,
            "target_analysis": target_analysis,
            "mappings": mapping_result["mappings"],
            "operations": plan_result["operations"],
            "issues": issues,
            "dynamic_code": plan_result["dynamic_code"],
            "validation_rules": plan_result["validation_rules"],
            "confidence": plan_result["confidence"],
            "requires_confirmation": True,
            "status": "awaiting_confirmation",
            "planner_version": PLANNER_VERSION,
            "prompt_version": PROMPT_VERSION,
        }


def confirm_plan(
    plan: dict[str, Any],
    *,
    approved: bool,
    reviewer_note: str = "",
    mapping_overrides: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Create an auditable reviewed copy; never mutate the agent's candidate plan."""

    reviewed = copy.deepcopy(plan)
    if mapping_overrides is not None:
        if not isinstance(mapping_overrides, list):
            raise TypeError("mapping_overrides must be a list")
        reviewed["mappings"] = copy.deepcopy(mapping_overrides)
    reviewed["confirmation"] = {
        "approved": bool(approved),
        "reviewer_note": str(reviewer_note),
        "mapping_overrides_applied": mapping_overrides is not None,
    }
    reviewed["requires_confirmation"] = not approved
    reviewed["status"] = "approved" if approved else "rejected"
    return reviewed
