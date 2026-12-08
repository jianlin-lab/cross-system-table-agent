"""Production orchestration for the end-to-end conversion workflow."""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import threading
from typing import Any, Callable, Mapping
from uuid import uuid4

import pandas as pd

from cross_system_table_agent.agent import (
    AgentPlanner,
    LLMSettings,
    OpenAICompatibleClient,
)
from cross_system_table_agent.core import (
    ColumnRule,
    DiffEngine,
    Exporter,
    OperationsEngine,
    SchemaAnalyzer,
    SpreadsheetReader,
    ValidationEngine,
    ValidationSpec,
    WorkbookData,
    normalize_date_format,
)
from cross_system_table_agent.core.schema import is_null
from cross_system_table_agent.sandbox import SandboxExecutor, SandboxSecurityError
from cross_system_table_agent.storage import SecretStore, WorkflowRepository


logger = logging.getLogger(__name__)
MIN_REVIEW_CONFIDENCE = 0.50


def _review_confidence_threshold(value: Any) -> float:
    """Return a bounded HITL threshold that cannot disable review entirely."""

    try:
        threshold = float(value)
    except (TypeError, ValueError):
        threshold = 0.75
    return min(1.0, max(MIN_REVIEW_CONFIDENCE, threshold))


class ConversionServiceError(RuntimeError):
    """Base error whose message is suitable for the desktop UI."""


class ConfirmationRequiredError(ConversionServiceError):
    """Execution was attempted without approving the exact candidate plan."""


class InvalidExecutionError(ConversionServiceError):
    """An invalid result cannot be exported as a target-system file."""


@dataclass(slots=True)
class _AnalysisSession:
    session_id: str
    run_id: str
    source: WorkbookData
    target: WorkbookData
    source_sheet: str
    target_sheet: str
    analysis: dict[str, Any]


@dataclass(slots=True)
class _ExecutionSession:
    execution_id: str
    run_id: str
    analysis_session: _AnalysisSession
    approved_plan: dict[str, Any]
    dataframe: pd.DataFrame
    execution: dict[str, Any]


def _safe_scalar(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _preview(frame: pd.DataFrame, *, max_rows: int = 200) -> dict[str, Any]:
    rows = []
    for record in frame.head(max_rows).to_dict(orient="records"):
        rows.append({str(key): _safe_scalar(value) for key, value in record.items()})
    return {
        "columns": [str(column) for column in frame.columns],
        "records": rows,
        "row_count": len(frame),
        "truncated": len(frame) > max_rows,
    }


def _record_dict(value: Any) -> dict[str, Any]:
    return asdict(value) if hasattr(value, "__dataclass_fields__") else dict(value)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


_PLAN_DIGEST_FIELDS = (
    "session_id",
    "run_id",
    "source_path",
    "target_path",
    "instruction",
    "source_sha256",
    "target_sha256",
    "selected_source_sheet",
    "selected_target_sheet",
    "source_header_row",
    "target_header_row",
    "source_schema",
    "target_schema",
    "selected_source_schema",
    "selected_target_schema",
    "source_analysis",
    "target_analysis",
    "mappings",
    "operations",
    "validation_rules",
    "dynamic_code",
    "issues",
    "mapping_override_audits",
    "workflow_reuse",
)


def compute_plan_digest(plan: Mapping[str, Any]) -> str:
    """Return a stable digest for exactly the plan content shown for review."""

    payload = {field: plan.get(field) for field in _PLAN_DIGEST_FIELDS}
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _text_sha256(value: str | None) -> str | None:
    return hashlib.sha256(value.encode("utf-8")).hexdigest() if value else None


def _unique_issues(value: Any) -> list[dict[str, Any]]:
    """Return issue objects with stable, unique IDs for UI decision binding."""

    rows = value if isinstance(value, list) else []
    result: list[dict[str, Any]] = []
    used: set[str] = set()
    for index, raw in enumerate(rows):
        if not isinstance(raw, Mapping):
            continue
        issue = deepcopy(dict(raw))
        supplied = str(issue.get("id") or issue.get("issue_id") or "").strip()
        if supplied:
            base = supplied
        else:
            payload = json.dumps(
                issue,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            )
            base = "issue:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}:{suffix}"
            suffix += 1
        used.add(candidate)
        if supplied and candidate != supplied:
            issue["source_issue_id"] = supplied
        issue["id"] = candidate
        issue.pop("issue_id", None)
        result.append(issue)
    return result


class ConversionService:
    """Coordinate read → Agent plan → confirmation → execute → validate → export.

    The public methods are synchronous.  The Qt layer deliberately invokes them
    from QThread workers so this class remains independent of the GUI toolkit.
    """

    DEFAULT_BASE_URL = "https://api.openai.com/v1"
    DEFAULT_MODEL = "gpt-4.1-mini"

    def __init__(
        self,
        *,
        repository: WorkflowRepository | None = None,
        secret_store: SecretStore | None = None,
        reader: SpreadsheetReader | None = None,
        schema_analyzer: SchemaAnalyzer | None = None,
        operations_engine: OperationsEngine | None = None,
        validation_engine: ValidationEngine | None = None,
        diff_engine: DiffEngine | None = None,
        exporter: Exporter | None = None,
        sandbox: SandboxExecutor | None = None,
        planner_factory: Callable[..., AgentPlanner] = AgentPlanner,
        client_factory: Callable[..., OpenAICompatibleClient] = OpenAICompatibleClient,
        preview_rows: int = 200,
    ) -> None:
        self.repository = repository or WorkflowRepository()
        self.secret_store = secret_store or SecretStore()
        self.reader = reader or SpreadsheetReader()
        self.schema_analyzer = schema_analyzer or SchemaAnalyzer()
        self.operations_engine = operations_engine or OperationsEngine()
        self.validation_engine = validation_engine or ValidationEngine()
        self.diff_engine = diff_engine or DiffEngine()
        self.exporter = exporter or Exporter()
        self.sandbox = sandbox or SandboxExecutor()
        self.planner_factory = planner_factory
        self.client_factory = client_factory
        self.preview_rows = max(10, int(preview_rows))
        self._analyses: dict[str, _AnalysisSession] = {}
        self._executions: dict[str, _ExecutionSession] = {}
        self._lock = threading.RLock()

    def _llm_settings(self, overrides: Mapping[str, Any] | None = None) -> LLMSettings:
        values = dict(overrides or {})
        api_key = str(values.get("api_key") or self.secret_store.get_api_key() or "").strip()
        if not api_key:
            raise ConversionServiceError(
                "LLM API Key is not configured. Open Settings, enter a key, and test the connection."
            )
        base_url = str(
            values.get("base_url")
            or self.repository.get_setting("llm_base_url", self.DEFAULT_BASE_URL)
        )
        model = str(
            values.get("model")
            or self.repository.get_setting("llm_model", self.DEFAULT_MODEL)
        )
        timeout = float(
            values.get("timeout")
            or self.repository.get_setting("llm_timeout", 60.0)
        )
        max_retries = int(values.get("max_retries", 2))
        return LLMSettings(
            api_key=api_key,
            base_url=base_url,
            model=model,
            timeout=timeout,
            max_retries=max_retries,
            temperature=0.0,
        )

    def test_connection(self, settings: dict[str, Any]) -> dict[str, Any]:
        logger.info("Testing configured LLM connection")
        try:
            resolved = self._llm_settings(settings)
            client = self.client_factory(resolved)
            try:
                result = client.test_connection()
                logger.info(
                    "LLM connection test completed: success=%s model_available=%s",
                    result.get("success"),
                    result.get("model_available"),
                )
                return result
            finally:
                close = getattr(client, "close", None)
                if callable(close):
                    close()
        except Exception as exc:
            logger.warning("LLM connection test failed: %s", type(exc).__name__)
            return {
                "success": False,
                "message": str(exc),
                "latency_ms": 0,
                "model": str(settings.get("model") or ""),
                "model_available": False,
                "available_models": [],
            }

    @staticmethod
    def _select_sheet(workbook: WorkbookData, requested: str | None, *, target: bool) -> str:
        if requested is not None:
            workbook.get_sheet(requested)
            return requested
        if not workbook.sheets:
            raise ConversionServiceError("Workbook contains no sheets")
        if target:
            return max(
                workbook.sheets.values(),
                key=lambda sheet: (
                    sheet.column_count,
                    sheet.header_confidence,
                    sheet.row_count,
                ),
            ).name
        return max(
            workbook.sheets.values(),
            key=lambda sheet: (
                int(sheet.row_count > 0),
                sheet.header_confidence,
                sheet.row_count * max(1, sheet.column_count),
            ),
        ).name

    def _read_with_header_override(
        self,
        path: str,
        *,
        requested_sheet: str | None,
        header_row: int | None | str,
        target: bool,
    ) -> WorkbookData:
        if header_row == "auto":
            return self.reader.read(path)
        if requested_sheet:
            return self.reader.read(path, header_row={requested_sheet: header_row})
        # A header choice belongs to one logical table, not every worksheet.
        # Auto-read once only to choose that sheet; then re-read with a mapping
        # so instruction/help sheets retain independent header detection.
        initial = self.reader.read(path)
        selected = self._select_sheet(initial, None, target=target)
        return self.reader.read(path, header_row={selected: header_row})

    def _memory_for_agent(
        self, source_schema: dict[str, Any], target_schema: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        records = self.repository.recommend_workflows(source_schema, target_schema, limit=5)
        summaries: list[dict[str, Any]] = []
        prompt_memory: list[dict[str, Any]] = []
        for recommendation in records:
            summary = _record_dict(recommendation)
            summaries.append(summary)
            workflow = self.repository.get_workflow(
                recommendation.workflow_id, version=recommendation.version
            )
            prompt_memory.append(
                {
                    **summary,
                    "instruction": workflow.instruction,
                    "mappings": workflow.mappings,
                    "operations": workflow.operations,
                    "validation_rules": workflow.validation_rules,
                    "dynamic_code": workflow.dynamic_code,
                }
            )
        return summaries, prompt_memory

    def analyze(
        self,
        source_path: str,
        target_path: str,
        instruction: str,
        *,
        source_sheet: str | None = None,
        target_sheet: str | None = None,
        source_header_row: int | None | str = "auto",
        target_header_row: int | None | str = "auto",
    ) -> dict[str, Any]:
        if not instruction or not instruction.strip():
            raise ConversionServiceError("A natural-language conversion requirement is required")
        run = self.repository.create_run(
            source_path=source_path,
            target_path=target_path,
            instruction=instruction,
            status="analyzing",
            current_stage="source_schema",
            recovery={"can_retry": True, "stage": "source_schema"},
        )
        logger.info("Analysis run %s started", run.id)
        try:
            source = self._read_with_header_override(
                source_path,
                requested_sheet=source_sheet,
                header_row=source_header_row,
                target=False,
            )
            target = self._read_with_header_override(
                target_path,
                requested_sheet=target_sheet,
                header_row=target_header_row,
                target=True,
            )
            selected_source = self._select_sheet(source, source_sheet, target=False)
            selected_target = self._select_sheet(target, target_sheet, target=True)
            source_schema_obj = self.schema_analyzer.analyze(source)
            target_schema_obj = self.schema_analyzer.analyze(target)
            source_schema = source_schema_obj.to_dict()
            target_schema = target_schema_obj.to_dict()
            selected_source_schema = source_schema_obj.get_sheet(selected_source).to_dict()
            selected_target_schema = target_schema_obj.get_sheet(selected_target).to_dict()
            selected_source_schema.update(
                {
                    "workbook_format": source.file_format,
                    "selected_sheet": selected_source,
                    "available_sheets": list(source.sheets),
                    "encoding": source.encoding,
                    "delimiter": source.delimiter,
                }
            )
            selected_target_schema.update(
                {
                    "workbook_format": target.file_format,
                    "selected_sheet": selected_target,
                    "available_sheets": list(target.sheets),
                    "encoding": target.encoding,
                    "delimiter": target.delimiter,
                }
            )
            recommendations, prompt_memory = self._memory_for_agent(
                source_schema, target_schema
            )
            self.repository.update_run(
                run.id,
                current_stage="agent_planning",
                progress=0.2,
                recovery={"can_retry": True, "stage": "agent_planning"},
                event_message="Source and target schemas analyzed",
            )
            settings = self._llm_settings()
            client = self.client_factory(settings)
            try:
                threshold = _review_confidence_threshold(
                    self.repository.get_setting("confidence_threshold", 0.75)
                )
                planner = self.planner_factory(
                    client, confidence_threshold=threshold
                )
                plan = planner.plan(
                    selected_source_schema,
                    selected_target_schema,
                    instruction.strip(),
                    prompt_memory,
                )
            finally:
                close = getattr(client, "close", None)
                if callable(close):
                    close()

            header_issues: list[dict[str, Any]] = []
            for role, requested_header, selected_sheet_data in (
                ("source", source_header_row, source.get_sheet(selected_source)),
                ("target", target_header_row, target.get_sheet(selected_target)),
            ):
                if (
                    requested_header == "auto"
                    and selected_sheet_data.row_count > 0
                    and selected_sheet_data.header_row is None
                ):
                    header_issues.append(
                        {
                            "id": f"schema-header:{role}",
                            "kind": "ambiguous_header_detection",
                            "scope": "global",
                            "message": (
                                f"Automatic {role} header detection was not reliable; "
                                "the first logical row was preserved as data"
                            ),
                            "confidence": float(selected_sheet_data.header_confidence),
                            "blocking": True,
                            "related_fields": [str(column) for column in selected_sheet_data.dataframe.columns],
                            "requires_plan_revision": True,
                            "suggested_action": (
                                "Choose an explicit 1-based header row, or choose none for a "
                                "truly headerless table, then run Analyze again"
                            ),
                        }
                    )
            data_issues = self._detect_plan_data_anomalies(
                source.get_sheet(selected_source).dataframe,
                plan,
            )
            plan["issues"] = _unique_issues(
                list(plan.get("issues", [])) + header_issues + data_issues
            )

            session_id = str(uuid4())
            analysis = {
                "session_id": session_id,
                "run_id": run.id,
                "source_path": str(source.source_path),
                "target_path": str(target.source_path),
                "instruction": instruction.strip(),
                "source_sha256": source.sha256,
                "target_sha256": target.sha256,
                "source_sheets": list(source.sheets),
                "target_sheets": list(target.sheets),
                "selected_source_sheet": selected_source,
                "selected_target_sheet": selected_target,
                "source_header_row": source.get_sheet(selected_source).header_row,
                "target_header_row": target.get_sheet(selected_target).header_row,
                "source_schema": source_schema,
                "target_schema": target_schema,
                "selected_source_schema": selected_source_schema,
                "selected_target_schema": selected_target_schema,
                "recommendations": recommendations,
                **plan,
            }
            analysis["plan_digest"] = compute_plan_digest(analysis)
            analysis["dynamic_code_sha256"] = _text_sha256(
                str(analysis.get("dynamic_code")) if analysis.get("dynamic_code") else None
            )
            session = _AnalysisSession(
                session_id=session_id,
                run_id=run.id,
                source=source,
                target=target,
                source_sheet=selected_source,
                target_sheet=selected_target,
                analysis=deepcopy(analysis),
            )
            with self._lock:
                self._analyses[session_id] = session
            self.repository.update_run(
                run.id,
                status="awaiting_confirmation",
                current_stage="human_confirmation",
                progress=0.45,
                analysis=analysis,
                recovery={"can_retry": True, "stage": "human_confirmation"},
                event_message="Agent plan is waiting for explicit user confirmation",
            )
            logger.info(
                "Analysis run %s is awaiting confirmation: mappings=%d operations=%d issues=%d",
                run.id,
                len(analysis.get("mappings", [])),
                len(analysis.get("operations", [])),
                len(analysis.get("issues", [])),
            )
            return analysis
        except Exception as exc:
            self.repository.update_run(
                run.id,
                status="failed",
                current_stage="analysis_failed",
                error={"type": type(exc).__name__, "message": str(exc)},
                recovery={"can_retry": True, "stage": "analysis"},
                event_message="Analysis failed",
            )
            logger.exception("Analysis run %s failed", run.id)
            raise

    def refresh_plan_for_mapping_overrides(
        self,
        analysis: dict[str, Any],
        mapping_overrides: Mapping[str, str],
    ) -> dict[str, Any]:
        """Create a new server-owned candidate after a user changes mappings.

        Mapping changes can redirect date/enum/type operations to different
        physical cells.  The refreshed candidate rewrites those operations,
        reruns data-level anomaly detection, and resets the confirmation gate so
        newly exposed cells must be reviewed before execution.
        """

        if not mapping_overrides:
            return deepcopy(analysis)
        session = self._session_for_analysis(analysis)
        if compute_plan_digest(analysis) != compute_plan_digest(session.analysis):
            raise ConfirmationRequiredError(
                "The plan changed outside the controlled mapping-review flow; re-run Analyze"
            )
        refreshed = deepcopy(session.analysis)
        before = session.source.get_sheet(session.source_sheet).dataframe
        audits = self._apply_mapping_overrides(
            refreshed,
            mapping_overrides,
            source_columns={str(column) for column in before.columns},
            original_plan=session.analysis,
        )
        existing_issues = [
            deepcopy(issue)
            for issue in refreshed.get("issues", [])
            if isinstance(issue, Mapping)
            and not str(issue.get("id") or "").startswith("data-anomaly:")
            and not str(issue.get("id") or "").startswith("mapping-override:")
        ]
        for audit in audits:
            token = hashlib.sha256(
                f"{audit['target']}|{audit['confirmed_source']}".encode("utf-8")
            ).hexdigest()[:16]
            existing_issues.append(
                {
                    "id": f"mapping-override:{token}",
                    "kind": "mapping_override_review",
                    "scope": "global",
                    "message": (
                        f"Target {audit['target']!r} will use the manually selected "
                        f"source field {audit['confirmed_source']!r}"
                    ),
                    "confidence": 1.0,
                    "blocking": True,
                    "related_fields": [
                        audit["confirmed_source"],
                        audit["target"],
                    ],
                    "suggested_action": "Review the rewritten operations and confirm this mapping",
                }
            )
        refreshed["issues"] = _unique_issues(
            existing_issues + self._detect_plan_data_anomalies(before, refreshed)
        )
        refreshed["mapping_override_audits"] = audits
        refreshed.pop("confirmation", None)
        refreshed["requires_confirmation"] = True
        refreshed["status"] = "awaiting_confirmation"
        refreshed["plan_digest"] = compute_plan_digest(refreshed)
        refreshed["dynamic_code_sha256"] = _text_sha256(
            str(refreshed.get("dynamic_code")) if refreshed.get("dynamic_code") else None
        )
        with self._lock:
            session.analysis = deepcopy(refreshed)
        self.repository.update_run(
            session.run_id,
            status="awaiting_confirmation",
            current_stage="human_confirmation",
            progress=0.45,
            analysis=refreshed,
            recovery={"can_retry": True, "stage": "human_confirmation"},
            event_message="Mapping override was re-planned and data anomalies were re-scanned",
        )
        logger.info(
            "Run %s mapping override refreshed: mappings=%d issues=%d",
            session.run_id,
            len(audits),
            len(refreshed["issues"]),
        )
        return refreshed

    def refresh_plan_for_workflow(
        self,
        analysis: dict[str, Any],
        workflow_plan: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Adopt stored workflow content as a new, fully gated candidate plan."""

        session = self._session_for_analysis(analysis)
        if compute_plan_digest(analysis) != compute_plan_digest(session.analysis):
            raise ConfirmationRequiredError(
                "The current plan changed before Workflow reuse; re-run Analyze"
            )
        refreshed = deepcopy(session.analysis)
        for field in ("mappings", "operations", "validation_rules"):
            value = workflow_plan.get(field, [])
            if not isinstance(value, list):
                raise ConversionServiceError(f"Workflow {field} must be a list")
            refreshed[field] = deepcopy(value)
        code = str(workflow_plan.get("dynamic_code") or "")
        if code:
            try:
                self.sandbox.guard.validate(code)
            except SandboxSecurityError as exc:
                raise ConversionServiceError(
                    f"Stored Workflow dynamic code no longer passes the AST policy: {exc}"
                ) from exc
        refreshed["dynamic_code"] = code or None

        supported_operations = {
            re.sub(r"[^a-z0-9]", "", name.casefold())
            for name in self.operations_engine.supported_operations
        }
        for index, operation in enumerate(refreshed["operations"]):
            if not isinstance(operation, Mapping):
                raise ConversionServiceError(
                    f"Workflow operation at index {index} must be an object"
                )
            raw_name = str(
                operation.get("operation")
                or operation.get("op")
                or operation.get("type")
                or ""
            )
            if re.sub(r"[^a-z0-9]", "", raw_name.casefold()) not in supported_operations:
                raise ConversionServiceError(
                    f"Stored Workflow uses unsupported operation {raw_name!r}"
                )

        source_columns = {
            str(column)
            for column in session.source.get_sheet(session.source_sheet).dataframe.columns
        }
        target_columns = set(
            self.schema_analyzer.analyze_sheet(
                session.target.get_sheet(session.target_sheet)
            ).column_names
        )
        issues: list[dict[str, Any]] = []
        workflow_id = str(workflow_plan.get("workflow_id") or "unknown")
        workflow_version = workflow_plan.get("version", "unknown")
        issues.append(
            {
                "id": f"workflow-reuse:{workflow_id}:v{workflow_version}",
                "kind": "workflow_reuse_review",
                "scope": "global",
                "message": (
                    "A stored Workflow replaced Mapping, Operations, Validation, and "
                    "dynamic code for this new input"
                ),
                "suggested_action": "Review every mapping, operation, rule, and code hash",
                "confidence": 1.0,
                "blocking": True,
                "related_fields": [],
            }
        )
        for index, mapping in enumerate(refreshed["mappings"]):
            if not isinstance(mapping, dict):
                raise ConversionServiceError(
                    f"Workflow mapping at index {index} must be an object"
                )
            source = mapping.get("source")
            target = mapping.get("target")
            sources = (
                [str(item) for item in source]
                if isinstance(source, list)
                else [str(source)] if isinstance(source, str) else []
            )
            mapping["confidence"] = 0.0
            mapping["reason"] = (
                "Stored Workflow candidate; explicit confirmation is required for this file"
            )
            missing_sources = [item for item in sources if item not in source_columns]
            if missing_sources:
                issues.append(
                    {
                        "id": f"workflow-missing-source:{index}",
                        "kind": "workflow_missing_source",
                        "scope": "global",
                        "message": f"Stored mapping references absent source field(s): {missing_sources}",
                        "confidence": 1.0,
                        "blocking": True,
                        "related_fields": missing_sources + ([str(target)] if target else []),
                        "suggested_action": "Choose an existing source field for the target",
                    }
                )
            if not isinstance(target, str) or target not in target_columns:
                issues.append(
                    {
                        "id": f"workflow-unknown-target:{index}",
                        "kind": "workflow_unknown_target",
                        "scope": "global",
                        "message": f"Stored mapping target {target!r} is absent from this template",
                        "confidence": 1.0,
                        "blocking": True,
                        "related_fields": [str(target)] if target else [],
                        "suggested_action": "Use an Agent plan matching the current target template",
                    }
                )

        # Fail closed on invalid/unknown validation rules before offering the
        # candidate to the user.  The result itself is discarded here.
        self._validation_spec(session, refreshed)
        before = session.source.get_sheet(session.source_sheet).dataframe
        refreshed["issues"] = _unique_issues(
            issues + self._detect_plan_data_anomalies(before, refreshed)
        )
        refreshed["workflow_reuse"] = {
            "workflow_id": workflow_id,
            "version": workflow_version,
            "name": str(workflow_plan.get("name") or ""),
        }
        refreshed.pop("confirmation", None)
        refreshed["requires_confirmation"] = True
        refreshed["status"] = "awaiting_confirmation"
        refreshed["plan_digest"] = compute_plan_digest(refreshed)
        refreshed["dynamic_code_sha256"] = _text_sha256(code or None)
        with self._lock:
            session.analysis = deepcopy(refreshed)
        self.repository.update_run(
            session.run_id,
            status="awaiting_confirmation",
            current_stage="human_confirmation",
            progress=0.45,
            analysis=refreshed,
            recovery={"can_retry": True, "stage": "human_confirmation"},
            workflow_id=workflow_id if workflow_id != "unknown" else None,
            workflow_version=(
                int(workflow_version)
                if isinstance(workflow_version, int)
                else None
            ),
            event_message="Stored Workflow was revalidated and data anomalies were re-scanned",
        )
        return refreshed

    def _validate_confirmation(
        self,
        analysis: Mapping[str, Any],
        mapping_overrides: Mapping[str, str] | None,
        issue_decisions: Mapping[str, Any] | None,
        *,
        candidate: Mapping[str, Any],
    ) -> None:
        confirmation = analysis.get("confirmation")
        if not isinstance(confirmation, Mapping) or confirmation.get("approved") is not True:
            raise ConfirmationRequiredError(
                "Review and explicitly approve the proposed mapping and transformation plan before execution"
            )
        expected_digest = compute_plan_digest(analysis)
        if confirmation.get("plan_digest") != expected_digest:
            raise ConfirmationRequiredError(
                "The approved plan no longer matches the plan shown for review. Review it again before execution."
            )
        if expected_digest != compute_plan_digest(candidate):
            raise ConfirmationRequiredError(
                "The approved candidate does not match the server-owned analysis session. "
                "Re-run Analyze or use the controlled Mapping/Workflow refresh flow."
            )
        code = str(analysis.get("dynamic_code")) if analysis.get("dynamic_code") else None
        if confirmation.get("dynamic_code_sha256") != _text_sha256(code):
            raise ConfirmationRequiredError(
                "The reviewed dynamic-code hash does not match the executable code"
            )
        supplied_overrides = {
            str(target): str(source)
            for target, source in (mapping_overrides or {}).items()
        }
        confirmed_overrides = {
            str(target): str(source)
            for target, source in dict(confirmation.get("mapping_overrides") or {}).items()
        }
        if supplied_overrides != confirmed_overrides:
            raise ConfirmationRequiredError(
                "Mapping choices changed after approval; review and approve them again"
            )
        supplied_decisions = dict(issue_decisions or {})
        confirmed_decisions = dict(confirmation.get("issue_decisions") or {})
        if supplied_decisions != confirmed_decisions:
            raise ConfirmationRequiredError(
                "Issue decisions changed after approval; review and approve them again"
            )
        issues = analysis.get("issues", [])
        for index, issue in enumerate(issues if isinstance(issues, list) else []):
            if not isinstance(issue, Mapping):
                continue
            issue_id = self._issue_id(issue, index)
            if issue.get("requires_plan_revision"):
                raise ConfirmationRequiredError(
                    f"Issue {issue_id!r} requires the source data or plan to be revised "
                    "and analyzed again; it cannot be acknowledged in place."
                )
            if issue_id not in supplied_decisions:
                raise ConfirmationRequiredError(
                    f"Issue {issue_id!r} still requires an explicit decision"
                )
            if self._decision_action(supplied_decisions[issue_id]) == "reject":
                raise ConfirmationRequiredError(
                    f"Issue {issue_id!r} was rejected; execution is blocked"
                )
        threshold = _review_confidence_threshold(
            self.repository.get_setting("confidence_threshold", 0.75)
        )
        required_targets = {
            str(mapping.get("target"))
            for mapping in analysis.get("mappings", [])
            if isinstance(mapping, Mapping)
            and (
                not mapping.get("source")
                or float(mapping.get("confidence") or 0.0) < threshold
            )
        }
        confirmed_targets = {
            str(value) for value in confirmation.get("confirmed_mapping_targets", [])
        }
        missing = sorted(required_targets - confirmed_targets)
        if missing:
            raise ConfirmationRequiredError(
                f"Low-confidence or unresolved mappings still require row-level confirmation: {missing}"
            )

    @staticmethod
    def _issue_id(issue: Mapping[str, Any], index: int) -> str:
        return str(issue.get("id") or issue.get("issue_id") or index)

    @staticmethod
    def _decision_action(value: Any) -> str:
        if isinstance(value, Mapping):
            value = value.get("action", value.get("decision"))
        return str(value or "").strip().casefold().replace("-", "_").replace(" ", "_")

    @staticmethod
    def _apply_mapping_overrides(
        plan: dict[str, Any],
        mapping_overrides: Mapping[str, str] | None,
        *,
        source_columns: set[str],
        original_plan: Mapping[str, Any] | None = None,
    ) -> list[dict[str, str]]:
        if not mapping_overrides:
            return []
        target_names = {str(item.get("target")) for item in plan.get("mappings", [])}
        target_to_source = bool(set(mapping_overrides).intersection(target_names))
        if target_to_source:
            replacements = {str(target): str(source) for target, source in mapping_overrides.items()}
        else:
            replacements = {str(target): str(source) for source, target in mapping_overrides.items()}
        audits: list[dict[str, str]] = []
        original_sources = {
            str(item.get("target")): item.get("source")
            for item in (original_plan or {}).get("mappings", [])
            if isinstance(item, Mapping) and item.get("target") is not None
        }
        for mapping in plan.get("mappings", []):
            target = str(mapping.get("target"))
            if target in replacements:
                replacement = replacements[target]
                if replacement not in source_columns:
                    raise ConversionServiceError(
                        f"Confirmed source column {replacement!r} does not exist"
                    )
                previous = mapping.get("source")
                if previous == replacement and target in original_sources:
                    previous = original_sources[target]
                if isinstance(previous, list):
                    if len(previous) != 1:
                        raise ConversionServiceError(
                            f"Mapping override for derived target {target!r} cannot be rewritten safely"
                        )
                    previous = previous[0]
                previous_text = str(previous) if previous is not None else ""
                mapping["source"] = replacement
                mapping["confidence"] = 1.0
                mapping["reason"] = "Confirmed by user override"
                if previous_text and previous_text != replacement:
                    ConversionService._rewrite_mapping_operations(
                        plan.get("operations", []),
                        old_source=previous_text,
                        new_source=replacement,
                        target=target,
                    )
                audits.append(
                    {
                        "target": target,
                        "previous_source": previous_text,
                        "confirmed_source": replacement,
                    }
                )
        unknown_targets = sorted(set(replacements) - target_names)
        if unknown_targets:
            raise ConversionServiceError(
                f"Mapping override references unknown target column(s): {unknown_targets}"
            )
        return audits

    @staticmethod
    def _rewrite_mapping_operations(
        operations: Any,
        *,
        old_source: str,
        new_source: str,
        target: str,
    ) -> None:
        """Rewrite column references up to the operation that creates target."""

        if not isinstance(operations, list):
            return

        def replace_columns(value: Any) -> Any:
            if isinstance(value, str):
                return new_source if value == old_source else value
            if isinstance(value, list):
                return [replace_columns(item) for item in value]
            return value

        renamed = False
        for operation in operations:
            if renamed or not isinstance(operation, Mapping):
                continue
            name = str(
                operation.get("operation") or operation.get("op") or operation.get("type") or ""
            ).casefold()
            operation_key = re.sub(r"[^a-z0-9]", "", name)
            if "parameters" in operation or "params" in operation:
                parameters = operation.get("parameters", operation.get("params", {}))
            else:
                parameters = operation
            if not isinstance(parameters, dict):
                continue
            if "conditions" in parameters and isinstance(parameters["conditions"], list):
                for condition in parameters["conditions"]:
                    if isinstance(condition, dict) and condition.get("column") == old_source:
                        condition["column"] = new_source
            for key in ("column", "columns", "subset", "from"):
                if key in parameters:
                    parameters[key] = replace_columns(parameters[key])
            if operation_key == "cast":
                type_mapping = parameters.get("types", parameters.get("mapping"))
                if isinstance(type_mapping, dict) and old_source in type_mapping:
                    if new_source in type_mapping and new_source != old_source:
                        raise ConversionServiceError(
                            f"Mapping override makes Cast rules collide on {new_source!r}"
                        )
                    type_mapping[new_source] = type_mapping.pop(old_source)
            elif operation_key == "fillnull":
                values = parameters.get("value")
                if isinstance(values, dict) and old_source in values:
                    if new_source in values and new_source != old_source:
                        raise ConversionServiceError(
                            f"Mapping override makes FillNull rules collide on {new_source!r}"
                        )
                    values[new_source] = values.pop(old_source)
            if operation_key == "rename":
                mapping = parameters.get("mapping")
                if isinstance(mapping, dict) and mapping.get(old_source) == target:
                    del mapping[old_source]
                    mapping[new_source] = target
                    renamed = True
                elif parameters.get("to", parameters.get("new_name")) == target:
                    if parameters.get("from", parameters.get("column")) == new_source:
                        renamed = True

    @staticmethod
    def _direct_mapping_renames(frame: pd.DataFrame, mappings: list[dict[str, Any]]) -> pd.DataFrame:
        rename: dict[str, str] = {}
        for mapping in mappings:
            source = mapping.get("source")
            target = mapping.get("target")
            if not isinstance(source, str) or not isinstance(target, str) or source == target:
                continue
            if target in frame.columns or source not in frame.columns:
                continue
            if mapping.get("transforms"):
                continue
            rename[source] = target
        if rename:
            proposed = [rename.get(str(column), str(column)) for column in frame.columns]
            if len(proposed) != len(set(proposed)):
                raise ConversionServiceError("Confirmed mappings would create duplicate columns")
            frame = frame.rename(columns=rename)
        return frame

    @staticmethod
    def _target_analysis_columns(plan: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
        target_analysis = plan.get("target_analysis", {})
        if not isinstance(target_analysis, Mapping):
            return {}
        columns = target_analysis.get("columns", [])
        if not isinstance(columns, list):
            return {}
        return {
            str(item.get("name")): item
            for item in columns
            if isinstance(item, Mapping) and item.get("name")
        }

    def _detect_plan_data_anomalies(
        self,
        frame: pd.DataFrame,
        plan: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        """Locate data-level uncertainty before the user approves execution.

        The scanner is deliberately plan-aware: it checks cells that would be
        coerced by date/enum/type operations or feed required targets.  It never
        logs or embeds the cell value in an issue.
        """

        limit = max(1, int(self.repository.get_setting("max_preflight_issues", 500)))
        issues: list[dict[str, Any]] = []
        scan_frame = frame.copy(deep=True)
        detected_count = 0
        seen: set[tuple[str, str, str]] = set()
        target_to_source = {
            str(mapping.get("target")): str(mapping.get("source"))
            for mapping in plan.get("mappings", [])
            if isinstance(mapping, Mapping)
            and isinstance(mapping.get("source"), str)
            and isinstance(mapping.get("target"), str)
        }

        def source_column(requested: str) -> str | None:
            if requested in scan_frame.columns:
                return requested
            candidate = target_to_source.get(requested)
            return candidate if candidate in scan_frame.columns else None

        def add_cell_issue(
            *,
            kind: str,
            row: Any,
            column: str,
            message: str,
            confidence: float,
            suggested_action: str,
        ) -> None:
            nonlocal detected_count
            detected_count += 1
            serial_row = _safe_scalar(row)
            key = (kind, repr(serial_row), column)
            if key in seen or len(issues) >= limit:
                return
            seen.add(key)
            token = hashlib.sha256(
                f"{kind}|{repr(serial_row)}|{column}".encode("utf-8")
            ).hexdigest()[:16]
            issues.append(
                {
                    "id": f"data-anomaly:{token}",
                    "kind": kind,
                    "scope": "cell",
                    "message": message,
                    "confidence": max(0.0, min(1.0, float(confidence))),
                    "blocking": True,
                    "related_fields": [column],
                    "row": serial_row,
                    "column": column,
                    "suggested_action": suggested_action,
                }
            )

        def add_mask(
            mask: pd.Series,
            *,
            kind: str,
            column: str,
            message: str,
            confidence: float = 0.99,
            suggested_action: str = "Review the planned conversion, keep the original, clear it, or drop the row",
        ) -> None:
            for row in mask.index[mask.fillna(False)]:
                add_cell_issue(
                    kind=kind,
                    row=row,
                    column=column,
                    message=message,
                    confidence=confidence,
                    suggested_action=suggested_action,
                )

        # Required targets fed by empty source cells must be reviewed before
        # conversion even if a later FillNull operation proposes a remedy.
        target_columns = self._target_analysis_columns(plan)
        for target, details in target_columns.items():
            if not bool(details.get("required", False)):
                continue
            raw_column = source_column(target)
            if raw_column is None:
                continue
            nulls = scan_frame[raw_column].map(is_null)
            add_mask(
                nulls,
                kind="required_source_value_missing",
                column=raw_column,
                message=f"Source cell feeding required target {target!r} is empty",
                suggested_action="Review the planned FillNull, keep the value, or drop the row",
            )

        for operation_index, raw_operation in enumerate(plan.get("operations", [])):
            if not isinstance(raw_operation, Mapping):
                continue
            operation_name = str(
                raw_operation.get("operation")
                or raw_operation.get("op")
                or raw_operation.get("type")
                or ""
            )
            operation_key = re.sub(r"[^a-z0-9]", "", operation_name.casefold())
            nested = raw_operation.get("parameters", raw_operation.get("params"))
            parameters = (
                dict(nested)
                if isinstance(nested, Mapping)
                else {
                    str(key): value
                    for key, value in raw_operation.items()
                    if key not in {"operation", "op", "type", "confidence", "reason"}
                }
            )
            raw_columns = parameters.get("columns", parameters.get("column", []))
            requested_columns = (
                [raw_columns]
                if isinstance(raw_columns, str)
                else [str(value) for value in raw_columns]
                if isinstance(raw_columns, (list, tuple))
                else []
            )

            if operation_key == "formatdate":
                for requested in requested_columns:
                    raw_column = source_column(requested)
                    if raw_column is None:
                        continue
                    series = scan_frame[raw_column]
                    kwargs: dict[str, Any] = {
                        "errors": "coerce",
                        "dayfirst": bool(parameters.get("dayfirst", False)),
                        "format": "mixed",
                    }
                    try:
                        if parameters.get("input_format"):
                            kwargs["format"] = normalize_date_format(
                                str(parameters["input_format"])
                            )
                        parsed = pd.to_datetime(series, **kwargs)
                    except (TypeError, ValueError) as exc:
                        token = hashlib.sha256(
                            f"date-parameters|{raw_column}".encode("utf-8")
                        ).hexdigest()[:16]
                        issues.append(
                            {
                                "id": f"data-anomaly:{token}",
                                "kind": "invalid_date_operation_parameters",
                                "scope": "global",
                                "message": f"FormatDate parameters are invalid for {raw_column!r}: {exc}",
                                "confidence": 1.0,
                                "blocking": True,
                                "related_fields": [raw_column],
                            }
                        )
                        continue
                    invalid = ~series.map(is_null) & parsed.isna()
                    add_mask(
                        invalid,
                        kind="unparseable_date",
                        column=raw_column,
                        message=f"Cell cannot be parsed by the planned date conversion for {requested!r}",
                    )

            elif operation_key == "mapenum":
                value_mapping = parameters.get("mapping")
                if not isinstance(value_mapping, Mapping):
                    continue
                case_sensitive = bool(parameters.get("case_sensitive", True))
                lookup = {
                    key if case_sensitive else str(key).casefold()
                    for key in value_mapping
                }
                for requested in requested_columns:
                    raw_column = source_column(requested)
                    if raw_column is None:
                        continue

                    def known_enum(value: Any) -> bool:
                        if is_null(value):
                            return True
                        key = value if case_sensitive else str(value).casefold()
                        try:
                            return key in lookup
                        except TypeError:
                            return False

                    unknown = ~scan_frame[raw_column].map(known_enum)
                    add_mask(
                        unknown,
                        kind="unmapped_enum_value",
                        column=raw_column,
                        message=f"Cell is not present in the planned enum mapping for {requested!r}",
                    )

            elif operation_key == "cast":
                type_mapping = parameters.get("types", parameters.get("mapping"))
                if not isinstance(type_mapping, Mapping):
                    target_type = parameters.get("to", parameters.get("dtype"))
                    type_mapping = {
                        requested: target_type for requested in requested_columns
                    }
                for requested, raw_type in type_mapping.items():
                    raw_column = source_column(str(requested))
                    if raw_column is None or not isinstance(raw_type, str):
                        continue
                    series = scan_frame[raw_column]
                    non_null = ~series.map(is_null)
                    type_key = re.sub(r"[^a-z0-9]", "", raw_type.casefold())
                    if type_key in {"integer", "int", "int64", "nullableinteger"}:
                        numeric = pd.to_numeric(series, errors="coerce")
                        invalid = non_null & (numeric.isna() | ((numeric % 1) != 0))
                    elif type_key in {"float", "float64", "number", "numeric", "decimal"}:
                        invalid = non_null & pd.to_numeric(series, errors="coerce").isna()
                    elif type_key in {"datetime", "timestamp", "date"}:
                        invalid = non_null & pd.to_datetime(
                            series, errors="coerce", format="mixed"
                        ).isna()
                    elif type_key in {"boolean", "bool"}:
                        allowed_boolean = {
                            "true", "yes", "y", "1", "是", "真",
                            "false", "no", "n", "0", "否", "假",
                        }
                        invalid = non_null & ~series.map(
                            lambda value: str(value).strip().casefold() in allowed_boolean
                        )
                    else:
                        continue
                    add_mask(
                        invalid,
                        kind="invalid_cast_value",
                        column=raw_column,
                        message=f"Cell cannot be converted to planned type {raw_type!r}",
                    )

            # Advance a private dry-run frame so each following coercive
            # operation is inspected against the actual output of preceding
            # Trim/Regex/Fill/Merge/Split/Rename/Filter steps.
            try:
                scan_frame = self.operations_engine.execute(
                    scan_frame, [deepcopy(dict(raw_operation))]
                ).dataframe
            except Exception as exc:
                token = hashlib.sha256(
                    f"operation-preflight|{operation_index}|{operation_key}".encode("utf-8")
                ).hexdigest()[:16]
                issues.append(
                    {
                        "id": f"data-anomaly:{token}",
                        "kind": "operation_preflight_failed",
                        "scope": "global",
                        "message": (
                            f"Operation {operation_index + 1} ({operation_name or 'unknown'}) "
                            f"cannot be safely dry-run ({type(exc).__name__})"
                        ),
                        "confidence": 1.0,
                        "blocking": True,
                        "related_fields": requested_columns,
                        "requires_plan_revision": True,
                        "suggested_action": "Revise the operation or mapping and re-run Analyze",
                    }
                )
                break

        if detected_count > len(issues):
            issues.append(
                {
                    "id": "data-anomaly:overflow",
                    "kind": "data_anomaly_limit_reached",
                    "scope": "global",
                    "message": (
                        f"Detected {detected_count} cell-level anomalies; only the first "
                        f"{limit} are shown. Refine the plan or source data before execution."
                    ),
                    "confidence": 1.0,
                    "blocking": True,
                    "related_fields": [],
                    "requires_plan_revision": True,
                    "suggested_action": (
                        "Refine the source data or conversion plan and re-run Analyze; "
                        "execution is blocked while anomalies are truncated"
                    ),
                }
            )
        return issues

    def _validation_spec(
        self,
        session: _AnalysisSession,
        plan: Mapping[str, Any],
    ) -> ValidationSpec:
        target_sheet_schema = self.schema_analyzer.analyze_sheet(
            session.target.get_sheet(session.target_sheet)
        )
        expected = target_sheet_schema.column_names
        agent_columns = self._target_analysis_columns(plan)
        rules: dict[str, ColumnRule] = {}
        for physical in target_sheet_schema.columns:
            agent = agent_columns.get(physical.name, {})
            inferred = str(agent.get("inferred_type") or physical.inferred_type or "")
            dtype = None if inferred in {"", "empty", "unknown"} else inferred
            allowed = agent.get("allowed_values")
            rules[physical.name] = ColumnRule(
                dtype=dtype,
                required=bool(agent.get("required", False)),
                nullable=bool(agent.get("nullable", not agent.get("required", False))),
                date_format=str(agent.get("date_format") or "") or None,
                enum=list(allowed) if isinstance(allowed, list) and allowed else None,
                unique=bool(agent.get("unique", False)),
            )
        target_analysis = plan.get("target_analysis", {})
        key_candidates = (
            target_analysis.get("key_candidates", [])
            if isinstance(target_analysis, Mapping)
            else []
        )
        id_columns = [str(value) for value in key_candidates if str(value) in expected]
        source_to_target: dict[str, str] = {}
        for mapping in plan.get("mappings", []):
            if isinstance(mapping, Mapping) and isinstance(mapping.get("source"), str):
                source_to_target[str(mapping["source"])] = str(mapping.get("target"))
        spec = ValidationSpec(
            expected_columns=expected,
            column_rules=rules,
            enforce_column_order=True,
            allow_extra_columns=False,
            id_columns=id_columns,
            allow_row_loss=False,
            max_row_loss_ratio=0.0,
            max_data_loss_ratio=0.0,
            source_to_target_mapping=source_to_target,
        )

        def columns_from(parameters: Mapping[str, Any]) -> list[str]:
            value = parameters.get("columns", parameters.get("column"))
            if value is None:
                return []
            return [value] if isinstance(value, str) else [str(item) for item in value]

        def existing_rules(columns: list[str], rule_name: str) -> list[ColumnRule]:
            unknown = [column for column in columns if column not in rules]
            if unknown:
                raise ConversionServiceError(
                    f"Validation rule {rule_name!r} references unknown target columns: {unknown}"
                )
            return [rules[column] for column in columns]

        def required_rules(columns: list[str], rule_name: str) -> list[ColumnRule]:
            if not columns:
                raise ConversionServiceError(
                    f"Validation rule {rule_name!r} requires at least one target column"
                )
            if len(columns) != len(set(columns)):
                raise ConversionServiceError(
                    f"Validation rule {rule_name!r} contains duplicate target columns"
                )
            return existing_rules(columns, rule_name)

        for raw_rule in plan.get("validation_rules", []):
            if not isinstance(raw_rule, Mapping):
                raise ConversionServiceError("Every validation rule must be a JSON object")
            raw_name = str(raw_rule.get("rule") or raw_rule.get("type") or "")
            name = re.sub(r"[^a-z0-9]", "", raw_name.casefold())
            parameters = raw_rule.get("parameters", {})
            parameters = parameters if isinstance(parameters, Mapping) else {}
            # Accept direct parameters too, while retaining the documented
            # nested {rule, parameters} contract.
            parameters = {
                **{
                    str(key): value
                    for key, value in raw_rule.items()
                    if key not in {"rule", "type", "parameters", "severity", "reason"}
                },
                **dict(parameters),
            }
            columns = columns_from(parameters)
            if name in {"allowrowloss", "rowloss"}:
                if "max_ratio" not in parameters:
                    raise ConversionServiceError(
                        f"Validation rule {raw_name!r} requires explicit max_ratio"
                    )
                try:
                    max_ratio = float(parameters["max_ratio"])
                except (TypeError, ValueError) as exc:
                    raise ConversionServiceError(
                        f"Validation rule {raw_name!r} requires numeric max_ratio"
                    ) from exc
                if not 0.0 <= max_ratio <= 1.0:
                    raise ConversionServiceError(
                        f"Validation rule {raw_name!r} max_ratio must be between 0 and 1"
                    )
                spec.allow_row_loss = bool(parameters.get("allowed", True))
                spec.max_row_loss_ratio = max_ratio
            elif name in {"maxdataloss", "dataloss"}:
                if "max_ratio" not in parameters:
                    raise ConversionServiceError(
                        f"Validation rule {raw_name!r} requires explicit max_ratio"
                    )
                try:
                    max_ratio = float(parameters["max_ratio"])
                except (TypeError, ValueError) as exc:
                    raise ConversionServiceError(
                        f"Validation rule {raw_name!r} requires numeric max_ratio"
                    ) from exc
                if not 0.0 <= max_ratio <= 1.0:
                    raise ConversionServiceError(
                        f"Validation rule {raw_name!r} max_ratio must be between 0 and 1"
                    )
                spec.max_data_loss_ratio = max_ratio
            elif name in {"allowextracolumns", "extracolumns"}:
                if not isinstance(parameters.get("allowed"), bool):
                    raise ConversionServiceError(
                        f"Validation rule {raw_name!r} requires explicit boolean allowed"
                    )
                spec.allow_extra_columns = bool(parameters["allowed"])
            elif name in {"duplicateid", "uniquekey"}:
                required_rules(columns, raw_name)
                spec.id_columns = columns
            elif name in {"required", "requiredfield", "requiredcolumns"}:
                for rule in required_rules(columns, raw_name):
                    rule.required = True
                    rule.nullable = False
            elif name in {"nullable", "allownull"}:
                allowed = bool(parameters.get("allowed", parameters.get("nullable", True)))
                for rule in required_rules(columns, raw_name):
                    rule.nullable = allowed
                    if not allowed:
                        rule.required = True
            elif name in {"enum", "allowedvalues", "mapenum"}:
                values = parameters.get("values", parameters.get("allowed_values", parameters.get("enum")))
                if not isinstance(values, list):
                    raise ConversionServiceError(f"Validation rule {raw_name!r} requires a values list")
                for rule in required_rules(columns, raw_name):
                    rule.enum = list(values)
            elif name in {"dateformat", "formatdate"}:
                date_format = parameters.get("format", parameters.get("date_format"))
                if not isinstance(date_format, str) or not date_format:
                    raise ConversionServiceError(f"Validation rule {raw_name!r} requires a format")
                for rule in required_rules(columns, raw_name):
                    rule.date_format = date_format
            elif name in {"unique", "uniquevalue"}:
                for rule in required_rules(columns, raw_name):
                    rule.unique = True
            elif name in {"type", "dtype", "columntype"}:
                dtype = parameters.get("dtype", parameters.get("type"))
                if not isinstance(dtype, str) or not dtype:
                    raise ConversionServiceError(f"Validation rule {raw_name!r} requires dtype")
                for rule in required_rules(columns, raw_name):
                    rule.dtype = dtype
            elif name in {"columnorder", "reordercolumns"}:
                required_rules(columns, raw_name)
                if set(columns) != set(expected):
                    raise ConversionServiceError(
                        "ColumnOrder must contain every target column exactly once"
                    )
                spec.expected_columns = columns
                spec.enforce_column_order = bool(parameters.get("enforce", True))
            else:
                raise ConversionServiceError(
                    f"Unsupported validation rule {raw_name!r}; the plan must be reviewed"
                )
        return spec

    def _session_for_analysis(self, analysis: Mapping[str, Any]) -> _AnalysisSession:
        session_id = str(analysis.get("session_id") or "")
        with self._lock:
            session = self._analyses.get(session_id)
        if session is None:
            raise ConversionServiceError(
                "The in-memory analysis session is no longer available. Re-run Analyze to safely reload the files."
            )
        if session.source.sha256 != analysis.get("source_sha256"):
            raise ConversionServiceError("Source session identity does not match the confirmed analysis")
        if session.target.sha256 != analysis.get("target_sha256"):
            raise ConversionServiceError("Target session identity does not match the confirmed analysis")
        return session

    @staticmethod
    def _issue_location(
        frame: pd.DataFrame, issue: Mapping[str, Any]
    ) -> tuple[Any | None, int | None, str | None]:
        raw_row = issue.get("row", issue.get("row_index"))
        label: Any | None = None
        position: int | None = None
        if raw_row is not None and raw_row != "":
            if isinstance(raw_row, bool):
                candidate = -1
            elif isinstance(raw_row, int):
                candidate = raw_row
            elif isinstance(raw_row, str) and re.fullmatch(r"-?\d+", raw_row.strip()):
                candidate = int(raw_row.strip())
            else:
                candidate = -1
            if 0 <= candidate < len(frame):
                position = candidate
                label = frame.index[candidate]
        column = issue.get("column", issue.get("field"))
        if not isinstance(column, str) or not column:
            related = issue.get("related_fields", [])
            if isinstance(related, list):
                column = next((str(item) for item in related if str(item) in frame.columns), None)
            else:
                column = None
        return label, position, column if isinstance(column, str) else None

    def _apply_issue_decisions(
        self,
        frame: pd.DataFrame,
        plan: Mapping[str, Any],
        decisions: Mapping[str, Any] | None,
    ) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
        current = frame.copy(deep=True)
        restores: list[dict[str, Any]] = []
        audits: list[dict[str, Any]] = []
        mappings = plan.get("mappings", [])
        source_targets = {
            str(mapping.get("source")): str(mapping.get("target"))
            for mapping in mappings
            if isinstance(mapping, Mapping)
            and isinstance(mapping.get("source"), str)
            and isinstance(mapping.get("target"), str)
        }
        allowed_acknowledgements = {
            "accept_suggestion",
            "acknowledge",
            "accept",
            "approve",
            "approve_row",
            "approve_global",
            "confirmed",
        }
        resolved: list[tuple[str, str, Any | None, int | None, str | None]] = []
        for index, issue in enumerate(plan.get("issues", [])):
            if not isinstance(issue, Mapping):
                continue
            issue_id = self._issue_id(issue, index)
            raw_decision = (decisions or {}).get(issue_id)
            action = self._decision_action(raw_decision)
            label, position, column = self._issue_location(frame, issue)
            if action == "reject":
                raise ConfirmationRequiredError(f"Issue {issue_id!r} was rejected")
            if action not in allowed_acknowledgements | {
                "drop_row",
                "fill_null",
                "keep_original",
            }:
                raise ConversionServiceError(
                    f"Unsupported decision {action!r} for issue {issue_id!r}"
                )
            if action == "drop_row" and label is None:
                raise ConversionServiceError(
                    f"Issue {issue_id!r} has no valid row for drop_row"
                )
            if action in {"fill_null", "keep_original"} and (
                label is None or column not in frame.columns
            ):
                raise ConversionServiceError(
                    f"Issue {issue_id!r} needs a valid row and column for {action}"
                )
            resolved.append((issue_id, action, label, position, column))

        # Multiple cell anomalies may refer to the same record.  A confirmed
        # drop supersedes cell-level actions for that record, independent of
        # issue ordering, and the row is removed exactly once.
        drop_labels = {
            label for _, action, label, _, _ in resolved
            if action == "drop_row" and label is not None
        }
        dropped_labels: set[Any] = set()
        cleared_cells: set[tuple[Any, str]] = set()
        for issue_id, action, label, position, column in resolved:
            if action in allowed_acknowledgements:
                audits.append({"issue_id": issue_id, "action": action, "applied": True})
                continue
            if action == "drop_row":
                duplicate = label in dropped_labels
                if not duplicate:
                    current = current.drop(index=label)
                    dropped_labels.add(label)
                audit = {
                    "issue_id": issue_id,
                    "action": action,
                    "applied": True,
                    "row": position,
                }
                if duplicate:
                    audit["duplicate_action"] = True
                audits.append(audit)
                continue
            if label in drop_labels:
                audits.append(
                    {
                        "issue_id": issue_id,
                        "action": action,
                        "applied": True,
                        "row": position,
                        "column": column,
                        "superseded_by_drop_row": True,
                    }
                )
                continue
            if action == "fill_null":
                cell_key = (label, str(column))
                duplicate = cell_key in cleared_cells
                current.at[label, column] = pd.NA
                cleared_cells.add(cell_key)
                audit = {
                    "issue_id": issue_id,
                    "action": action,
                    "applied": duplicate,
                    "row": position,
                    "column": column,
                }
                if duplicate:
                    audit["duplicate_action"] = True
                else:
                    restores.append(
                        {
                            "issue_id": issue_id,
                            "row_label": label,
                            "row_position": position,
                            "source_column": column,
                            "target_column": source_targets.get(column, column),
                            "value": pd.NA,
                        }
                    )
                audits.append(audit)
                continue
            if action == "keep_original":
                restores.append(
                    {
                        "issue_id": issue_id,
                        "row_label": label,
                        "row_position": position,
                        "source_column": column,
                        "target_column": source_targets.get(column, column),
                        "value": frame.at[label, column],
                    }
                )
                audits.append(
                    {
                        "issue_id": issue_id,
                        "action": action,
                        "applied": False,
                        "row": position,
                        "column": column,
                    }
                )
                continue
        return current, restores, audits

    @staticmethod
    def _canonicalise_row_identity(
        frame: pd.DataFrame,
        original_tokens: set[str],
    ) -> tuple[pd.DataFrame, set[str]]:
        result = frame.copy(deep=True)
        retained: set[str] = set()
        canonical: list[str] = []
        for raw_value in result.index.tolist():
            token = str(raw_value) if not is_null(raw_value) else ""
            if token in original_tokens and token not in retained:
                retained.add(token)
                canonical.append(token)
            else:
                canonical.append(f"new:{uuid4().hex}")
        result.index = canonical
        result.index.name = None
        return result, retained

    @staticmethod
    def _restore_original_cells(
        frame: pd.DataFrame,
        restores: list[dict[str, Any]],
        audits: list[dict[str, Any]],
    ) -> pd.DataFrame:
        result = frame.copy(deep=True)
        audit_by_id = {item["issue_id"]: item for item in audits}
        for restore in restores:
            column = restore["target_column"]
            if column not in result.columns:
                raise ConversionServiceError(
                    f"keep_original target column {column!r} is absent after transformation"
                )
            row_identity = restore.get("row_identity")
            matches = [label for label in result.index if label == row_identity]
            if len(matches) != 1:
                raise ConversionServiceError(
                    "A reviewed cell's stable row identity was removed or duplicated by the "
                    "transformation; the decision cannot be applied safely"
                )
            result.at[matches[0], column] = restore["value"]
            audit_by_id[restore["issue_id"]]["applied"] = True
        return result

    @staticmethod
    def _align_before_for_diff(
        before: pd.DataFrame,
        mappings: Any,
    ) -> tuple[pd.DataFrame, list[dict[str, str]]]:
        aligned = before.copy(deep=True)
        applied: list[dict[str, str]] = []
        mapped_sources: set[str] = set()
        target_names: set[str] = set()
        for mapping in mappings if isinstance(mappings, list) else []:
            if not isinstance(mapping, Mapping):
                continue
            source = mapping.get("source")
            target = mapping.get("target")
            if not isinstance(source, str) or not isinstance(target, str):
                continue
            if source not in before.columns:
                continue
            aligned[target] = before[source]
            mapped_sources.add(source)
            target_names.add(target)
            applied.append({"source": source, "target": target})
        removable = [
            column
            for column in mapped_sources
            if column not in target_names and column in aligned.columns
        ]
        if removable:
            aligned = aligned.drop(columns=removable)
        return aligned, applied

    def execute(
        self,
        analysis: dict[str, Any],
        *,
        mapping_overrides: dict[str, str] | None = None,
        issue_decisions: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        session = self._session_for_analysis(analysis)
        self._validate_confirmation(
            analysis,
            mapping_overrides,
            issue_decisions,
            candidate=session.analysis,
        )
        plan = deepcopy(session.analysis)
        before = session.source.get_sheet(session.source_sheet).dataframe.copy(deep=True)
        mapping_audits = self._apply_mapping_overrides(
            plan,
            mapping_overrides,
            source_columns={str(column) for column in before.columns},
            original_plan=session.analysis,
        )
        if isinstance(plan.get("mapping_override_audits"), list):
            mapping_audits = deepcopy(plan["mapping_override_audits"]) + mapping_audits
        reviewed_anomaly_ids = {
            str(issue.get("id"))
            for issue in plan.get("issues", [])
            if isinstance(issue, Mapping)
            and str(issue.get("id") or "").startswith("data-anomaly:")
        }
        effective_anomalies = self._detect_plan_data_anomalies(before, plan)
        unreviewed_anomalies = [
            issue
            for issue in effective_anomalies
            if str(issue.get("id")) not in reviewed_anomaly_ids
        ]
        if unreviewed_anomalies:
            raise ConfirmationRequiredError(
                "The effective mapping exposes new data anomalies that were not part of "
                "the approved plan. Refresh the mapping plan and review the new cell issues."
            )
        if _sha256(session.source.source_path) != session.source.sha256:
            raise ConversionServiceError(
                "The source file changed after analysis. Re-run Analyze before executing."
            )
        if _sha256(session.target.source_path) != session.target.sha256:
            raise ConversionServiceError(
                "The target template changed after analysis. Re-run Analyze before executing."
            )
        original_tokens = [uuid4().hex for _ in range(len(before))]
        token_to_position = {
            token: position for position, token in enumerate(original_tokens)
        }
        token_to_index = {
            token: before.index[position]
            for position, token in enumerate(original_tokens)
        }
        identified_before = before.copy(deep=True)
        identified_before.index = original_tokens
        identified_before.index.name = None
        working, restores, decision_audits = self._apply_issue_decisions(
            identified_before, plan, issue_decisions
        )
        for restore in restores:
            position = restore.get("row_position")
            if not isinstance(position, int) or not 0 <= position < len(original_tokens):
                raise ConversionServiceError(
                    "A reviewed cell has no valid source-row identity"
                )
            restore["row_identity"] = original_tokens[position]
        logger.info("Execution for run %s started after bound user confirmation", session.run_id)
        try:
            self.repository.update_run(
                session.run_id,
                status="running",
                current_stage="structured_operations",
                progress=0.55,
                event_message="User-approved plan execution started",
            )
            operation_result = self.operations_engine.execute(
                working, plan.get("operations", [])
            )
            transformed = operation_result.dataframe
            transformed = self._direct_mapping_renames(
                transformed, list(plan.get("mappings", []))
            )
            dynamic_code = plan.get("dynamic_code")
            sandbox_result: dict[str, Any] | None = None
            if dynamic_code:
                self.repository.update_run(
                    session.run_id,
                    current_stage="sandbox",
                    progress=0.68,
                    event_message="AST-approved dynamic transformation entered the sandbox",
                )
                safe_result = self.sandbox.execute(transformed, str(dynamic_code))
                sandbox_result = {
                    "success": safe_result.success,
                    "error": safe_result.error,
                    "duration_ms": safe_result.duration_ms,
                    "violations": list(safe_result.violations),
                    "failure_kind": safe_result.failure_kind,
                    "input_shape": safe_result.input_shape,
                    "output_shape": safe_result.output_shape,
                }
                if not safe_result.success or not isinstance(safe_result.dataframe, pd.DataFrame):
                    raise ConversionServiceError(
                        safe_result.error or "Sandbox transformation failed"
                    )
                transformed = safe_result.dataframe

            transformed, retained_tokens = self._canonicalise_row_identity(
                transformed, set(original_tokens)
            )
            transformed = self._restore_original_cells(
                transformed,
                restores,
                decision_audits,
            )
            canonical_tokens = [str(value) for value in transformed.index.tolist()]
            # Compare retained original rows before replacing opaque lineage
            # tokens with user-visible indexes.  Aggregate non-null counts can
            # miss a destructive cell clear when another row gains a value.
            exact_value_loss_counts: dict[str, int] = {}
            token_rows = {
                str(token): transformed.iloc[position]
                for position, token in enumerate(canonical_tokens)
                if str(token) in token_to_position
            }
            transformed.index = [
                token_to_index.get(token, f"new-row:{token.removeprefix('new:')}")
                for token in canonical_tokens
            ]
            transformed.index.name = None

            self.repository.update_run(
                session.run_id,
                status="validating",
                current_stage="validation_and_diff",
                progress=0.8,
                event_message="Transformation completed; validation and Diff started",
            )
            spec = self._validation_spec(session, plan)
            confirmed_drop_rows = {
                audit.get("row")
                for audit in decision_audits
                if audit.get("action") == "drop_row"
                and audit.get("applied") is True
                and not audit.get("duplicate_action")
            }
            spec.allowed_row_loss_count = len(confirmed_drop_rows)
            removed_positions = [
                token_to_position[token]
                for token in original_tokens
                if token not in retained_tokens
            ]
            spec.observed_removed_row_count = len(removed_positions)
            removed_non_null_counts: dict[str, int] = {}
            for source_column in spec.source_to_target_mapping:
                if source_column not in before.columns:
                    continue
                removed_non_null_counts[source_column] = sum(
                    not is_null(before.iloc[position][source_column])
                    for position in removed_positions
                )
            spec.removed_row_non_null_counts.update(removed_non_null_counts)
            for source_column, target_column in spec.source_to_target_mapping.items():
                if source_column not in before.columns or target_column not in transformed.columns:
                    continue
                loss_count = 0
                for token, target_row in token_rows.items():
                    source_value = before.iloc[token_to_position[token]][source_column]
                    if not is_null(source_value) and is_null(target_row[target_column]):
                        loss_count += 1
                exact_value_loss_counts[source_column] = loss_count
            spec.observed_value_loss_counts = exact_value_loss_counts
            confirmed_value_loss: dict[str, int] = {}
            confirmed_cells: set[tuple[Any, str]] = set()
            for audit in decision_audits:
                if (
                    audit.get("action") != "fill_null"
                    or audit.get("applied") is not True
                    or audit.get("duplicate_action")
                    or audit.get("superseded_by_drop_row")
                    or not isinstance(audit.get("column"), str)
                ):
                    continue
                cell = (audit.get("row"), str(audit["column"]))
                if cell in confirmed_cells:
                    continue
                confirmed_cells.add(cell)
                column = str(audit["column"])
                row_position = audit.get("row")
                if (
                    not isinstance(row_position, int)
                    or isinstance(row_position, bool)
                    or not 0 <= row_position < len(before)
                    or column not in before.columns
                    or is_null(before.iloc[row_position][column])
                ):
                    continue
                confirmed_value_loss[column] = confirmed_value_loss.get(column, 0) + 1
            spec.allowed_value_loss_counts.update(confirmed_value_loss)
            validation = self.validation_engine.validate(
                transformed, spec, source_dataframe=before
            )
            aligned_before, aligned_mappings = self._align_before_for_diff(
                before, plan.get("mappings", [])
            )
            common_keys = [
                column
                for column in spec.id_columns
                if column in aligned_before.columns and column in transformed.columns
            ]
            diff_result = self.diff_engine.compare(
                aligned_before, transformed, key_columns=common_keys, max_details=10_000
            )
            diff = diff_result.to_dict()
            diff["aligned_mappings"] = aligned_mappings
            if _sha256(session.source.source_path) != session.source.sha256:
                raise ConversionServiceError(
                    "The source file changed during execution. Discarding the result; re-run Analyze."
                )
            if _sha256(session.target.source_path) != session.target.sha256:
                raise ConversionServiceError(
                    "The target template changed during execution. Discarding the result; re-run Analyze."
                )
            execution_id = str(uuid4())
            success = validation.is_valid
            execution = {
                "execution_id": execution_id,
                "session_id": session.session_id,
                "run_id": session.run_id,
                "success": success,
                "selected_source_sheet": session.source_sheet,
                "selected_target_sheet": session.target_sheet,
                "preview": _preview(transformed, max_rows=self.preview_rows),
                "validation": validation.to_dict(),
                "diff": diff,
                "operation_audits": [audit.to_dict() for audit in operation_result.audits],
                "mapping_override_audits": mapping_audits,
                "issue_decision_audits": decision_audits,
                "validation_allowances": {
                    "confirmed_drop_rows": len(confirmed_drop_rows),
                    "confirmed_value_loss_counts": confirmed_value_loss,
                },
                "sandbox": sandbox_result,
                "effective_plan": {
                    "mappings": deepcopy(plan.get("mappings", [])),
                    "operations": deepcopy(plan.get("operations", [])),
                    "validation_rules": deepcopy(plan.get("validation_rules", [])),
                    "dynamic_code": plan.get("dynamic_code"),
                },
                "source_sha256": session.source.sha256,
                "target_sha256": session.target.sha256,
            }
            execution_session = _ExecutionSession(
                execution_id=execution_id,
                run_id=session.run_id,
                analysis_session=session,
                approved_plan=deepcopy(plan),
                dataframe=transformed.copy(deep=True),
                execution=deepcopy(execution),
            )
            with self._lock:
                self._executions[execution_id] = execution_session
            self.repository.update_run(
                session.run_id,
                status="ready_to_export" if success else "failed",
                current_stage="export" if success else "validation_failed",
                progress=0.9 if success else 0.82,
                execution={
                    key: value for key, value in execution.items() if key != "preview"
                },
                validation=execution["validation"],
                diff=execution["diff"],
                error=None if success else {
                    "type": "ValidationError",
                    "message": "Output did not satisfy the target schema",
                },
                recovery={
                    "can_retry": True,
                    "stage": "human_confirmation" if not success else "export",
                },
                event_message=(
                    "Validation passed; output is ready to export"
                    if success
                    else "Validation failed; review issues before export"
                ),
            )
            logger.info(
                "Execution for run %s finished: valid=%s rows=%d",
                session.run_id,
                success,
                len(transformed),
            )
            return execution
        except Exception as exc:
            self.repository.update_run(
                session.run_id,
                status="failed",
                current_stage="execution_failed",
                error={"type": type(exc).__name__, "message": str(exc)},
                recovery={"can_retry": True, "stage": "human_confirmation"},
                event_message="Transformation execution failed",
            )
            logger.exception("Execution for run %s failed", session.run_id)
            raise

    def _execution_for_result(self, execution: Mapping[str, Any]) -> _ExecutionSession:
        execution_id = str(execution.get("execution_id") or "")
        with self._lock:
            session = self._executions.get(execution_id)
        if session is None:
            raise ConversionServiceError(
                "The in-memory result is no longer available. Re-run the confirmed plan before export."
            )
        return session

    def _save_workflow(self, execution: _ExecutionSession) -> tuple[str, int]:
        analysis = execution.approved_plan
        source_schema = analysis["source_schema"]
        target_schema = analysis["target_schema"]
        recommendations = self.repository.recommend_workflows(
            source_schema, target_schema, limit=1, min_similarity=0.999999
        )
        mappings = analysis.get("mappings", [])
        operations = analysis.get("operations", [])
        validation_rules = analysis.get("validation_rules", [])
        dynamic_code = str(analysis.get("dynamic_code") or "")
        metadata = {
            "planner_version": analysis.get("planner_version"),
            "prompt_version": analysis.get("prompt_version"),
            "source_sheet": execution.analysis_session.source_sheet,
            "target_sheet": execution.analysis_session.target_sheet,
        }
        if recommendations:
            existing = self.repository.get_workflow(
                recommendations[0].workflow_id, version=recommendations[0].version
            )
            if (
                existing.mappings == mappings
                and existing.operations == operations
                and existing.validation_rules == validation_rules
                and existing.dynamic_code == dynamic_code
            ):
                return existing.workflow_id, existing.version
            version = self.repository.add_workflow_version(
                existing.workflow_id,
                mappings=mappings,
                operations=operations,
                validation_rules=validation_rules,
                dynamic_code=dynamic_code,
                agent_metadata=metadata,
                source_schema=source_schema,
                target_schema=target_schema,
                instruction=str(analysis.get("instruction") or ""),
            )
            return version.workflow_id, version.version
        target_name = Path(str(analysis.get("target_path") or "target")).stem
        workflow = self.repository.create_workflow(
            name=f"{target_name} conversion",
            source_schema=source_schema,
            target_schema=target_schema,
            mappings=mappings,
            operations=operations,
            validation_rules=validation_rules,
            dynamic_code=dynamic_code,
            instruction=str(analysis.get("instruction") or ""),
            agent_metadata=metadata,
        )
        return workflow.workflow_id, workflow.version

    def export(
        self,
        execution: dict[str, Any],
        output_path: str,
        *,
        encoding: str = "target",
        delimiter: str | None = None,
        overwrite: bool = False,
    ) -> str:
        session = self._execution_for_result(execution)
        if not session.execution.get("success"):
            raise InvalidExecutionError(
                "Export is blocked because Validation contains errors"
            )
        output = Path(output_path).expanduser().resolve(strict=False)
        analysis = session.analysis_session
        if _sha256(analysis.source.source_path) != analysis.source.sha256:
            raise ConversionServiceError(
                "The source file changed after execution. Export was stopped to preserve audit integrity."
            )
        if _sha256(analysis.target.source_path) != analysis.target.sha256:
            raise ConversionServiceError(
                "The target template changed after execution. Export was stopped to preserve audit integrity."
            )
        source_paths = [analysis.source.source_path, analysis.target.source_path]
        extension = output.suffix.casefold()
        if extension not in {".xlsx", ".xls", ".csv"}:
            raise ConversionServiceError(
                "Export requires an output extension of .xlsx, .xls, or .csv"
            )
        if output in {path.resolve(strict=False) for path in source_paths}:
            raise ConversionServiceError(
                "The output path cannot be the source file or target template"
            )
        if output.exists() and not output.is_file():
            raise ConversionServiceError("The output path exists and is not a regular file")
        if output.exists() and not overwrite:
            raise FileExistsError(f"Output already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        staged_output = output.with_name(
            f".{output.stem}.{uuid4().hex}.service-stage{extension}"
        )
        backup_output = output.with_name(
            f".{output.name}.{uuid4().hex}.service-backup"
        )
        backup_active = False
        committed = False

        def cleanup_file(path: Path) -> None:
            try:
                if path.exists() and path.is_file():
                    path.unlink()
            except OSError:
                logger.warning("Could not clean export transaction file %s", path.name)

        def assert_inputs_unchanged(phase: str) -> None:
            if _sha256(analysis.source.source_path) != analysis.source.sha256:
                raise ConversionServiceError(
                    f"The source file changed {phase}. No untrusted output was committed; re-run Analyze."
                )
            if _sha256(analysis.target.source_path) != analysis.target.sha256:
                raise ConversionServiceError(
                    f"The target template changed {phase}. No untrusted output was committed; re-run Analyze."
                )

        if extension == ".csv":
            data: pd.DataFrame | Mapping[str, pd.DataFrame] = session.dataframe
        else:
            frames: "OrderedDict[str, pd.DataFrame]" = OrderedDict(
                (name, sheet.dataframe.copy(deep=True))
                for name, sheet in analysis.target.sheets.items()
            )
            frames[analysis.target_sheet] = session.dataframe.copy(deep=True)
            data = frames
        try:
            self.repository.update_run(
                session.run_id,
                status="exporting",
                current_stage="export",
                progress=0.95,
                event_message="Atomic export and reopen verification started",
            )
            resolved_encoding = (
                analysis.target.encoding or "utf-8-sig"
                if not encoding or encoding.casefold() == "target"
                else encoding
            )
            resolved_delimiter = delimiter or analysis.target.delimiter or ","
            target_sheet_data = analysis.target.get_sheet(analysis.target_sheet)
            if (
                extension == ".csv"
                and analysis.target.source_path.suffix.casefold() == ".csv"
                and hasattr(self.exporter, "export_to_csv_template")
            ):
                export_result = self.exporter.export_to_csv_template(
                    session.dataframe,
                    analysis.target.source_path,
                    staged_output,
                    header_row=target_sheet_data.header_row,
                    template_encoding=analysis.target.encoding or "utf-8-sig",
                    template_delimiter=analysis.target.delimiter or ",",
                    encoding=resolved_encoding,
                    delimiter=resolved_delimiter,
                    source_paths=source_paths,
                    overwrite=False,
                    verify=True,
                    sheet_name=analysis.target_sheet,
                )
            elif (
                extension == ".xlsx"
                and analysis.target.source_path.suffix.casefold() == ".xlsx"
                and hasattr(self.exporter, "export_to_xlsx_template")
            ):
                export_result = self.exporter.export_to_xlsx_template(
                    session.dataframe,
                    analysis.target.source_path,
                    staged_output,
                    sheet_name=analysis.target_sheet,
                    header_row=target_sheet_data.header_row,
                    source_paths=source_paths,
                    overwrite=False,
                    verify=True,
                )
            else:
                export_result = self.exporter.export(
                    data,
                    staged_output,
                    source_paths=source_paths,
                    overwrite=False,
                    encoding=resolved_encoding,
                    delimiter=resolved_delimiter,
                    include_header=target_sheet_data.header_row is not None,
                    verify=True,
                    default_sheet_name=analysis.target_sheet,
                )
            assert_inputs_unchanged("during export")
            if output.exists():
                if not overwrite:
                    raise FileExistsError(
                        f"Output was created by another process during export: {output}"
                    )
                os.replace(output, backup_output)
                backup_active = True
            try:
                os.replace(staged_output, output)
                committed = True
                assert_inputs_unchanged("while the verified output was committed")
            except Exception:
                if committed:
                    cleanup_file(output)
                    committed = False
                if backup_active and backup_output.exists():
                    os.replace(backup_output, output)
                    backup_active = False
                raise
            if backup_active:
                cleanup_file(backup_output)
                backup_active = False
            export_result.path = output
            export_result.size_bytes = output.stat().st_size
            export_result.sha256 = _sha256(output)
            workflow_id, workflow_version = self._save_workflow(session)
            self.repository.update_run(
                session.run_id,
                status="completed",
                current_stage="completed",
                progress=1.0,
                output_path=export_result.path,
                workflow_id=workflow_id,
                workflow_version=workflow_version,
                execution={
                    **session.execution,
                    "export": export_result.to_dict(),
                },
                recovery={"can_retry": False},
                event_message="Export reopened successfully and workflow memory was saved",
            )
            logger.info("Run %s exported to %s", session.run_id, export_result.path)
            return str(export_result.path)
        except Exception as exc:
            cleanup_file(staged_output)
            if backup_active and backup_output.exists() and not output.exists():
                try:
                    os.replace(backup_output, output)
                    backup_active = False
                except OSError:
                    logger.exception("Failed to restore the previous export output")
            if backup_active:
                logger.error(
                    "Previous output could not be restored automatically; recovery copy retained at %s",
                    backup_output,
                )
            self.repository.update_run(
                session.run_id,
                status="failed",
                current_stage="export_failed",
                error={"type": type(exc).__name__, "message": str(exc)},
                recovery={"can_retry": True, "stage": "export"},
                event_message="Export failed",
            )
            logger.exception("Export for run %s failed", session.run_id)
            raise


__all__ = [
    "ConfirmationRequiredError",
    "ConversionService",
    "ConversionServiceError",
    "InvalidExecutionError",
    "compute_plan_digest",
]
