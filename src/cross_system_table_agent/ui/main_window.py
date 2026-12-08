"""Production desktop window for the spreadsheet conversion agent."""

from __future__ import annotations

import json
import hashlib
import inspect
import logging
from copy import deepcopy
from pathlib import Path
from datetime import UTC, datetime
from typing import Any, Iterable, Mapping, Sequence

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QCloseEvent, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QDoubleSpinBox,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
    QInputDialog,
)

from cross_system_table_agent.storage import SecretStore, WorkflowRepository

from .contracts import ConversionService
from .worker import WorkerFailure, WorkerManager


MAPPING_CONFIDENCE_THRESHOLD = 0.75
MIN_MAPPING_CONFIDENCE_THRESHOLD = 0.50
SUPPORTED_INPUT_SUFFIXES = {".xlsx", ".xls", ".csv"}
logger = logging.getLogger(__name__)


def _dynamic_code_sha256(code: Any) -> str | None:
    text = str(code or "")
    return hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None


def _fallback_plan_digest(plan: Mapping[str, Any]) -> str:
    payload = {
        key: plan.get(key)
        for key in ("mappings", "operations", "validation_rules", "dynamic_code", "issues")
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _is_reject_decision(value: Any) -> bool:
    if value is False:
        return True
    return str(value or "").strip().casefold() in {
        "reject",
        "rejected",
        "deny",
        "denied",
        "block",
        "blocked",
        "拒绝",
    }


def _pick(mapping: Mapping[str, Any], *keys: str, default: Any = "") -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _confidence(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if result > 1 and result <= 100:
        result /= 100
    return max(0.0, min(1.0, result))


def _display(value: Any, *, limit: int = 500) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    elif isinstance(value, (dict, list, tuple, set)):
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        except TypeError:
            text = str(value)
    else:
        text = str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _json_text(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, indent=2, default=str)
    except TypeError:
        return str(value)


def _mapping_list(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [dict(item) for item in value if isinstance(item, Mapping)]
    if isinstance(value, Mapping):
        result: list[dict[str, Any]] = []
        for source, target in value.items():
            if isinstance(target, Mapping):
                row = dict(target)
                row.setdefault("source", source)
            else:
                row = {"source": source, "target": target, "confidence": 1.0}
            result.append(row)
        return result
    return []


def _row_dicts(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        for key in ("rows", "records", "data", "preview"):
            nested = value.get(key)
            if isinstance(nested, list):
                return [dict(row) for row in nested if isinstance(row, Mapping)]
        if all(not isinstance(item, (Mapping, list, tuple)) for item in value.values()):
            return [dict(value)]
    if isinstance(value, list):
        return [dict(row) for row in value if isinstance(row, Mapping)]
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            records = to_dict(orient="records")
        except TypeError:
            records = to_dict()
        return _row_dicts(records)
    return []


class MainWindow(QMainWindow):
    """End-to-end desktop workflow with injectable synchronous core service."""

    def __init__(
        self,
        service: ConversionService,
        repository: WorkflowRepository | None = None,
        secret_store: SecretStore | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.service = service
        self.repository = repository or WorkflowRepository()
        self.secret_store = secret_store or SecretStore()
        self._service_owns_run_history = getattr(service, "repository", None) is self.repository
        self.worker_manager = WorkerManager(self)
        self.current_analysis: dict[str, Any] | None = None
        self.current_execution: dict[str, Any] | None = None
        self.current_run_id: str | None = None
        self.applied_workflow_id: str | None = None
        self.applied_workflow_version: int | None = None
        self._message_boxes: list[QMessageBox] = []
        self._busy_label = ""

        self.setObjectName("main_window")
        self.setWindowTitle("跨系统表格数据转换智能体")
        self.resize(1360, 900)
        self.setMinimumSize(1080, 720)
        self._build_ui()
        self._apply_style()
        try:
            interrupted = self.repository.reconcile_incomplete_runs()
            if interrupted:
                self._append_log(
                    "WARNING",
                    f"检测到 {len(interrupted)} 个上次异常中断的任务，已转为可恢复状态。",
                )
        except Exception as exc:
            self._append_log("ERROR", f"启动任务恢复检查失败：{exc}")
        self._load_settings()
        self._update_execution_readiness()
        QTimer.singleShot(0, self.refresh_history)

    # ----- UI construction -------------------------------------------------

    def _build_ui(self) -> None:
        root = QWidget(self)
        root.setObjectName("app_root")
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(20, 16, 20, 18)
        root_layout.setSpacing(12)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("跨系统表格数据转换智能体")
        title.setObjectName("app_title")
        subtitle = QLabel("Schema 分析 · 语义映射 · 安全转换 · Validation · Diff · Workflow Memory")
        subtitle.setObjectName("app_subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch(1)
        self.global_status_label = QLabel("就绪")
        self.global_status_label.setObjectName("status_pill")
        header.addWidget(self.global_status_label, alignment=Qt.AlignmentFlag.AlignTop)
        root_layout.addLayout(header)

        self.main_tabs = QTabWidget()
        self.main_tabs.setObjectName("main_tabs")
        self.conversion_page = self._build_conversion_page()
        self.history_page = self._build_history_page()
        self.settings_page = self._build_settings_page()
        self.main_tabs.addTab(self.conversion_page, "转换任务")
        self.main_tabs.addTab(self.history_page, "任务历史与恢复")
        self.main_tabs.addTab(self.settings_page, "LLM 设置")
        root_layout.addWidget(self.main_tabs, 1)

        bottom = QHBoxLayout()
        self.task_status_label = QLabel("请选择源文件与目标模板")
        self.task_status_label.setObjectName("task_status")
        self.task_progress = QProgressBar()
        self.task_progress.setObjectName("task_progress")
        self.task_progress.setRange(0, 100)
        self.task_progress.setValue(0)
        self.task_progress.setTextVisible(False)
        self.task_progress.setMaximumWidth(260)
        bottom.addWidget(self.task_status_label, 1)
        bottom.addWidget(self.task_progress)
        root_layout.addLayout(bottom)

        self.setCentralWidget(root)
        self.worker_manager.active_count_changed.connect(self._active_tasks_changed)

    def _build_conversion_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.setSpacing(12)

        input_group = QGroupBox("1. 输入文件与转换要求")
        input_group.setObjectName("card")
        input_grid = QGridLayout(input_group)
        input_grid.setColumnStretch(1, 1)
        input_grid.setColumnStretch(4, 1)

        self.source_path_edit = QLineEdit()
        self.source_path_edit.setObjectName("source_path_edit")
        self.source_path_edit.setClearButtonEnabled(True)
        self.source_browse_button = QPushButton("选择源文件")
        self.source_browse_button.setObjectName("source_browse_button")
        self.source_sheet_edit = QLineEdit()
        self.source_sheet_edit.setObjectName("source_sheet_edit")
        self.source_sheet_edit.setPlaceholderText("留空由 Agent 判断")
        self.target_path_edit = QLineEdit()
        self.target_path_edit.setObjectName("target_path_edit")
        self.target_path_edit.setClearButtonEnabled(True)
        self.target_browse_button = QPushButton("选择目标模板")
        self.target_browse_button.setObjectName("target_browse_button")
        self.target_sheet_edit = QLineEdit()
        self.target_sheet_edit.setObjectName("target_sheet_edit")
        self.target_sheet_edit.setPlaceholderText("留空由 Agent 判断")
        self.source_header_row_combo = QComboBox()
        self.source_header_row_combo.setObjectName("source_header_row_combo")
        self.source_header_row_combo.setEditable(True)
        self.source_header_row_combo.addItems(["auto", "none", "1"])
        self.source_header_row_combo.setCurrentText("auto")
        self.target_header_row_combo = QComboBox()
        self.target_header_row_combo.setObjectName("target_header_row_combo")
        self.target_header_row_combo.setEditable(True)
        self.target_header_row_combo.addItems(["auto", "none", "1"])
        self.target_header_row_combo.setCurrentText("auto")
        self.instruction_edit = QPlainTextEdit()
        self.instruction_edit.setObjectName("instruction_edit")
        self.instruction_edit.setMinimumHeight(84)
        self.instruction_edit.setMaximumHeight(116)
        self.instruction_edit.setPlaceholderText(
            "用自然语言说明筛选、字段含义、日期/枚举格式、异常处理与目标系统约束。"
        )

        input_grid.addWidget(QLabel("源 Excel / CSV"), 0, 0)
        input_grid.addWidget(self.source_path_edit, 0, 1)
        input_grid.addWidget(self.source_browse_button, 0, 2)
        input_grid.addWidget(QLabel("源 Sheet（可选）"), 1, 0)
        input_grid.addWidget(self.source_sheet_edit, 1, 1, 1, 2)
        input_grid.addWidget(QLabel("目标系统模板"), 0, 3)
        input_grid.addWidget(self.target_path_edit, 0, 4)
        input_grid.addWidget(self.target_browse_button, 0, 5)
        input_grid.addWidget(QLabel("目标 Sheet（可选）"), 1, 3)
        input_grid.addWidget(self.target_sheet_edit, 1, 4, 1, 2)
        input_grid.addWidget(QLabel("源 Header 行"), 2, 0)
        input_grid.addWidget(self.source_header_row_combo, 2, 1, 1, 2)
        input_grid.addWidget(QLabel("目标 Header 行"), 2, 3)
        input_grid.addWidget(self.target_header_row_combo, 2, 4, 1, 2)
        input_grid.addWidget(QLabel("转换要求"), 3, 0, alignment=Qt.AlignmentFlag.AlignTop)
        input_grid.addWidget(self.instruction_edit, 3, 1, 1, 5)

        self.source_browse_button.clicked.connect(self._browse_source)
        self.target_browse_button.clicked.connect(self._browse_target)
        self.source_path_edit.textChanged.connect(self._inputs_changed)
        self.target_path_edit.textChanged.connect(self._inputs_changed)
        self.source_sheet_edit.textChanged.connect(self._inputs_changed)
        self.target_sheet_edit.textChanged.connect(self._inputs_changed)
        self.instruction_edit.textChanged.connect(self._inputs_changed)
        self.source_header_row_combo.currentTextChanged.connect(self._inputs_changed)
        self.target_header_row_combo.currentTextChanged.connect(self._inputs_changed)
        layout.addWidget(input_group)

        action_bar = QHBoxLayout()
        self.analyze_button = QPushButton("分析 Schema 并生成计划")
        self.analyze_button.setObjectName("analyze_button")
        self.analyze_button.setProperty("primary", True)
        self.execute_button = QPushButton("执行已确认计划")
        self.execute_button.setObjectName("execute_button")
        self.execute_button.setProperty("primary", True)
        self.save_workflow_button = QPushButton("保存为 Workflow")
        self.save_workflow_button.setObjectName("save_workflow_button")
        self.save_workflow_button.setEnabled(False)
        action_bar.addWidget(self.analyze_button)
        action_bar.addWidget(self.execute_button)
        action_bar.addWidget(self.save_workflow_button)
        action_bar.addStretch(1)
        self.plan_confirm_checkbox = QCheckBox(
            "我已审阅字段映射、异常决策、Operations 与 Validation Plan"
        )
        self.plan_confirm_checkbox.setObjectName("plan_confirm_checkbox")
        action_bar.addWidget(self.plan_confirm_checkbox)
        layout.addLayout(action_bar)

        self.analyze_button.clicked.connect(self.start_analysis)
        self.execute_button.clicked.connect(self.start_execution)
        self.save_workflow_button.clicked.connect(self._prompt_save_workflow)
        self.plan_confirm_checkbox.stateChanged.connect(self._update_execution_readiness)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)
        self.analysis_tabs = QTabWidget()
        self.analysis_tabs.setObjectName("analysis_tabs")

        self.schema_view = QPlainTextEdit()
        self.schema_view.setObjectName("schema_view")
        self.schema_view.setReadOnly(True)
        self.analysis_tabs.addTab(self.schema_view, "Schema")

        self.mapping_table = QTableWidget(0, 5)
        self.mapping_table.setObjectName("mapping_table")
        self.mapping_table.setHorizontalHeaderLabels(
            ["源字段（可编辑）", "目标字段", "Confidence", "Agent 理由", "人工确认"]
        )
        self.mapping_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.mapping_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.mapping_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.mapping_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.mapping_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.mapping_table.verticalHeader().setVisible(False)
        self.mapping_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.mapping_table.itemChanged.connect(self._update_execution_readiness)
        self.analysis_tabs.addTab(self.mapping_table, "Mapping")

        self.operations_table = QTableWidget(0, 3)
        self.operations_table.setObjectName("operations_table")
        self.operations_table.setHorizontalHeaderLabels(["顺序", "Operation", "参数 / 说明"])
        self.operations_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.operations_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.operations_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.operations_table.verticalHeader().setVisible(False)
        self.operations_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.analysis_tabs.addTab(self.operations_table, "Operations")

        self.validation_plan_view = QPlainTextEdit()
        self.validation_plan_view.setObjectName("validation_plan_view")
        self.validation_plan_view.setReadOnly(True)
        self.analysis_tabs.addTab(self.validation_plan_view, "Validation Plan")

        dynamic_code_widget = QWidget()
        dynamic_code_layout = QVBoxLayout(dynamic_code_widget)
        dynamic_code_layout.setContentsMargins(8, 8, 8, 8)
        dynamic_code_header = QHBoxLayout()
        dynamic_code_header.addWidget(
            QLabel("复杂转换代码只会在 AST 检查通过后进入独立进程 Sandbox。")
        )
        dynamic_code_header.addStretch(1)
        self.dynamic_code_sha_label = QLabel("SHA-256：无")
        self.dynamic_code_sha_label.setObjectName("dynamic_code_sha_label")
        dynamic_code_header.addWidget(self.dynamic_code_sha_label)
        self.dynamic_code_view = QPlainTextEdit()
        self.dynamic_code_view.setObjectName("dynamic_code_view")
        self.dynamic_code_view.setReadOnly(True)
        self.dynamic_code_view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.dynamic_code_view.setFont(QFont("Consolas", 10))
        dynamic_code_layout.addLayout(dynamic_code_header)
        dynamic_code_layout.addWidget(self.dynamic_code_view, 1)
        self.analysis_tabs.addTab(dynamic_code_widget, "Dynamic Code")

        self.issues_table = QTableWidget(0, 6)
        self.issues_table.setObjectName("issues_table")
        self.issues_table.setHorizontalHeaderLabels(
            ["位置", "异常", "Confidence", "建议", "人工决策", "标识"]
        )
        for index in (0, 2, 5):
            self.issues_table.horizontalHeader().setSectionResizeMode(
                index, QHeaderView.ResizeMode.ResizeToContents
            )
        self.issues_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.issues_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.issues_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.issues_table.verticalHeader().setVisible(False)
        self.issues_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.analysis_tabs.addTab(self.issues_table, "异常确认")

        self.validation_table = QTableWidget(0, 4)
        self.validation_table.setObjectName("validation_table")
        self.validation_table.setHorizontalHeaderLabels(["检查项", "结果", "说明", "详情"])
        self.validation_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.validation_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.validation_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.validation_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.validation_table.verticalHeader().setVisible(False)
        self.validation_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.analysis_tabs.addTab(self.validation_table, "Validation")

        self.diff_tree = QTreeWidget()
        self.diff_tree.setObjectName("diff_tree")
        self.diff_tree.setHeaderLabels(["变化类型 / 路径", "值 / 统计"])
        self.diff_tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.diff_tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.analysis_tabs.addTab(self.diff_tree, "Diff")

        self.preview_table = QTableWidget()
        self.preview_table.setObjectName("preview_table")
        self.preview_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.preview_table.setAlternatingRowColors(True)
        self.preview_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.analysis_tabs.addTab(self.preview_table, "预览")

        memory_widget = QWidget()
        memory_layout = QVBoxLayout(memory_widget)
        memory_layout.setContentsMargins(0, 0, 0, 0)
        self.recommendations_table = QTableWidget(0, 5)
        self.recommendations_table.setObjectName("recommendations_table")
        self.recommendations_table.setHorizontalHeaderLabels(
            ["Workflow", "版本", "综合相似度", "源 Schema", "目标 Schema"]
        )
        self.recommendations_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for index in range(1, 5):
            self.recommendations_table.horizontalHeader().setSectionResizeMode(
                index, QHeaderView.ResizeMode.ResizeToContents
            )
        self.recommendations_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.recommendations_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.recommendations_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.apply_workflow_button = QPushButton("应用选中 Workflow（仍需人工确认）")
        self.apply_workflow_button.setObjectName("apply_workflow_button")
        self.apply_workflow_button.clicked.connect(self.apply_selected_workflow)
        memory_layout.addWidget(self.recommendations_table, 1)
        memory_layout.addWidget(self.apply_workflow_button, alignment=Qt.AlignmentFlag.AlignRight)
        self.analysis_tabs.addTab(memory_widget, "Workflow Memory")
        splitter.addWidget(self.analysis_tabs)

        export_group = QGroupBox("3. 安全导出（源文件与模板始终只读）")
        export_group.setObjectName("card")
        export_layout = QGridLayout(export_group)
        self.output_path_edit = QLineEdit()
        self.output_path_edit.setObjectName("output_path_edit")
        self.output_path_edit.setClearButtonEnabled(True)
        self.output_browse_button = QPushButton("选择输出位置")
        self.output_browse_button.setObjectName("output_browse_button")
        self.output_encoding_combo = QComboBox()
        self.output_encoding_combo.setObjectName("output_encoding_combo")
        self.output_encoding_combo.addItem("与目标模板一致", "target")
        self.output_encoding_combo.addItem("UTF-8 with BOM", "utf-8-sig")
        self.output_encoding_combo.addItem("UTF-8", "utf-8")
        self.output_encoding_combo.addItem("GBK / CP936", "gbk")
        self.output_delimiter_combo = QComboBox()
        self.output_delimiter_combo.setObjectName("output_delimiter_combo")
        self.output_delimiter_combo.addItem("与目标模板一致", "target")
        self.output_delimiter_combo.addItem("逗号 ,", ",")
        self.output_delimiter_combo.addItem("分号 ;", ";")
        self.output_delimiter_combo.addItem("制表符 TAB", "\t")
        self.output_delimiter_combo.addItem("竖线 |", "|")
        self.export_button = QPushButton("验证后导出")
        self.export_button.setObjectName("export_button")
        self.export_button.setProperty("primary", True)
        export_layout.addWidget(QLabel("输出文件"), 0, 0)
        export_layout.addWidget(self.output_path_edit, 0, 1)
        export_layout.addWidget(self.output_browse_button, 0, 2)
        export_layout.addWidget(QLabel("CSV 编码"), 0, 3)
        export_layout.addWidget(self.output_encoding_combo, 0, 4)
        export_layout.addWidget(QLabel("CSV 分隔符"), 0, 5)
        export_layout.addWidget(self.output_delimiter_combo, 0, 6)
        export_layout.addWidget(self.export_button, 0, 7)
        self.output_browse_button.clicked.connect(self._browse_output)
        self.output_path_edit.textChanged.connect(self._update_execution_readiness)
        self.export_button.clicked.connect(self.start_export)
        splitter.addWidget(export_group)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        layout.addWidget(splitter, 1)
        return page

    def _build_history_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 12, 0, 0)
        toolbar = QHBoxLayout()
        info = QLabel("每个阶段、错误详情与恢复上下文均持久化到本机 SQLite。")
        toolbar.addWidget(info)
        toolbar.addStretch(1)
        self.history_refresh_button = QPushButton("刷新")
        self.history_refresh_button.setObjectName("history_refresh_button")
        self.history_resume_button = QPushButton("载入 / 恢复选中任务")
        self.history_resume_button.setObjectName("history_resume_button")
        self.history_resume_button.setEnabled(False)
        toolbar.addWidget(self.history_refresh_button)
        toolbar.addWidget(self.history_resume_button)
        layout.addLayout(toolbar)

        self.history_table = QTableWidget(0, 8)
        self.history_table.setObjectName("history_table")
        self.history_table.setHorizontalHeaderLabels(
            ["更新时间", "状态", "阶段", "源文件", "目标模板", "输出", "错误", "任务 ID"]
        )
        self.history_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.history_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.history_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        for index in (3, 4, 5, 6):
            self.history_table.horizontalHeader().setSectionResizeMode(index, QHeaderView.ResizeMode.Stretch)
        self.history_table.horizontalHeader().setSectionResizeMode(7, QHeaderView.ResizeMode.ResizeToContents)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.history_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.history_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(self.history_table, 1)

        self.history_refresh_button.clicked.connect(self.refresh_history)
        self.history_resume_button.clicked.connect(self.resume_selected_run)
        self.history_table.itemSelectionChanged.connect(
            lambda: self.history_resume_button.setEnabled(bool(self.history_table.selectedItems()))
        )
        self.history_table.itemDoubleClicked.connect(lambda _item: self.resume_selected_run())
        return page

    def _build_settings_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.setSpacing(12)

        group = QGroupBox("真实 LLM 连接")
        group.setObjectName("card")
        form = QFormLayout(group)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setObjectName("api_key_edit")
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("输入后由 Windows 安全凭据存储保存")
        self.base_url_edit = QLineEdit()
        self.base_url_edit.setObjectName("base_url_edit")
        self.base_url_edit.setPlaceholderText("例如兼容 OpenAI API 的 HTTPS Base URL")
        self.model_edit = QLineEdit()
        self.model_edit.setObjectName("model_edit")
        self.model_edit.setPlaceholderText("填写服务端实际可用的模型标识")
        self.timeout_spin = QSpinBox()
        self.timeout_spin.setObjectName("llm_timeout_spin")
        self.timeout_spin.setRange(5, 600)
        self.timeout_spin.setSuffix(" 秒")
        self.confidence_threshold_spin = QDoubleSpinBox()
        self.confidence_threshold_spin.setObjectName("confidence_threshold_spin")
        self.confidence_threshold_spin.setRange(MIN_MAPPING_CONFIDENCE_THRESHOLD, 1.0)
        self.confidence_threshold_spin.setSingleStep(0.05)
        self.confidence_threshold_spin.setDecimals(2)
        self.secret_backend_label = QLabel()
        self.secret_backend_label.setObjectName("secret_backend_label")
        self.secret_backend_label.setWordWrap(True)
        form.addRow("API Key", self.api_key_edit)
        form.addRow("Base URL", self.base_url_edit)
        form.addRow("Model", self.model_edit)
        form.addRow("请求超时", self.timeout_spin)
        form.addRow("人工确认阈值", self.confidence_threshold_spin)
        form.addRow("凭据存储", self.secret_backend_label)
        layout.addWidget(group)

        buttons = QHBoxLayout()
        self.save_settings_button = QPushButton("保存设置")
        self.save_settings_button.setObjectName("save_settings_button")
        self.clear_api_key_button = QPushButton("清除 API Key")
        self.clear_api_key_button.setObjectName("clear_api_key_button")
        self.test_connection_button = QPushButton("测试真实连接")
        self.test_connection_button.setObjectName("test_connection_button")
        self.test_connection_button.setProperty("primary", True)
        buttons.addWidget(self.save_settings_button)
        buttons.addWidget(self.clear_api_key_button)
        buttons.addStretch(1)
        buttons.addWidget(self.test_connection_button)
        layout.addLayout(buttons)

        self.connection_result_view = QPlainTextEdit()
        self.connection_result_view.setObjectName("connection_result_view")
        self.connection_result_view.setReadOnly(True)
        self.connection_result_view.setMaximumHeight(220)
        layout.addWidget(QLabel("连接诊断"))
        layout.addWidget(self.connection_result_view)

        self.log_view = QPlainTextEdit()
        self.log_view.setObjectName("log_view")
        self.log_view.setReadOnly(True)
        layout.addWidget(QLabel("本次应用日志"))
        layout.addWidget(self.log_view, 1)

        self.save_settings_button.clicked.connect(self.save_settings)
        self.clear_api_key_button.clicked.connect(self.clear_api_key)
        self.test_connection_button.clicked.connect(self.start_connection_test)
        return page

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QWidget#app_root { background: #f4f7fb; color: #172033; }
            QLabel#app_title { font-size: 24px; font-weight: 700; color: #0f1d35; }
            QLabel#app_subtitle { color: #667085; }
            QLabel#status_pill { background: #e8f1ff; color: #155eef; border-radius: 12px;
                                 padding: 6px 12px; font-weight: 600; }
            QGroupBox#card { background: white; border: 1px solid #dfe5ee; border-radius: 10px;
                             margin-top: 12px; padding: 12px; font-weight: 600; }
            QGroupBox#card::title { subcontrol-origin: margin; left: 14px; padding: 0 6px; }
            QLineEdit, QPlainTextEdit, QTableWidget, QTreeWidget, QComboBox {
                background: white; border: 1px solid #cfd7e5; border-radius: 6px;
                selection-background-color: #dbe9ff; padding: 5px;
            }
            QTableWidget { padding: 0; gridline-color: #e7ebf1; }
            QHeaderView::section { background: #eef2f8; color: #344054; padding: 7px;
                                   border: none; border-right: 1px solid #dfe5ee;
                                   border-bottom: 1px solid #dfe5ee; font-weight: 600; }
            QPushButton { background: #ffffff; border: 1px solid #bfc9d8; border-radius: 6px;
                          padding: 7px 12px; }
            QPushButton:hover { border-color: #4676d7; color: #174ea6; }
            QPushButton[primary="true"] { background: #1f5fd1; color: white; border-color: #1f5fd1;
                                           font-weight: 600; }
            QPushButton[primary="true"]:disabled { background: #9eb5dc; color: #edf2fa;
                                                    border-color: #9eb5dc; }
            QPushButton:disabled { color: #98a2b3; background: #f2f4f7; }
            QTabWidget::pane { border: 1px solid #dfe5ee; background: white; border-radius: 8px; }
            QTabBar::tab { background: #e9eef6; padding: 8px 14px; margin-right: 2px; }
            QTabBar::tab:selected { background: white; color: #155eef; font-weight: 600; }
            QProgressBar { background: #e5eaf2; border: none; border-radius: 3px; height: 6px; }
            QProgressBar::chunk { background: #2e6bd4; border-radius: 3px; }
            """
        )

    # ----- Inputs and settings --------------------------------------------

    def _browse_source(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择源数据文件", "", "表格文件 (*.xlsx *.xls *.csv)"
        )
        if path:
            self.source_path_edit.setText(path)

    def _browse_target(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择目标系统模板", "", "表格文件 (*.xlsx *.xls *.csv)"
        )
        if path:
            self.target_path_edit.setText(path)

    def _browse_output(self) -> None:
        suggested = self.output_path_edit.text().strip() or self._default_output_path()
        path, _ = QFileDialog.getSaveFileName(
            self,
            "选择导出位置",
            suggested,
            "Excel 工作簿 (*.xlsx);;Excel 97-2003 (*.xls);;CSV 文件 (*.csv)",
        )
        if path:
            self.output_path_edit.setText(path)

    @staticmethod
    def _parse_header_row(value: str) -> str | int | None:
        text = value.strip().casefold()
        if text in {"", "auto", "自动"}:
            return "auto"
        if text in {"none", "no", "无", "无表头", "headerless"}:
            return None
        try:
            one_based = int(text)
        except ValueError as exc:
            raise ValueError("Header 行必须是 auto、none 或从 1 开始的行号") from exc
        if one_based < 1:
            raise ValueError("Header 行号必须从 1 开始")
        return one_based - 1

    @staticmethod
    def _header_row_text(value: Any) -> str:
        if value is None:
            return "none"
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value + 1)
        return "auto"

    @staticmethod
    def _supported_kwargs(function: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Pass new optional UI fields while remaining compatible with older services."""

        try:
            signature = inspect.signature(function)
        except (TypeError, ValueError):
            return kwargs
        if any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        ):
            return kwargs
        return {key: value for key, value in kwargs.items() if key in signature.parameters}

    def _call_analyze_service(
        self,
        source_path: str,
        target_path: str,
        instruction: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self.service.analyze(
            source_path,
            target_path,
            instruction,
            **self._supported_kwargs(self.service.analyze, kwargs),
        )

    def _inputs_changed(self) -> None:
        if self.current_analysis is not None:
            self.current_analysis = None
            self.current_execution = None
            self.current_run_id = None
            self.plan_confirm_checkbox.setChecked(False)
            self.task_status_label.setText("输入已变化，请重新分析")
        self._update_execution_readiness()

    def _load_settings(self) -> None:
        self.base_url_edit.setText(str(self.repository.get_setting("llm_base_url", "") or ""))
        self.model_edit.setText(str(self.repository.get_setting("llm_model", "") or ""))
        self.timeout_spin.setValue(int(self.repository.get_setting("llm_timeout", 60) or 60))
        raw_threshold = self.repository.get_setting(
            "confidence_threshold", MAPPING_CONFIDENCE_THRESHOLD
        )
        try:
            threshold = float(raw_threshold)
        except (TypeError, ValueError):
            threshold = MAPPING_CONFIDENCE_THRESHOLD
        self.confidence_threshold_spin.setValue(
            min(1.0, max(MIN_MAPPING_CONFIDENCE_THRESHOLD, threshold))
        )
        try:
            has_key = self.secret_store.has_api_key()
        except Exception as exc:
            has_key = False
            self._append_log("ERROR", f"读取安全凭据失败：{exc}")
        if has_key:
            self.api_key_edit.setPlaceholderText("API Key 已安全保存；留空表示保留现有值")
        status = self.secret_store.status
        message = f"{status.backend}；{'持久化' if status.persistent else '仅本次会话'}"
        if status.warning:
            message += f"。{status.warning}"
        self.secret_backend_label.setText(message)

    def save_settings(self) -> bool:
        base_url = self.base_url_edit.text().strip()
        model = self.model_edit.text().strip()
        api_key = self.api_key_edit.text().strip()
        try:
            self.repository.set_setting("llm_base_url", base_url)
            self.repository.set_setting("llm_model", model)
            self.repository.set_setting("llm_timeout", self.timeout_spin.value())
            self.repository.set_setting(
                "confidence_threshold", self.confidence_threshold_spin.value()
            )
            if api_key:
                self.secret_store.set_api_key(api_key)
                self.api_key_edit.clear()
                self.api_key_edit.setPlaceholderText(
                    "API Key 已安全保存；留空表示保留现有值"
                )
        except Exception as exc:
            self._notify("error", "设置保存失败", str(exc))
            return False
        self._append_log("INFO", "LLM 设置已保存（API Key 未写入 SQLite）")
        self.global_status_label.setText("设置已保存")
        return True

    def clear_api_key(self) -> None:
        try:
            self.secret_store.delete_api_key()
        except Exception as exc:
            self._notify("error", "清除失败", str(exc))
            return
        self.api_key_edit.clear()
        self.api_key_edit.setPlaceholderText("输入后由 Windows 安全凭据存储保存")
        self.connection_result_view.setPlainText("API Key 已从安全凭据存储中移除。")
        self._append_log("INFO", "API Key 已清除")

    def _settings_payload(self) -> dict[str, Any]:
        entered_key = self.api_key_edit.text().strip()
        api_key = entered_key or self.secret_store.get_api_key() or ""
        return {
            "api_key": api_key,
            "base_url": self.base_url_edit.text().strip(),
            "model": self.model_edit.text().strip(),
            "timeout": self.timeout_spin.value(),
            "confidence_threshold": self.confidence_threshold_spin.value(),
        }

    def start_connection_test(self) -> None:
        if self.worker_manager.has_active_tasks:
            self._notify("warning", "任务进行中", "请等待当前后台任务完成后再测试连接。")
            return
        try:
            settings = self._settings_payload()
        except Exception as exc:
            self._notify("error", "无法读取安全凭据", str(exc))
            return
        missing = [key for key in ("api_key", "base_url", "model") if not settings[key]]
        if missing:
            self._notify("warning", "连接参数不完整", "请填写 API Key、Base URL 和 Model。")
            return
        if not self.save_settings():
            return
        self._begin_busy("正在测试真实 LLM 连接…")
        self.connection_result_view.setPlainText("正在连接服务端并验证模型响应…")
        self.worker_manager.submit(
            self.service.test_connection,
            settings,
            on_result=self._connection_test_finished,
            on_error=lambda failure: self._task_failed("connection", failure),
            on_finished=self._end_busy,
        )

    def _connection_test_finished(self, result: Any) -> None:
        if not isinstance(result, Mapping):
            self._task_failed(
                "connection",
                WorkerFailure("InvalidServiceResponse", "连接测试必须返回 dict", repr(result)),
            )
            return
        self.connection_result_view.setPlainText(_json_text(dict(result)))
        success = bool(result.get("success", result.get("ok", True)))
        self.global_status_label.setText("连接成功" if success else "连接失败")
        self._append_log("INFO" if success else "ERROR", f"LLM 连接测试结果：{_display(result)}")

    # ----- Analysis / confirmation / execution ----------------------------

    def _validate_input_path(self, path_text: str, label: str) -> Path | None:
        if not path_text.strip():
            self._notify("warning", "输入不完整", f"请选择{label}。")
            return None
        path = Path(path_text).expanduser().resolve()
        if not path.is_file():
            self._notify("warning", "文件不存在", f"{label}不存在：{path}")
            return None
        if path.suffix.casefold() not in SUPPORTED_INPUT_SUFFIXES:
            self._notify("warning", "不支持的文件类型", f"{label}必须是 .xlsx、.xls 或 .csv。")
            return None
        return path

    def start_analysis(self) -> None:
        if self.worker_manager.has_active_tasks:
            return
        source = self._validate_input_path(self.source_path_edit.text(), "源文件")
        target = self._validate_input_path(self.target_path_edit.text(), "目标模板")
        if source is None or target is None:
            return
        if source == target:
            self._notify("warning", "文件冲突", "源文件与目标模板不能是同一个文件。")
            return
        instruction = self.instruction_edit.toPlainText().strip()
        if not instruction:
            self._notify("warning", "缺少转换要求", "请用自然语言描述转换要求。")
            return
        try:
            source_header_row = self._parse_header_row(
                self.source_header_row_combo.currentText()
            )
            target_header_row = self._parse_header_row(
                self.target_header_row_combo.currentText()
            )
        except ValueError as exc:
            self._notify("warning", "Header 行设置无效", str(exc))
            return

        recovery = {
            "stage": "analysis",
            "source_path": str(source),
            "target_path": str(target),
            "instruction": instruction,
            "source_sheet": self.source_sheet_edit.text().strip() or None,
            "target_sheet": self.target_sheet_edit.text().strip() or None,
            "source_header_row": source_header_row,
            "target_header_row": target_header_row,
        }
        if self._service_owns_run_history:
            # The production service persists every internal stage itself.  Avoid
            # creating a duplicate UI-only run for the same conversion.
            self.current_run_id = None
        else:
            try:
                run = self.repository.create_run(
                    source_path=source,
                    target_path=target,
                    instruction=instruction,
                    status="analyzing",
                    current_stage="schema_analysis",
                    recovery=recovery,
                )
            except Exception as exc:
                self._notify("error", "无法创建任务记录", str(exc))
                return
            self.current_run_id = run.id
        self.current_analysis = None
        self.current_execution = None
        self.applied_workflow_id = None
        self.applied_workflow_version = None
        self.plan_confirm_checkbox.setChecked(False)
        self._clear_results()
        self._begin_busy("Agent 正在分析 Source / Target Schema 并规划转换…")
        self.worker_manager.submit(
            self._call_analyze_service,
            str(source),
            str(target),
            instruction,
            source_sheet=self.source_sheet_edit.text().strip() or None,
            target_sheet=self.target_sheet_edit.text().strip() or None,
            source_header_row=source_header_row,
            target_header_row=target_header_row,
            on_result=self._analysis_finished,
            on_error=lambda failure: self._task_failed("analysis", failure),
            on_finished=self._end_busy,
        )

    def _analysis_finished(self, result: Any) -> None:
        try:
            analysis = self._validate_analysis_result(result)
            analysis.setdefault(
                "source_header_row",
                self._parse_header_row(self.source_header_row_combo.currentText()),
            )
            analysis.setdefault(
                "target_header_row",
                self._parse_header_row(self.target_header_row_combo.currentText()),
            )
            self.current_analysis = analysis
            service_run_id = str(analysis.get("run_id") or "").strip()
            if self._service_owns_run_history and service_run_id:
                self.current_run_id = service_run_id
            self._render_analysis(analysis)
            needs_confirmation = self._analysis_needs_confirmation(analysis)
            status = "awaiting_confirmation" if needs_confirmation else "planned"
            if self.current_run_id:
                recovery = {
                    "stage": "confirmation",
                    "analysis": analysis,
                    "source_path": self.source_path_edit.text(),
                    "target_path": self.target_path_edit.text(),
                    "instruction": self.instruction_edit.toPlainText(),
                    "source_header_row": analysis.get("source_header_row", "auto"),
                    "target_header_row": analysis.get("target_header_row", "auto"),
                }
                self.repository.update_run(
                    self.current_run_id,
                    status=status,
                    current_stage="human_confirmation",
                    progress=0.35,
                    analysis=analysis,
                    recovery=recovery,
                    event_message="Agent analysis completed; waiting for plan confirmation",
                )
            self._load_workflow_recommendations()
            self.task_status_label.setText(
                "分析完成：请逐项确认低置信度映射、异常和 Operations Plan"
            )
            self.global_status_label.setText("等待人工确认")
            self.analysis_tabs.setCurrentWidget(self.mapping_table)
            self.output_path_edit.setText(self._default_output_path())
            self._append_log("INFO", "Schema、Mapping 与 Operations Plan 已生成")
        except Exception as exc:
            self._task_failed(
                "analysis",
                WorkerFailure(type(exc).__name__, str(exc), repr(exc)),
            )
        self._update_execution_readiness()

    @staticmethod
    def _validate_analysis_result(result: Any) -> dict[str, Any]:
        if not isinstance(result, Mapping):
            raise TypeError("analyze() 必须返回 dict")
        analysis = dict(result)
        required = ("source_schema", "target_schema", "mappings", "operations")
        missing = [key for key in required if key not in analysis]
        if missing:
            raise ValueError(f"Agent 分析结果缺少字段：{', '.join(missing)}")
        analysis["mappings"] = _mapping_list(analysis.get("mappings"))
        if not isinstance(analysis.get("operations"), list):
            if isinstance(analysis.get("operations"), Mapping):
                analysis["operations"] = [dict(analysis["operations"])]
            else:
                raise ValueError("Agent operations 必须是结构化列表")
        issues = analysis.get("issues", [])
        analysis["issues"] = (
            [dict(item) for item in issues if isinstance(item, Mapping)]
            if isinstance(issues, list)
            else []
        )
        analysis.setdefault("recommendations", [])
        analysis.setdefault("requires_confirmation", False)
        return analysis

    def _analysis_needs_confirmation(self, analysis: Mapping[str, Any]) -> bool:
        if bool(analysis.get("requires_confirmation")) or bool(analysis.get("issues")):
            return True
        return any(
            _confidence(_pick(row, "confidence", default=0.0))
            < self._effective_confidence_threshold()
            or not str(_pick(row, "target", "target_column", "target_field", default="")).strip()
            for row in _mapping_list(analysis.get("mappings"))
        )

    def _effective_confidence_threshold(self) -> float:
        try:
            threshold = float(
                self.repository.get_setting(
                    "confidence_threshold", self.confidence_threshold_spin.value()
                )
            )
        except (TypeError, ValueError):
            threshold = self.confidence_threshold_spin.value()
        return min(1.0, max(MIN_MAPPING_CONFIDENCE_THRESHOLD, threshold))

    def _render_analysis(self, analysis: Mapping[str, Any]) -> None:
        self.schema_view.setPlainText(
            _json_text(
                {
                    "source_schema": analysis.get("source_schema"),
                    "target_schema": analysis.get("target_schema"),
                    "recommendations": analysis.get("recommendations", []),
                }
            )
        )
        self._render_mappings(_mapping_list(analysis.get("mappings")))
        self._render_operations(analysis.get("operations", []))
        self.validation_plan_view.setPlainText(
            _json_text(
                {
                    "target_analysis": analysis.get("target_analysis", {}),
                    "validation_rules": analysis.get("validation_rules", []),
                }
            )
        )
        self._render_dynamic_code(analysis.get("dynamic_code"))
        self._render_issues(analysis.get("issues", []))

    def _render_mappings(self, mappings: list[dict[str, Any]]) -> None:
        self.mapping_table.blockSignals(True)
        self.mapping_table.setRowCount(len(mappings))
        for row_index, mapping in enumerate(mappings):
            source_value = _pick(
                mapping, "source", "source_fields", "source_column", "source_field", default=""
            )
            source = (
                json.dumps(source_value, ensure_ascii=False)
                if isinstance(source_value, (list, tuple))
                else str(source_value or "")
            )
            target = str(_pick(mapping, "target", "target_column", "target_field", default=""))
            score = _confidence(_pick(mapping, "confidence", default=0.0))
            reason = str(_pick(mapping, "reason", "rationale", "explanation", default=""))
            source_item = QTableWidgetItem(source)
            source_item.setData(Qt.ItemDataRole.UserRole, source_value)
            source_item.setData(Qt.ItemDataRole.UserRole + 1, dict(mapping))
            if isinstance(source_value, (list, tuple)):
                source_item.setFlags(source_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                source_item.setToolTip(
                    "多源 Merge/Split 映射由完整 Workflow 保存；如需改变源字段，请重新分析计划。"
                )
            target_item = QTableWidgetItem(target)
            target_item.setFlags(target_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            confidence_item = QTableWidgetItem(f"{score:.0%}")
            confidence_item.setData(Qt.ItemDataRole.UserRole, score)
            confidence_item.setFlags(confidence_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            reason_item = QTableWidgetItem(reason)
            reason_item.setFlags(reason_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            source_resolved = (
                bool([item for item in source_value if str(item).strip()])
                if isinstance(source_value, (list, tuple))
                else bool(str(source_value or "").strip())
            )
            required = (
                score < self._effective_confidence_threshold()
                or not target.strip()
                or not source_resolved
            )
            if required:
                color = QColor("#fff0df")
                for item in (source_item, target_item, confidence_item, reason_item):
                    item.setBackground(color)
                confidence_item.setForeground(QColor("#b54708"))
            else:
                confidence_item.setForeground(QColor("#027a48"))
            checkbox = QCheckBox("已确认")
            checkbox.setProperty("confirmation_required", required)
            checkbox.setChecked(not required)
            checkbox.setEnabled(required)
            checkbox.stateChanged.connect(self._update_execution_readiness)
            self.mapping_table.setItem(row_index, 0, source_item)
            self.mapping_table.setItem(row_index, 1, target_item)
            self.mapping_table.setItem(row_index, 2, confidence_item)
            self.mapping_table.setItem(row_index, 3, reason_item)
            self.mapping_table.setCellWidget(row_index, 4, checkbox)
        self.mapping_table.blockSignals(False)

    def _render_operations(self, operations: Any) -> None:
        rows = operations if isinstance(operations, list) else []
        self.operations_table.setRowCount(len(rows))
        for index, operation in enumerate(rows):
            if isinstance(operation, Mapping):
                name = str(_pick(operation, "operation", "type", "name", "op", default="Operation"))
                details = {key: value for key, value in operation.items() if key not in {"operation", "type", "name", "op"}}
            else:
                name, details = str(operation), {}
            self.operations_table.setItem(index, 0, QTableWidgetItem(str(index + 1)))
            self.operations_table.setItem(index, 1, QTableWidgetItem(name))
            self.operations_table.setItem(index, 2, QTableWidgetItem(_display(details, limit=2000)))

    def _render_dynamic_code(self, code: Any) -> None:
        text = str(code or "")
        self.dynamic_code_view.setPlainText(
            text if text else "未生成动态代码；本计划仅使用结构化 Operations Engine。"
        )
        digest = _dynamic_code_sha256(text)
        self.dynamic_code_sha_label.setText(
            f"SHA-256：{digest}" if digest else "SHA-256：无"
        )

    def _render_issues(self, issues: Any) -> None:
        rows = issues if isinstance(issues, list) else []
        self.issues_table.setRowCount(len(rows))
        for index, issue in enumerate(rows):
            if not isinstance(issue, Mapping):
                continue
            issue_id = str(_pick(issue, "id", "issue_id", default=index))
            row = _pick(issue, "row", "row_index", default="")
            column = _pick(issue, "column", "field", default="")
            declared_scope = str(_pick(issue, "scope", "level", default="")).casefold()
            is_row_level = row != "" or declared_scope in {"row", "cell", "record", "行", "单元格"}
            location_detail = str(_pick(issue, "location", default="")) or (
                f"行 {row} / {column}" if row != "" or column != "" else ""
            )
            location = (
                f"行级 · {location_detail or column or '记录'}"
                if is_row_level
                else f"全局 · {location_detail or '整个计划'}"
            )
            message = str(_pick(issue, "error", "message", "description", default="异常数据"))
            score = _confidence(_pick(issue, "confidence", default=0.0))
            suggestion = str(
                _pick(issue, "suggested_action", "suggestion", "recommended_action", default="")
            )
            values = [location, message, f"{score:.0%}", suggestion]
            for column_index, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setBackground(QColor("#fff0df"))
                self.issues_table.setItem(index, column_index, item)
            combo = QComboBox()
            combo.setObjectName(f"issue_decision_{index}")
            requires_revision = bool(issue.get("requires_plan_revision", False))
            combo.addItem(
                "必须修正源数据或计划后重新分析"
                if requires_revision
                else "请选择处理方式",
                None,
            )
            if requires_revision:
                combo.setEnabled(False)
            elif is_row_level:
                combo.addItem("确认计划中的行级处理", "acknowledge")
                if row != "" and column != "":
                    combo.addItem("将该单元格设为空值", "fill_null")
                    combo.addItem("保留该单元格原值", "keep_original")
                if row != "":
                    combo.addItem("删除该行", "drop_row")
            elif not requires_revision:
                combo.addItem("确认计划中的全局处理", "acknowledge")
            if not requires_revision:
                combo.addItem("拒绝此处理并阻止执行", "reject")
            combo.currentIndexChanged.connect(self._update_execution_readiness)
            self.issues_table.setCellWidget(index, 4, combo)
            id_item = QTableWidgetItem(issue_id)
            id_item.setData(Qt.ItemDataRole.UserRole, issue_id)
            self.issues_table.setItem(index, 5, id_item)
        issue_tab_index = self.analysis_tabs.indexOf(self.issues_table)
        if issue_tab_index >= 0:
            self.analysis_tabs.setTabText(issue_tab_index, f"异常确认 ({len(rows)})")

    def _mapping_confirmations_complete(self) -> bool:
        for row in range(self.mapping_table.rowCount()):
            source = self.mapping_table.item(row, 0)
            target = self.mapping_table.item(row, 1)
            checkbox = self.mapping_table.cellWidget(row, 4)
            if source is None or not source.text().strip() or target is None or not target.text().strip():
                return False
            if isinstance(checkbox, QCheckBox) and checkbox.property("confirmation_required"):
                if not checkbox.isChecked():
                    return False
        return True

    def _issue_decisions_complete(self) -> bool:
        for row in range(self.issues_table.rowCount()):
            combo = self.issues_table.cellWidget(row, 4)
            if isinstance(combo, QComboBox):
                decision = combo.currentData()
                if decision is None or _is_reject_decision(decision):
                    return False
        return True

    def _collect_mapping_overrides(self) -> dict[str, str] | None:
        overrides: dict[str, str] = {}
        for row in range(self.mapping_table.rowCount()):
            source_item = self.mapping_table.item(row, 0)
            target_item = self.mapping_table.item(row, 1)
            if source_item is None or target_item is None:
                continue
            original_value = source_item.data(Qt.ItemDataRole.UserRole)
            if isinstance(original_value, (list, tuple)):
                continue
            original_source = str(original_value or "")
            if source_item.text().strip() != original_source:
                # The target template field is immutable; users choose which source
                # field feeds it.  The production service accepts target -> source.
                overrides[target_item.text().strip()] = source_item.text().strip()
        return overrides or None

    def _current_mappings(self) -> list[dict[str, Any]]:
        mappings: list[dict[str, Any]] = []
        for row in range(self.mapping_table.rowCount()):
            source_item = self.mapping_table.item(row, 0)
            target_item = self.mapping_table.item(row, 1)
            confidence_item = self.mapping_table.item(row, 2)
            if source_item is None or target_item is None:
                continue
            original_mapping = source_item.data(Qt.ItemDataRole.UserRole + 1)
            mapping = dict(original_mapping) if isinstance(original_mapping, Mapping) else {}
            original_source = source_item.data(Qt.ItemDataRole.UserRole)
            mapping["source"] = (
                list(original_source)
                if isinstance(original_source, (list, tuple))
                else source_item.text().strip()
            )
            mapping["target"] = target_item.text().strip()
            if confidence_item is not None:
                mapping["confidence"] = _confidence(
                    confidence_item.data(Qt.ItemDataRole.UserRole), 1.0
                )
            mappings.append(mapping)
        return mappings

    def _confirmed_mapping_targets(self) -> list[str]:
        targets: list[str] = []
        for row in range(self.mapping_table.rowCount()):
            checkbox = self.mapping_table.cellWidget(row, 4)
            target_item = self.mapping_table.item(row, 1)
            if (
                isinstance(checkbox, QCheckBox)
                and checkbox.property("confirmation_required")
                and checkbox.isChecked()
                and target_item is not None
                and target_item.text().strip()
            ):
                targets.append(target_item.text().strip())
        return targets

    def _collect_issue_decisions(self) -> dict[str, Any] | None:
        decisions: dict[str, Any] = {}
        for row in range(self.issues_table.rowCount()):
            id_item = self.issues_table.item(row, 5)
            combo = self.issues_table.cellWidget(row, 4)
            if id_item is not None and isinstance(combo, QComboBox):
                decisions[str(id_item.data(Qt.ItemDataRole.UserRole) or id_item.text())] = combo.currentData()
        return decisions or None

    @staticmethod
    def _compute_plan_digest(plan: Mapping[str, Any]) -> str:
        try:
            from cross_system_table_agent import services as service_module
        except ImportError:
            return _fallback_plan_digest(plan)
        helper = getattr(service_module, "compute_plan_digest", None)
        if callable(helper):
            return str(helper(plan))
        return _fallback_plan_digest(plan)

    def _update_execution_readiness(self, *_args: Any) -> None:
        ready = (
            self.current_analysis is not None
            and self.plan_confirm_checkbox.isChecked()
            and self._mapping_confirmations_complete()
            and self._issue_decisions_complete()
            and not self.worker_manager.has_active_tasks
        )
        self.execute_button.setEnabled(ready)
        execution_success = bool(self.current_execution and self.current_execution.get("success"))
        output_valid = bool(self.output_path_edit.text().strip())
        self.export_button.setEnabled(
            execution_success and output_valid and not self.worker_manager.has_active_tasks
        )
        self.save_workflow_button.setEnabled(
            execution_success and not self.worker_manager.has_active_tasks
        )

    def start_execution(self) -> None:
        if not self.execute_button.isEnabled() or self.current_analysis is None:
            return
        mapping_overrides = self._collect_mapping_overrides()
        mapping_refresher = getattr(
            self.service, "refresh_plan_for_mapping_overrides", None
        )
        if mapping_overrides and callable(mapping_refresher):
            self._begin_busy("正在重写 Mapping 并重新扫描真实数据异常…")
            self.worker_manager.submit(
                mapping_refresher,
                self.current_analysis,
                mapping_overrides,
                on_result=lambda result: self._candidate_plan_refreshed(
                    result, "Mapping 已更新；请审阅重写后的 Operations 与新增异常"
                ),
                on_error=lambda failure: self._task_failed("mapping_refresh", failure),
                on_finished=self._end_busy,
            )
            return
        issue_decisions = self._collect_issue_decisions()
        confirmed_analysis = dict(self.current_analysis)
        confirmed_mapping_targets = self._confirmed_mapping_targets()
        confirmed_analysis["confirmed_mapping_targets"] = confirmed_mapping_targets
        try:
            plan_digest = self._compute_plan_digest(confirmed_analysis)
        except Exception as exc:
            self._notify("error", "无法生成计划审批摘要", str(exc))
            return
        dynamic_code_sha256 = _dynamic_code_sha256(confirmed_analysis.get("dynamic_code"))
        confirmed_analysis["requires_confirmation"] = False
        confirmed_analysis["confirmation"] = {
            "approved": True,
            "approved_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "mapping_overrides": mapping_overrides or {},
            "issue_decisions": issue_decisions or {},
            "confirmed_mapping_targets": confirmed_mapping_targets,
            "confidence_threshold": self._effective_confidence_threshold(),
            "plan_digest": plan_digest,
            "dynamic_code_sha256": dynamic_code_sha256,
        }
        if self.current_run_id:
            try:
                self.repository.update_run(
                    self.current_run_id,
                    status="running",
                    current_stage="transformation",
                    progress=0.45,
                    recovery={
                        "stage": "execution",
                        "analysis": confirmed_analysis,
                        "mapping_overrides": mapping_overrides,
                        "issue_decisions": issue_decisions,
                    },
                    workflow_id=self.applied_workflow_id,
                    workflow_version=self.applied_workflow_version,
                )
            except Exception as exc:
                self._notify("error", "无法更新任务状态", str(exc))
                return
        self._begin_busy("正在安全执行 Operations，并进行 Validation 与 Diff…")
        self.worker_manager.submit(
            self.service.execute,
            confirmed_analysis,
            mapping_overrides=mapping_overrides,
            issue_decisions=issue_decisions,
            on_result=self._execution_finished,
            on_error=lambda failure: self._task_failed("execution", failure),
            on_finished=self._end_busy,
        )

    def _candidate_plan_refreshed(self, result: Any, message: str) -> None:
        try:
            analysis = self._validate_analysis_result(result)
            self.current_analysis = analysis
            self.current_execution = None
            service_run_id = str(analysis.get("run_id") or "").strip()
            if self._service_owns_run_history and service_run_id:
                self.current_run_id = service_run_id
            self.plan_confirm_checkbox.setChecked(False)
            self.validation_table.setRowCount(0)
            self.diff_tree.clear()
            self.preview_table.clear()
            self.preview_table.setRowCount(0)
            self.preview_table.setColumnCount(0)
            self._render_analysis(analysis)
            self.task_status_label.setText(message)
            self.global_status_label.setText("等待重新确认")
            self.analysis_tabs.setCurrentWidget(self.mapping_table)
            self._append_log("INFO", message)
        except Exception as exc:
            self._task_failed(
                "plan_refresh", WorkerFailure(type(exc).__name__, str(exc), repr(exc))
            )
        self._update_execution_readiness()

    def _execution_finished(self, result: Any) -> None:
        try:
            if not isinstance(result, Mapping):
                raise TypeError("execute() 必须返回 dict")
            execution = dict(result)
            for key in ("preview", "validation", "diff", "success", "run_id"):
                execution.setdefault(key, {} if key in {"validation", "diff"} else None)
            self.current_execution = execution
            self._render_validation(execution.get("validation"))
            self._render_diff(execution.get("diff"))
            self._render_preview(execution.get("preview"))
            success = bool(execution.get("success"))
            if self.current_run_id and not self._service_owns_run_history:
                self.repository.update_run(
                    self.current_run_id,
                    status="ready_to_export" if success else "failed",
                    current_stage="export" if success else "validation",
                    progress=0.85 if success else 1.0,
                    execution=execution,
                    validation=execution.get("validation"),
                    diff=execution.get("diff"),
                    error=None if success else {"message": "Validation or execution reported failure"},
                    recovery={
                        "stage": "export" if success else "execution",
                        "analysis": self.current_analysis,
                        "execution": execution,
                    },
                )
            if success:
                self.global_status_label.setText("验证通过，待导出")
                self.task_status_label.setText("转换与 Validation 完成，请审阅 Diff 后导出")
                self.analysis_tabs.setCurrentWidget(self.validation_table)
                self._append_log("INFO", "安全转换、Validation 与 Diff 已完成")
            else:
                self.global_status_label.setText("转换未通过")
                self.task_status_label.setText("执行结果未通过 Validation，请检查详细结果")
                self._append_log("ERROR", "执行结果 success=false")
        except Exception as exc:
            self._task_failed(
                "execution", WorkerFailure(type(exc).__name__, str(exc), repr(exc))
            )
        self.refresh_history()
        self._update_execution_readiness()

    # ----- Validation, diff, preview, export -------------------------------

    def _validation_rows(self, validation: Any) -> list[tuple[str, str, str, Any]]:
        rows: list[tuple[str, str, str, Any]] = []
        if isinstance(validation, list):
            candidates = validation
        elif isinstance(validation, Mapping):
            candidates = next(
                (
                    validation[key]
                    for key in ("issues", "checks", "results", "items", "violations")
                    if isinstance(validation.get(key), list)
                ),
                [],
            )
            summary = {
                key: value
                for key, value in validation.items()
                if key not in {"issues", "checks", "results", "items", "violations"}
            }
            if summary:
                overall_valid = bool(
                    validation.get(
                        "is_valid",
                        validation.get("passed", validation.get("success", True)),
                    )
                )
                rows.append(
                    (
                        "总体结果",
                        "通过" if overall_valid else "失败",
                        str(validation.get("message", "")),
                        summary,
                    )
                )
        else:
            candidates = []
            if validation not in (None, ""):
                rows.append(("Validation", "信息", str(validation), {}))
        for index, check in enumerate(candidates):
            if isinstance(check, Mapping):
                name = str(
                    _pick(
                        check,
                        "name",
                        "check",
                        "rule",
                        "code",
                        "field",
                        default=f"检查 {index + 1}",
                    )
                )
                passed = _pick(check, "passed", "success", "valid", default=None)
                status = str(_pick(check, "status", default=""))
                if not status:
                    severity = str(check.get("severity", "")).casefold()
                    if severity == "error":
                        status = "失败"
                    elif severity == "warning":
                        status = "警告"
                    else:
                        status = "通过" if passed is True else "失败" if passed is False else "信息"
                message = str(_pick(check, "message", "error", "description", default=""))
                details = {
                    key: value
                    for key, value in check.items()
                    if key not in {"name", "check", "rule", "code", "field", "passed", "success", "valid", "status", "severity", "message", "error", "description"}
                }
                rows.append((name, status, message, details))
            else:
                rows.append((f"检查 {index + 1}", "信息", str(check), {}))
        return rows

    def _render_validation(self, validation: Any) -> None:
        rows = self._validation_rows(validation)
        self.validation_table.setRowCount(len(rows))
        for row_index, (name, status, message, details) in enumerate(rows):
            items = [
                QTableWidgetItem(name),
                QTableWidgetItem(status),
                QTableWidgetItem(message),
                QTableWidgetItem(_display(details, limit=2000)),
            ]
            status_lower = status.casefold()
            if any(token in status_lower for token in ("fail", "error", "失败", "不通过")):
                items[1].setForeground(QColor("#b42318"))
                items[1].setBackground(QColor("#fee4e2"))
            elif any(token in status_lower for token in ("pass", "success", "通过")):
                items[1].setForeground(QColor("#027a48"))
                items[1].setBackground(QColor("#d1fadf"))
            for column, item in enumerate(items):
                self.validation_table.setItem(row_index, column, item)

    def _render_diff(self, diff: Any) -> None:
        self.diff_tree.clear()
        self._append_tree_value(self.diff_tree.invisibleRootItem(), "Diff", diff, depth=0)
        self.diff_tree.expandToDepth(1)

    def _append_tree_value(
        self,
        parent: QTreeWidgetItem,
        key: str,
        value: Any,
        *,
        depth: int,
    ) -> None:
        if depth > 6:
            parent.addChild(QTreeWidgetItem([key, _display(value, limit=1000)]))
            return
        if isinstance(value, Mapping):
            node = QTreeWidgetItem([key, f"{len(value)} 项"])
            parent.addChild(node)
            for child_key, child_value in list(value.items())[:500]:
                self._append_tree_value(node, str(child_key), child_value, depth=depth + 1)
        elif isinstance(value, list):
            node = QTreeWidgetItem([key, f"{len(value)} 项"])
            parent.addChild(node)
            for index, child_value in enumerate(value[:500]):
                label = str(_pick(child_value, "type", "field", "column", default=f"#{index + 1}")) if isinstance(child_value, Mapping) else f"#{index + 1}"
                self._append_tree_value(node, label, child_value, depth=depth + 1)
        else:
            parent.addChild(QTreeWidgetItem([key, _display(value, limit=1000)]))

    def _render_preview(self, preview: Any) -> None:
        rows = _row_dicts(preview)[:200]
        columns: list[str] = []
        for row in rows:
            for key in row:
                if str(key) not in columns:
                    columns.append(str(key))
        self.preview_table.clear()
        self.preview_table.setRowCount(len(rows))
        self.preview_table.setColumnCount(len(columns))
        self.preview_table.setHorizontalHeaderLabels(columns)
        for row_index, row in enumerate(rows):
            for column_index, column in enumerate(columns):
                self.preview_table.setItem(
                    row_index, column_index, QTableWidgetItem(_display(row.get(column), limit=1000))
                )
        self.preview_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        if columns:
            self.preview_table.horizontalHeader().setStretchLastSection(True)

    def _default_output_path(self) -> str:
        source_text = self.source_path_edit.text().strip()
        target_text = self.target_path_edit.text().strip()
        if not source_text:
            return ""
        source = Path(source_text).expanduser().resolve()
        target_suffix = Path(target_text).suffix.casefold() if target_text else source.suffix.casefold()
        suffix = target_suffix if target_suffix in SUPPORTED_INPUT_SUFFIXES else ".xlsx"
        return str(source.with_name(f"{source.stem}_converted{suffix}"))

    def start_export(self) -> None:
        if not self.export_button.isEnabled() or self.current_execution is None:
            return
        output_text = self.output_path_edit.text().strip()
        if not output_text:
            self._notify("warning", "缺少输出路径", "请选择输出文件。")
            return
        output = Path(output_text).expanduser().resolve()
        source = Path(self.source_path_edit.text()).expanduser().resolve()
        target = Path(self.target_path_edit.text()).expanduser().resolve()
        if output in {source, target}:
            self._notify(
                "error",
                "禁止覆盖原始文件",
                "输出路径不能与源文件或目标模板相同。请选择新的文件名。",
            )
            return
        if output.suffix.casefold() not in SUPPORTED_INPUT_SUFFIXES:
            self._notify("warning", "输出类型无效", "输出必须是 .xlsx、.xls 或 .csv。")
            return
        overwrite = False
        if output.exists():
            answer = QMessageBox.question(
                self,
                "确认替换输出文件",
                f"输出文件已存在：\n{output}\n\n确认替换该输出副本？源文件和模板不会被修改。",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            overwrite = True
        if self.current_run_id and not self._service_owns_run_history:
            self.repository.update_run(
                self.current_run_id,
                status="exporting",
                current_stage="export",
                progress=0.9,
                recovery={
                    "stage": "export",
                    "analysis": self.current_analysis,
                    "execution": self.current_execution,
                    "output_path": str(output),
                },
            )
        self._begin_busy("正在写入新的导出文件并验证可重新打开…")
        self.worker_manager.submit(
            self._call_export_service,
            self.current_execution,
            str(output),
            encoding=str(self.output_encoding_combo.currentData()),
            delimiter=str(self.output_delimiter_combo.currentData()),
            overwrite=overwrite,
            on_result=self._export_finished,
            on_error=lambda failure: self._task_failed("export", failure),
            on_finished=self._end_busy,
        )

    def _call_export_service(
        self,
        execution: dict[str, Any],
        output_path: str,
        **kwargs: Any,
    ) -> str:
        return self.service.export(
            execution,
            output_path,
            **self._supported_kwargs(
                self.service.export,
                {
                    **kwargs,
                    "delimiter": (
                        None if kwargs.get("delimiter") == "target" else kwargs.get("delimiter")
                    ),
                },
            ),
        )

    def _export_finished(self, result: Any) -> None:
        exported = Path(str(result)).expanduser().resolve()
        source = Path(self.source_path_edit.text()).expanduser().resolve()
        target = Path(self.target_path_edit.text()).expanduser().resolve()
        if exported in {source, target}:
            self._task_failed(
                "export",
                WorkerFailure(
                    "UnsafeExportPath",
                    "服务返回了源文件或目标模板路径；已拒绝标记为完成",
                    str(exported),
                ),
            )
            return
        if not exported.is_file():
            self._task_failed(
                "export",
                WorkerFailure("MissingExport", "导出服务返回的文件不存在", str(exported)),
            )
            return
        if self.current_run_id and not self._service_owns_run_history:
            self.repository.update_run(
                self.current_run_id,
                status="completed",
                current_stage="completed",
                progress=1.0,
                output_path=exported,
                event_message="Export completed and output file exists",
            )
        self.output_path_edit.setText(str(exported))
        self.global_status_label.setText("已完成")
        self.task_status_label.setText(f"导出成功：{exported}")
        self.task_progress.setValue(100)
        self._append_log("INFO", f"文件已导出并确认存在：{exported}")
        self.refresh_history()

    # ----- Workflow memory -------------------------------------------------

    def _load_workflow_recommendations(self) -> None:
        self.recommendations_table.setRowCount(0)
        if self.current_analysis is None:
            return
        try:
            recommendations = self.repository.recommend_workflows(
                self.current_analysis.get("source_schema"),
                self.current_analysis.get("target_schema"),
            )
        except Exception as exc:
            self._append_log("ERROR", f"Workflow 推荐读取失败：{exc}")
            return
        self.recommendations_table.setRowCount(len(recommendations))
        for row, recommendation in enumerate(recommendations):
            name_item = QTableWidgetItem(recommendation.name)
            name_item.setData(Qt.ItemDataRole.UserRole, recommendation.workflow_id)
            name_item.setData(Qt.ItemDataRole.UserRole + 1, recommendation.version)
            values = [
                name_item,
                QTableWidgetItem(str(recommendation.version)),
                QTableWidgetItem(f"{recommendation.similarity:.0%}"),
                QTableWidgetItem(f"{recommendation.source_similarity:.0%}"),
                QTableWidgetItem(f"{recommendation.target_similarity:.0%}"),
            ]
            for column, item in enumerate(values):
                self.recommendations_table.setItem(row, column, item)
        self.apply_workflow_button.setEnabled(bool(recommendations))

    def apply_selected_workflow(self) -> None:
        selection = self.recommendations_table.selectionModel().selectedRows()
        if not selection:
            self._notify("warning", "未选择 Workflow", "请选择一条 Workflow 推荐。")
            return
        item = self.recommendations_table.item(selection[0].row(), 0)
        if item is None or self.current_analysis is None:
            return
        workflow_id = str(item.data(Qt.ItemDataRole.UserRole))
        version = int(item.data(Qt.ItemDataRole.UserRole + 1))
        try:
            workflow = self.repository.get_workflow(workflow_id, version=version)
        except Exception as exc:
            self._notify("error", "Workflow 读取失败", str(exc))
            return
        workflow_refresher = getattr(self.service, "refresh_plan_for_workflow", None)
        if callable(workflow_refresher):
            self.applied_workflow_id = workflow_id
            self.applied_workflow_version = version
            payload = {
                "workflow_id": workflow_id,
                "version": version,
                "name": workflow.name,
                "mappings": deepcopy(workflow.mappings),
                "operations": deepcopy(workflow.operations),
                "validation_rules": deepcopy(workflow.validation_rules),
                "dynamic_code": workflow.dynamic_code,
            }
            self._begin_busy("正在针对当前文件复核 Workflow 并扫描异常…")
            self.worker_manager.submit(
                workflow_refresher,
                self.current_analysis,
                payload,
                on_result=lambda result: self._candidate_plan_refreshed(
                    result,
                    f"Workflow“{workflow.name}”v{version} 已复核；请重新确认全部映射和异常",
                ),
                on_error=lambda failure: self._task_failed("workflow_refresh", failure),
                on_finished=self._end_busy,
            )
            return
        updated_analysis = dict(self.current_analysis)
        updated_analysis["mappings"] = deepcopy(workflow.mappings)
        updated_analysis["operations"] = deepcopy(workflow.operations)
        updated_analysis["validation_rules"] = deepcopy(workflow.validation_rules)
        updated_analysis["dynamic_code"] = workflow.dynamic_code
        updated_analysis["issues"] = [
            {
                "id": f"workflow-reuse:{workflow_id}:v{version}",
                "scope": "global",
                "error": "历史 Workflow 已完整替换当前 Mapping、Operations、Validation 与 Dynamic Code。",
                "suggested_action": "重新审阅全部字段映射及代码摘要后批准复用",
                "confidence": 1.0,
            }
        ]
        updated_analysis["requires_confirmation"] = True
        updated_analysis.pop("confirmation", None)
        updated_analysis.pop("confirmed_mapping_targets", None)
        updated_analysis.setdefault("recommendations", []).append(
            {
                "type": "workflow_memory",
                "workflow_id": workflow_id,
                "version": version,
                "message": "已载入历史 Workflow；因 Schema 可能仅相似，必须重新人工确认。",
            }
        )
        self.current_analysis = updated_analysis
        self.current_execution = None
        self.validation_table.setRowCount(0)
        self.diff_tree.clear()
        self.preview_table.clear()
        self.preview_table.setRowCount(0)
        self.preview_table.setColumnCount(0)
        self.applied_workflow_id = workflow_id
        self.applied_workflow_version = version
        self.plan_confirm_checkbox.setChecked(False)
        self._render_analysis(updated_analysis)
        # Even high-confidence historical mappings require explicit re-confirmation
        # when they are applied to a new enterprise file.
        for row in range(self.mapping_table.rowCount()):
            checkbox = self.mapping_table.cellWidget(row, 4)
            if isinstance(checkbox, QCheckBox):
                checkbox.setProperty("confirmation_required", True)
                checkbox.setEnabled(True)
                checkbox.setChecked(False)
        self.task_status_label.setText(
            f"已载入 Workflow“{workflow.name}”v{version}，请重新确认全部映射"
        )
        self.analysis_tabs.setCurrentWidget(self.mapping_table)
        self._update_execution_readiness()

    def _prompt_save_workflow(self) -> None:
        if not self.current_execution or not self.current_execution.get("success"):
            return
        name, accepted = QInputDialog.getText(
            self, "保存 Workflow", "Workflow 名称（用于后续相似 Schema 推荐）："
        )
        if accepted and name.strip():
            self.save_current_workflow(name.strip())

    def save_current_workflow(
        self, name: str, *, workflow_id: str | None = None
    ) -> Any:
        """Persist the confirmed current plan; exposed for non-dialog integrations/tests."""

        if self.current_analysis is None or not self.current_execution or not self.current_execution.get(
            "success"
        ):
            raise RuntimeError("Only a successful confirmed conversion can be saved as a Workflow")
        effective_plan = self.current_execution.get("effective_plan")
        if isinstance(effective_plan, Mapping):
            mappings = deepcopy(effective_plan.get("mappings", []))
            operations = deepcopy(effective_plan.get("operations", []))
            validation_rules = deepcopy(effective_plan.get("validation_rules", {}))
            dynamic_code = str(effective_plan.get("dynamic_code") or "")
        else:
            if self._collect_mapping_overrides():
                raise RuntimeError(
                    "Execution did not return effective_plan; refusing to save a Workflow "
                    "whose edited mappings may not match its Operations"
                )
            mappings = self._current_mappings()
            operations = deepcopy(self.current_analysis.get("operations", []))
            validation_rules = deepcopy(self.current_analysis.get("validation_rules", {}))
            dynamic_code = str(self.current_analysis.get("dynamic_code") or "")
        metadata = {
            "saved_from_run": self.current_run_id,
            "service_run_id": self.current_execution.get("run_id"),
        }
        if workflow_id:
            workflow = self.repository.add_workflow_version(
                workflow_id,
                mappings=mappings,
                operations=operations,
                validation_rules=validation_rules,
                dynamic_code=dynamic_code,
                agent_metadata=metadata,
                source_schema=self.current_analysis.get("source_schema"),
                target_schema=self.current_analysis.get("target_schema"),
                instruction=self.instruction_edit.toPlainText(),
            )
        else:
            workflow = self.repository.create_workflow(
                name=name,
                source_schema=self.current_analysis.get("source_schema"),
                target_schema=self.current_analysis.get("target_schema"),
                mappings=mappings,
                operations=operations,
                validation_rules=validation_rules,
                dynamic_code=dynamic_code,
                instruction=self.instruction_edit.toPlainText(),
                agent_metadata=metadata,
            )
        if self.current_run_id:
            self.repository.update_run(
                self.current_run_id,
                workflow_id=workflow.workflow_id,
                workflow_version=workflow.version,
                event_message=f"Successful conversion saved as workflow v{workflow.version}",
            )
        self.applied_workflow_id = workflow.workflow_id
        self.applied_workflow_version = workflow.version
        self._append_log("INFO", f"Workflow 已保存：{workflow.name} v{workflow.version}")
        self._load_workflow_recommendations()
        return workflow

    # ----- History and recovery -------------------------------------------

    def refresh_history(self) -> None:
        try:
            runs = self.repository.list_runs(limit=200)
        except Exception as exc:
            self._append_log("ERROR", f"任务历史读取失败：{exc}")
            return
        self.history_table.setRowCount(len(runs))
        for row, run in enumerate(runs):
            error_text = str(run.error.get("message", "")) if isinstance(run.error, Mapping) else _display(run.error)
            values = [
                run.updated_at,
                run.status,
                run.current_stage,
                run.source_path,
                run.target_path,
                run.output_path or "",
                error_text,
                run.id,
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if column == 7:
                    item.setData(Qt.ItemDataRole.UserRole, run.id)
                if column == 1 and run.status == "failed":
                    item.setForeground(QColor("#b42318"))
                    item.setBackground(QColor("#fee4e2"))
                elif column == 1 and run.status == "completed":
                    item.setForeground(QColor("#027a48"))
                    item.setBackground(QColor("#d1fadf"))
                self.history_table.setItem(row, column, item)

    def resume_selected_run(self) -> None:
        selected = self.history_table.selectionModel().selectedRows()
        if not selected:
            return
        item = self.history_table.item(selected[0].row(), 7)
        if item is None:
            return
        run_id = str(item.data(Qt.ItemDataRole.UserRole) or item.text())
        previous_run_id = self.current_run_id
        previous_analysis = self.current_analysis
        previous_execution = self.current_execution
        try:
            run = self.repository.get_run(run_id)
            can_retry_in_place = (
                not self._service_owns_run_history
                or (previous_run_id == run_id and previous_analysis is not None)
            )
            if run.status in {"failed", "interrupted", "cancelled"} and can_retry_in_place:
                run = self.repository.retry_run(run_id)
        except Exception as exc:
            self._notify("error", "任务恢复失败", str(exc))
            return
        self.current_run_id = run.id
        self.source_path_edit.blockSignals(True)
        self.target_path_edit.blockSignals(True)
        self.source_sheet_edit.blockSignals(True)
        self.target_sheet_edit.blockSignals(True)
        self.instruction_edit.blockSignals(True)
        self.source_header_row_combo.blockSignals(True)
        self.target_header_row_combo.blockSignals(True)
        self.source_path_edit.setText(run.source_path)
        self.target_path_edit.setText(run.target_path)
        self.instruction_edit.setPlainText(run.instruction)
        recovery_analysis = (
            run.recovery.get("analysis", {})
            if isinstance(run.recovery, Mapping)
            and isinstance(run.recovery.get("analysis"), Mapping)
            else {}
        )
        source_sheet = (
            run.analysis.get("selected_source_sheet")
            if isinstance(run.analysis, Mapping) and run.analysis.get("selected_source_sheet")
            else recovery_analysis.get("selected_source_sheet", run.recovery.get("source_sheet", ""))
        )
        target_sheet = (
            run.analysis.get("selected_target_sheet")
            if isinstance(run.analysis, Mapping) and run.analysis.get("selected_target_sheet")
            else recovery_analysis.get("selected_target_sheet", run.recovery.get("target_sheet", ""))
        )
        self.source_sheet_edit.setText(str(source_sheet or ""))
        self.target_sheet_edit.setText(str(target_sheet or ""))
        source_header = (
            run.analysis.get("source_header_row")
            if isinstance(run.analysis, Mapping) and "source_header_row" in run.analysis
            else run.recovery.get("source_header_row", "auto")
        )
        target_header = (
            run.analysis.get("target_header_row")
            if isinstance(run.analysis, Mapping) and "target_header_row" in run.analysis
            else run.recovery.get("target_header_row", "auto")
        )
        self.source_header_row_combo.setCurrentText(self._header_row_text(source_header))
        self.target_header_row_combo.setCurrentText(self._header_row_text(target_header))
        self.source_path_edit.blockSignals(False)
        self.target_path_edit.blockSignals(False)
        self.source_sheet_edit.blockSignals(False)
        self.target_sheet_edit.blockSignals(False)
        self.instruction_edit.blockSignals(False)
        self.source_header_row_combo.blockSignals(False)
        self.target_header_row_combo.blockSignals(False)
        self.output_path_edit.setText(run.output_path or str(run.recovery.get("output_path", "")))
        stored_analysis = dict(run.analysis) if isinstance(run.analysis, Mapping) and run.analysis else None
        stored_execution = dict(run.execution) if isinstance(run.execution, Mapping) and run.execution else None
        same_live_session = previous_run_id == run.id and previous_analysis is not None
        self.current_analysis = previous_analysis if same_live_session else stored_analysis
        self.current_execution = previous_execution if same_live_session else stored_execution
        if stored_analysis:
            self._render_analysis(stored_analysis)
            self._load_workflow_recommendations()
        if stored_execution:
            self._render_validation(run.validation or stored_execution.get("validation"))
            self._render_diff(run.diff or stored_execution.get("diff"))
            self._render_preview(stored_execution.get("preview"))
        if self._service_owns_run_history and not same_live_session:
            # Production sessions intentionally keep DataFrames only in memory.
            # A restarted app must re-read and re-hash both inputs before it may
            # execute/export; stored JSON remains visible for audit only.
            self.current_analysis = None
            self.current_execution = None
        self.plan_confirm_checkbox.setChecked(False)
        self.main_tabs.setCurrentWidget(self.conversion_page)
        self.task_status_label.setText(
            "任务上下文已恢复；请重新审阅确认后，从可用阶段继续。"
            if same_live_session or not self._service_owns_run_history
            else "历史上下文已载入；为重新校验文件哈希，请点击“分析 Schema 并生成计划”。"
        )
        self.global_status_label.setText("已恢复任务")
        self._update_execution_readiness()

    # ----- Task state / error handling ------------------------------------

    def _begin_busy(self, label: str) -> None:
        self._busy_label = label
        self.task_status_label.setText(label)
        self.global_status_label.setText("后台运行中")
        self.task_progress.setRange(0, 0)
        self.analyze_button.setEnabled(False)
        self.execute_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.test_connection_button.setEnabled(False)
        for widget in (
            self.source_path_edit,
            self.target_path_edit,
            self.source_sheet_edit,
            self.target_sheet_edit,
            self.source_header_row_combo,
            self.target_header_row_combo,
            self.instruction_edit,
            self.source_browse_button,
            self.target_browse_button,
        ):
            widget.setEnabled(False)

    def _end_busy(self) -> None:
        self.task_progress.setRange(0, 100)
        if self.task_progress.value() == 0:
            self.task_progress.setValue(35)
        self.analyze_button.setEnabled(True)
        self.test_connection_button.setEnabled(True)
        for widget in (
            self.source_path_edit,
            self.target_path_edit,
            self.source_sheet_edit,
            self.target_sheet_edit,
            self.source_header_row_combo,
            self.target_header_row_combo,
            self.instruction_edit,
            self.source_browse_button,
            self.target_browse_button,
        ):
            widget.setEnabled(True)
        self._update_execution_readiness()

    def _active_tasks_changed(self, count: int) -> None:
        if count:
            self.global_status_label.setText(f"后台任务 {count}")
        self._update_execution_readiness()

    def _task_failed(self, stage: str, failure: WorkerFailure) -> None:
        error = {
            "stage": stage,
            "type": failure.exception_type,
            "message": failure.message,
            "traceback": failure.traceback,
        }
        if self.current_run_id and stage != "connection":
            try:
                self.repository.update_run(
                    self.current_run_id,
                    status="failed",
                    current_stage=stage,
                    progress=1.0,
                    error=error,
                    recovery={
                        "stage": stage,
                        "analysis": self.current_analysis,
                        "execution": self.current_execution,
                        "source_path": self.source_path_edit.text(),
                        "target_path": self.target_path_edit.text(),
                        "instruction": self.instruction_edit.toPlainText(),
                        "output_path": self.output_path_edit.text(),
                    },
                    event_message=f"{stage} failed: {failure.message}",
                )
            except Exception as storage_error:
                self._append_log("ERROR", f"错误状态持久化失败：{storage_error}")
        if stage == "connection":
            self.connection_result_view.setPlainText(_json_text(error))
        self.global_status_label.setText("发生错误，可恢复")
        self.task_status_label.setText(f"{stage} 失败：{failure.message}")
        self._append_log("ERROR", f"{stage}: {failure.exception_type}: {failure.message}")
        self.refresh_history()
        self._notify("error", "任务失败", f"{failure.message}\n\n错误上下文已保存，可在任务历史中恢复。")

    def _clear_results(self) -> None:
        self.schema_view.clear()
        self.mapping_table.setRowCount(0)
        self.operations_table.setRowCount(0)
        self.validation_plan_view.clear()
        self.dynamic_code_view.clear()
        self.dynamic_code_sha_label.setText("SHA-256：无")
        self.issues_table.setRowCount(0)
        self.validation_table.setRowCount(0)
        self.diff_tree.clear()
        self.preview_table.clear()
        self.preview_table.setRowCount(0)
        self.preview_table.setColumnCount(0)
        self.recommendations_table.setRowCount(0)

    def _append_log(self, level: str, message: str) -> None:
        self.log_view.appendPlainText(f"[{level}] {message}")
        numeric_level = {
            "DEBUG": logging.DEBUG,
            "INFO": logging.INFO,
            "WARNING": logging.WARNING,
            "ERROR": logging.ERROR,
            "CRITICAL": logging.CRITICAL,
        }.get(level.upper(), logging.INFO)
        logger.log(numeric_level, "%s", message)

    def _notify(self, level: str, title: str, message: str) -> None:
        application = QApplication.instance()
        if application is not None and application.platformName().casefold() == "offscreen":
            # Headless tests/builds have no user who can dismiss a native modal
            # surface.  Status and logs still retain the full notification.
            logger.log(
                logging.ERROR if level == "error" else logging.WARNING,
                "%s: %s",
                title,
                message,
            )
            return
        box = QMessageBox(self)
        icon = {
            "error": QMessageBox.Icon.Critical,
            "warning": QMessageBox.Icon.Warning,
            "info": QMessageBox.Icon.Information,
        }.get(level, QMessageBox.Icon.Information)
        box.setIcon(icon)
        box.setWindowTitle(title)
        box.setText(message)
        box.setStandardButtons(QMessageBox.StandardButton.Ok)
        self._message_boxes.append(box)
        box.finished.connect(lambda _result, box=box: self._message_boxes.remove(box) if box in self._message_boxes else None)
        box.open()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.worker_manager.has_active_tasks:
            self.task_status_label.setText("后台任务仍在运行；请等待完成后再关闭应用。")
            event.ignore()
            return
        self.repository.close()
        event.accept()


__all__ = ["MAPPING_CONFIDENCE_THRESHOLD", "MainWindow"]
