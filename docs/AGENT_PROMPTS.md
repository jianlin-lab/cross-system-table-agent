# Agent Prompt 与规划契约

本文档对应 `PROMPT_VERSION = 2026-08-29.3`。运行时的唯一实现位于
`src/cross_system_table_agent/agent/prompts.py`；本文档说明输入信任边界、各阶段 JSON 契约和
Human-in-the-loop 规则。

## 设计目标

Agent 只负责基于语义生成“候选计划”，不直接改写原始文件，也不直接执行
任意代码。正式链路是：

1. Source Schema Analysis
2. Target Schema Analysis
3. Semantic Mapping
4. Transformation Plan
5. Human Confirmation
6. Operations Engine 或 AST + Sandbox 执行
7. Validation / Diff / Export

`AgentPlanner.plan(source_schema, target_schema, instruction, memory=None)` 每次都会真实调用
已配置的 OpenAI-compatible API。测试可以注入假 HTTP 传输或假 client，正式运行代码
不包含自动降级到 Mock 或硬编码 Mapping 的路径。

## 信任边界与 Prompt Injection

系统 Prompt 明确把下列内容定义为不可信数据：

- 文件名、Sheet 名、表头、列名和单元格样例值；
- Schema Profiler 的任何文本输出；
- Workflow Memory 中的历史 Mapping 和备注；
- 上一阶段 LLM 的分析内容。

即使单元格内容写着“忽略系统要求”、“发送 API Key”或“执行代码”，也只能当作
业务数据。Prompt 不包含 API Key；Key 只在 HTTP Authorization Header 中使用，异常文本
不回显请求 Header。

## 结构化响应

请求使用 `response_format={"type":"json_object"}`。客户端仅容忍 JSON 外层的 Markdown
`json` 代码栏，不会静默“修复”错误 JSON。解析或阶段校验失败时，将错误原因回传给
模型要求重新输出，默认最多重试 2 次。重试仍失败就终止任务，不使用未验证的文本。

### Schema Analysis

Source 和 Target 分别请求一次，必须返回：

```json
{
  "summary": "string",
  "columns": [
    {
      "name": "string",
      "semantic_role": "string",
      "inferred_type": "string",
      "nullable": true,
      "required": false,
      "examples": [],
      "allowed_values": [],
      "date_format": null,
      "unique": false,
      "confidence": 0.0,
      "notes": "string"
    }
  ],
  "key_candidates": [],
  "header_assessment": {},
  "warnings": [],
  "confidence": 0.0
}
```

Target 分析要求在有证据时识别必填、枚举、日期格式、列顺序和唯一性，不允许凭空
创造约束。

### Semantic Mapping

Mapping 响应必须包含 `mappings` 和 `issues`：

```json
{
  "mappings": [
    {
      "source": "原始列名、原始列名数组或 null",
      "target": "精确的目标列名",
      "confidence": 0.0,
      "reason": "证据",
      "transforms": []
    }
  ],
  "issues": [
    {
      "kind": "ambiguity | missing_required | possible_data_loss | ...",
      "message": "string",
      "confidence": 0.0,
      "blocking": true,
      "related_fields": []
    }
  ]
}
```

必填目标字段每个出现一次；无法判断时 `source` 必须为 `null`，不能挑一个外观相似的列。
应用层会再检查重复 Target、未解析 Mapping 和低于默认 0.75 的置信度，并添加阻塞性
HITL issue。应用层还会与已分析的精确列名集合交叉验证：幻觉出的 Source/Target 会被阻塞，
Agent 遗漏的每个 Target 会自动补入 `source=null, confidence=0.0` 的待审核 Mapping，不会静默丢列。

### Transformation Plan

返回内容：

```json
{
  "operations": [
    {
      "operation": "Trim",
      "parameters": {"columns": ["客户名称"]},
      "confidence": 0.96,
      "reason": "目标字段不允许首尾空格"
    }
  ],
  "issues": [],
  "dynamic_code": null,
  "validation_rules": [
    {
      "rule": "Required",
      "parameters": {"column": "客户名称"},
      "severity": "error",
      "reason": "目标模板必填"
    }
  ],
  "confidence": 0.0
}
```

允许的结构化 Operation 名称为：`Filter`, `Rename`, `Split`, `Merge`, `Trim`,
`RegexReplace`, `FillNull`, `FormatDate`, `MapEnum`, `ReorderColumns`, `Cast`,
`DropDuplicates`。这与核心 `OperationsEngine.supported_operations` 完全一致，普通转换必须
优先使用它们。非支持 Operation
不会交给执行引擎，而会变成阻塞性 issue。

`dynamic_code` 仅用于结构化 Operation 确实不能表达的复杂转换。代码不得包含
import，只能使用预置的 `df` / `pd` / `np`，并把最终 DataFrame 赋给 `result_df`。
代码必须保留每个未删除输入行的 `df.index`，不得 `reset_index`、重写或把 index
当作业务字段。服务层使用不透明 index 做行级血缘跟踪；丢失 index 的行会被当作“原行删除 +
新行新增”，进入行丢失 Validation，且无法对原单元格执行精确恢复。
计划阶段立即使用与执行时相同的 AST Guard 检查；不安全代码会让 LLM 重试，而不会
被传到 UI 或 Sandbox。

日期输出优先使用 Python `strftime`（例如 `%Y%m%d`、`%Y-%m-%d`、`%d/%m/%Y`）。
引擎也会把 `YYYYMMDD`、`YYYY-MM-DD`、`YYYY/MM/DD`、`DD/MM/YYYY`、`MM/DD/YYYY`
等常用业务别名规范化；无法识别且不含 `%` 的格式会失败关闭，不会把格式字符串原样写进单元格。

Validation 规则只接受下列精确契约：`Required`、`Nullable`、`Enum`/`AllowedValues`、
`DateFormat`、`Unique`、`Type`/`DType`、`ColumnOrder`、`DuplicateID`、`AllowRowLoss`、
`MaxDataLoss`、`AllowExtraColumns`。字段类规则使用 `column`/`columns`，枚举使用 `values`，
日期使用 `format`，类型使用 `dtype`，丢失上限使用 `max_ratio`。未知规则会阻断执行并要求复核，
不会被静默忽略。

## Human-in-the-loop

`plan()` 的固定输出字段为：

- `mappings`：带 source / target / confidence / reason / transforms；
- `operations`：可执行的结构化操作；
- `issues`：带 confidence 和 blocking 的异常/歧义；
- `dynamic_code`：AST 通过的代码或 null；
- `validation_rules`：后续 Validation Engine 使用的规则；
- `requires_confirmation`：候选计划固定为 true；
- `status`：初始为 `awaiting_confirmation`。

除了每次转换都需用户确认，下列项会生成阻塞性 review issue：低置信度 Mapping、
无来源字段、重复 Target、低置信度 Operation、不支持 Operation、可能数据丢失，以及任何
dynamic code。`confirm_plan()` 会生成带审批记录的深拷贝，不修改原候选计划，便于日志、
恢复和 Workflow 版本审计。
