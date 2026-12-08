# 跨系统表格数据转换智能体

这是一款面向 Windows 的本地桌面软件，用真实大模型 Agent 分析未知企业表格，把
`.xlsx`、`.xls`、`.csv` 源数据转换为目标系统模板。产品链路不是文件名规则或固定字段
脚本，而是：

`Source Schema → Target Schema → Semantic Mapping → Transformation Plan → 人工确认 → 安全执行 → Validation → Diff → Export`

原始源文件和目标模板始终只读；导出使用新的临时文件，验证可重新打开后再原子落盘。

## 已实现能力

- 真实 Excel/CSV：`.xlsx`、Excel 97–2003 `.xls`、UTF-8/GBK/GB18030 CSV；支持读取多 Sheet、
  分隔符/编码检测、标题行/空行/重复或缺失表头、混合日期/数字/文本及空值。
- 真实 LLM：OpenAI-compatible `API Key + Base URL + Model`，包含真实 `/models` 与最小
  chat completion 连接探测；正式链路没有 Mock 或硬编码 Mapping 回退。
- Agent：分阶段完成 Source/Target Schema 语义分析、带 confidence/reason 的字段映射、
  Operations Plan、异常识别和 Validation 规则生成。
- Human-in-the-loop：每个候选计划都必须显式确认；低置信度 Mapping、未决字段、异常和
  dynamic code 必须逐项处理，未确认时服务层也拒绝执行。
- Operations Engine：`Filter`、`Rename`、`Split`、`Merge`、`Trim`、`RegexReplace`、
  `FillNull`、`FormatDate`、`MapEnum`、`ReorderColumns`、`Cast`、`DropDuplicates`。
- Dynamic Pandas Sandbox：AST 静态策略、受限 globals、文件/网络/进程 API 封锁、Windows
  `spawn` 独立进程、超时/RSS/输入输出大小限制、受控 DataFrame 序列化。
- Validation：目标字段、列顺序、类型、日期格式、必填、枚举、唯一值/重复 ID、意外行丢失
  和非空值丢失检测。
- Diff：先按已确认语义 Mapping 对齐源/目标字段，再计算新增/删除字段、类型变化、修改单元格、
  新增/删除行及完整统计；大量细节有上限，统计
  不截断。
- Workflow Memory：SQLite Schema 指纹和相似度推荐、Workflow 版本、运行历史、阶段事件、
  错误上下文和恢复信息。
- Windows GUI：源/目标文件和 Sheet、自然语言要求、Mapping 与 confidence、Operations、异常
  决策、Validation、Diff、预览、导出、历史恢复、Workflow 推荐/保存、日志和 LLM 设置。
  文件读取、LLM、转换、Sandbox、Validation、Diff 和导出均通过 QThread Worker 运行。
- API Key：优先使用系统 keyring；Windows 下提供 DPAPI 加密文件后端；两者都不可用时只在
  当前进程内存保存，不会以明文写入 SQLite 或日志。

## Windows 安装与运行（源码）

要求 Windows 10/11、64 位 Python 3.11–3.13。建议在 PowerShell 中使用独立虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m cross_system_table_agent
```

首次使用先打开“LLM 设置”：

1. 填写 OpenAI-compatible API Key、API 根 Base URL（通常以 `/v1` 结尾）和 Model。
2. 点击“保存设置”，再点击“测试真实连接”。
3. 连接结果会显示鉴权、模型可用性和延迟；正式“分析”也会发起真实 LLM 请求，
   鉴权、网络或响应契约失败时会停止该次任务。

随后在“转换任务”页选择源文件和目标模板，填写自然语言要求，分析后逐项确认 Mapping、异常、
Operations Plan 和可能放宽数据丢失的 Validation Plan。只有 Validation 通过，导出按钮才会启用。

> 隐私提示：Schema、字段名和 Schema 分析中保留的少量样例值会发送到用户配置的 LLM
> 提供方。应用不会把 API Key 放进 Prompt。使用企业网关前仍应遵守组织的数据出境策略。

## 试跑合成样例

在“转换任务”里选用 [来源表](examples/source.csv)与[目标模板](examples/target-schema.csv)，
输入“对齐工号、姓名、部门和入职日期，日期用 YYYY-MM-DD，保留全部数据行”。
目标模板的样例行用于推断列类型。确认字段映射和操作计划后导出 CSV，
预期得到两条记录，日期分别为 `2026-01-05` 和 `2026-02-16`。
完整界面流程需要自行配置兼容模型服务。自动化测试可离线复查转换逻辑。

## 构建 Windows EXE

仓库提供 PyInstaller one-file spec 和自动化构建脚本：

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\build_windows.ps1
```

脚本默认清理并重建专用 `.venv-build`、安装版本范围受约束的依赖、以 offscreen 模式运行完整测试，再构建
`dist\CrossSystemTableAgent.exe`，随后在 120 秒超时保护下实际启动打包产物，渲染完整窗口并
运行一次真实的冻结进程 Sandbox 转换 smoke test，最后
打印大小和 SHA-256。测试、打包或启动验证任一失败都会阻止发布。再次构建可用：

```powershell
.\build_windows.ps1 -ReuseEnvironment
```

发布环境若要求可信安装体验，应由发布方再对 EXE 做 Authenticode 代码签名；本仓库不包含
任何私钥或证书。

## 测试

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
python -m pytest
```

测试覆盖真实文件读取、Schema、全部结构化 Operations、LLM HTTP/JSON 契约、Agent 规划、
Sandbox 攻击拒绝与独立进程、Validation、Diff、Workflow/历史、安全凭据策略、GUI Worker 和
三种格式导出复读。端到端验收测试会生成两份完全不同字段结构的源工作簿，通过可注入的
测试 LLM 响应走完整产品服务，转换到同一目标模板，并验证原文件哈希不变。测试文件只在
pytest 临时目录生成，不是产品运行依赖。

## 数据安全和恢复

- 输入路径只以读取方式打开；服务在分析、执行和导出前后校验文件 SHA-256，检测外部修改。
- 输出路径等于源文件或目标模板时始终拒绝；替换已有“输出副本”需要 GUI 二次确认。
- 每次运行把状态和错误写入 SQLite；完整 DataFrame 和 GUI 预览不写入历史库。
  为了可审计性，Validation 异常样例与有上限的 Diff 前后值可能保存在本地未加密 SQLite；
  应按组织敏感数据政策管理 Windows 用户目录权限。应用重启后会显示审计上下文，但必须
  重新分析并核验文件哈希，才允许继续执行。
- 日志使用轮转文件并对 API Key、Bearer Header 和常见 `sk-...` 凭据形式脱敏。

## 物理限制

- CSV 本身只能表示单个 Sheet。一次任务选择一个源 Sheet 和一个目标 Sheet 进行转换；以
  `.xlsx` 模板导出时会保留模板前置行、未选择的其他 Sheet、隐藏状态及基础数据行样式。
- BIFF8 `.xls` 上限为 65,536 行、256 列；超限会明确报错，不会静默截断。
- `.xls` 导出会重新生成工作簿，不承诺保留旧 BIFF8 模板的样式、宏或前置说明行；需要保留
  模板物理布局时应使用 `.xlsx` 目标模板。
- `.xlsx` 模板仅清理表头后的连续样例区。空行之后的内容保守视为页脚；新数据会覆盖页脚时会
  失败关闭，不自动搬移公式/合并布局。无空行分隔的页脚无法与样例数据无歧义区分；带 totals row
  的匹配 Excel Table 会明确拒绝。
- Excel 单元格文本超过 32,767 字符、正负无穷或 XML 非法控制字符会在写入前明确报错，
  不会静默截断或清洗。
- 当前执行模型以 Pandas 内存 DataFrame 为主；QThread 保证 GUI 不被耗时任务阻塞，但超大文件
  仍受机器可用内存限制。Sandbox 另有默认输入/输出和 RSS 上限。
- 自动表头识别是带 confidence 的启发式流程；不确定时会保守保留首行并生成列名，
  同时阻止执行。用户必须在 GUI 以 `none / 1-based` 明确指定无表头或表头行后重新分析。
- Dynamic Pandas 代码必须保留未删除输入行的 DataFrame index。若重置/替换 index，服务会将其视为原行删除
  与新行新增，数据丢失默认会阻止通过，原单元格的人工恢复也会失败关闭。
- Windows Sandbox 的内存限制是父进程 RSS 监测与强制终止，不等同于内核级容器。具体威胁
  模型见 [Sandbox 安全文档](docs/SANDBOX_SECURITY.md)。

## 代码结构

```text
src/cross_system_table_agent/
  agent/       OpenAI-compatible client、Prompt、Planner
  core/        文件读取、Schema、Operations、Validation、Diff、Export
  sandbox/     AST Guard、独立进程、受控序列化
  services/    端到端编排与门禁
  storage/     SQLite Workflow/运行历史、API Key 安全存储
  ui/          PySide6 主窗口和 QThread Worker
```

Prompt 的完整契约见 [Agent Prompt 文档](docs/AGENT_PROMPTS.md)，Sandbox 的防护层、失败行为和
已知边界见 [Sandbox 安全文档](docs/SANDBOX_SECURITY.md)。
