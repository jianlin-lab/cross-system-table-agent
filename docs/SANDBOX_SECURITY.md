# Dynamic Pandas Sandbox 安全设计

## 适用范围

Sandbox 只执行无法用 Operations Engine 表达的 DataFrame 转换。`Filter` / `Rename` /
`Split` / `Merge` / `Trim` / `RegexReplace` / `FillNull` / `FormatDate` / `MapEnum` /
`ReorderColumns` 等任务不应进入 Sandbox。它不是通用 Python 执行器，也不承诺可以运行
任意 Python 程序。

代码契约：输入 DataFrame 名为 `df`，可使用受控的 `pd` 和 `np`，最终必须把 DataFrame
赋给 `result_df`。原 DataFrame 在 worker 中深拷贝；原始文件路径从不传入 Sandbox。

## 分层防护

### 1. AST Guard

`ast.parse(..., mode="exec")` 之后先执行静态策略，不通过就不创建子进程。策略包括：

- 完全禁止 `Import` / `ImportFrom`；
- 禁止 `open`, `eval`, `exec`, `compile`, `__import__`, `getattr`, `setattr`,
  `globals`, `locals`, `vars`, `type`, `object` 等名称；
- 禁止 `os`, `sys`, `subprocess`, `socket`, `pathlib`, `shutil`, `requests`,
  `httpx`, `urllib`, `ctypes`, `pickle`, `importlib` 等模块名称；
- 禁止所有下划线/私有属性，防止 `__class__` -> `__mro__` -> `__subclasses__`
  一类对象图逃逸；
- `pd.*` 和 `np.*` 的直接根 API 使用正向 allowlist；
- 追踪 `pd` / `np` / `df` 的赋值与传递别名，禁止通过普通赋值、解包、容器、
  walrus、lambda 或 identity call 将受保护根对象改名后绕过 namespace allowlist；
- 禁止 Pandas/NumPy 文件、SQL、剪贴板和网络读写 API；
- 禁止可通过 `buf="path"` 写文件的 `to_html`, `to_markdown`, `to_string`,
  `to_latex`，以及 `to_csv`, `to_excel`, `to_json`, `to_pickle`, `to_parquet`
  等方法；
- 检查 `agg` / `aggregate` / `apply` / `transform` / `pipe` 的字符串式间接调度，
  `df.agg("to_csv", ...)` 与直接文件 API 一样在 spawn 前被拒绝；
- 禁止 Pandas `eval` / `query` 表达式执行器；
- 限制代码长度，必须赋值 `result_df`。

Lambda 允许用于 `Series.apply`，但 Lambda 内的 Name / Attribute 同样经过上述检查。

### 2. Restricted globals

worker 不继承桌面主进程的 globals。生成代码只能看到：

- 一份受控 safe builtins allowlist（数值、容器、迭代和常用异常类）；
- `df`；
- `pd` 和 `np`。

allowlist 中没有 import、文件、反射、shell、网络和 print 能力。

### 3. Defense-in-depth I/O 封锁

只在可信的 pandas/numpy 导入和输入反序列化完成后，worker 局部 monkeypatch：

- `builtins.open`；
- `socket.socket` / `socket.create_connection`；
- `subprocess.Popen` / `run` / `call` / `check_*`；
- `os.system` / `os.popen`。

它们统一抛出 `PermissionError`。补丁只存在于随后终止的子进程，不会污染桌面主进程。

### 4. Windows spawn 独立进程

每次执行都使用 `multiprocessing.get_context("spawn")`创建全新进程，不使用 fork。子进程
设为 daemon，不能继续创建子进程。这与 Windows 以及 PyInstaller 的 `multiprocessing.freeze_support()`
兼容；打包入口在导入 Qt/Pandas 之前调用 `freeze_support()`。Windows 构建脚本的
冻结产物 smoke test 会真实执行一次良性 DataFrame Sandbox spawn，用于验证 one-file
multiprocessing 路径，而不只是打开 Qt 窗口。

父进程实时执行：

- wall-clock timeout，超时先 terminate，必要时 kill；
- 通过 psutil 监测 worker 及子进程 RSS，超限终止；
- RSS 监测在执行期间不可用时失败关闭，不会静默跳过内存限制；
- POSIX 平台另外 best-effort 设置 `RLIMIT_CPU`；
- 限制输入/输出序列化字节数与输出行、列数。

Windows 本身没有 `resource.setrlimit`，因此内存限制是父进程的高频 RSS 监视与强制终止，
是可移植的 best-effort 限制，不等同于操作系统内核级硬配额。

### 5. 受控序列化

主进程和 worker 之间不传入任意 Python 对象或文件路径。DataFrame 使用 pandas `orient="table"`
JSON 转为 UTF-8 字符串，信封含固定版本和编码名，收发两端均校验字节限制。结果
必须是 DataFrame，否则执行失败。

`multiprocessing.Pipe` 传输的只是受控 JSON 字符串和小型状态 dict；不接受 Agent 提供的
pickle。对象型单元格通过 JSON `default_handler=str` 降级为文本，避免把自定义对象带入 worker。

## 失败行为

`SandboxExecutor.execute(dataframe, code)` 不向 GUI worker 抛未处理异常，而是返回
`SandboxResult`，包含 `success`, `dataframe`, `error`, `duration_ms`, `stdout`,
`violations`, `failure_kind`, `input_shape`, `output_shape`。`stdout` 始终为空。AST 失败返回
可展示的规则和行/列位置；运行时错误最多 1000 字符，不返回 worker globals 或完整
traceback。

`execute_dataframe(code, dataframe)` 是服务层便利方法：成功直接返回 DataFrame，失败按
security / timeout / resource / serialisation / execution 抛出明确的类型异常。

## 已知边界

- AST 检查不能单独构成强对抗性容器；本实现依赖多层组合，并且只对受控 DataFrame
  转换开放。
- pandas table JSON 会把不可 JSON 序列化的 object 单元格降级成字符串；进入 Sandbox
  前应由 Schema/Validation 层记录此类型变化。
- 重复列名不传入 Sandbox，必须先在结构化引擎中解决异常表头，否则序列化失败。
- Sandbox 不读写原文件；导出必须由主流程在 Validation 和 Diff 成功后完成。
