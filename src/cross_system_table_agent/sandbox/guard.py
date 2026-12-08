"""Static safety policy for model-generated DataFrame transformations.

This is a deliberately restrictive AST allow/deny policy, not a general Python
sandbox.  It is one layer in front of process isolation, resource limits and
controlled DataFrame serialisation.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass


class SandboxSecurityError(ValueError):
    """Generated code violates the sandbox policy."""


@dataclass(frozen=True, slots=True)
class SecurityFinding:
    line: int
    column: int
    rule: str
    message: str

    def format(self) -> str:
        location = f"line {self.line}, column {self.column}"
        return f"{self.rule} at {location}: {self.message}"


_FORBIDDEN_NODE_TYPES = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.With,
    ast.AsyncWith,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
    ast.ClassDef,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
)

_FORBIDDEN_NAMES = {
    "__builtins__",
    "__import__",
    "open",
    "eval",
    "exec",
    "compile",
    "input",
    "breakpoint",
    "help",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
    "memoryview",
    "classmethod",
    "staticmethod",
    "property",
    "type",
    "object",
    "super",
    "os",
    "sys",
    "subprocess",
    "socket",
    "pathlib",
    "shutil",
    "requests",
    "httpx",
    "urllib",
    "ftplib",
    "ssl",
    "asyncio",
    "multiprocessing",
    "threading",
    "ctypes",
    "marshal",
    "pickle",
    "shelve",
    "builtins",
    "importlib",
}

_FORBIDDEN_ATTRIBUTES = {
    # Reflection / object graph traversal.
    "mro",
    "subclasses",
    "func_globals",
    "gi_frame",
    "f_globals",
    "f_locals",
    "tb_frame",
    "code",
    "globals",
    "builtins",
    "format",
    "format_map",
    # Process, shell and environment access.
    "system",
    "popen",
    "spawn",
    "fork",
    "forkpty",
    "startfile",
    "execl",
    "execle",
    "execlp",
    "execlpe",
    "execv",
    "execve",
    "execvp",
    "execvpe",
    "environ",
    "getenv",
    "putenv",
    "unsetenv",
    # File/network capable pandas/numpy or ordinary object APIs.
    "open",
    "read",
    "write",
    "read_csv",
    "read_excel",
    "read_fwf",
    "read_table",
    "read_json",
    "read_html",
    "read_xml",
    "read_pickle",
    "read_parquet",
    "read_feather",
    "read_orc",
    "read_hdf",
    "read_stata",
    "read_sas",
    "read_spss",
    "read_sql",
    "read_sql_query",
    "read_sql_table",
    "read_clipboard",
    "to_csv",
    "to_excel",
    "to_json",
    "to_xml",
    "to_pickle",
    "to_parquet",
    "to_feather",
    "to_orc",
    "to_hdf",
    "to_sql",
    "to_stata",
    "to_clipboard",
    "to_gbq",
    "to_html",
    "to_markdown",
    "to_string",
    "to_latex",
    "load",
    "loads",
    "save",
    "savez",
    "savez_compressed",
    "savetxt",
    "fromfile",
    "tofile",
    "memmap",
    "dump",
    "dumps",
    "urlopen",
    "urlretrieve",
    "request",
    "connect",
    "send",
    "recv",
    # NumPy exposes native-memory helpers through these attributes.  Keep
    # these blocked globally as defence in depth even when a value was
    # produced by an otherwise allowed NumPy call.
    "ctypes",
    "ctypeslib",
    # Pandas expression evaluators can reach more Python than intended.
    "eval",
    "query",
    # Rich display/template systems are unnecessary and may touch files.
    "style",
    "plot",
    "hist",
}

_FORBIDDEN_PANDAS_NAMESPACES = {
    "io",
    "compat",
    "core",
    "util",
    "testing",
    "api",
    "options",
}

_SAFE_PD_ROOT_ATTRIBUTES = {
    "NA",
    "NaT",
    "Timestamp",
    "Timedelta",
    "DateOffset",
    "Series",
    "DataFrame",
    "Categorical",
    "CategoricalDtype",
    "StringDtype",
    "array",
    "isna",
    "isnull",
    "notna",
    "notnull",
    "to_datetime",
    "to_numeric",
    "to_timedelta",
    "concat",
    "merge",
    "crosstab",
    "pivot_table",
    "cut",
    "qcut",
    "unique",
}

_SAFE_NP_ROOT_ATTRIBUTES = {
    "nan",
    "NaN",
    "inf",
    "bool_",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "float32",
    "float64",
    "datetime64",
    "timedelta64",
    "array",
    "asarray",
    "where",
    "select",
    "isnan",
    "isfinite",
    "isinf",
    "logical_and",
    "logical_or",
    "logical_not",
    "minimum",
    "maximum",
    "clip",
    "round",
    "floor",
    "ceil",
    "abs",
    "sum",
    "mean",
    "median",
    "std",
    "var",
    "min",
    "max",
    "percentile",
    "quantile",
    "sort",
    "argsort",
    "unique",
    "concatenate",
}


def _root_name(node: ast.AST) -> str | None:
    current = node
    while isinstance(current, (ast.Attribute, ast.Subscript)):
        current = current.value
    return current.id if isinstance(current, ast.Name) else None


_PROTECTED_BINDING_ROOTS = frozenset({"pd", "np", "df"})


def _bound_names(target: ast.AST) -> set[str]:
    """Return names which an assignment target binds or stores through.

    Subscript/attribute targets matter here too: ``box[0] = pd`` must not be
    a way to hide a protected object and retrieve it under another name.
    """

    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, ast.Starred):
        return _bound_names(target.value)
    if isinstance(target, (ast.Tuple, ast.List)):
        names: set[str] = set()
        for item in target.elts:
            names.update(_bound_names(item))
        return names
    if isinstance(target, (ast.Attribute, ast.Subscript)):
        root = _root_name(target)
        return {root} if root is not None else set()
    return set()


class _GuardVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.findings: list[SecurityFinding] = []
        # Values supplied by the worker are capabilities, not ordinary local
        # variables.  Track direct aliases conservatively so a positive API
        # check cannot be bypassed with ``p = pd; p.io``.
        self._alias_origins: dict[str, frozenset[str]] = {
            name: frozenset({name}) for name in _PROTECTED_BINDING_ROOTS
        }
        self._protected_containers: set[str] = set()

    def _add(self, node: ast.AST, rule: str, message: str) -> None:
        self.findings.append(
            SecurityFinding(
                line=getattr(node, "lineno", 1),
                column=getattr(node, "col_offset", 0) + 1,
                rule=rule,
                message=message,
            )
        )

    def generic_visit(self, node: ast.AST) -> None:
        if isinstance(node, _FORBIDDEN_NODE_TYPES):
            self._add(node, "forbidden-syntax", f"{type(node).__name__} is not allowed")
            return
        super().generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        name = node.id
        if name.startswith("__") or name in _FORBIDDEN_NAMES:
            self._add(node, "forbidden-name", f"name {name!r} is not allowed")
        if isinstance(node.ctx, (ast.Store, ast.Del)) and name in _PROTECTED_BINDING_ROOTS:
            self._add(
                node,
                "protected-rebind",
                f"sandbox binding {name!r} cannot be replaced or deleted",
            )

    def _origins(self, node: ast.AST | None) -> frozenset[str]:
        """Identify protected objects preserved by a reference expression.

        Approved Pandas/NumPy calls end propagation: normal transformations
        such as ``working = df.copy()`` and ``values = pd.to_numeric(...)``
        produce new in-memory data and remain legal. A bare module/DataFrame
        object, module namespace, container holding one, or identity-style
        call remains a capability and may not be rebound.
        """

        if node is None:
            return frozenset()
        if isinstance(node, ast.Name):
            return self._alias_origins.get(node.id, frozenset())
        if isinstance(node, ast.Attribute):
            origins = self._origins(node.value)
            # Selecting a Series/column from a DataFrame is ordinary data
            # transformation, not an alias of the DataFrame object.  Pandas
            # and NumPy namespaces, however, must retain their provenance.
            return frozenset(origin for origin in origins if origin in {"pd", "np"})
        if isinstance(node, ast.Subscript):
            origins = self._origins(node.value)
            if self._is_container_expression(node.value):
                return origins
            return frozenset(origin for origin in origins if origin in {"pd", "np"})
        if isinstance(node, ast.Starred):
            return self._origins(node.value)
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            origins: set[str] = set()
            for item in node.elts:
                origins.update(self._origins(item))
            return frozenset(origins)
        if isinstance(node, ast.Dict):
            origins = set()
            for item in (*node.keys, *node.values):
                origins.update(self._origins(item))
            return frozenset(origins)
        if isinstance(node, ast.IfExp):
            return self._origins(node.body) | self._origins(node.orelse)
        if isinstance(node, ast.BoolOp):
            origins: set[str] = set()
            for value in node.values:
                origins.update(self._origins(value))
            return frozenset(origins)
        if isinstance(node, ast.NamedExpr):
            return self._origins(node.value)
        if isinstance(node, ast.Lambda):
            origins = set(self._origins(node.body))
            for default in (*node.args.defaults, *node.args.kw_defaults):
                origins.update(self._origins(default))
            return frozenset(origins)
        if isinstance(node, ast.Call):
            # Direct calls into approved Pandas/NumPy/DataFrame APIs produce
            # ordinary in-memory values. Container extraction, lambdas and
            # user-bound callables can instead return the exact capability.
            if isinstance(node.func, ast.Attribute):
                receiver_origins = self._origins(node.func.value)
                if self._is_container_expression(node.func.value):
                    return receiver_origins
                return frozenset()
            if isinstance(node.func, ast.Lambda):
                origins = set(self._origins(node.func))
                for argument in (*node.args, *(item.value for item in node.keywords)):
                    origins.update(self._origins(argument))
                return frozenset(origins)
            if isinstance(node.func, ast.Name):
                pass_through_builtins = {
                    "dict",
                    "enumerate",
                    "filter",
                    "list",
                    "map",
                    "max",
                    "min",
                    "next",
                    "reversed",
                    "set",
                    "sorted",
                    "tuple",
                    "zip",
                }
                primitive_builtins = {
                    "abs",
                    "all",
                    "any",
                    "bool",
                    "float",
                    "int",
                    "isinstance",
                    "issubclass",
                    "len",
                    "range",
                    "round",
                    "slice",
                    "str",
                    "sum",
                }
                if node.func.id in primitive_builtins:
                    return frozenset()
                origins = set()
                for argument in (*node.args, *(item.value for item in node.keywords)):
                    argument_origins = self._origins(argument)
                    if node.func.id in pass_through_builtins:
                        argument_origins = frozenset(
                            origin
                            for origin in argument_origins
                            if origin in {"pd", "np"}
                            or self._is_container_expression(argument)
                        )
                    origins.update(argument_origins)
                return frozenset(origins)
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            origins = set(self._origins(node.elt))
            generators = node.generators
        elif isinstance(node, ast.DictComp):
            origins = set(self._origins(node.key)) | set(self._origins(node.value))
            generators = node.generators
        else:
            return frozenset()
        for generator in generators:
            iter_origins = self._origins(generator.iter)
            if self._is_container_expression(generator.iter):
                origins.update(iter_origins)
            else:
                origins.update(origin for origin in iter_origins if origin in {"pd", "np"})
        return frozenset(origins)

    def _is_container_expression(self, node: ast.AST | None) -> bool:
        if isinstance(node, (ast.Tuple, ast.List, ast.Set, ast.Dict)):
            return True
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return True
        if isinstance(node, ast.Name):
            return node.id in self._protected_containers
        if isinstance(node, ast.IfExp):
            return self._is_container_expression(node.body) or self._is_container_expression(
                node.orelse
            )
        if isinstance(node, ast.NamedExpr):
            return self._is_container_expression(node.value)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return node.func.id in {
                "dict",
                "enumerate",
                "filter",
                "list",
                "map",
                "reversed",
                "set",
                "sorted",
                "tuple",
                "zip",
            }
        return False

    @staticmethod
    def _is_result_df_target(targets: list[ast.AST]) -> bool:
        return (
            len(targets) == 1
            and isinstance(targets[0], ast.Name)
            and targets[0].id == "result_df"
        )

    def _check_alias_binding(
        self,
        node: ast.AST,
        targets: list[ast.AST],
        value: ast.AST | None,
    ) -> None:
        origins = self._origins(value)
        target_names: set[str] = set()
        for target in targets:
            target_names.update(_bound_names(target))

        # The contract deliberately permits the final output to refer to the
        # supplied DataFrame directly.  Pandas/NumPy modules are never valid
        # outputs, and every other target is an alias/capability escape.
        result_df_exception = self._is_result_df_target(targets) and origins <= {"df"}
        if origins and not result_df_exception:
            origin_text = ", ".join(sorted(origins))
            target_text = ", ".join(sorted(target_names)) or "an assignment target"
            self._add(
                node,
                "protected-alias",
                f"cannot bind protected object(s) {origin_text} through {target_text}",
            )

        # Propagate provenance even after recording a finding.  This keeps the
        # rest of a malicious program fail-closed and lets attribute policy use
        # the original pd/np identity rather than the spelling of an alias.
        if origins:
            for name in target_names:
                self._alias_origins[name] = origins
                if self._is_container_expression(value):
                    self._protected_containers.add(name)
        if self._is_result_df_target(targets) and not origins:
            # Whatever expression produced it, result_df is a DataFrame by the
            # execution contract.  A later bare alias of it is still blocked.
            self._alias_origins["result_df"] = frozenset({"df"})

    def visit_Assign(self, node: ast.Assign) -> None:
        self._check_alias_binding(node, list(node.targets), node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._check_alias_binding(node, [node.target], node.value)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self._check_alias_binding(node, [node.target], node.value)
        self.generic_visit(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._check_alias_binding(node, [node.target], node.value)
        self.generic_visit(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        origins = self._origins(node)
        if origins:
            self._add(
                node,
                "protected-alias",
                "lambda cannot capture or return a protected sandbox object",
            )
        self.generic_visit(node)

    def _visit_container(self, node: ast.AST) -> None:
        module_origins = self._origins(node) & {"pd", "np"}
        if module_origins:
            self._add(
                node,
                "protected-container",
                "Pandas/NumPy modules or namespaces cannot be stored in a container",
            )
        self.generic_visit(node)

    def visit_List(self, node: ast.List) -> None:
        self._visit_container(node)

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self._visit_container(node)

    def visit_Set(self, node: ast.Set) -> None:
        self._visit_container(node)

    def visit_Dict(self, node: ast.Dict) -> None:
        self._visit_container(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        attribute = node.attr
        root = _root_name(node)
        root_origins = self._alias_origins.get(root or "", frozenset())
        if attribute.startswith("_"):
            self._add(node, "private-attribute", f"attribute {attribute!r} is not allowed")
        elif attribute in _FORBIDDEN_ATTRIBUTES:
            self._add(node, "dangerous-attribute", f"attribute {attribute!r} is not allowed")
        elif "pd" in root_origins:
            # For direct pd.foo access use a positive allowlist.  Chained access is
            # allowed only after the direct attribute itself passes this check.
            direct = node.value
            if attribute in _FORBIDDEN_PANDAS_NAMESPACES:
                self._add(node, "pandas-namespace", f"pandas namespace {attribute!r} is blocked")
            elif isinstance(direct, ast.Name) and attribute not in _SAFE_PD_ROOT_ATTRIBUTES:
                self._add(
                    node,
                    "pandas-api",
                    f"pandas attribute {attribute!r} is outside the safe API",
                )
        elif "np" in root_origins and isinstance(node.value, ast.Name):
            if attribute not in _SAFE_NP_ROOT_ATTRIBUTES:
                self._add(
                    node,
                    "numpy-api",
                    f"NumPy attribute {attribute!r} is outside the safe API",
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        """Reject string-based dispatch to methods the attribute check would block.

        Pandas accepts method names in helpers such as ``agg``.  Without this
        check, ``df.agg('to_csv', ...)`` could conceal a file API in a string.
        Process-level I/O blocking would still stop it, but rejecting it before
        spawn gives a clearer and cheaper failure.
        """

        preserved_origins = self._origins(node)
        if preserved_origins:
            self._add(
                node,
                "protected-alias",
                "call may preserve or expose a protected sandbox object",
            )

        dispatcher = node.func.attr if isinstance(node.func, ast.Attribute) else ""
        if dispatcher in {"agg", "aggregate", "apply", "transform", "pipe"}:
            candidates = list(node.args[:1])
            candidates.extend(
                keyword.value for keyword in node.keywords if keyword.arg in {"func", "function"}
            )
            for candidate in candidates:
                for text_node in ast.walk(candidate):
                    if (
                        isinstance(text_node, ast.Constant)
                        and isinstance(text_node.value, str)
                        and text_node.value.casefold() in _FORBIDDEN_ATTRIBUTES
                    ):
                        self._add(
                            text_node,
                            "indirect-dispatch",
                            f"indirect call to {text_node.value!r} is not allowed",
                        )
        self.generic_visit(node)


class ASTGuard:
    """Parse and validate a constrained DataFrame transformation program."""

    def __init__(self, *, max_code_chars: int = 100_000, require_result: bool = True) -> None:
        self.max_code_chars = max_code_chars
        self.require_result = require_result

    def inspect(self, code: str) -> list[SecurityFinding]:
        if not isinstance(code, str):
            return [SecurityFinding(1, 1, "invalid-code", "code must be a string")]
        if not code.strip():
            return [SecurityFinding(1, 1, "empty-code", "code must not be empty")]
        if len(code) > self.max_code_chars:
            return [
                SecurityFinding(
                    1,
                    1,
                    "code-size",
                    f"code exceeds the {self.max_code_chars} character limit",
                )
            ]
        try:
            tree = ast.parse(code, filename="<agent-transform>", mode="exec")
        except SyntaxError as exc:
            return [
                SecurityFinding(
                    exc.lineno or 1,
                    exc.offset or 1,
                    "syntax-error",
                    exc.msg,
                )
            ]
        visitor = _GuardVisitor()
        visitor.visit(tree)
        if self.require_result and not _assigns_name(tree, "result_df"):
            visitor.findings.append(
                SecurityFinding(
                    1,
                    1,
                    "missing-result",
                    "code must assign the final DataFrame to result_df",
                )
            )
        return visitor.findings

    def validate(self, code: str) -> None:
        findings = self.inspect(code)
        if findings:
            detail = "; ".join(item.format() for item in findings[:8])
            if len(findings) > 8:
                detail += f"; and {len(findings) - 8} more finding(s)"
            raise SandboxSecurityError(detail)

    def is_safe(self, code: str) -> bool:
        return not self.inspect(code)


def _assigns_name(tree: ast.AST, name: str) -> bool:
    for node in ast.walk(tree):
        targets: list[ast.AST] = []
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            target = node.target if not isinstance(node, ast.Assign) else None
            targets = node.targets if isinstance(node, ast.Assign) else [target]
        elif isinstance(node, ast.AugAssign):
            targets = [node.target]
        for target in targets:
            if isinstance(target, ast.Name) and target.id == name:
                return True
    return False


def validate_code(code: str) -> None:
    """Convenience API used by the planner and tests."""

    ASTGuard().validate(code)
