from __future__ import annotations

import pytest

from cross_system_table_agent.sandbox import ASTGuard, SandboxSecurityError


def test_guard_accepts_typical_in_memory_pandas_transform() -> None:
    code = """
result_df = df.copy()
result_df["name"] = result_df["name"].astype(str).str.strip()
result_df["date"] = pd.to_datetime(result_df["date"], errors="coerce")
result_df["amount"] = np.where(result_df["amount"].isna(), 0, result_df["amount"])
"""
    ASTGuard().validate(code)


def test_guard_accepts_computed_pandas_and_numpy_intermediates() -> None:
    code = """
working = df.copy()
numeric = pd.to_numeric(working["amount"], errors="coerce")
cleaned = np.where(numeric.isna(), 0, numeric)
result_df = working.assign(amount=cleaned)
"""
    ASTGuard().validate(code)


@pytest.mark.parametrize(
    "code",
    [
        "p = pd\nx = p.io\nresult_df = df.copy()",
        "n = np\nx = n.ctypeslib\nresult_df = df.copy()",
        "source_alias = df\nresult_df = source_alias.copy()",
        "module_box = [pd]\nresult_df = df.copy()",
        "module_box = {'numpy': np}\nresult_df = df.copy()",
        "left, right = (pd, np)\nresult_df = df.copy()",
        "module_box = [None]\nmodule_box[0] = pd\nresult_df = df.copy()",
        "result_df = df.copy()\nif (module_alias := np):\n    pass",
        "module_alias: object = pd\nresult_df = df.copy()",
        "p = pd\nq = p\nx = q.io\nresult_df = df.copy()",
        "p = [pd].pop()\nx = p.io\nresult_df = df.copy()",
        "n = {'module': np}.get('module')\nx = n.ctypeslib\nresult_df = df.copy()",
        "source_alias = [df][0]\nresult_df = source_alias.copy()",
        "p = (lambda: pd)()\nx = p.io\nresult_df = df.copy()",
        "identity = lambda value: value\nn = identity(np)\nresult_df = df.copy()",
        "p = max(pd, np, key=lambda _: 0)\nx = p.io\nresult_df = df.copy()",
        "p = None or pd\nx = p.io\nresult_df = df.copy()",
        "raise ValueError(pd)\nresult_df = df.copy()",
    ],
)
def test_guard_rejects_protected_object_aliases_in_all_assignment_forms(code: str) -> None:
    findings = ASTGuard().inspect(code)
    assert "protected-alias" in {item.rule for item in findings}


@pytest.mark.parametrize(
    "code, expected",
    [
        ("import os\nresult_df = df", "forbidden-syntax"),
        ("result_df = df\nopen('stolen.txt', 'w')", "forbidden-name"),
        ("result_df = df\neval('1 + 1')", "forbidden-name"),
        ("result_df = df\nexec('x = 1')", "forbidden-name"),
        ("result_df = df\n__import__('os').system('whoami')", "forbidden"),
        ("result_df = df\nos.system('whoami')", "forbidden"),
        ("result_df = df\nrequests.get('https://example.com')", "forbidden"),
        ("result_df = pd.read_csv('secret.csv')", "dangerous-attribute"),
        ("result_df = df\ndf.to_csv('secret.csv')", "dangerous-attribute"),
        ("result_df = df.query('x > 1')", "dangerous-attribute"),
        ("result_df = df\nnp.load('secret.npy')", "dangerous-attribute"),
        ("result_df = df\nx = df.__class__", "private-attribute"),
        ("result_df = df\nx = pd.io.common", "pandas-namespace"),
        ("result_df = df\npathlib.Path('x').write_text('x')", "forbidden"),
        ("result_df = df\ndf.to_html(buf='escape.html')", "dangerous-attribute"),
        ("result_df = df\ndf.to_markdown(buf='escape.md')", "dangerous-attribute"),
        ("result_df = df\ndf.to_string(buf='escape.txt')", "dangerous-attribute"),
        ("result_df = df\ndf.to_latex(buf='escape.tex')", "dangerous-attribute"),
        ('result_df = df\nx = "{x.__class__}".format_map({"x": df})', "dangerous-attribute"),
        ("result_df = df\ndf.to_gbq('project.dataset.table')", "dangerous-attribute"),
        ("result_df = df\ndf.agg('to_csv', path_or_buf='escape.csv')", "indirect-dispatch"),
    ],
)
def test_guard_rejects_file_network_shell_reflection_and_expression_escape(
    code: str, expected: str
) -> None:
    findings = ASTGuard().inspect(code)
    assert findings
    assert expected in " ".join(item.rule for item in findings)


def test_guard_requires_result_dataframe_assignment() -> None:
    with pytest.raises(SandboxSecurityError, match="result_df"):
        ASTGuard().validate('df["x"] = 1')


def test_guard_returns_bounded_clear_locations() -> None:
    with pytest.raises(SandboxSecurityError) as error:
        ASTGuard().validate("result_df = df\nopen('x')")
    assert "line 2" in str(error.value)
    assert "open" in str(error.value)
