from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import cross_system_table_agent.sandbox.executor as executor_module
from cross_system_table_agent.sandbox import (
    SandboxConfig,
    SandboxExecutionError,
    SandboxExecutor,
    SandboxSecurityError,
    SandboxTimeoutError,
)


def test_executor_runs_in_spawned_process_and_preserves_input() -> None:
    source = pd.DataFrame(
        {
            "name": [" Alice ", "Bob "],
            "amount": ["1.5", "bad"],
            "date": ["2026-08-29", None],
        }
    )
    original = source.copy(deep=True)
    code = """
result_df = df.copy()
result_df["name"] = result_df["name"].astype(str).str.strip()
result_df["amount"] = pd.to_numeric(result_df["amount"], errors="coerce")
result_df["date"] = pd.to_datetime(result_df["date"], errors="coerce")
"""
    result = SandboxExecutor(SandboxConfig(timeout_seconds=20)).execute(source, code)
    assert result.success, result.error
    assert result.stdout == ""
    assert result.input_shape == (2, 3)
    assert result.output_shape == (2, 3)
    assert result.dataframe["name"].tolist() == ["Alice", "Bob"]
    assert result.dataframe["amount"].iloc[0] == 1.5
    assert pd.isna(result.dataframe["amount"].iloc[1])
    pd.testing.assert_frame_equal(source, original)


def test_executor_rejects_file_write_before_process_start(tmp_path: Path) -> None:
    destination = tmp_path / "escape.html"
    code = f"result_df = df\ndf.to_html(buf={str(destination)!r})"
    result = SandboxExecutor().execute(pd.DataFrame({"a": [1]}), code)
    assert result.success is False
    assert result.failure_kind == "security"
    assert result.violations
    assert not destination.exists()


@pytest.mark.parametrize(
    "code",
    [
        "p = pd\nx = p.io\nresult_df = df.copy()",
        "n = np\nx = n.ctypeslib\nresult_df = df.copy()",
        "source_alias = df\nresult_df = source_alias.copy()",
        "module_box = [pd]\nresult_df = df.copy()",
        "first, second = (pd, np)\nresult_df = df.copy()",
        "result_df = df.copy()\nif (module_alias := pd):\n    pass",
        "p = [pd].pop()\nx = p.io\nresult_df = df.copy()",
        "n = (lambda value: value)(np)\nx = n.ctypeslib\nresult_df = df.copy()",
    ],
)
def test_executor_rejects_protected_aliases_before_spawn(code: str) -> None:
    result = SandboxExecutor().execute(pd.DataFrame({"a": [1]}), code)
    assert result.success is False
    assert result.failure_kind == "security"
    assert any("protected-alias" in violation for violation in result.violations)


def test_executor_times_out_infinite_loop() -> None:
    result = SandboxExecutor(SandboxConfig(timeout_seconds=0.5)).execute(
        pd.DataFrame({"a": [1]}), "while True:\n    pass\nresult_df = df"
    )
    assert result.success is False
    assert result.failure_kind == "timeout"
    with pytest.raises(SandboxTimeoutError):
        SandboxExecutor(SandboxConfig(timeout_seconds=0.5)).execute_dataframe(
            "while True:\n    pass\nresult_df = df", pd.DataFrame({"a": [1]})
        )


def test_executor_returns_clear_runtime_error_and_convenience_method_raises() -> None:
    executor = SandboxExecutor(SandboxConfig(timeout_seconds=20))
    source = pd.DataFrame({"a": [1]})
    code = 'result_df = df["missing"].to_frame()'
    result = executor.execute(source, code)
    assert result.success is False
    assert result.failure_kind == "execution"
    assert "KeyError" in (result.error or "")
    with pytest.raises(SandboxExecutionError, match="KeyError"):
        executor.execute_dataframe(code, source)


def test_execute_dataframe_raises_security_error() -> None:
    with pytest.raises(SandboxSecurityError, match="AST safety policy"):
        SandboxExecutor().execute_dataframe(
            "import os\nresult_df = df", pd.DataFrame({"a": [1]})
        )


def test_memory_monitor_unavailable_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(executor_module, "_rss_bytes", lambda _pid: None)

    result = SandboxExecutor(SandboxConfig(timeout_seconds=5)).execute(
        pd.DataFrame({"a": [1]}), "result_df = df.copy()"
    )

    assert result.success is False
    assert result.failure_kind == "resource"
    assert "monitor is unavailable" in (result.error or "")
