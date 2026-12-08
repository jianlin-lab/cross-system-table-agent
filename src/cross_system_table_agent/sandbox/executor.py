"""Spawn-process executor for AST-approved DataFrame transformation code."""

from __future__ import annotations

import contextlib
import io
import multiprocessing
import os
import time
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from typing import Any

from .guard import ASTGuard, SandboxSecurityError
from .serialization import (
    SandboxSerializationError,
    dataframe_to_payload,
    payload_to_dataframe,
)


class SandboxError(RuntimeError):
    """Base exception raised by the convenience execution API."""


class SandboxExecutionError(SandboxError):
    """Approved code failed while running or returned an invalid result."""


class SandboxTimeoutError(SandboxError):
    """The isolated process exceeded its wall-clock timeout."""


class SandboxResourceError(SandboxError):
    """The isolated process exceeded a configured resource/output limit."""


@dataclass(frozen=True, slots=True)
class SandboxConfig:
    timeout_seconds: float = 15.0
    max_memory_mb: int = 1024
    max_input_bytes: int = 128 * 1024 * 1024
    max_output_bytes: int = 128 * 1024 * 1024
    max_output_rows: int = 5_000_000
    max_output_columns: int = 10_000
    poll_interval_seconds: float = 0.05

    def __post_init__(self) -> None:
        if not 0.1 <= self.timeout_seconds <= 3600:
            raise ValueError("timeout_seconds must be between 0.1 and 3600")
        if self.max_memory_mb < 128:
            raise ValueError("max_memory_mb must be at least 128")
        if self.max_input_bytes < 1024 or self.max_output_bytes < 1024:
            raise ValueError("serialisation limits must be at least 1024 bytes")
        if self.max_output_rows < 1 or self.max_output_columns < 1:
            raise ValueError("output shape limits must be positive")
        if not 0.01 <= self.poll_interval_seconds <= 1.0:
            raise ValueError("poll interval must be between 0.01 and 1.0 seconds")


@dataclass(slots=True)
class SandboxResult:
    success: bool
    dataframe: Any | None = None
    error: str | None = None
    duration_ms: int = 0
    stdout: str = ""
    violations: list[str] = field(default_factory=list)
    failure_kind: str | None = None
    input_shape: tuple[int, int] | None = None
    output_shape: tuple[int, int] | None = None


_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "issubclass": issubclass,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "next": next,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "RuntimeError": RuntimeError,
}


def _apply_posix_limits(config: SandboxConfig) -> None:
    """Best-effort CPU limit; memory is also watched by the parent on every OS."""

    if os.name == "nt":
        return
    try:
        import resource

        cpu_seconds = max(1, int(config.timeout_seconds) + 1)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
    except (ImportError, OSError, ValueError):
        # Parent wall-clock and RSS monitors remain in force.
        return


def _sandbox_worker(
    send_conn: Connection,
    payload: dict[str, Any],
    code: str,
    config: SandboxConfig,
) -> None:
    """Top-level target is required for Windows ``spawn`` and PyInstaller."""

    try:
        # Limit native math thread fan-out before importing pandas/numpy.
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        os.environ["NUMEXPR_NUM_THREADS"] = "1"
        _apply_posix_limits(config)

        import numpy as np
        import pandas as pd

        dataframe = payload_to_dataframe(payload, max_bytes=config.max_input_bytes)
        globals_scope: dict[str, Any] = {
            "__builtins__": _SAFE_BUILTINS,
            "pd": pd,
            "np": np,
            "df": dataframe.copy(deep=True),
        }
        locals_scope: dict[str, Any] = {}
        compiled = compile(code, "<agent-transform>", "exec", dont_inherit=True, optimize=2)
        _disable_process_io()
        # Generated code cannot call print and output is never returned, but redirect
        # library chatter so a packaged desktop app has no stray console output.
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(compiled, globals_scope, locals_scope)
        result = locals_scope.get("result_df", globals_scope.get("result_df"))
        if not isinstance(result, pd.DataFrame):
            raise TypeError("result_df must be a pandas DataFrame")
        rows, columns = result.shape
        if rows > config.max_output_rows:
            raise SandboxResourceError(
                f"result has {rows} rows, above the {config.max_output_rows} row limit"
            )
        if columns > config.max_output_columns:
            raise SandboxResourceError(
                f"result has {columns} columns, above the {config.max_output_columns} column limit"
            )
        output = dataframe_to_payload(result, max_bytes=config.max_output_bytes)
        send_conn.send(
            {
                "ok": True,
                "payload": output,
                "shape": (int(rows), int(columns)),
            }
        )
    except BaseException as exc:  # process boundary must convert all failures to data
        kind = "resource" if isinstance(exc, (MemoryError, SandboxResourceError)) else "execution"
        message = f"{type(exc).__name__}: {str(exc)[:1000]}"
        try:
            send_conn.send({"ok": False, "kind": kind, "error": message})
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        send_conn.close()


def _disable_process_io() -> None:
    """Defense in depth after trusted imports and input deserialisation finish.

    AST validation and restricted globals are the primary controls.  These process-
    local monkeypatches make accidental access through a third-party object fail
    closed as well.  The worker exits immediately afterwards, so no state leaks
    back into the desktop process.
    """

    import builtins
    import socket
    import subprocess

    def blocked(*_: Any, **__: Any) -> Any:
        raise PermissionError("file, network and process access is disabled in the sandbox")

    builtins.open = blocked
    socket.socket = blocked
    socket.create_connection = blocked
    for name in (
        "Popen",
        "run",
        "call",
        "check_call",
        "check_output",
        "getoutput",
        "getstatusoutput",
    ):
        setattr(subprocess, name, blocked)
    os.system = blocked
    os.popen = blocked


def _rss_bytes(pid: int) -> int | None:
    try:
        import psutil

        process = psutil.Process(pid)
        total = process.memory_info().rss
        for child in process.children(recursive=True):
            try:
                total += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return total
    except Exception:
        return None


def _stop_process(process: multiprocessing.Process) -> None:
    if process.pid is None:
        return
    if not process.is_alive():
        process.join(timeout=0.2)
        return
    native_children: list[Any] = []
    try:
        import psutil

        native_children = psutil.Process(process.pid).children(recursive=True)
        for child in reversed(native_children):
            try:
                child.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    except Exception:
        native_children = []
    process.terminate()
    process.join(timeout=1.0)
    if process.is_alive() and hasattr(process, "kill"):
        process.kill()
        process.join(timeout=1.0)
    if native_children:
        try:
            import psutil

            _gone, alive = psutil.wait_procs(native_children, timeout=0.5)
            for child in alive:
                try:
                    child.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except Exception:
            pass


class SandboxExecutor:
    """Validate and execute DataFrame code in a fresh spawned process."""

    def __init__(
        self,
        config: SandboxConfig | None = None,
        *,
        guard: ASTGuard | None = None,
    ) -> None:
        self.config = config or SandboxConfig()
        self.guard = guard or ASTGuard()

    def execute(self, dataframe: Any, code: str) -> SandboxResult:
        started = time.perf_counter()
        input_shape = tuple(dataframe.shape) if hasattr(dataframe, "shape") else None
        findings = self.guard.inspect(code)
        if findings:
            return SandboxResult(
                success=False,
                error="Generated code was rejected by the AST safety policy",
                duration_ms=int((time.perf_counter() - started) * 1000),
                violations=[finding.format() for finding in findings],
                failure_kind="security",
                input_shape=input_shape,
            )
        try:
            payload = dataframe_to_payload(dataframe, max_bytes=self.config.max_input_bytes)
        except SandboxSerializationError as exc:
            return SandboxResult(
                success=False,
                error=str(exc),
                duration_ms=int((time.perf_counter() - started) * 1000),
                failure_kind="serialization",
                input_shape=input_shape,
            )

        context = multiprocessing.get_context("spawn")
        recv_conn, send_conn = context.Pipe(duplex=False)
        process = context.Process(
            target=_sandbox_worker,
            args=(send_conn, payload, code, self.config),
            name="table-agent-sandbox",
            daemon=True,
        )
        response: dict[str, Any] | None = None
        failure_kind: str | None = None
        failure_message: str | None = None
        try:
            process.start()
            send_conn.close()
            deadline = started + self.config.timeout_seconds
            memory_limit = self.config.max_memory_mb * 1024 * 1024
            if process.pid and _rss_bytes(process.pid) is None:
                failure_kind = "resource"
                failure_message = "sandbox memory monitor is unavailable; execution failed closed"
            while True:
                if failure_message:
                    break
                if recv_conn.poll(self.config.poll_interval_seconds):
                    try:
                        response = recv_conn.recv()
                    except EOFError:
                        response = None
                    break
                now = time.perf_counter()
                if now >= deadline:
                    failure_kind = "timeout"
                    failure_message = (
                        f"sandbox exceeded the {self.config.timeout_seconds:g} second timeout"
                    )
                    break
                if process.pid:
                    rss = _rss_bytes(process.pid)
                    if rss is None:
                        failure_kind = "resource"
                        failure_message = (
                            "sandbox memory monitor became unavailable; execution failed closed"
                        )
                        break
                    if rss > memory_limit:
                        failure_kind = "resource"
                        failure_message = (
                            f"sandbox exceeded the {self.config.max_memory_mb} MB memory limit"
                        )
                        break
                if not process.is_alive():
                    if recv_conn.poll():
                        try:
                            response = recv_conn.recv()
                        except EOFError:
                            response = None
                    break
        except (OSError, RuntimeError) as exc:
            failure_kind = "process"
            failure_message = f"could not start sandbox process: {exc}"
        finally:
            _stop_process(process)
            recv_conn.close()
            try:
                send_conn.close()
            except OSError:
                pass

        duration_ms = int((time.perf_counter() - started) * 1000)
        if failure_message:
            return SandboxResult(
                success=False,
                error=failure_message,
                duration_ms=duration_ms,
                failure_kind=failure_kind,
                input_shape=input_shape,
            )
        if not isinstance(response, dict):
            return SandboxResult(
                success=False,
                error=f"sandbox exited without a result (exit code {process.exitcode})",
                duration_ms=duration_ms,
                failure_kind="process",
                input_shape=input_shape,
            )
        if not response.get("ok"):
            return SandboxResult(
                success=False,
                error=str(response.get("error") or "sandbox execution failed"),
                duration_ms=duration_ms,
                failure_kind=str(response.get("kind") or "execution"),
                input_shape=input_shape,
            )
        try:
            result_df = payload_to_dataframe(
                response["payload"], max_bytes=self.config.max_output_bytes
            )
        except (KeyError, SandboxSerializationError) as exc:
            return SandboxResult(
                success=False,
                error=f"invalid sandbox output: {exc}",
                duration_ms=duration_ms,
                failure_kind="serialization",
                input_shape=input_shape,
            )
        output_shape = tuple(int(value) for value in result_df.shape)
        return SandboxResult(
            success=True,
            dataframe=result_df,
            duration_ms=duration_ms,
            input_shape=input_shape,
            output_shape=output_shape,
        )

    def execute_dataframe(self, code: str, dataframe: Any) -> Any:
        """Return the DataFrame on success and raise a typed error on failure."""

        result = self.execute(dataframe, code)
        if result.success:
            return result.dataframe
        message = result.error or "sandbox execution failed"
        if result.failure_kind == "security":
            detail = "; ".join(result.violations)
            raise SandboxSecurityError(f"{message}: {detail}")
        if result.failure_kind == "timeout":
            raise SandboxTimeoutError(message)
        if result.failure_kind == "resource":
            raise SandboxResourceError(message)
        if result.failure_kind == "serialization":
            raise SandboxSerializationError(message)
        raise SandboxExecutionError(message)
