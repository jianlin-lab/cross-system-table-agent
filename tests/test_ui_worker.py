from __future__ import annotations

import os
import time

import pytest
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication

from cross_system_table_agent.ui.worker import WorkerFailure, WorkerManager


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def wait_until(qapp: QApplication, predicate, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.005)
    qapp.processEvents()
    assert predicate()


def test_worker_manager_returns_result_without_blocking_gui(qapp: QApplication) -> None:
    manager = WorkerManager()
    results: list[int] = []
    manager.submit(lambda left, right: left + right, 20, 22, on_result=results.append)
    assert manager.has_active_tasks
    wait_until(qapp, lambda: not manager.has_active_tasks)
    assert results == [42]


def test_worker_manager_reports_structured_failure(qapp: QApplication) -> None:
    manager = WorkerManager()
    failures: list[WorkerFailure] = []

    def fail() -> None:
        raise ValueError("bad conversion")

    manager.submit(fail, on_error=failures.append)
    wait_until(qapp, lambda: not manager.has_active_tasks)
    assert failures[0].exception_type == "ValueError"
    assert failures[0].message == "bad conversion"
    assert "raise ValueError" in failures[0].traceback


def test_worker_callbacks_are_marshaled_to_gui_thread(qapp: QApplication) -> None:
    manager = WorkerManager()
    gui_thread = QThread.currentThread()
    callback_threads: list[QThread] = []

    manager.submit(
        lambda: 7,
        on_result=lambda _value: callback_threads.append(QThread.currentThread()),
    )
    wait_until(qapp, lambda: not manager.has_active_tasks)

    assert callback_threads == [gui_thread]
