"""Reusable QObject/QThread background execution primitives."""

from __future__ import annotations

import traceback as traceback_module
from dataclasses import dataclass
from typing import Any, Callable

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot


@dataclass(frozen=True, slots=True)
class WorkerFailure:
    exception_type: str
    message: str
    traceback: str


class FunctionWorker(QObject):
    """Run one synchronous callable in the thread owning this QObject."""

    started = Signal()
    result = Signal(object)
    error = Signal(object)
    finished = Signal()

    def __init__(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self._function = function
        self._args = args
        self._kwargs = kwargs

    @Slot()
    def run(self) -> None:
        self.started.emit()
        try:
            value = self._function(*self._args, **self._kwargs)
        except BaseException as exc:
            self.error.emit(
                WorkerFailure(
                    exception_type=type(exc).__name__,
                    message=str(exc) or repr(exc),
                    traceback="".join(
                        traceback_module.format_exception(type(exc), exc, exc.__traceback__)
                    ),
                )
            )
        else:
            self.result.emit(value)
        finally:
            self.finished.emit()


class _TaskCallbacks(QObject):
    """Marshal every Python/UI callback onto the manager's owning thread."""

    def __init__(
        self,
        manager: "WorkerManager",
        thread: QThread,
        *,
        on_result: Callable[[Any], None] | None,
        on_error: Callable[[WorkerFailure], None] | None,
        on_finished: Callable[[], None] | None,
    ) -> None:
        super().__init__(manager)
        self._manager = manager
        self._thread = thread
        self._on_result = on_result
        self._on_error = on_error
        self._on_finished = on_finished

    @Slot(object)
    def result(self, value: Any) -> None:
        if self._on_result is not None:
            self._on_result(value)

    @Slot(object)
    def error(self, failure: WorkerFailure) -> None:
        if self._on_error is not None:
            self._on_error(failure)

    @Slot()
    def finished(self) -> None:
        if self._on_finished is not None:
            self._on_finished()

    @Slot()
    def release(self) -> None:
        self._manager._release(self._thread)


class WorkerManager(QObject):
    """Own active worker threads and prevent premature QThread destruction."""

    active_count_changed = Signal(int)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._tasks: dict[QThread, tuple[FunctionWorker, _TaskCallbacks]] = {}

    @property
    def active_count(self) -> int:
        return len(self._tasks)

    @property
    def has_active_tasks(self) -> bool:
        return bool(self._tasks)

    def submit(
        self,
        function: Callable[..., Any],
        *args: Any,
        on_result: Callable[[Any], None] | None = None,
        on_error: Callable[[WorkerFailure], None] | None = None,
        on_finished: Callable[[], None] | None = None,
        **kwargs: Any,
    ) -> QThread:
        thread = QThread(self)
        worker = FunctionWorker(function, *args, **kwargs)
        callbacks = _TaskCallbacks(
            self,
            thread,
            on_result=on_result,
            on_error=on_error,
            on_finished=on_finished,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.result.connect(callbacks.result, Qt.ConnectionType.QueuedConnection)
        worker.error.connect(callbacks.error, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        worker.finished.connect(callbacks.finished, Qt.ConnectionType.QueuedConnection)
        thread.finished.connect(callbacks.release, Qt.ConnectionType.QueuedConnection)
        self._tasks[thread] = (worker, callbacks)
        self.active_count_changed.emit(self.active_count)
        thread.start()
        return thread

    def _release(self, thread: QThread) -> None:
        self._tasks.pop(thread, None)
        thread.deleteLater()
        self.active_count_changed.emit(self.active_count)

    def request_interruption(self) -> None:
        """Request cooperative cancellation from all active QThreads.

        Synchronous services need to check ``QThread.currentThread().isInterruptionRequested()``
        at safe boundaries if they want to support cancellation.
        """

        for thread in tuple(self._tasks):
            thread.requestInterruption()


__all__ = ["FunctionWorker", "WorkerFailure", "WorkerManager"]
