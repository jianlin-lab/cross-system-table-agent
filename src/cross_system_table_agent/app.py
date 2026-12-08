"""Windows desktop application bootstrap."""

from __future__ import annotations

import logging
import multiprocessing
import sys
from collections.abc import Sequence
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

from cross_system_table_agent import __version__
from cross_system_table_agent.logging_config import configure_logging
from cross_system_table_agent.paths import APP_AUTHOR, APP_NAME, get_app_paths
from cross_system_table_agent.services import ConversionService
from cross_system_table_agent.storage import (
    SecretStorageStatus,
    SecretStore,
    WorkflowRepository,
)
from cross_system_table_agent.ui import MainWindow
from cross_system_table_agent.ui.contracts import ConversionService as ConversionServiceProtocol


logger = logging.getLogger(__name__)


class _SmokeSecretStore:
    """No-op credential backend used only by the packaged startup smoke test."""

    status = SecretStorageStatus(
        backend="Smoke-test session memory",
        persistent=False,
        secure=True,
        warning="Release smoke test does not access the user's credential vault.",
    )

    def get_api_key(self) -> None:
        return None

    def has_api_key(self) -> bool:
        return False

    def set_api_key(self, _value: str) -> None:
        return None

    def delete_api_key(self) -> None:
        return None


def create_main_window(
    *,
    service: ConversionServiceProtocol | None = None,
    repository: WorkflowRepository | None = None,
    secret_store: SecretStore | None = None,
) -> MainWindow:
    """Create the fully wired production window while retaining test injection."""

    paths = get_app_paths()
    repository = repository or WorkflowRepository(paths.database)
    secret_store = secret_store or SecretStore(data_dir=paths.data_dir)
    service = service or ConversionService(
        repository=repository,
        secret_store=secret_store,
    )
    return MainWindow(
        service=service,
        repository=repository,
        secret_store=secret_store,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    service: ConversionServiceProtocol | None = None,
    repository: WorkflowRepository | None = None,
    secret_store: SecretStore | None = None,
) -> int:
    """Start the real PySide6 desktop event loop."""

    multiprocessing.freeze_support()
    arguments = list(argv) if argv is not None else list(sys.argv)
    verbose = "--verbose" in arguments
    smoke_test = "--smoke-test" in arguments
    qt_arguments = [
        argument
        for argument in arguments
        if argument not in {"--verbose", "--smoke-test"}
    ]
    paths = get_app_paths()
    configure_logging(paths.log_dir, verbose=verbose)
    if smoke_test and secret_store is None:
        secret_store = _SmokeSecretStore()  # type: ignore[assignment]
    QCoreApplication.setOrganizationName(APP_AUTHOR)
    QCoreApplication.setApplicationName(APP_NAME)
    QCoreApplication.setApplicationVersion(__version__)
    application = QApplication.instance()
    owns_application = application is None
    if application is None:
        application = QApplication(qt_arguments)
    application.setStyle("Fusion")
    application.setQuitOnLastWindowClosed(True)
    window = create_main_window(
        service=service,
        repository=repository,
        secret_store=secret_store,
    )
    window.show()
    logger.info("Desktop application started (version %s)", __version__)
    if smoke_test:
        # Instantiate/render the production window and prove that a benign
        # DataFrame can cross the real spawned Sandbox boundary.  This exercises
        # the PyInstaller multiprocessing runtime, not only Qt imports.
        application.processEvents()
        try:
            import pandas as pd

            from cross_system_table_agent.sandbox import SandboxConfig, SandboxExecutor

            sandbox_result = SandboxExecutor(
                SandboxConfig(timeout_seconds=30.0, max_memory_mb=1024)
            ).execute(
                pd.DataFrame({"value": [1, 2]}),
                'result_df = df.copy()\nresult_df["value"] = result_df["value"] + 1',
            )
            if (
                not sandbox_result.success
                or sandbox_result.dataframe is None
                or sandbox_result.dataframe["value"].tolist() != [2, 3]
            ):
                logger.error(
                    "Packaged sandbox smoke test failed: kind=%s error=%s",
                    sandbox_result.failure_kind,
                    sandbox_result.error,
                )
                return 3
        finally:
            window.close()
            application.processEvents()
        return 0
    if not owns_application:
        return 0
    return int(application.exec())


__all__ = ["create_main_window", "main"]
