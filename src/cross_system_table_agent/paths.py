"""Application-owned filesystem locations.

The input spreadsheets selected by a user are never placed here and are never
opened for writing.  Only application state, logs, temporary sandbox files and
explicitly exported results live below these directories.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from platformdirs import user_cache_dir, user_data_dir, user_log_dir


APP_NAME = "CrossSystemTableAgent"
APP_AUTHOR = "CrossSystemTableAgent"


@dataclass(frozen=True, slots=True)
class AppPaths:
    data_dir: Path
    cache_dir: Path
    log_dir: Path
    database: Path
    sandbox_dir: Path

    def ensure(self) -> "AppPaths":
        for directory in (self.data_dir, self.cache_dir, self.log_dir, self.sandbox_dir):
            directory.mkdir(parents=True, exist_ok=True)
        return self


def get_app_paths(*, portable_root: Path | None = None) -> AppPaths:
    """Resolve writable locations for an installed or portable application."""

    if portable_root is None:
        configured_root = os.environ.get("CROSS_SYSTEM_TABLE_AGENT_PORTABLE_ROOT", "").strip()
        if configured_root:
            portable_root = Path(configured_root)
    if portable_root is not None:
        root = Path(portable_root).expanduser().resolve()
        data = root / "data"
        cache = root / "cache"
        logs = root / "logs"
    else:
        data = Path(user_data_dir(APP_NAME, APP_AUTHOR, roaming=True))
        cache = Path(user_cache_dir(APP_NAME, APP_AUTHOR))
        logs = Path(user_log_dir(APP_NAME, APP_AUTHOR))
    return AppPaths(
        data_dir=data,
        cache_dir=cache,
        log_dir=logs,
        database=data / "workflows.sqlite3",
        sandbox_dir=cache / "sandbox",
    ).ensure()


__all__ = ["APP_AUTHOR", "APP_NAME", "AppPaths", "get_app_paths"]
