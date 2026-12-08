from __future__ import annotations

import logging
from pathlib import Path

from cross_system_table_agent.logging_config import configure_logging
from cross_system_table_agent.paths import get_app_paths


def test_portable_paths_and_redacted_logging(tmp_path):
    paths = get_app_paths(portable_root=tmp_path)
    assert paths.database.parent.is_dir()
    assert paths.sandbox_dir.is_dir()

    log_path = configure_logging(paths.log_dir, verbose=True)
    logging.getLogger("test").info("api_key=sk-this-secret-must-not-leak")
    for handler in logging.getLogger().handlers:
        handler.flush()
    text = log_path.read_text(encoding="utf-8")
    assert "sk-this-secret-must-not-leak" not in text
    assert "api_key=***" in text


def test_portable_root_can_be_isolated_by_environment(monkeypatch, tmp_path):
    isolated = tmp_path / "isolated-app-state"
    monkeypatch.setenv("CROSS_SYSTEM_TABLE_AGENT_PORTABLE_ROOT", str(isolated))

    paths = get_app_paths()

    assert paths.data_dir == (isolated / "data").resolve()
    assert paths.database == (isolated / "data" / "workflows.sqlite3").resolve()
    assert paths.cache_dir.is_dir()
    assert paths.log_dir.is_dir()
