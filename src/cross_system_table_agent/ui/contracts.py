"""Service boundary consumed by the desktop UI.

Implementations are synchronous by design.  :class:`MainWindow` always invokes
them through reusable QThread workers, so core services remain independent from
Qt and can be tested without a GUI.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ConversionService(Protocol):
    def test_connection(self, settings: dict[str, Any]) -> dict[str, Any]:
        """Perform a real LLM API connection test and return diagnostic metadata."""

    def analyze(
        self,
        source_path: str,
        target_path: str,
        instruction: str,
        *,
        source_sheet: str | None = None,
        target_sheet: str | None = None,
        source_header_row: str | int | None = "auto",
        target_header_row: str | int | None = "auto",
    ) -> dict[str, Any]:
        """Analyze source/target schemas and produce mappings plus operations."""

    def execute(
        self,
        analysis: dict[str, Any],
        *,
        mapping_overrides: dict[str, str] | None = None,
        issue_decisions: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Safely execute a confirmed transformation plan."""

    def refresh_plan_for_mapping_overrides(
        self,
        analysis: dict[str, Any],
        mapping_overrides: dict[str, str],
    ) -> dict[str, Any]:
        """Rewrite mappings and rescan data anomalies as a new candidate."""

    def refresh_plan_for_workflow(
        self,
        analysis: dict[str, Any],
        workflow_plan: dict[str, Any],
    ) -> dict[str, Any]:
        """Revalidate a stored workflow against the current files."""

    def export(
        self,
        execution: dict[str, Any],
        output_path: str,
        *,
        encoding: str = "target",
        overwrite: bool = False,
        delimiter: str | None = None,
    ) -> str:
        """Export a successful execution without overwriting either input file."""


__all__ = ["ConversionService"]
