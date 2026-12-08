"""Controlled, non-pickle DataFrame transport for the sandbox process."""

from __future__ import annotations

import io
from typing import Any


FORMAT_VERSION = 1


class SandboxSerializationError(ValueError):
    """A DataFrame could not be transported within configured safety limits."""


def dataframe_to_payload(dataframe: Any, *, max_bytes: int) -> dict[str, Any]:
    import pandas as pd

    if not isinstance(dataframe, pd.DataFrame):
        raise SandboxSerializationError("sandbox input must be a pandas DataFrame")
    if not dataframe.columns.is_unique:
        raise SandboxSerializationError(
            "dynamic-code sandbox requires unique column names; resolve duplicate headers first"
        )
    try:
        data = dataframe.to_json(
            orient="table",
            date_format="iso",
            date_unit="ms",
            force_ascii=False,
            default_handler=str,
            index=True,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise SandboxSerializationError(f"could not serialise DataFrame: {exc}") from exc
    size = len(data.encode("utf-8"))
    if size > max_bytes:
        raise SandboxSerializationError(
            f"serialised DataFrame is {size} bytes, above the {max_bytes} byte limit"
        )
    return {"version": FORMAT_VERSION, "encoding": "pandas-table-json", "data": data, "bytes": size}


def payload_to_dataframe(payload: dict[str, Any], *, max_bytes: int) -> Any:
    import pandas as pd

    if not isinstance(payload, dict) or payload.get("version") != FORMAT_VERSION:
        raise SandboxSerializationError("unsupported sandbox DataFrame payload")
    if payload.get("encoding") != "pandas-table-json" or not isinstance(payload.get("data"), str):
        raise SandboxSerializationError("invalid sandbox DataFrame payload")
    data = payload["data"]
    size = len(data.encode("utf-8"))
    if size > max_bytes:
        raise SandboxSerializationError(
            f"sandbox payload is {size} bytes, above the {max_bytes} byte limit"
        )
    try:
        return pd.read_json(io.StringIO(data), orient="table")
    except (TypeError, ValueError, OverflowError) as exc:
        raise SandboxSerializationError(f"could not deserialise DataFrame: {exc}") from exc

