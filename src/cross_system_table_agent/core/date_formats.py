"""Shared date-format handling for operations and validation.

The Agent may naturally use either Python ``strftime`` directives or common
business-template tokens such as ``YYYYMMDD``.  Keeping the conversion in one
place prevents the executor and validator from disagreeing about a format.
"""

from __future__ import annotations


class DateFormatError(ValueError):
    """Raised when a non-Python date format is not in the supported whitelist."""


_ALIASES: dict[str, str] = {
    "YYYYMMDD": "%Y%m%d",
    "YYYY-MM-DD": "%Y-%m-%d",
    "YYYY/MM/DD": "%Y/%m/%d",
    "DD/MM/YYYY": "%d/%m/%Y",
    "DD-MM-YYYY": "%d-%m-%Y",
    "MM/DD/YYYY": "%m/%d/%Y",
    "MM-DD-YYYY": "%m-%d-%Y",
    "YYYYMMDDHHmmss": "%Y%m%d%H%M%S",
    "YYYY-MM-DD HH:mm:ss": "%Y-%m-%d %H:%M:%S",
    "YYYY/MM/DD HH:mm:ss": "%Y/%m/%d %H:%M:%S",
    "YYYY-MM-DD HH:mm": "%Y-%m-%d %H:%M",
    "YYYY/MM/DD HH:mm": "%Y/%m/%d %H:%M",
    "YYYY-MM-DDTHH:mm:ss": "%Y-%m-%dT%H:%M:%S",
    "YYYY-MM-DDTHH:mm:ssZ": "%Y-%m-%dT%H:%M:%SZ",
    # Common Java/.NET-style variants emitted by models and enterprise specs.
    "yyyyMMdd": "%Y%m%d",
    "yyyy-MM-dd": "%Y-%m-%d",
    "yyyy/MM/dd": "%Y/%m/%d",
    "dd/MM/yyyy": "%d/%m/%Y",
    "dd-MM-yyyy": "%d-%m-%Y",
    "MM/dd/yyyy": "%m/%d/%Y",
    "MM-dd-yyyy": "%m-%d-%Y",
    "yyyyMMddHHmmss": "%Y%m%d%H%M%S",
    "yyyy-MM-dd HH:mm:ss": "%Y-%m-%d %H:%M:%S",
    "yyyy/MM/dd HH:mm:ss": "%Y/%m/%d %H:%M:%S",
    "yyyy-MM-dd HH:mm": "%Y-%m-%d %H:%M",
    "yyyy/MM/dd HH:mm": "%Y/%m/%d %H:%M",
    "yyyy-MM-ddTHH:mm:ss": "%Y-%m-%dT%H:%M:%S",
    "yyyy-MM-ddTHH:mm:ssZ": "%Y-%m-%dT%H:%M:%SZ",
}


def normalize_date_format(date_format: str) -> str:
    """Return a Python ``strftime`` format for a supported date pattern.

    Python formats are passed through unchanged.  A plain, unknown token is
    rejected instead of being interpreted as literal output by ``strftime``.
    That fail-closed behaviour is important because ``"YYYYMMDD"`` would
    otherwise silently write the same eight letters into every output row.
    """

    if not isinstance(date_format, str):
        raise DateFormatError("date format must be a string")
    candidate = date_format.strip()
    if not candidate:
        raise DateFormatError("date format cannot be empty")
    if candidate in _ALIASES:
        return _ALIASES[candidate]
    if "%" in candidate:
        return candidate
    supported = ", ".join(sorted(_ALIASES))
    raise DateFormatError(
        f"Unsupported date format {date_format!r}; use Python strftime directives "
        f"or one of: {supported}"
    )


__all__ = ["DateFormatError", "normalize_date_format"]
