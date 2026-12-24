"""Normalize source identifiers, dates and text fields on ingestion."""

from __future__ import annotations

import re
from datetime import date, datetime, time, timedelta, timezone
from urllib.parse import urlsplit

BEIJING = timezone(timedelta(hours=8))


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


_CODE = re.compile(r"[0-9]{6}")


_TS_CODE = re.compile(r"([0-9]{6})\.(SH|SZ|BJ)")


_ATTACHMENT = re.compile(r"finalpage/([0-9]{4}-[0-9]{2}-[0-9]{2})/[0-9]+\.[Pp][Dd][Ff]")


def ms_to_beijing_date(value: object) -> str:
    """Convert integer Unix milliseconds to the UTC+08:00 calendar date.

    No rounding, seconds-to-milliseconds guessing, or local-system timezone is
    used. The accepted range is Python's representable datetime range after
    conversion. S01 only covers modern dates, when Beijing is fixed UTC+08:00.
    """
    if type(value) is not int:
        raise ValueError("timestamp_requires_integer_milliseconds")
    try:
        instant = _EPOCH + timedelta(milliseconds=value)
        return instant.astimezone(BEIJING).date().isoformat()
    except (OverflowError, ValueError) as exc:
        raise ValueError("timestamp_out_of_range") from exc


def earliest_available_at(date_str: str) -> str:
    """Return the next calendar day's midnight, including the +08:00 offset."""
    if not isinstance(date_str, str) or not _DATE.fullmatch(date_str):
        raise ValueError("disclosure_date_requires_yyyy_mm_dd")
    try:
        next_day = date.fromisoformat(date_str) + timedelta(days=1)
        return datetime.combine(next_day, time.min, BEIJING).isoformat()
    except (ValueError, OverflowError) as exc:
        raise ValueError("disclosure_date_invalid_or_out_of_range") from exc


def normalize_security_code(value: object, source: str) -> str:
    """Keep leading zeros; strip only a known Tushare exchange suffix.

    Multiple codes, numbers, empty values, whitespace and unrecognised shapes
    are rejected. In particular, short numeric strings are never zero-padded.
    The returned code does not establish A-share eligibility or stable identity.
    """
    if source not in {"cninfo_index", "tushare_anns_d"}:
        raise ValueError("security_code_unknown_source")
    if value is None or value == "":
        raise ValueError("security_code_missing")
    if isinstance(value, (list, tuple, set)):
        raise ValueError("security_code_multiple_or_container")
    if not isinstance(value, str):
        raise ValueError("security_code_requires_string")
    if any(delimiter in value for delimiter in (",", ";", "，", "；", "|", "/")):
        raise ValueError("security_code_multiple")
    pattern = _CODE if source == "cninfo_index" else _TS_CODE
    match = pattern.fullmatch(value)
    if not match:
        raise ValueError("security_code_invalid_format")
    return value if source == "cninfo_index" else match.group(1)


def normalize_attachment_url(value: object) -> str | None:
    """Return an observed CNINFO finalpage PDF path, without inventing a URL.

    Accept a relative path (optionally one leading slash) or an HTTP(S) URL
    whose authority is exactly static.cninfo.com.cn. Preserve filename case.
    Queries, fragments, encoded paths, credentials, ports and traversal paths
    are rejected rather than silently dropped. Empty values remain missing.
    """
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise ValueError("attachment_requires_string")
    if value != value.strip() or any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError("attachment_whitespace_or_control_character")
    try:
        parts = urlsplit(value)
    except ValueError as exc:
        raise ValueError("attachment_invalid_url") from exc
    if parts.query or parts.fragment or "?" in value or "#" in value:
        raise ValueError("attachment_query_or_fragment")
    if parts.scheme or parts.netloc:
        if parts.scheme not in {"http", "https"} or parts.netloc.lower() != "static.cninfo.com.cn":
            raise ValueError("attachment_unrecognised_origin")
        path = parts.path.removeprefix("/")
    else:
        path = parts.path.removeprefix("/")
    match = _ATTACHMENT.fullmatch(path)
    if not match:
        raise ValueError("attachment_invalid_relative_path")
    try:
        date.fromisoformat(match.group(1))
    except ValueError as exc:
        raise ValueError("attachment_invalid_path_date") from exc
    return path
