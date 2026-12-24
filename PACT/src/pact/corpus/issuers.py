"""Classify historical security identifiers and normalize issuer records."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta


def classify_code(code: str) -> dict:
    """Apply only the number ranges stated in S02; unknown ranges stay unknown."""
    if not isinstance(code, str) or re.fullmatch(r'[0-9]{6}', code) is None:
        raise ValueError('security code must be a six-digit string')
    prefix = code[:3]
    if prefix in ('600', '601', '603', '605'):
        values = ('SSE', 'main', 'A_share', 1)
    elif prefix == '688':
        values = ('SSE', 'star', 'A_share', 1)
    elif prefix == '689':
        values = ('SSE', 'star', 'depositary_receipt', 1)
    elif prefix == '900':
        values = ('SSE', 'main', 'B_share', 0)
    elif prefix in ('000', '001', '002', '003'):
        values = ('SZSE', 'main', 'A_share', 1)
    elif prefix in ('300', '301', '302'):
        values = ('SZSE', 'chinext', 'A_share', 1)
    elif prefix in ('200', '201'):
        values = ('SZSE', 'main', 'B_share', 0)
    elif code.startswith(('4', '8', '920')):
        values = ('BSE', 'bse', 'A_share', 0)
    else:
        values = (None, None, 'unknown', 0)
    return dict(zip(('exchange', 'board', 'security_type', 'in_scope'), values))


def parse_sid(sid: str) -> tuple[str, str]:
    if (
        not isinstance(sid, str)
        or (match := re.fullmatch(r'CN\.EQ\.(SSE|SZSE|BSE)\.([0-9]{6})', sid)) is None
    ):
        raise ValueError(f'Invalid snapshot sid: {sid!r}')
    return match[2], match[1]


def iso_date(value) -> str | None:
    if value is None or value == '':
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str):
        return date.fromisoformat(value).isoformat()
    raise ValueError(f'Unsupported date value: {value!r}')


def compress_names(observations):
    """Compress ordered (date, name, rows) observations into half-open intervals.

    A missing name interrupts the interval at that observed day. The last
    interval ends one calendar day after the final observation, not infinity.
    Missing calendar days between snapshot observations do not themselves
    create evidence of a name change (weekends are not supplied as observations).
    """
    current_name = start = last_date = None
    count = 0
    for day, name, rows in observations:
        if last_date is not None and day <= last_date:
            raise ValueError('Name observations must have strictly increasing dates')
        if rows < 1:
            raise ValueError('Observation rows must be positive')
        if name != current_name:
            if current_name is not None:
                yield current_name, start, day, count
            current_name, start, count = name, day, 0
        if name is not None:
            count += rows
        last_date = day
    if current_name is not None:
        yield (
            current_name,
            start,
            (date.fromisoformat(last_date) + timedelta(days=1)).isoformat(),
            count,
        )
