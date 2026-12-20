"""Recognize company names and listing events in disclosure titles."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from datetime import date

RULE_VERSION = "document_flags_v1"


COMPANY_NAME = re.compile(r"[\u3400-\u9fffA-Za-z0-9（()）·•&＆\- \t]{2,}?有限公司")


def _compact(value: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value))


def comparable_short_name(name: str | None) -> str | None:
    """Remove only ST / *ST warning prefixes, never replace historical names."""
    if name is None:
        return None
    if not isinstance(name, str):
        raise ValueError("Historical short name must be text or None")
    value = _compact(name)
    value = re.sub(r"^\*?ST", "", value, flags=re.IGNORECASE)
    return value or None


def company_names_in_title(title: str) -> list[dict]:
    """Return literal name spans ending in 有限公司; punctuation separates issuers."""
    if not isinstance(title, str):
        raise ValueError("Title must be text")
    result = []
    for match in COMPANY_NAME.finditer(title):
        raw = match.group()
        leading = len(raw) - len(raw.lstrip())
        trailing = len(raw.rstrip())
        text = raw.strip()
        result.append(
            {"text": text, "start": match.start() + leading, "end": match.start() + trailing}
        )
    return result


def _document_evidence(record: dict) -> dict:
    return {
        "rule_version": RULE_VERSION,
        "code": record["code"],
        "report_year": record["report_year"],
        "disclosure_date": record.get("disclosure_date"),
        "title": record.get("title"),
        "title_source": record.get("title_source"),
        "disclosure_source": record.get("disclosure_source"),
    }


def single_document_flags(record: dict) -> list[dict]:
    """Evaluate four local rules using a supplied historical disclosure-day name.

    `short_name` must come from the same code's half-open name interval containing
    `disclosure_date`. A missing interval means no name comparison; no current
    name or other code is substituted. `title` and date are supplied by the
    caller after resolving the official-listing preference.
    """
    announcement_id = record["announcement_id"]
    if not isinstance(announcement_id, str) or not announcement_id:
        raise ValueError("Announcement ID must be a nonempty string")
    title = record.get("title")
    if title is not None and not isinstance(title, str):
        raise ValueError("Title must be text or None")
    year = record.get("report_year")
    if not isinstance(year, int) or isinstance(year, bool) or not 1900 <= year <= 2099:
        raise ValueError("Report year must be an integer between 1900 and 2099")
    result = []

    def add(flag, detail):
        result.append(
            {
                "announcement_id": announcement_id,
                "flag": flag,
                "evidence": {**_document_evidence(record), **detail},
            }
        )

    if title is not None:
        normalized_title = _compact(title)
        overseas = [
            term
            for term in ("H股", "港股", "境内同步披露")
            if term.casefold() in normalized_title.casefold()
        ]
        if overseas:
            add("h_share_or_overseas", {"matched_terms": overseas})
        derivative = [term for term in ("一图读懂", "图解", "长图") if term in normalized_title]
        if derivative:
            add("derivative", {"matched_terms": derivative})
        short_name = comparable_short_name(record.get("short_name"))
        if short_name is not None:
            names = company_names_in_title(title)
            mismatches = [name for name in names if short_name not in _compact(name["text"])]
            if mismatches:
                add(
                    "name_mismatch",
                    {
                        "historical_short_name": record["short_name"],
                        "comparison_short_name": short_name,
                        "name_interval": record.get("name_interval"),
                        "company_name_spans": mismatches,
                    },
                )
    disclosed = record.get("disclosure_date")
    if disclosed is not None:
        disclosed_date = date.fromisoformat(disclosed)
        period_end = date(year, 12, 31)
        if disclosed_date < period_end:
            add("disclosed_before_period_end", {"report_period_end": period_end.isoformat()})
    return result


def derive_version_flags(records, identical_groups=()) -> list[dict]:
    """Return stable review rows without mutating inputs or writing a database.

    `records` contains one row per expected or supplementary announcement.
    Multiple-full groups use category == 'full', orgId when present, otherwise
    the original code, plus report year. Revised copies retain their category.

    An `identical_groups` entry is a mapping with `announcement_ids`, `sha256`,
    `byte_count`, and `bytes_verified=True`. The caller must first verify hashes,
    sizes and compare actual file bytes; matching digests alone is insufficient.
    """
    documents = {}
    for record in records:
        row = dict(record)
        key = row["announcement_id"]
        if key in documents:
            raise ValueError(f"Duplicate expected announcement: {key}")
        documents[key] = row
    flags = []
    full_groups = defaultdict(list)
    for announcement_id, record in sorted(documents.items()):
        flags.extend(single_document_flags(record))
        if record["category"] == "full":
            company_key = (
                "org:" + record["org_id"] if record.get("org_id") else "code:" + record["code"]
            )
            full_groups[company_key, record["report_year"]].append(announcement_id)
    for (company_key, year), ids in sorted(full_groups.items()):
        if len(ids) > 1:
            for announcement_id in ids:
                flags.append(
                    {
                        "announcement_id": announcement_id,
                        "flag": "multiple_full",
                        "evidence": {
                            "rule_version": RULE_VERSION,
                            "company_key": company_key,
                            "report_year": year,
                            "announcement_ids": ids,
                        },
                    }
                )

    identical_seen = set()
    for group in identical_groups:
        if group.get("bytes_verified") is not True:
            raise ValueError("identical_bytes requires an actual byte-for-byte comparison")
        digest, size = group["sha256"], group["byte_count"]
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("Invalid verified SHA256")
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            raise ValueError("Invalid verified byte count")
        ids = sorted(set(group["announcement_ids"]))
        if len(ids) < 2:
            raise ValueError("Identical-byte group needs at least two distinct announcements")
        if any(key not in documents for key in ids):
            raise ValueError("Identical-byte group references an unexpected announcement")
        if any(key in identical_seen for key in ids):
            raise ValueError("Announcement occurs in more than one identical-byte group")
        identical_seen.update(ids)
        for announcement_id in ids:
            flags.append(
                {
                    "announcement_id": announcement_id,
                    "flag": "identical_bytes",
                    "evidence": {
                        "rule_version": RULE_VERSION,
                        "announcement_ids": ids,
                        "sha256": digest,
                        "byte_count": size,
                        "comparison": "byte_for_byte",
                    },
                }
            )
    return sorted(flags, key=lambda row: (row["announcement_id"], row["flag"]))
