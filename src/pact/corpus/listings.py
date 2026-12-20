"""Match annual-report titles against official disclosure listings."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from datetime import date, timedelta
from typing import Iterable, Mapping

from pact.corpus.ingestion import parse_row, reject_constant, unique_object
from pact.corpus.issuers import classify_code
from pact.corpus.normalization import earliest_available_at
from pact.serialization import canonical_json


def normalize_title(title: str) -> str:
    """Normalize typography for matching without altering the stored title."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", title))


_REPORT_NAME = r"(?:年度报告|年报(?:报告|告)?)"


_FORMAT_TOKENS = (
    r"全文|正文|合并报告|[ABH]股|含财务报告|经审计|企业|"
    r"挂网版|终稿|上传版|标准版|可视版|图文版|配图版|印刷版|"
    r"中文|简体|繁体|XBRL|版本|更正|修订|修正|订正|修改|更新|变更|补充|披露|"
    r"已|第|次|前|后|年|月|日|版|稿|本|书|[一二三四五六七八九十]|"
    r"[0-9vV_\-.,()《》【】\[\]]"
)


_FULL_END = _REPORT_NAME + r"(?:" + _FORMAT_TOKENS + r")*(?:\.(?:docx?|pdf))?$"


_REVISION = r"(?:更正|修订|修正|订正|修改|变更|补充|更新(?!前))"


_HEADER_DOCUMENT_END = (
    _REPORT_NAME + r"(?:" + _FORMAT_TOKENS + r"|摘要|英文|英语|English|删节)*(?:\.(?:docx?|pdf))?$"
)


def _rule(rule_id: str, priority: int, category: str, pattern: str, description: str) -> dict:
    return dict(
        rule_id=rule_id,
        priority=priority,
        category=category,
        pattern=pattern,
        description=description,
    )


RULES = (
    _rule("AR001", 1, "cancelled", r"已取消", "标题明确标记已取消；优先于文种与语言。"),
    _rule("AR002", 2, "semiannual", r"半年度报告|半年报", "半年度报告及所有相关标题。"),
    _rule(
        "AR003",
        3,
        "other",
        r"持续督导|受托管理|债券|基金|募集资金|风险控制指标|"
        r"社会责任|可持续发展|环境效益|内部控制|内控审计|企业年度报告|"
        r"(?:独立董事|审计委员会).*年度报告书|年度独立董事年度报告",
        "债券、基金、持续督导、专项报告及董事/委员会报告，不是公司年报全文。",
    ),
    _rule(
        "AR004",
        4,
        "about",
        r"关于|提示|问询|回复|答复|说明|制度|核查|意见|通知|"
        r"规程|办法|细则|条例|工作规|工作制|修正案|责任追究|差错追究|"
        r"声明|承诺|履职|监督职责|述职|监事会工作报告|董事会工作报告|"
        r"议案|决议|事前认可|审议|预告|快报|解读|路演|发布会|"
        r"投资者关系|关注函|监管函|监管工作函|审阅|延迟|延期|寄发|"
        r"保荐书|交易报告书|招股|现场检查|保荐总结",
        "年报相关公告、治理规则、问询、活动和其他文件中的年报引用。",
    ),
    _rule(
        "AR005",
        5,
        "other",
        r"审计报告|财务报表|财务决算报告|"
        r"(?:年度报告|年报).*(?:附件|报表|商誉减值|之财务报告)|"
        r"(?:年度报告|年报)[_-]*审计|年报表",
        "年报的单独财务、审计或附件文件，非年报全文。",
    ),
    _rule(
        "AR006",
        6,
        "about",
        r"公告(?!.*" + _HEADER_DOCUMENT_END + r")|"
        r"(?:年度报告|年报).*公告",
        "公告形式的更正、补充、披露等说明；纯文种外加公告编号或H股公告括号不改变文种。",
    ),
    _rule("AR007", 7, "english", r"英文|英语|English", "英文版优先于摘要和修订状态。"),
    _rule("AR008", 8, "summary", r"摘要|经营概要", "年度报告摘要，包括修订后的摘要。"),
    _rule(
        "AR009",
        9,
        "revised_full",
        r"^(?=.*" + _REVISION + r")(?=.*" + _FULL_END + r").*$",
        "文种结尾符合全文且明确更正、修订、更新或补充；单独更新前不是修订后。",
    ),
    _rule("AR010", 10, "full", _FULL_END, "年度报告/年报全文及明确的正文、格式、上传或原版标记。"),
    _rule("AR099", 99, "other", r".*", "其余标题，不根据日期或范围猜测为全文。"),
)


_COMPILED_RULES = tuple((rule, re.compile(rule["pattern"], re.IGNORECASE)) for rule in RULES)


_YEAR = r"(?:19[0-9]{2}|20[0-9]{2})"


_YEAR_BEFORE_REPORT = re.compile(
    r"(?<![0-9])(" + _YEAR + r")(?:年|年度)?[_\-]*(?:[ABH]股)?(?:半年度报告|半年报|年度报告|年报)"
)


_CHINESE_DIGITS = str.maketrans("〇○零一二三四五六七八九", "000123456789")


def extract_report_year(title: str) -> int | None:
    """Prefer explicit report-year phrases; leave absent/ambiguous years null.

    A year in a later revision annotation never replaces the year directly
    attached to 年度报告/年报. Multiple distinct report years remain ambiguous.
    With no report-year phrase, a sole explicit four-digit year is retained;
    two different years or no year yield None. Chinese digit years are literal
    spellings, not an inference from the disclosure date.
    """
    text = normalize_title(title)
    text = re.sub(
        r"[二一][〇○零一二三四五六七八九]{3}",
        lambda match: match.group().translate(_CHINESE_DIGITS),
        text,
    )
    if re.search(
        r"(?<![0-9])" + _YEAR + r"(?:年)?[至到\-/—~～]" + _YEAR + r"年?(?:年度报告|年报)", text
    ):
        return None
    explicit = set(_YEAR_BEFORE_REPORT.findall(text))
    if explicit:
        return int(next(iter(explicit))) if len(explicit) == 1 else None
    years = set(re.findall(r"(?<![0-9])(" + _YEAR + r")(?![0-9])", text))
    return int(next(iter(years))) if len(years) == 1 else None


def classify_title(title: str) -> tuple[str, int | None, str]:
    """Return one category, nullable report year, and the first matched rule."""
    text = normalize_title(title)
    year = extract_report_year(title)
    for rule, pattern in _COMPILED_RULES:
        if pattern.search(text):
            return rule["category"], year, rule["rule_id"]
    raise AssertionError("The final catch-all rule must match")


S01_COLUMNS = (
    "source",
    "filename",
    "line_number",
    "announcement_id",
    "security_code",
    "security_code_raw",
    "security_name",
    "org_id",
    "title",
    "disclosure_ms",
    "disclosure_date",
    "attachment_url",
    "attachment_relative",
    "attachment_size_kb",
    "raw_json",
)


COMPARISON_FIELDS = (
    "announcement_id",
    "security_code",
    "security_name",
    "org_id",
    "title",
    "disclosure_ms",
    "disclosure_date",
    "attachment_url",
    "attachment_relative",
    "attachment_size_kb",
)


def monthly_query_plan(start="2025-01-01", end="2026-11-30", exchanges=("SSE_SZSE",)):
    """Return disjoint inclusive calendar windows, not unverified wire fields."""
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    if first > last or not exchanges or len(set(exchanges)) != len(exchanges):
        raise ValueError("Invalid date range or duplicate/empty exchange selection")
    if any(exchange not in {"SSE", "SZSE", "SSE_SZSE"} for exchange in exchanges):
        raise ValueError("Official annual-report plan is limited to SSE and SZSE")
    if "SSE_SZSE" in exchanges and len(exchanges) > 1:
        raise ValueError("Joint and individual exchange windows would overlap")
    plan = []
    cursor = first
    while cursor <= last:
        next_month = (cursor.replace(day=28) + timedelta(days=4)).replace(day=1)
        stop = min(last, next_month - timedelta(days=1))
        for exchange in exchanges:
            plan.append(
                {
                    "query_key": f"{exchange}:{cursor.isoformat()}:{stop.isoformat()}",
                    "exchange": exchange,
                    "date_from": cursor.isoformat(),
                    "date_to": stop.isoformat(),
                }
            )
        cursor = next_month
    return plan


def _nonnegative_integer(value, field):
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return value


def parse_listing_page(raw: bytes, page_number: int, page_size: int, response_name: str) -> dict:
    """Parse one retained JSON response using exactly the S01 row normalizer.

    ``response_name`` is a provenance token, normally the response asset's
    relative path. The returned filename/line_number identifies an element in
    that response, not a physical JSONL line. The original response bytes must
    remain available; raw_json here is the decoded element serialized as JSON.
    Schema/type failures reject the page; individual bad IDs remain bad_records.
    """
    if (
        type(page_number) is not int
        or page_number < 1
        or type(page_size) is not int
        or page_size < 1
    ):
        raise ValueError("page_number and page_size must be positive integers")
    payload = json.loads(
        raw.decode("utf-8-sig"), object_pairs_hook=unique_object, parse_constant=reject_constant
    )
    if not isinstance(payload, dict):
        raise ValueError("Official page must be a JSON object")
    total = _nonnegative_integer(payload.get("totalAnnouncement"), "totalAnnouncement")
    total_page_values = {
        key: _nonnegative_integer(payload[key], key)
        for key in ("totalpages", "totalPages")
        if key in payload
    }
    if len(set(total_page_values.values())) > 1:
        raise ValueError("Conflicting official total-page fields")
    reported_pages = next(iter(total_page_values.values()), None)
    has_more = payload.get("hasMore")
    if "hasMore" in payload and type(has_more) is not bool:
        raise ValueError("hasMore must be a boolean when supplied")
    if "pageNum" in payload and (
        type(payload["pageNum"]) is not int or payload["pageNum"] != page_number
    ):
        raise ValueError("Official pageNum differs from the requested page")
    entries = payload.get("announcements")
    if entries is None and total == 0 and "announcements" in payload:
        entries = []
    if not isinstance(entries, list):
        raise ValueError("announcements must be an array (or null only for zero total)")
    records, bad_records, issues = [], [], []
    for ordinal, entry in enumerate(entries, 1):
        encoded = json.dumps(entry, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        try:
            row, row_issues = parse_row(
                "cninfo_index", response_name, ordinal, encoded.encode("utf-8")
            )
        except (ValueError, UnicodeError, OverflowError, RecursionError) as exc:
            bad_records.append(
                {
                    "filename": response_name,
                    "line_number": ordinal,
                    "raw_json": encoded,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        records.append(dict(zip(S01_COLUMNS, row)))
        issues.extend(
            {
                "filename": response_name,
                "line_number": ordinal,
                "field": issue[3],
                "reason": issue[4],
            }
            for issue in row_issues
        )
    return {
        "page_number": page_number,
        "page_size": page_size,
        "response_name": response_name,
        "total_announcements": total,
        "reported_total_pages": reported_pages,
        "has_more": has_more,
        "raw_count": len(entries),
        "records": records,
        "bad_records": bad_records,
        "issues": issues,
    }


def _reference(record):
    return {"filename": record.get("filename"), "line_number": record.get("line_number")}


def _record_order(record):
    return (record.get("filename") or "", record.get("line_number") or 0)


def reconcile_pages(pages: Iterable[Mapping]) -> dict:
    """Compare every page and total within one query; do not silently dedupe."""
    pages = list(pages)
    errors = []
    warnings = []
    if not pages:
        return {
            "complete": False,
            "errors": [{"kind": "no_pages"}],
            "page_count": 0,
            "raw_count": 0,
            "record_count": 0,
            "bad_count": 0,
            "page_metadata_warnings": warnings,
        }
    totals = sorted({page["total_announcements"] for page in pages})
    sizes = sorted({page["page_size"] for page in pages})
    if len(totals) != 1:
        errors.append({"kind": "total_changed", "observed": totals})
    if len(sizes) != 1:
        errors.append({"kind": "page_size_changed", "observed": sizes})
    total, size = pages[0]["total_announcements"], pages[0]["page_size"]
    expected_pages = max(1, (total + size - 1) // size)
    numbers = [page["page_number"] for page in pages]
    if sorted(numbers) != list(range(1, expected_pages + 1)):
        errors.append(
            {
                "kind": "page_numbers",
                "expected": list(range(1, expected_pages + 1)),
                "observed": sorted(numbers),
            }
        )
    seen = defaultdict(list)
    all_ids = set()
    for page in pages:
        number = page["page_number"]
        expected_count = min(size, max(0, total - (number - 1) * size))
        if page["raw_count"] != expected_count:
            errors.append(
                {
                    "kind": "page_length",
                    "page": number,
                    "expected": expected_count,
                    "observed": page["raw_count"],
                }
            )
        reported = page["reported_total_pages"]
        allowed_pages = {0, 1} if total == 0 else {total // size, expected_pages}
        if reported is not None and reported not in allowed_pages:
            errors.append(
                {
                    "kind": "reported_total_pages",
                    "page": number,
                    "expected": sorted(allowed_pages),
                    "observed": reported,
                }
            )
        elif total > 0 and reported is not None and reported != expected_pages:
            warnings.append(
                {
                    "kind": "reported_total_pages_floor",
                    "page": number,
                    "reported_total_pages": reported,
                    "required_pages": expected_pages,
                    "total_announcements": total,
                    "page_size": size,
                }
            )
        if page["has_more"] is not None and page["has_more"] != (number < expected_pages):
            errors.append(
                {
                    "kind": "has_more",
                    "page": number,
                    "expected": number < expected_pages,
                    "observed": page["has_more"],
                }
            )
        if page["raw_count"] != len(page["records"]) + len(page["bad_records"]):
            errors.append({"kind": "parse_count", "page": number})
        if page["bad_records"]:
            errors.append(
                {"kind": "bad_records", "page": number, "count": len(page["bad_records"])}
            )
        for record in page["records"]:
            all_ids.add(record["announcement_id"])
            identity = canonical_json([record.get(field) for field in COMPARISON_FIELDS])
            seen[identity].append({"page": number, **_reference(record)})
    duplicates = [refs for refs in seen.values() if len(refs) > 1]
    if duplicates:
        errors.append({"kind": "repeated_identical_records", "groups": duplicates})
    raw_count = sum(page["raw_count"] for page in pages)
    if raw_count != total:
        errors.append({"kind": "total_rows", "expected": total, "observed": raw_count})
    return {
        "complete": not errors,
        "errors": errors,
        "page_metadata_warnings": warnings,
        "page_count": len(pages),
        "expected_pages": expected_pages,
        "total_announcements": total,
        "raw_count": raw_count,
        "record_count": sum(len(page["records"]) for page in pages),
        "bad_count": sum(len(page["bad_records"]) for page in pages),
        "issue_count": sum(len(page["issues"]) for page in pages),
        "unique_announcement_ids": len(all_ids),
    }


def _group_records(records):
    groups = defaultdict(list)
    for item in records:
        row = dict(item)
        groups[row["announcement_id"]].append(row)
    return groups


def _observed_values(rows, field):
    return sorted(
        {row.get(field) for row in rows}, key=lambda value: (value is not None, str(value))
    )


def verify_expected(expected_rows, official_records) -> list[dict]:
    """Keep one result per expected ID, with all official time variants visible."""
    groups = _group_records(official_records)
    results = []
    seen = set()
    for item in sorted(
        (dict(row) for row in expected_rows), key=lambda row: row["announcement_id"]
    ):
        aid = item["announcement_id"]
        if aid in seen:
            raise ValueError(f"Duplicate expected announcement: {aid}")
        seen.add(aid)
        rows = groups.get(aid, [])
        milliseconds = _observed_values(rows, "disclosure_ms")
        dates = _observed_values(rows, "disclosure_date")
        known_dates = [value for value in dates if value is not None]
        official_date = known_dates[0] if len(known_dates) == 1 and None not in dates else None
        official_ms = milliseconds[0] if len(milliseconds) == 1 else None
        if not rows:
            status = "absent"
        elif not known_dates or None in dates:
            status = "missing_time"
        elif len(known_dates) > 1:
            status = "conflicting_time"
        elif item.get("disclosure_date") is None:
            status = "index_time_missing"
        else:
            status = "matched" if official_date == item["disclosure_date"] else "mismatch"
        results.append(
            {
                "announcement_id": aid,
                "official_present": bool(rows),
                "official_rows": len(rows),
                "index_disclosure_date": item.get("disclosure_date"),
                "official_disclosure_ms": official_ms,
                "official_disclosure_date": official_date,
                "date_status": status,
                "time_conflict": len(milliseconds) > 1,
                "observed_milliseconds": milliseconds,
                "observed_dates": dates,
                "official_references": [_reference(row) for row in sorted(rows, key=_record_order)],
            }
        )
    return results


def derive_supplements(official_records, expected_ids) -> list[dict]:
    """Derive target-year additions using frozen S02 rules; do not repair titles."""
    expected_ids = set(expected_ids)
    groups = _group_records(official_records)
    supplements = []
    for aid, rows in sorted(groups.items()):
        if aid in expected_ids:
            continue
        classified, eligible = [], []
        for row in rows:
            title, code = row.get("title"), row.get("security_code")
            if not title or not ("年度报告" in title or "年报" in title):
                continue
            category, year, rule_id = classify_title(title)
            candidate = {**row, "category": category, "report_year": year, "rule_id": rule_id}
            classified.append(candidate)
            if (
                code is not None
                and classify_code(code)["in_scope"]
                and category in {"full", "revised_full"}
                and year in {2024, 2025}
            ):
                eligible.append(candidate)
        if not eligible:
            continue
        chosen = min(eligible, key=_record_order)
        flags = []
        for field in (
            "security_code",
            "org_id",
            "title",
            "disclosure_ms",
            "disclosure_date",
            "attachment_relative",
        ):
            if len(_observed_values(rows, field)) > 1:
                flags.append(field + "_conflict")
        for field in ("category", "report_year"):
            if len(_observed_values(classified, field)) > 1:
                flags.append(field + "_conflict")
        dates = _observed_values(rows, "disclosure_date")
        urls = _observed_values(rows, "attachment_relative")
        timestamps = _observed_values(rows, "disclosure_ms")
        day = dates[0] if len(dates) == 1 else None
        attachment = urls[0] if len(urls) == 1 else None
        if attachment is None:
            flags.append("attachment_missing_invalid_or_conflicting")
        if day is None or len(timestamps) != 1 or timestamps[0] is None:
            flags.append("time_ineligible")
        path_date = attachment.split("/")[1] if attachment else None
        if path_date and path_date != day:
            flags.append("attachment_date_mismatch")
        code, org = chosen["security_code"], chosen["org_id"]
        supplements.append(
            {
                "announcement_id": aid,
                "document_type": "annual_report_full",
                "code": code,
                "org_id": org,
                "company_key": "org:" + org if org else "code:" + code,
                "report_year": chosen["report_year"],
                "category": chosen["category"],
                "rule_id": chosen["rule_id"],
                "title": chosen["title"],
                "disclosure_ms": timestamps[0] if len(timestamps) == 1 else None,
                "disclosure_date": day,
                "earliest_available_at": earliest_available_at(day) if day else None,
                "attachment_relative": attachment,
                "attachment_path_date": path_date,
                "time_eligible": "time_ineligible" not in flags,
                "flags": sorted(flags),
                "source_reference": _reference(chosen),
                "official_references": [_reference(row) for row in sorted(rows, key=_record_order)],
            }
        )
    return supplements
