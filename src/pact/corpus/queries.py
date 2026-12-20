"""Build and interpret official index queries for report discovery."""

from __future__ import annotations

import hashlib
import json
from datetime import date, timedelta

from pact.corpus.download import (
    PAGE_SIZE,
    InvalidListingPage,
    fetch_page,
    insert_equal,
    query_parameters,
)
from pact.corpus.http import FetchError, FetchStopped
from pact.corpus.listings import COMPARISON_FIELDS, reconcile_pages
from pact.serialization import canonical_json

QUERY_PAGE_SIZE = PAGE_SIZE


class QueryIncompleteError(ValueError):
    def __init__(self, details):
        self.details = details
        super().__init__(
            f"Cannot guarantee complete official query {details['series_key']}: "
            + canonical_json(details["errors"])
        )


def _page_summary(page):
    return {
        key: page.get(key)
        for key in (
            "request_hash",
            "response_asset_id",
            "page_number",
            "page_size",
            "total_announcements",
            "reported_total_pages",
            "has_more",
            "raw_count",
        )
    }


def _save(db, details):
    with db:
        insert_equal(
            db,
            "official_query_reconciliation",
            (details["series_key"], int(details["complete"]), canonical_json(details)),
        )


def _page_metadata_errors(page, total, first_day, last_day):
    """Check an observed page before any additional request or subdivision."""
    errors = []
    size, number = page["page_size"], page["page_number"]
    required_pages = max(1, (total + size - 1) // size)
    expected_count = min(size, max(0, total - (number - 1) * size))
    if page["total_announcements"] != total:
        errors.append(
            {
                "kind": "total_changed",
                "expected": total,
                "observed": page["total_announcements"],
                "page": number,
            }
        )
    if page["raw_count"] != expected_count:
        errors.append(
            {
                "kind": "page_length",
                "expected": expected_count,
                "observed": page["raw_count"],
                "page": number,
            }
        )
    if size != QUERY_PAGE_SIZE:
        errors.append({"kind": "page_size", "expected": QUERY_PAGE_SIZE, "observed": size})
    if page["bad_records"]:
        errors.append({"kind": "bad_records", "page": number, "count": len(page["bad_records"])})
    if page["raw_count"] != len(page["records"]) + len(page["bad_records"]):
        errors.append({"kind": "parse_count", "page": number})
    allowed_pages = {0, 1} if total == 0 else {total // size, required_pages}
    if (
        page["reported_total_pages"] is not None
        and page["reported_total_pages"] not in allowed_pages
    ):
        errors.append(
            {
                "kind": "reported_total_pages",
                "page": number,
                "expected": sorted(allowed_pages),
                "observed": page["reported_total_pages"],
            }
        )
    if page["has_more"] is not None and page["has_more"] != (number < required_pages):
        errors.append(
            {
                "kind": "has_more",
                "page": number,
                "expected": number < required_pages,
                "observed": page["has_more"],
            }
        )
    outside = [
        {
            "line_number": row["line_number"],
            "announcement_id": row["announcement_id"],
            "disclosure_date": row["disclosure_date"],
        }
        for row in page["records"]
        if row["disclosure_date"] is None or not first_day <= row["disclosure_date"] <= last_day
    ]
    if outside:
        errors.append(
            {"kind": "disclosure_date_outside_query_or_missing", "page": number, "records": outside}
        )
    return errors


def fetch_complete_series(
    db,
    client,
    archive,
    datefrom,
    dateto,
    purpose="listing",
    stock="",
    category="category_ndbg_szsh;",
):
    """Fetch and append a reconciled query tree, returning a compact summary.

    The endpoint is queried at its observed 30-row page size. A shorter-than-
    required response or inconsistent metadata stops immediately.
    A multi-day result above that size is divided at the calendar midpoint. A
    single day above the size uses ordinary pages and must pass strict overlap
    and count checks. Network interruptions leave HTTP audit/page rows available
    for resumption but do not finalize an unfinished parent reconciliation.
    """
    first, last = date.fromisoformat(datefrom), date.fromisoformat(dateto)
    if first > last:
        raise ValueError("Query start date must not be after its end date")
    if purpose not in {"listing", "company"}:
        raise ValueError("Official query purpose must be listing or company")

    def fetch_window(start, stop):
        start_text, stop_text = start.isoformat(), stop.isoformat()

        def request(number):
            parameters = query_parameters(
                start_text, stop_text, number, stock=stock, category=category
            )
            parameters["pageSize"] = str(QUERY_PAGE_SIZE)
            return fetch_page(db, client, archive, parameters, purpose=purpose)

        first_page = request(1)
        total, series = first_page["total_announcements"], first_page["series_key"]
        pages = [first_page]
        first_keys = {
            canonical_json([row.get(field) for field in COMPARISON_FIELDS])
            for row in first_page["records"]
        }
        details = {
            "series_key": series,
            "date_from": start_text,
            "date_to": stop_text,
            "purpose": purpose,
            "stock": stock,
            "category": category,
            "requested_page_size": QUERY_PAGE_SIZE,
            "total_announcements": total,
            "complete": False,
            "errors": [],
            "pages": [_page_summary(first_page)],
            "series_keys": [series],
            "leaf_series_keys": [],
            "page_count": 1,
            "leaf_page_count": 0,
            "retained_raw_count": first_page["raw_count"],
            "first_page_unique_record_count": len(first_keys),
            "first_page_duplicate_record_count": len(first_page["records"]) - len(first_keys),
            "page_metadata_warnings": reconcile_pages(pages)["page_metadata_warnings"],
        }
        details["errors"] = _page_metadata_errors(first_page, total, start_text, stop_text)
        if details["errors"]:
            details["strategy"] = "rejected_first_page"
            _save(db, details)
            raise QueryIncompleteError(details)

        if total > QUERY_PAGE_SIZE and start < stop:
            details["strategy"] = "calendar_split"
            midpoint = start + timedelta(days=(stop - start).days // 2)
            details["split_date"] = midpoint.isoformat()
            children, record_keys = [], set()
            for child_start, child_end in ((start, midpoint), (midpoint + timedelta(days=1), stop)):
                try:
                    child, child_keys = fetch_window(child_start, child_end)
                except QueryIncompleteError as exc:
                    details["children"] = children + [
                        {"series_key": exc.details["series_key"], "complete": False}
                    ]
                    details["series_keys"].extend(exc.details["series_keys"])
                    details["leaf_series_keys"].extend(exc.details["leaf_series_keys"])
                    details["page_count"] += exc.details["page_count"]
                    details["leaf_page_count"] += exc.details["leaf_page_count"]
                    details["retained_raw_count"] += exc.details["retained_raw_count"]
                    details["errors"].append(
                        {"kind": "incomplete_child", "series_key": exc.details["series_key"]}
                    )
                    _save(db, details)
                    raise QueryIncompleteError(details) from exc
                children.append(
                    {
                        "series_key": child["series_key"],
                        "complete": child["complete"],
                        "date_from": child["date_from"],
                        "date_to": child["date_to"],
                        "total_announcements": child["total_announcements"],
                    }
                )
                overlap = record_keys & child_keys
                if overlap:
                    details["errors"].append(
                        {"kind": "duplicate_across_children", "records": sorted(overlap)}
                    )
                record_keys.update(child_keys)
                details["series_keys"].extend(child["series_keys"])
                details["leaf_series_keys"].extend(child["leaf_series_keys"])
                details["page_count"] += child["page_count"]
                details["leaf_page_count"] += child["leaf_page_count"]
                details["retained_raw_count"] += child["retained_raw_count"]
            details["children"] = children
            child_total = sum(child["total_announcements"] for child in children)
            details["children_total"] = child_total
            details["unique_record_count"] = len(record_keys)
            missing_parent_rows = first_keys - record_keys
            if missing_parent_rows:
                details["errors"].append(
                    {
                        "kind": "parent_observed_records_missing_from_children",
                        "records": sorted(missing_parent_rows),
                    }
                )
            if child_total != total:
                details["errors"].append(
                    {"kind": "split_total_mismatch", "parent": total, "children": child_total}
                )
            if len(record_keys) != total:
                details["errors"].append(
                    {"kind": "unique_record_count", "expected": total, "observed": len(record_keys)}
                )
            details["complete"] = not details["errors"]
            _save(db, details)
            if not details["complete"]:
                raise QueryIncompleteError(details)
            return details, record_keys

        details["strategy"] = "single_page" if total <= QUERY_PAGE_SIZE else "single_day_pagination"
        required_pages = max(1, (total + QUERY_PAGE_SIZE - 1) // QUERY_PAGE_SIZE)
        for number in range(2, required_pages + 1):
            current = request(number)
            pages.append(current)
            details["pages"].append(_page_summary(current))
            errors = _page_metadata_errors(current, total, start_text, stop_text)
            if errors:
                details["errors"].extend(errors)
                break
        reconciliation = reconcile_pages(pages)
        details["page_metadata_warnings"] = reconciliation["page_metadata_warnings"]
        details["page_reconciliation"] = reconciliation
        details["errors"].extend(reconciliation["errors"])
        keys = {
            canonical_json([row.get(field) for field in COMPARISON_FIELDS])
            for page in pages
            for row in page["records"]
        }
        details.update(
            page_count=len(pages),
            leaf_page_count=len(pages),
            leaf_series_keys=[series],
            unique_record_count=len(keys),
            retained_raw_count=sum(page["raw_count"] for page in pages),
        )
        if len(keys) != total:
            details["errors"].append(
                {"kind": "unique_record_count", "expected": total, "observed": len(keys)}
            )
        details["complete"] = not details["errors"]
        _save(db, details)
        if not details["complete"]:
            raise QueryIncompleteError(details)
        return details, keys

    summary, _ = fetch_window(first, last)
    return summary


def fetch_company_series(
    db, client, archive, code, org_id, datefrom="2025-01-01", dateto="2026-11-30"
):
    """Append company-query evidence using page 1 and disjoint date splits.

    Terminal results, including discrepancies and ordinary fetch failures, are
    immutable and reused across runs. A shared HTTP stop propagates without
    finalizing its unfinished ancestors. No company query requests page 2.
    Scope-matched rows remain eligible observations even when their disclosure
    time is missing or outside the window; those time anomalies prevent a claim
    of completeness and remain visible in the query details.
    """
    if not isinstance(code, str) or len(code) != 6 or not code.isascii() or not code.isdigit():
        raise ValueError("Company code must be a six-digit string")
    if (
        not isinstance(org_id, str)
        or not org_id.strip()
        or org_id != org_id.strip()
        or "," in org_id
    ):
        raise ValueError("Company query requires a nonempty, unambiguous orgId")
    first, last = date.fromisoformat(datefrom), date.fromisoformat(dateto)
    if first > last:
        raise ValueError("Query start date must not be after its end date")

    def save(details):
        with db:
            insert_equal(
                db,
                "official_company_query",
                (
                    details["series_key"],
                    code,
                    org_id,
                    details["date_from"],
                    details["date_to"],
                    int(details["complete"]),
                    canonical_json(details),
                    archive.run_id,
                ),
            )
        return details

    def fetch_window(start, stop):
        start_text, stop_text = start.isoformat(), stop.isoformat()
        parameters = query_parameters(start_text, stop_text, 1, stock=f"{code},{org_id}")
        parameters["pageSize"] = "30"
        series = hashlib.sha256(
            canonical_json(
                {key: value for key, value in parameters.items() if key != "pageNum"}
            ).encode()
        ).hexdigest()
        prior = db.execute(
            "SELECT code,org_id,date_from,date_to,details_json FROM official_company_query WHERE series_key=?",
            (series,),
        ).fetchone()
        if prior is not None:
            if tuple(prior[:4]) != (code, org_id, start_text, stop_text):
                raise ValueError("Stored company-query identity disagrees with its request")
            return json.loads(prior[4])
        details = {
            "series_key": series,
            "root_series_key": series,
            "code": code,
            "org_id": org_id,
            "date_from": start_text,
            "date_to": stop_text,
            "parameters": parameters,
            "complete": False,
            "errors": [],
            "total_announcements": None,
            "all_series_keys": [series],
            "leaf_series_keys": [series],
            "pages": [],
            "page_count": 0,
            "leaf_page_count": 0,
            "retained_raw_count": 0,
            "leaf_raw_count": 0,
            "admitted_announcement_ids": [],
            "leaf_announcement_ids": [],
            "observed_record_hashes": [],
            "leaf_record_hashes": [],
            "unique_announcement_count": 0,
            "leaf_unique_announcement_count": 0,
            "first_page_duplicate_count": 0,
            "scope_anomaly_count": 0,
            "time_anomaly_count": 0,
            "page_metadata_warnings": [],
        }
        previous_attempt = getattr(archive, "last_attempt", None)
        try:
            page = fetch_page(db, client, archive, parameters, purpose="company")
        except FetchStopped:
            raise
        except (FetchError, InvalidListingPage) as exc:
            last_attempt = getattr(archive, "last_attempt", None)
            details.update(
                strategy="failed_first_page",
                errors=[
                    {
                        "kind": "invalid_page"
                        if isinstance(exc, InvalidListingPage)
                        else "fetch_failed",
                        "exception": type(exc).__name__,
                        "reason": str(exc),
                        "attempt_id": last_attempt if last_attempt != previous_attempt else None,
                    }
                ],
            )
            return save(details)

        if page["series_key"] != series or page["page_number"] != 1 or page["page_size"] != 30:
            raise RuntimeError(
                "Company response page identity disagrees with its request: "
                + canonical_json(_page_summary(page))
            )
        total = page["total_announcements"]
        details.update(
            total_announcements=total,
            pages=[_page_summary(page)],
            page_count=1,
            leaf_page_count=1,
            retained_raw_count=page["raw_count"],
            leaf_raw_count=page["raw_count"],
        )
        reconciliation = reconcile_pages([page])
        details["page_reconciliation"] = reconciliation
        details["page_metadata_warnings"] = reconciliation["page_metadata_warnings"]
        details["errors"].extend(
            error
            for error in reconciliation["errors"]
            if total <= 30 or error["kind"] not in {"page_numbers", "total_rows"}
        )
        if page["issues"]:
            details["errors"].append({"kind": "field_issues", "issues": page["issues"]})

        admitted_ids, record_hashes, id_lines = set(), set(), {}
        scope_anomalies, time_anomalies = [], []
        with db:
            for row in page["records"]:
                aid = row["announcement_id"]
                reference = {
                    "response_asset_id": page["response_asset_id"],
                    "line_number": row["line_number"],
                    "announcement_id": aid,
                    "security_code": row["security_code"],
                    "org_id": row["org_id"],
                    "disclosure_date": row["disclosure_date"],
                }
                id_lines.setdefault(aid, []).append(row["line_number"])
                if row["security_code"] == code or (row["org_id"] and row["org_id"] == org_id):
                    insert_equal(
                        db,
                        "official_company_record",
                        (page["response_asset_id"], row["line_number"]),
                    )
                    admitted_ids.add(aid)
                    record_hashes.add(
                        hashlib.sha256(
                            canonical_json([row.get(field) for field in COMPARISON_FIELDS]).encode()
                        ).hexdigest()
                    )
                else:
                    scope_anomalies.append(reference)
                if (
                    row["disclosure_date"] is None
                    or not start_text <= row["disclosure_date"] <= stop_text
                ):
                    time_anomalies.append(reference)
        if scope_anomalies:
            details["errors"].append({"kind": "company_scope_mismatch", "records": scope_anomalies})
        if time_anomalies:
            details["errors"].append(
                {"kind": "disclosure_date_outside_query_or_missing", "records": time_anomalies}
            )
        duplicates = [
            {"announcement_id": aid, "line_numbers": lines}
            for aid, lines in sorted(id_lines.items())
            if len(lines) > 1
        ]
        details.update(
            first_page_duplicate_count=sum(len(item["line_numbers"]) - 1 for item in duplicates),
            scope_anomaly_count=len(scope_anomalies),
            time_anomaly_count=len(time_anomalies),
        )
        if duplicates:
            details["errors"].append({"kind": "duplicate_announcement_ids", "groups": duplicates})
        details.update(
            admitted_announcement_ids=sorted(admitted_ids),
            leaf_announcement_ids=sorted(admitted_ids),
            observed_record_hashes=sorted(record_hashes),
            leaf_record_hashes=sorted(record_hashes),
            unique_announcement_count=len(admitted_ids),
            leaf_unique_announcement_count=len(admitted_ids),
        )
        if page["raw_count"] and not admitted_ids:
            details["strategy"] = "scope_not_effective"
            details["errors"].append(
                {
                    "kind": "scope_not_effective",
                    "raw_count": page["raw_count"],
                    "reason": "No returned record passed the requested code/orgId scope check",
                }
            )
            return save(details)
        if total <= 30:
            details["strategy"] = "single_page"
            if len(admitted_ids) != total:
                details["errors"].append(
                    {
                        "kind": "unique_announcement_count",
                        "expected": total,
                        "observed": len(admitted_ids),
                    }
                )
            details["complete"] = not details["errors"]
            return save(details)
        if start == stop:
            details["strategy"] = "single_day_over_limit"
            details["errors"].append(
                {
                    "kind": "single_day_over_limit",
                    "total_announcements": total,
                    "observed": page["raw_count"],
                    "page_size": 30,
                }
            )
            return save(details)

        details["strategy"] = "calendar_split"
        midpoint = start + timedelta(days=(stop - start).days // 2)
        details.update(
            split_date=midpoint.isoformat(),
            leaf_series_keys=[],
            leaf_page_count=0,
            leaf_raw_count=0,
        )
        first_record_hashes = set(record_hashes)
        children, leaf_ids, leaf_hashes = [], set(), set()
        for child_start, child_stop in ((start, midpoint), (midpoint + timedelta(days=1), stop)):
            child = fetch_window(child_start, child_stop)
            children.append(
                {
                    key: child[key]
                    for key in (
                        "series_key",
                        "date_from",
                        "date_to",
                        "complete",
                        "total_announcements",
                    )
                }
            )
            details["all_series_keys"].extend(child["all_series_keys"])
            details["leaf_series_keys"].extend(child["leaf_series_keys"])
            for key in ("page_count", "leaf_page_count", "retained_raw_count", "leaf_raw_count"):
                details[key] += child[key]
            details["page_metadata_warnings"].extend(child["page_metadata_warnings"])
            overlap = leaf_ids.intersection(child["leaf_announcement_ids"])
            if overlap:
                details["errors"].append(
                    {"kind": "duplicate_across_children", "announcement_ids": sorted(overlap)}
                )
            leaf_ids.update(child["leaf_announcement_ids"])
            leaf_hashes.update(child["leaf_record_hashes"])
            admitted_ids.update(child["admitted_announcement_ids"])
            record_hashes.update(child["observed_record_hashes"])
            if not child["complete"]:
                details["errors"].append(
                    {"kind": "incomplete_child", "series_key": child["series_key"]}
                )
        totals = [child["total_announcements"] for child in children]
        children_total = sum(totals) if all(value is not None for value in totals) else None
        details.update(
            children=children,
            children_total=children_total,
            admitted_announcement_ids=sorted(admitted_ids),
            leaf_announcement_ids=sorted(leaf_ids),
            observed_record_hashes=sorted(record_hashes),
            leaf_record_hashes=sorted(leaf_hashes),
            unique_announcement_count=len(admitted_ids),
            leaf_unique_announcement_count=len(leaf_ids),
        )
        missing_parent = first_record_hashes - leaf_hashes
        if missing_parent:
            details["errors"].append(
                {
                    "kind": "parent_observed_records_missing_from_children",
                    "record_hashes": sorted(missing_parent),
                }
            )
        if children_total != total:
            details["errors"].append(
                {"kind": "split_total_mismatch", "parent": total, "children": children_total}
            )
        if len(leaf_ids) != total:
            details["errors"].append(
                {"kind": "unique_announcement_count", "expected": total, "observed": len(leaf_ids)}
            )
        if details["leaf_raw_count"] != total:
            details["errors"].append(
                {"kind": "leaf_raw_count", "expected": total, "observed": details["leaf_raw_count"]}
            )
        details["complete"] = not details["errors"]
        return save(details)

    return fetch_window(first, last)
