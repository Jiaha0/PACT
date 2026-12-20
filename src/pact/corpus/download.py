"""Fetch individual documents and reconcile the annual-report download queue."""

from __future__ import annotations

import base64
import hashlib
import json
from collections import defaultdict
from urllib.parse import urlencode
from uuid import uuid4

from pact.corpus.documents import inspect_pdf, install_pdf, verify_document
from pact.corpus.http import FetchError, FetchStopped, HttpClient
from pact.corpus.ingestion import asset_path, register_asset, verify_asset
from pact.corpus.listings import parse_listing_page
from pact.corpus.normalization import normalize_attachment_url
from pact.serialization import canonical_json


def document_response_error(request, response, context):
    """Count unusable document responses as failures before the shared stop gate."""
    if context.get("purpose") != "document" or not 200 <= response.status < 300:
        return None
    if response.status != 200:
        return f"document_http_status_{response.status}"
    if not inspect_pdf(response.body)["valid_pdf"]:
        return "invalid_pdf_header_or_eof"
    return None


def _record_attempt(db, run_id, attempt):
    context, response = attempt.context, attempt.response
    if context.get("purpose") != "document":
        raise ValueError("Document handler received a non-document attempt")
    prior = db.execute(
        "SELECT * FROM document_file WHERE attempt_id=?", (attempt.start_token,)
    ).fetchone()
    if prior is not None:
        raise ValueError(f"Document attempt already recorded: {attempt.start_token}")
    details = inspect_pdf(response.body) if response is not None else None
    success = bool(
        response is not None
        and response.status == 200
        and not attempt.failed
        and details["valid_pdf"]
    )
    relative = None
    if success:
        relative = normalize_attachment_url(attempt.request.url)
        _, installed = install_pdf(relative, response.body)
        if installed != details:
            raise RuntimeError("Installed document metadata differs from the audited response")
        reason = None
    elif attempt.error:
        reason = attempt.error
    elif response is None:
        reason = "network_error_without_response"
    elif 300 <= response.status < 400 and not attempt.failed:
        reason = "redirect_followed"
    elif response.status != 200:
        reason = f"http_status_{response.status}"
    else:
        reason = "invalid_pdf_header_or_eof"
    content_type = None
    if response is not None:
        content_type = next(
            (value for name, value in response.headers.items() if name.lower() == "content-type"),
            None,
        )
    values = (
        attempt.start_token,
        context["announcement_id"],
        attempt.request.url,
        relative,
        attempt.finished_at,
        response.status if response is not None else None,
        details["byte_count"] if details is not None else None,
        details["sha256"] if details is not None else None,
        content_type,
        int(details["pdf_header"]) if details is not None else 0,
        int(details["pdf_eof"]) if details is not None else 0,
        int(success),
        reason,
        run_id,
    )
    with db:
        db.execute("INSERT INTO document_file VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", values)


def record_storage_failure(db, run_id, attempt, reason):
    """Append failure metadata in the caller's transaction; never replace a row.

    A handler can fail after its document row was committed. In that case the
    existing success/failure remains intact and fetch_attempt carries the later
    handler error. The original exception is re-raised by RequestArchive.
    """
    if db.execute(
        "SELECT 1 FROM document_file WHERE attempt_id=?", (attempt.start_token,)
    ).fetchone():
        return False
    response = attempt.response
    details = inspect_pdf(response.body) if response is not None else None
    content_type = (
        next(
            (value for name, value in response.headers.items() if name.lower() == "content-type"),
            None,
        )
        if response is not None
        else None
    )
    db.execute(
        "INSERT INTO document_file VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            attempt.start_token,
            attempt.context["announcement_id"],
            attempt.request.url,
            None,
            attempt.finished_at,
            response.status if response is not None else None,
            details["byte_count"] if details is not None else None,
            details["sha256"] if details is not None else None,
            content_type,
            int(details["pdf_header"]) if details is not None else 0,
            int(details["pdf_eof"]) if details is not None else 0,
            0,
            reason,
            run_id,
        ),
    )
    return True


def _coverage(db, targets, unavailable):
    latest, successes = {}, {}
    for row in db.execute("SELECT * FROM document_file ORDER BY attempt_id"):
        row = dict(row)
        latest[row["announcement_id"]] = row
        if row["success"]:
            successes[row["announcement_id"]] = row
    groups = {}
    for target in targets:
        key = (target["report_year"], target["list_kind"])
        group = groups.setdefault(
            key,
            {
                "report_year": key[0],
                "list_kind": key[1],
                "expected": 0,
                "succeeded": 0,
                "failed": 0,
                "missing_or_invalid_attachment": 0,
                "not_attempted": 0,
                "incomplete": 0,
                "failure_reasons": defaultdict(int),
            },
        )
        group["expected"] += 1
        aid = target["announcement_id"]
        if aid in successes:
            group["succeeded"] += 1
        elif aid in latest and latest[aid]["failure_reason"] == "redirect_followed":
            group["incomplete"] += 1
        elif aid in latest:
            group["failed"] += 1
            group["failure_reasons"][latest[aid]["failure_reason"] or "unspecified_failure"] += 1
        elif aid in unavailable:
            group["missing_or_invalid_attachment"] += 1
            group["failure_reasons"][unavailable[aid]] += 1
        else:
            group["not_attempted"] += 1
    result = []
    for _, group in sorted(groups.items()):
        group["coverage"] = group["succeeded"] / group["expected"]
        group["failure_reasons"] = dict(sorted(group["failure_reasons"].items()))
        result.append(group)
    return result


def fetch_documents(db, client, archive, run_id, counts, targets):
    """Download each target once, preserving every attempt and previous failure.

    A successful registered original is verified before being skipped. A prior
    recorded failure without success is also skipped, so restarting the batch
    cannot give that document another retry budget. Missing/invalid addresses
    remain explicit denominator gaps and never generate invented URLs.
    """
    targets = [dict(target) for target in targets]
    seen, unavailable = set(), {}
    for target in targets:
        aid = target["announcement_id"]
        if not isinstance(aid, str) or not aid or aid in seen:
            raise ValueError(f"Invalid or duplicate document target: {aid!r}")
        seen.add(aid)
        if (
            target["report_year"] not in (2024, 2025)
            or not isinstance(target["list_kind"], str)
            or not target["list_kind"]
        ):
            raise ValueError("Document target must identify its target year and list kind")
        relative = target.get("attachment_relative")
        if relative is None or relative == "":
            unavailable[aid] = "missing_attachment"
        else:
            try:
                normalized = normalize_attachment_url(relative)
            except ValueError:
                normalized = None
            if normalized is None or normalized != relative:
                unavailable[aid] = "invalid_attachment"
    if getattr(client, "response_validator", None) is None:
        raise ValueError(
            "Document downloads require an HTTP response validator before stop-gate accounting"
        )
    if getattr(archive, "document_handler", None) is not None:
        raise ValueError("Document handler is already active")
    counts.update(
        document_targets=len(targets),
        document_processed=0,
        document_skipped_verified_success=0,
        document_skipped_previous_failure=0,
        document_new_successes=0,
        document_attempted_targets=0,
        document_missing_or_invalid_attachment=len(unavailable),
    )
    counts["document_unfetchable"] = [
        {
            "announcement_id": target["announcement_id"],
            "report_year": target["report_year"],
            "list_kind": target["list_kind"],
            "reason": unavailable[target["announcement_id"]],
        }
        for target in targets
        if target["announcement_id"] in unavailable
    ]

    def record(attempt):
        _record_attempt(db, run_id, attempt)
        if db.execute(
            "SELECT success FROM document_file WHERE attempt_id=?", (attempt.start_token,)
        ).fetchone()[0]:
            counts["document_new_successes"] += 1

    archive.document_handler = record
    try:
        for target in targets:
            aid = target["announcement_id"]
            success = db.execute(
                "SELECT * FROM document_file WHERE announcement_id=? AND success=1", (aid,)
            ).fetchone()
            if success is not None:
                if normalize_attachment_url(success["url"]) != success["relative_path"]:
                    raise ValueError(
                        f"Registered document URL and stored relative path disagree: {aid}"
                    )
                verify_document(success["relative_path"], success["byte_count"], success["sha256"])
                counts["document_skipped_verified_success"] += 1
            elif db.execute(
                "SELECT 1 FROM document_file WHERE announcement_id=? AND failure_reason<>'redirect_followed' LIMIT 1",
                (aid,),
            ).fetchone():
                counts["document_skipped_previous_failure"] += 1
            elif aid not in unavailable:
                counts["document_attempted_targets"] += 1
                try:
                    client.request(
                        "GET",
                        "https://static.cninfo.com.cn/" + target["attachment_relative"],
                        context={**target, "purpose": "document"},
                    )
                except FetchStopped:
                    if db.execute(
                        "SELECT 1 FROM document_file WHERE announcement_id=? LIMIT 1", (aid,)
                    ).fetchone():
                        counts["document_processed"] += 1
                    raise
                except FetchError:
                    if (
                        db.execute(
                            "SELECT 1 FROM document_file WHERE announcement_id=? LIMIT 1", (aid,)
                        ).fetchone()
                        is None
                    ):
                        raise
            counts["document_processed"] += 1
            if counts["document_processed"] % 50 == 0:
                print(
                    json.dumps(
                        {
                            "documents_processed": counts["document_processed"],
                            "documents_expected": len(targets),
                            "new_successes": counts["document_new_successes"],
                            "verified_skips": counts["document_skipped_verified_success"],
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
    finally:
        archive.document_handler = None
        counts["document_coverage"] = _coverage(db, targets, unavailable)
        counts["failed_documents"] = sum(group["failed"] for group in counts["document_coverage"])


QUERY_URL = "https://www.cninfo.com.cn/new/hisAnnouncement/query"


PAGE_SIZE = 30


class InvalidListingPage(ValueError):
    """An archived HTTP body could not be parsed as an official listing page."""


def request_hash(method, url, body):
    return hashlib.sha256(
        method.encode() + b"\0" + url.encode() + b"\0" + (body or b"")
    ).hexdigest()


def insert_equal(db, table, values):
    """Keep an existing derived row only if every stored value still agrees."""
    allowed = {
        "official_query_page",
        "official_annual_listing",
        "official_listing_issue",
        "official_sample_check",
        "official_sample_gate",
        "official_query_reconciliation",
        "official_time_check",
        "expected_supplement",
        "gap_review",
        "document_version_flag",
        "official_company_plan",
        "official_org_lookup",
        "official_company_query",
        "official_company_record",
        "official_company_status",
        "official_listing_total",
        "official_listing_balance",
        "official_listing_build",
    }
    if table not in allowed:
        raise ValueError(f"Not a S03 immutable derivation table: {table}")
    columns = list(db.execute(f'PRAGMA table_info("{table}")'))
    keys = [i for i, c in enumerate(columns) if c[5]]
    where = " AND ".join(columns[i][1] + "=?" for i in keys)
    prior = db.execute(
        f'SELECT * FROM "{table}" WHERE {where}', [values[i] for i in keys]
    ).fetchone()
    if prior is not None:
        if tuple(prior) != tuple(values):
            raise ValueError(f"Existing {table} derivation changed; not overwritten")
        return
    db.execute(f'INSERT INTO "{table}" VALUES ({",".join("?" for _ in columns)})', values)


class RequestArchive:
    """Persist the request before transport, then append its observed response."""

    def __init__(self, db, run_id, counts):
        self.db, self.run_id, self.counts = db, run_id, counts
        self.last_attempt = None
        self.document_handler = None

    def save_asset(self, suffix, body, description):
        relative = f"raw/cninfo_query/run_{self.run_id}_{uuid4().hex}.{suffix}"
        path = asset_path("bulk", relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path = asset_path("bulk", relative)
        with path.open("xb") as stream:
            stream.write(body)
        asset_id = register_asset(self.db, self.run_id, "bulk", relative, 1, description)
        self.counts["new_query_assets"] = self.counts.get("new_query_assets", 0) + 1
        return asset_id

    def on_start(self, request, context, metadata):
        payload = {
            "method": request.method,
            "url": request.url,
            "headers": request.headers,
            "body_base64": base64.b64encode(request.body or b"").decode("ascii"),
        }
        asset_id = self.save_asset(
            "request.json",
            canonical_json(payload).encode("utf-8"),
            "Exact official request metadata and base64 body",
        )
        cur = self.db.execute(
            """INSERT INTO fetch_attempt(run_id,request_hash,purpose,context_json,
            method,url,request_asset_id,started_at,retry_index,redirect_index)
            VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (
                self.run_id,
                request_hash(request.method, request.url, request.body),
                context["purpose"],
                canonical_json(context),
                request.method,
                request.url,
                asset_id,
                metadata["started_at"],
                metadata["retry_index"],
                metadata["redirect_index"],
            ),
        )
        self.db.commit()
        return cur.lastrowid

    def on_attempt(self, attempt):
        response = attempt.response
        response_asset = None
        if response is not None:
            if attempt.context["purpose"] != "document" or attempt.failed or response.status != 200:
                response_asset = self.save_asset(
                    "response.bin", response.body, "Unmodified official HTTP response body"
                )
        self.db.execute(
            """UPDATE fetch_attempt SET response_asset_id=?,finished_at=?,http_status=?,
            response_headers_json=?,byte_count=?,sha256=?,failed=?,restricted=?,error=?,stop_reason=?
            WHERE attempt_id=? AND finished_at IS NULL""",
            (
                response_asset,
                attempt.finished_at,
                response.status if response else None,
                canonical_json(response.headers) if response else None,
                len(response.body) if response else None,
                hashlib.sha256(response.body).hexdigest() if response else None,
                int(attempt.failed),
                int(attempt.restricted),
                attempt.error,
                attempt.stop_reason,
                attempt.start_token,
            ),
        )
        self.db.commit()
        self.last_attempt = attempt.start_token
        self.counts["http_attempts"] = self.counts.get("http_attempts", 0) + 1
        self.counts["http_failed_attempts"] = self.counts.get("http_failed_attempts", 0) + int(
            attempt.failed
        )
        self.counts["errors"] = self.counts.get("errors", 0) + int(attempt.failed)
        if attempt.context["purpose"] == "document" and self.document_handler is not None:
            try:
                self.document_handler(attempt)
            except BaseException as exc:
                self.db.rollback()
                reason = f"document_storage_error: {type(exc).__name__}: {exc}"
                audit_errors = []
                if response is not None and response_asset is None:
                    try:
                        response_asset = self.save_asset(
                            "response.bin",
                            response.body,
                            "Official response retained after document storage failure",
                        )
                    except Exception as save_exc:
                        self.db.rollback()
                        audit_errors.append(
                            f"response_archive_error: {type(save_exc).__name__}: {save_exc}"
                        )
                error = "; ".join(item for item in [attempt.error, reason, *audit_errors] if item)
                self.counts["document_handler_failures"] = (
                    self.counts.get("document_handler_failures", 0) + 1
                )
                if not attempt.failed:
                    self.counts["http_failed_attempts"] += 1
                    self.counts["errors"] += 1
                try:
                    with self.db:
                        self.db.execute(
                            """UPDATE fetch_attempt SET response_asset_id=?,failed=1,error=?,stop_reason=?
                            WHERE attempt_id=?""",
                            (
                                response_asset,
                                error,
                                attempt.stop_reason or "document_handler_failed",
                                attempt.start_token,
                            ),
                        )
                except Exception as record_exc:
                    audit_errors.append(
                        f"attempt_failure_record_error: {type(record_exc).__name__}: {record_exc}"
                    )
                try:
                    with self.db:
                        record_storage_failure(self.db, self.run_id, attempt, reason)
                except Exception as record_exc:
                    audit_errors.append(
                        f"document_failure_record_error: {type(record_exc).__name__}: {record_exc}"
                    )
                if audit_errors:
                    self.counts.setdefault("document_handler_audit_errors", []).append(
                        {"attempt_id": attempt.start_token, "errors": audit_errors}
                    )
                print(
                    canonical_json(
                        {
                            "attempt": attempt.start_token,
                            "purpose": "document",
                            "storage_error": reason,
                            "audit_errors": audit_errors,
                        }
                    ),
                    flush=True,
                )
                raise
        if attempt.context["purpose"] == "listing" or attempt.failed:
            print(
                canonical_json(
                    {
                        "attempt": attempt.start_token,
                        "purpose": attempt.context["purpose"],
                        "status": response.status if response else None,
                        "failed": attempt.failed,
                        "retry": attempt.retry_index,
                        "stop": attempt.stop_reason,
                    }
                ),
                flush=True,
            )


def make_client(db, run_id, counts, config, transport=None):
    archive = RequestArchive(db, run_id, counts)
    client = HttpClient(
        config,
        archive.on_attempt,
        transport=transport,
        on_start=archive.on_start,
        response_validator=document_response_error,
    )
    if db.execute("SELECT 1 FROM fetch_attempt WHERE finished_at IS NULL LIMIT 1").fetchone():
        raise RuntimeError(
            "Unfinished HTTP attempt exists; investigate before any new network request"
        )
    history = [
        tuple(r)
        for r in db.execute(
            "SELECT failed,restricted FROM fetch_attempt ORDER BY attempt_id DESC LIMIT ?",
            (config["stop"]["recent_requests"],),
        )
    ]
    client.seed_history(list(reversed(history)))
    return client, archive


def query_parameters(date_from, date_to, page_number, stock="", category="category_ndbg_szsh;"):
    return {
        "pageNum": str(page_number),
        "pageSize": str(PAGE_SIZE),
        "column": "szse",
        "tabName": "fulltext",
        "plate": "sh;sz;",
        "stock": stock,
        "searchkey": "",
        "secid": "",
        "category": category,
        "trade": "",
        "seDate": date_from + "~" + date_to,
        "sortName": "time",
        "sortType": "asc",
        "isHLtitle": "false",
    }


def fetch_page(db, client, archive, parameters, purpose="listing"):
    body = urlencode(parameters).encode("ascii")
    digest = request_hash("POST", QUERY_URL, body)
    series = hashlib.sha256(
        canonical_json({k: v for k, v in parameters.items() if k != "pageNum"}).encode()
    ).hexdigest()
    prior = db.execute(
        "SELECT * FROM official_query_page WHERE request_hash=?", (digest,)
    ).fetchone()
    if prior:
        response_asset = prior["response_asset_id"]
        path = verify_asset(db, response_asset)
        try:
            page = parse_listing_page(
                path.read_bytes(),
                int(parameters["pageNum"]),
                int(parameters["pageSize"]),
                db.execute(
                    "SELECT relative_path FROM asset WHERE asset_id=?", (response_asset,)
                ).fetchone()[0],
            )
        except (ValueError, UnicodeError) as exc:
            raise InvalidListingPage(str(exc)) from exc
        page.update(response_asset_id=response_asset, series_key=series, request_hash=digest)
        return page
    response = client.request(
        "POST",
        QUERY_URL,
        data=body,
        headers={
            "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
            "Accept": "application/json",
        },
        context={"purpose": purpose, "parameters": parameters, "series_key": series},
    )
    if response.status != 200:
        raise FetchError(f"Official query failed with HTTP {response.status}", response)
    attempt = db.execute(
        "SELECT * FROM fetch_attempt WHERE attempt_id=?", (archive.last_attempt,)
    ).fetchone()
    response_asset = attempt["response_asset_id"]
    path = verify_asset(db, response_asset)
    relative = db.execute(
        "SELECT relative_path FROM asset WHERE asset_id=?", (response_asset,)
    ).fetchone()[0]
    try:
        page = parse_listing_page(
            path.read_bytes(), int(parameters["pageNum"]), int(parameters["pageSize"]), relative
        )
    except (ValueError, UnicodeError) as exc:
        with db:
            insert_equal(
                db,
                "official_listing_issue",
                (response_asset, 1, "__page__", f"{type(exc).__name__}: {exc}", None),
            )
        raise InvalidListingPage(str(exc)) from exc
    with db:
        insert_equal(
            db,
            "official_query_page",
            (
                digest,
                series,
                canonical_json(parameters),
                purpose,
                page["page_number"],
                page["page_size"],
                response_asset,
                attempt["attempt_id"],
                page["total_announcements"],
                page["reported_total_pages"],
                page["has_more"],
                page["raw_count"],
                len(page["records"]),
                len(page["bad_records"]),
            ),
        )
        fields = (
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
        for row in page["records"]:
            insert_equal(
                db,
                "official_annual_listing",
                (response_asset, row["line_number"], *(row[field] for field in fields)),
            )
        for issue in page["issues"]:
            insert_equal(
                db,
                "official_listing_issue",
                (response_asset, issue["line_number"], issue["field"], issue["reason"], None),
            )
        for issue in page["bad_records"]:
            insert_equal(
                db,
                "official_listing_issue",
                (
                    response_asset,
                    issue["line_number"],
                    "__row__",
                    issue["reason"],
                    issue["raw_json"],
                ),
            )
    page.update(response_asset_id=response_asset, series_key=series, request_hash=digest)
    return page
