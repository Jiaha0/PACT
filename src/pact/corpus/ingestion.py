"""Load source indexes and register files used to construct the corpus."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from datetime import datetime
from pathlib import Path, PurePosixPath

from pact.corpus.normalization import (
    earliest_available_at,
    ms_to_beijing_date,
    normalize_attachment_url,
    normalize_security_code,
)
from pact.storage import bulk_root, data_root

MONTH_FILE = re.compile(r"\d{4}-(?:0[1-9]|1[0-2])\.jsonl\Z", re.ASCII)


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unique_object(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value: str):
    raise ValueError(f"non-finite JSON number: {value}")


def parse_row(source: str, filename: str, number: int, raw: bytes) -> tuple[tuple, list]:
    text = raw.decode("utf-8-sig" if number == 1 else "utf-8")
    obj = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)
    if not isinstance(obj, dict):
        raise ValueError("JSON row must be an object")
    announcement_id = obj.get("announcementId")
    if not isinstance(announcement_id, str) or not re.fullmatch(r"[0-9]+", announcement_id):
        raise ValueError("announcementId must be a nonempty digit string; not inferred from URL")
    issues = []

    def issue(field, reason):
        issues.append((source, filename, number, field, reason))

    def string_field(key, required=False):
        value = obj.get(key)
        if value is None and not required:
            return None
        if not isinstance(value, str) or not value.strip():
            issue(key, "missing_or_invalid_string")
            return None
        return value

    code_key = "secCode" if source == "cninfo_index" else "ts_code"
    raw_code = obj.get(code_key)
    try:
        code = normalize_security_code(raw_code, source)
    except ValueError as exc:
        code = None
        issue(code_key, str(exc))
    title = string_field(
        "announcementTitle" if source == "cninfo_index" else "title", required=True
    )
    name = string_field("secName" if source == "cninfo_index" else "name")
    org_id = string_field("orgId") if source == "cninfo_index" else None
    milliseconds = None
    disclosure_date = None
    try:
        if source == "cninfo_index":
            disclosure_date = ms_to_beijing_date(obj.get("announcementTime"))
            milliseconds = obj["announcementTime"]
        else:
            value = obj.get("ann_date")
            if not isinstance(value, str) or not re.fullmatch(r"[0-9]{8}", value):
                raise ValueError("ann_date must be YYYYMMDD")
            disclosure_date = datetime.strptime(value, "%Y%m%d").date().isoformat()
        earliest_available_at(disclosure_date)
    except (ValueError, OverflowError) as exc:
        disclosure_date = None
        milliseconds = None
        issue("disclosure_date", str(exc))

    url_key = "adjunctUrl" if source == "cninfo_index" else "url"
    url = string_field(url_key)
    try:
        relative = normalize_attachment_url(url)
    except ValueError as exc:
        relative = None
        issue("attachment_relative", str(exc))
    size = obj.get("adjunctSize") if source == "cninfo_index" else None
    if size is not None and (
        isinstance(size, bool)
        or not isinstance(size, (int, float))
        or not math.isfinite(size)
        or size < 0
    ):
        issue("adjunctSize", "invalid_nonnegative_kb")
        size = None
    row = (
        source,
        filename,
        number,
        announcement_id,
        code,
        json.dumps(raw_code, ensure_ascii=False, sort_keys=True),
        name,
        org_id,
        title,
        milliseconds,
        disclosure_date,
        url,
        relative,
        size,
        text,
    )
    for value in row:
        if isinstance(value, str):
            value.encode("utf-8", errors="strict")
    return row, issues


def input_files(directory: Path) -> list[Path]:
    if directory.is_symlink() or directory.is_junction():
        raise ValueError(f"Input directory must not be a link: {directory}")
    if not directory.is_dir():
        raise FileNotFoundError(f"Input directory missing: {directory}")
    files = []
    for path in directory.iterdir():
        if path.suffix != ".jsonl":
            continue
        if path.is_symlink() or path.is_junction() or not path.is_file():
            raise ValueError(f"Input JSONL must be a regular file: {path}")
        if not MONTH_FILE.fullmatch(path.name):
            raise ValueError(f"Unexpected JSONL filename: {path.name}")
        files.append(path)
    files.sort()
    if not files:
        raise ValueError(f"No monthly JSONL files: {directory}")
    return files


def ingest_file(db: sqlite3.Connection, source: str, path: Path) -> dict:
    before = path.stat()
    digest = file_hash(path)
    prior = db.execute(
        "SELECT sha256,byte_count,line_count,good_count,bad_count FROM source_file WHERE source=? AND filename=?",
        (source, path.name),
    ).fetchone()
    if prior:
        if prior[0] != digest or prior[1] != before.st_size:
            raise ValueError(
                f"Previously registered source file changed; not overwritten: {source}/{path.name}"
            )
        return {"skipped": 1, "lines": prior[2], "good": prior[3], "bad": prior[4]}
    good = bad = number = 0
    rows, bad_rows, issues = [], [], []
    running_hash = hashlib.sha256()

    def flush():
        db.executemany("INSERT INTO filing_index_row VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        db.executemany("INSERT INTO bad_index_row VALUES (?,?,?,?,?)", bad_rows)
        db.executemany("INSERT INTO index_issue VALUES (?,?,?,?,?)", issues)
        rows.clear()
        bad_rows.clear()
        issues.clear()

    with db:
        db.execute(
            "INSERT INTO source_file VALUES (?,?,?,?,0,0,0)",
            (source, path.name, digest, before.st_size),
        )
        with path.open("rb") as stream:
            for number, raw in enumerate(stream, 1):
                running_hash.update(raw)
                try:
                    row, row_issues = parse_row(source, path.name, number, raw)
                except (ValueError, UnicodeError, OverflowError, RecursionError) as exc:
                    bad_rows.append(
                        (source, path.name, number, raw, f"{type(exc).__name__}: {exc}")
                    )
                    bad += 1
                else:
                    rows.append(row)
                    issues.extend(row_issues)
                    good += 1
                if number % 2000 == 0:
                    flush()
            flush()
        after = path.stat()
        if (
            running_hash.hexdigest() != digest
            or after.st_size != before.st_size
            or after.st_mtime_ns != before.st_mtime_ns
        ):
            raise ValueError(f"Source changed during ingestion: {source}/{path.name}")
        db.execute(
            "UPDATE source_file SET line_count=?,good_count=?,bad_count=? WHERE source=? AND filename=?",
            (number, good, bad, source, path.name),
        )
    return {"skipped": 0, "lines": number, "good": good, "bad": bad}


def aggregate(db: sqlite3.Connection) -> None:
    """Recompute deterministic summaries, retaining all source variants."""
    with db:
        db.execute("""
            INSERT INTO filing
            SELECT announcement_id,
                   CASE WHEN count(DISTINCT title)=1 THEN min(title) END,
                   min(disclosure_date),
                   CASE WHEN min(disclosure_date) IS NOT NULL THEN date(min(disclosure_date),'+1 day') || 'T00:00:00+08:00' END,
                   CASE WHEN count(DISTINCT attachment_relative)=1 THEN min(attachment_relative) END,
                   sum(source='cninfo_index'), sum(source='tushare_anns_d'),
                   count(DISTINCT title)>1, count(DISTINCT disclosure_date)>1,
                   count(DISTINCT attachment_relative)>1, count(DISTINCT disclosure_date)=1
            FROM filing_index_row GROUP BY announcement_id
            ON CONFLICT(announcement_id) DO UPDATE SET
                title=excluded.title, first_disclosure_date=excluded.first_disclosure_date,
                earliest_available_at=excluded.earliest_available_at,
                attachment_relative=excluded.attachment_relative,
                cninfo_rows=excluded.cninfo_rows, tushare_rows=excluded.tushare_rows,
                title_conflict=excluded.title_conflict, date_conflict=excluded.date_conflict,
                attachment_conflict=excluded.attachment_conflict, time_eligible=excluded.time_eligible
        """)
        db.execute(
            "INSERT OR IGNORE INTO filing_security SELECT DISTINCT announcement_id,security_code FROM filing_index_row WHERE security_code IS NOT NULL"
        )
        for field, flag in (
            ("title", "title_conflict"),
            ("disclosure_date", "date_conflict"),
            ("attachment_relative", "attachment_conflict"),
        ):
            db.execute(
                f"""
                INSERT INTO filing_conflict
                SELECT r.announcement_id, ?, r.{field}, count(*)
                FROM filing_index_row r JOIN filing f ON r.announcement_id=f.announcement_id
                WHERE f.{flag}=1 AND r.{field} IS NOT NULL GROUP BY r.announcement_id,r.{field}
                ON CONFLICT(announcement_id,field,value) DO UPDATE SET source_rows=excluded.source_rows
            """,
                (field,),
            )


def content_fingerprints(db: sqlite3.Connection) -> dict:
    """Hash ordered logical rows, excluding the intentionally append-only run log."""
    result = {}
    names = [
        r[0]
        for r in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT IN ('run') AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]
    for name in names:
        columns = db.execute(f'PRAGMA table_info("{name}")').fetchall()
        keys = [r[1] for r in sorted(columns, key=lambda r: r[5]) if r[5]]
        order = ",".join('"' + key + '"' for key in keys)
        digest = hashlib.sha256()
        count = 0
        for row in db.execute(f'SELECT * FROM "{name}" ORDER BY {order}'):
            values = [
                {"bytes_hex": value.hex()} if isinstance(value, bytes) else value for value in row
            ]
            digest.update(
                json.dumps(
                    values, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                ).encode("utf-8")
                + b"\n"
            )
            count += 1
        result[name] = {"rows": count, "sha256": digest.hexdigest()}
    return result


def ingest(db: sqlite3.Connection, cninfo_dir: Path, anns_dir: Path, counts: dict) -> None:
    counts.update(files=0, skipped_files=0, lines=0, good=0, bad=0, errors=0)
    for source, directory in (("cninfo_index", cninfo_dir), ("tushare_anns_d", anns_dir)):
        for path in input_files(directory):
            result = ingest_file(db, source, path)
            counts["files"] += 1
            counts["skipped_files"] += result["skipped"]
            for key in ("lines", "good", "bad"):
                counts[key] += result[key]
            counts["errors"] += result["bad"]
            print(
                json.dumps({"source": source, "file": path.name, **result}, ensure_ascii=False),
                flush=True,
            )
    aggregate(db)
    counts["issues"] = db.execute("SELECT count(*) FROM index_issue").fetchone()[0]
    counts["conflict_variants"] = db.execute("SELECT count(*) FROM filing_conflict").fetchone()[0]
    counts["overlapping_announcements"] = db.execute(
        "SELECT count(*) FROM filing WHERE cninfo_rows>0 AND tushare_rows>0"
    ).fetchone()[0]
    mismatches = db.execute(
        "SELECT count(*) FROM file_reconciliation WHERE reconciled=0"
    ).fetchone()[0]
    if mismatches:
        raise RuntimeError(f"File reconciliation failed: {mismatches}")
    print("Computing deterministic logical table hashes...", flush=True)
    counts["content_fingerprints"] = content_fingerprints(db)


def _reject_link(path: Path) -> None:
    if path.is_symlink() or path.is_junction():
        raise ValueError(f"Input and destination paths must not be links: {path}")


def asset_path(root: str, relative_path: str) -> Path:
    """Resolve a portable relative path strictly within its registered root."""
    roots = {"data": data_root, "bulk": bulk_root}
    if root not in roots:
        raise ValueError(f"Unknown asset root: {root}")
    relative = PurePosixPath(relative_path)
    if (
        not relative_path
        or relative.is_absolute()
        or "\\" in relative_path
        or ":" in relative_path
        or any(part in {".", ".."} for part in relative.parts)
        or relative.as_posix() != relative_path
    ):
        raise ValueError(f"Invalid asset relative path: {relative_path}")
    base = roots[root]()
    _reject_link(base)
    path = base
    for part in relative.parts:
        path = path / part
        _reject_link(path)
    if not path.resolve().is_relative_to(base.resolve()):
        raise ValueError(f"Asset escaped its registered root: {relative_path}")
    return path


def _check_file(
    path: Path, expected_sha256: str | None = None, expected_bytes: int | None = None
) -> tuple[int, str]:
    _reject_link(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input file missing: {path}")
    before = path.stat()
    digest = file_hash(path)
    after = path.stat()
    if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
        raise ValueError(f"Input changed while hashing: {path}")
    if (expected_sha256 is not None and digest != expected_sha256) or (
        expected_bytes is not None and before.st_size != expected_bytes
    ):
        raise ValueError(f"Registered input hash or byte count changed: {path}")
    return before.st_size, digest


def verify_asset(db: sqlite3.Connection, asset_id: int) -> Path:
    """Check registered bytes before handing a path to any content reader."""
    row = db.execute("SELECT * FROM asset WHERE asset_id=?", (asset_id,)).fetchone()
    if row is None:
        raise ValueError(f"Unregistered asset ID: {asset_id}")
    path = asset_path(row["root"], row["relative_path"])
    _check_file(path, row["sha256"], row["byte_count"])
    return path


def register_asset(
    db: sqlite3.Connection,
    run_id: int,
    root: str,
    relative_path: str,
    source_level: int,
    description: str,
    expected_sha256: str | None = None,
    expected_bytes: int | None = None,
) -> int:
    """Insert once; an existing registration is immutable and must still match."""
    path = asset_path(root, relative_path)
    prior = db.execute(
        "SELECT * FROM asset WHERE root=? AND relative_path=?", (root, relative_path)
    ).fetchone()
    if prior is not None:
        verify_asset(db, prior["asset_id"])
        if (
            (expected_sha256 is not None and expected_sha256 != prior["sha256"])
            or (expected_bytes is not None and expected_bytes != prior["byte_count"])
            or source_level != prior["source_level"]
            or description != prior["description"]
        ):
            raise ValueError(f"Registered asset metadata differs: {root}/{relative_path}")
        return prior["asset_id"]
    byte_count, digest = _check_file(path, expected_sha256, expected_bytes)
    cursor = db.execute(
        "INSERT INTO asset(root,relative_path,byte_count,sha256,source_level,description,registered_run_id) "
        "VALUES (?,?,?,?,?,?,?)",
        (root, relative_path, byte_count, digest, source_level, description, run_id),
    )
    db.commit()
    return cursor.lastrowid
