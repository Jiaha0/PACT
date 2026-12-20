"""Record evidence-linked human annotations and serve the annotation interface."""

from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
import signal
import sqlite3
import threading
import unicodedata
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from pact.corpus.jobs import load_parsed
from pact.extraction.evidence import normalize_entity, qualified_fact_key
from pact.extraction.schema import FACT_FIELDS_V4, load_extract_config
from pact.extraction.validation import validate_fact
from pact.serialization import strict_json_dumps
from pact.storage import data_root, now

FORMAT = "pitkg_gold_v1"


STATUSES = {"draft", "reviewed", "reviewed_empty"}


def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError(f"Non-finite JSON number: {value}")

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            invalid(value)
        return number

    result = json.loads(
        text, object_pairs_hook=pairs, parse_constant=invalid, parse_float=finite_float
    )
    pending = [result]
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            try:
                value.encode('utf8')
            except UnicodeEncodeError as error:
                raise ValueError('JSON contains an unpaired Unicode surrogate') from error
        elif isinstance(value, dict):
            pending.extend(value.keys())
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    return result


_LEGAL_NAME = re.compile(
    r"[\u3400-\u9fffA-Za-z·()]{2,80}?(?:股份有限公司|股份公司|有限责任公司|有限公司|集团公司)"
)


_CHINESE_NAME_LABEL = re.compile(r"(?m)^[ \t]*(?:公司的)?中文名称[ \t:：]*(?:\r?\n[ \t]*)?")


_SELF_DEFINITION = re.compile(
    r"(?m)^[ \t]*(?:本公司|公司|本集团|本行)(?:[ \t]*[/、，,][^\r\n指]{1,60})?[ \t]*(?:\r?\n[ \t]*)?指\s*"
)


def _name_span(text, start, end):
    """Compact a bounded source span, retaining its original code-point map."""
    chars, positions = [], []
    for index in range(start, end):
        for char in unicodedata.normalize("NFKC", text[index]):
            if not char.isspace():
                chars.append(char)
                positions.append(index)
    compact = "".join(chars)
    match = _LEGAL_NAME.match(compact)
    if match is None:
        return None
    if match.group().endswith("集团公司"):
        boundary = next(
            (
                i
                for i in range(match.end(), len(positions))
                if "\n" in text[positions[i - 1] : positions[i] + 1]
            ),
            len(positions),
        )
        longer = re.match(
            r"[\u3400-\u9fffA-Za-z·()]{2,80}(?:股份有限公司|股份公司|有限责任公司|有限公司)",
            compact[:boundary],
        )
        if longer:
            match = longer
    left, right = positions[match.start()], positions[match.end() - 1] + 1
    return {
        "char_start": left,
        "char_end": right,
        "quote": text[left:right],
        "normalized_name": normalize_entity(text[left:right]),
    }


def load_issuer_metadata(db, announcement_id, *, parsed=None):
    """Resolve report-local legal names once per report, with primary raw spans.

    No cache crosses reports or disclosure dates. The optional parsed object is
    the already verified result of parse_jobs.load_parsed, not caller metadata.
    """
    pit = db.execute(
        "SELECT * FROM document_pit_version WHERE announcement_id=?", (announcement_id,)
    ).fetchone()
    source = db.execute(
        "SELECT * FROM parsed_document WHERE announcement_id=?", (announcement_id,)
    ).fetchone()
    admission = db.execute(
        "SELECT * FROM document_admission WHERE announcement_id=?", (announcement_id,)
    ).fetchone()
    if pit is None or source is None or admission is None:
        raise ValueError("Unit has no frozen PIT/source context")
    parsed = load_parsed(source) if parsed is None else parsed
    full_text = parsed["full_text"]
    time_evidence = strict_json(admission["time_evidence_json"])
    days = time_evidence.get("observed_dates", [])
    if (
        not admission["admitted"]
        or not time_evidence.get("eligible")
        or len(days) != 1
        or admission["company_key"] != pit["company_key"]
    ):
        raise ValueError("Issuer lacks unambiguous frozen primary disclosure evidence")
    date = days[0]
    names = [
        row[0]
        for row in db.execute(
            "SELECT name FROM security_name_interval WHERE code=? AND start_date<=? AND ?<end_date ORDER BY start_date,name",
            (pit["code"], date, date),
        )
    ]
    evidence = strict_json(admission["evidence_json"])
    check = evidence.get("checks", {}).get("issuer", {})
    bindings = check.get("name_identity", {}).get("cover_bindings", [])
    full_names, name_references = [], []

    def exact(item):
        left, right, quote = item.get("char_start"), item.get("char_end"), item.get("quote")
        return (
            type(left) is int
            and type(right) is int
            and 0 <= left < right <= len(full_text)
            and isinstance(quote, str)
            and full_text[left:right] == quote
        )

    def add(item, method, **binding):
        if not exact(item):
            return
        name = normalize_entity(item["quote"])
        if not _LEGAL_NAME.fullmatch(name) or re.match(r"(?:本公司|公司|子公司|本集团)", name):
            return
        full_names.append(name)
        name_references.append(
            {
                **item,
                "source": "parsed_document",
                "announcement_id": announcement_id,
                "method": method,
                "normalized_name": name,
                **binding,
            }
        )

    for binding in bindings:
        cover, matches = binding.get("cover_name", {}), binding.get("matches", [])
        if binding.get("status") != "same_company" or not matches:
            continue
        left, right, quote = cover.get("char_start"), cover.get("char_end"), cover.get("quote")
        if (
            type(left) is not int
            or type(right) is not int
            or not 0 <= left < right <= len(full_text)
            or not isinstance(quote, str)
            or full_text[left:right] != quote
            or normalize_entity(quote) != normalize_entity(cover.get("normalized_name", ""))
        ):
            continue
        cutoff = datetime.fromisoformat(pit["effective_from"])
        if any(
            match.get("company_key") != pit["company_key"]
            or not match.get("references")
            or not isinstance(match.get("earliest_available_at"), str)
            or datetime.fromisoformat(match["earliest_available_at"]) > cutoff
            or normalize_entity(match.get("full_name", "")) != normalize_entity(quote)
            for match in matches
        ):
            continue
        full_names.append(cover["normalized_name"])
        name_references.append(binding)
    pages = parsed.get("pages", [])[:15]
    for page in pages:
        left, right = page["char_start"], page["char_end"]
        for label in _CHINESE_NAME_LABEL.finditer(full_text, left, right):
            candidate = _name_span(full_text, label.end(), min(label.end() + 160, right))
            if candidate:
                add(
                    candidate,
                    "report_chinese_name_label",
                    page_number=page["page_number"],
                    label={
                        "char_start": label.start(),
                        "char_end": label.end(),
                        "quote": label.group(),
                    },
                )
        for definition in _SELF_DEFINITION.finditer(full_text, left, right):
            if re.search(
                r"子公司|孙公司|分公司|控股股东|参股公司|公司之",
                definition.group().split("指", 1)[0],
            ):
                continue
            candidate = _name_span(full_text, definition.end(), min(definition.end() + 160, right))
            if candidate:
                add(
                    candidate,
                    "report_self_definition",
                    page_number=page["page_number"],
                    self_reference={
                        "char_start": definition.start(),
                        "char_end": candidate["char_end"],
                        "quote": full_text[definition.start() : candidate["char_end"]],
                    },
                )
    for candidate in check.get("body_self_names", []):
        reference = candidate.get("self_reference", {})
        if not exact(reference):
            continue
        before = full_text[: reference["char_start"]].rstrip(" \t")
        if before and before[-1] not in "\n\r\f；;。|｜":
            continue
        if not re.match(r"^(?:本公司|公司)[、，,]", reference["quote"].lstrip()):
            continue
        if re.search(
            r"子公司|孙公司|分公司|控股股东|参股公司|公司之", reference["quote"].split("指", 1)[0]
        ):
            continue
        if (
            not exact(candidate)
            or not reference["char_start"]
            <= candidate["char_start"]
            < candidate["char_end"]
            <= reference["char_end"]
        ):
            continue
        add(candidate, "report_self_definition", self_reference=reference)
    covers = list(check.get("cover_names", []))
    for page in pages[:5]:
        start = page["char_start"]
        lines = [
            line
            for line in re.finditer(r"[^\r\n]+", full_text[start : page["char_end"]])
            if line.group().strip()
        ]
        lines = lines[:18] if page["page_number"] == 1 else lines[:1]
        for line in lines:
            candidate = _name_span(full_text, start + line.start(), start + line.end())
            remainder = (
                full_text[candidate["char_end"] : start + line.end()].strip() if candidate else None
            )
            if (
                candidate
                and candidate["char_start"]
                == start + line.start() + len(line.group()) - len(line.group().lstrip())
                and (not remainder or re.fullmatch(r"\d{4}\s*年.*?年度?报告(?:全文)?", remainder))
            ):
                covers.append({**candidate, "page_number": page["page_number"]})
    cover_names = {
        normalize_entity(item.get("quote", ""))
        for item in covers
        if exact(item) and _LEGAL_NAME.fullmatch(normalize_entity(item.get("quote", "")))
    }
    own_codes = [
        item
        for item in check.get("explicit_codes", [])
        if item.get("code") in set(check.get("expected_codes", [pit["code"]])) and exact(item)
    ]
    for candidate in covers:
        name = normalize_entity(candidate.get("quote", ""))
        if name in {normalize_entity(value) for value in full_names} or (
            own_codes and len(cover_names) == 1 and not check.get("conflicting_explicit_code")
        ):
            add(candidate, "report_cover_or_header", code_references=own_codes)
    issuer = {
        "company_key": pit["company_key"],
        "names": list(dict.fromkeys([*full_names, *names])),
        "disclosed_at": pit["effective_from"],
        "report_year": pit["report_year"],
        "code": pit["code"],
    }
    issuer.update(
        disclosure_date=date, name_references=name_references, names_evidence=name_references
    )
    return issuer


def load_unit_context(db, unit_id):
    """Load an exact source unit and metadata bound to its own report/date."""
    row = db.execute("SELECT * FROM text_unit WHERE unit_id=?", (unit_id,)).fetchone()
    if row is None:
        raise ValueError("Unknown text unit")
    unit = dict(row)
    source = db.execute(
        "SELECT * FROM parsed_document WHERE announcement_id=?", (unit["announcement_id"],)
    ).fetchone()
    if source is None:
        raise ValueError("Unit has no frozen source context")
    parsed = load_parsed(source)
    full_text = parsed["full_text"]
    if (
        full_text[unit["char_start"] : unit["char_end"]] != unit["text"]
        or hashlib.sha256(unit["text"].encode("utf8")).hexdigest() != unit["text_sha256"]
    ):
        raise ValueError("Unit source slice/hash mismatch")
    issuer = load_issuer_metadata(db, unit["announcement_id"], parsed=parsed)
    return unit, full_text, issuer


def _raw_fact(fact):
    if not isinstance(fact, dict):
        raise ValueError("Each fact must be a JSON object")
    raw = fact.get("original_fact", fact)
    if not isinstance(raw, dict) or set(raw) - set(FACT_FIELDS_V4):
        raise ValueError("Unexpected fact field")
    return dict(raw)


def _validated_facts(facts, unit, full_text, issuer, *, config=None, allow_derived=False):
    if not isinstance(facts, list):
        raise ValueError("facts must be an array")
    config = load_extract_config()[0] if config is None else config
    validated, groups = [], {}
    for fact in facts:
        alternatives = fact.get("additional_evidence", []) if isinstance(fact, dict) else []
        if alternatives and (not allow_derived or not isinstance(alternatives, list)):
            raise ValueError("additional_evidence is server-derived, not an input fact field")
        primary_key = None
        for candidate in [fact, *alternatives]:
            raw = _raw_fact(candidate)
            result = validate_fact(raw, unit, full_text, issuer, config=config, human=True)
            if result["validation_status"] != "valid":
                raise ValueError("Invalid human fact: " + strict_json_dumps(result["reasons"]))
            if result.get("offset_corrected"):
                raise ValueError("Human evidence offsets must already be exact")
            key = qualified_fact_key(result)
            if primary_key is not None and primary_key != key:
                raise ValueError("Additional evidence must support the same unit triple")
            primary_key = key
            if key in groups:
                first = groups[key]
                previous = [first, *first.get("additional_evidence", [])]
                if not any(
                    strict_json_dumps(item["original_fact"]) == strict_json_dumps(raw)
                    for item in previous
                ):
                    first.setdefault("additional_evidence", []).append(result)
            else:
                validated.append(result)
                groups[key] = result
    return validated


def _check_status(status, facts):
    if status not in STATUSES:
        raise ValueError("Unknown annotation completion state")
    if status == "reviewed_empty" and facts:
        raise ValueError("reviewed_empty cannot contain facts")
    if status == "reviewed" and not facts:
        raise ValueError("Use reviewed_empty for a completed empty unit")


class RevisionConflict(ValueError):
    """Another save has advanced this unit; existing human work is retained."""


class AnnotationStore:
    def __init__(
        self,
        db,
        sample_id="extract_v4",
        *,
        config_sha256,
        run_id=None,
        snapshot_dir=None,
        context_loader=load_unit_context,
    ):
        self.db = db
        self.sample_id = sample_id
        self.config_sha256 = config_sha256
        self.run_id = run_id
        self.context_loader = context_loader
        self.config = load_extract_config(sample_id)[0]
        digests = {
            row[0]
            for row in db.execute(
                "SELECT DISTINCT config_sha256 FROM extract_split_company WHERE sample_id=?",
                (sample_id,),
            )
        }
        if digests != {config_sha256}:
            raise ValueError(
                "Unknown sample or configuration differs from its frozen company split"
            )
        root = data_root().resolve()
        self.snapshot_dir = (
            Path(snapshot_dir)
            if snapshot_dir is not None
            else root / "derived" / "gold" / sample_id
        )
        self.snapshot_dir = self.snapshot_dir.resolve()
        if not self.snapshot_dir.is_relative_to(root):
            raise ValueError("Gold snapshots must stay within the configured data root")

    def _context(self, unit_id):
        row = self.db.execute(
            "SELECT * FROM gold_sample_unit WHERE sample_id=? AND unit_id=?",
            (self.sample_id, unit_id),
        ).fetchone()
        if row is None:
            raise ValueError("Unit is not in this independent human-gold sample")
        unit, full_text, issuer = self.context_loader(self.db, unit_id)
        if row["text_sha256"] != unit["text_sha256"]:
            raise ValueError("Frozen sample text hash differs from source")
        return unit, full_text, issuer

    def _record(self, annotation):
        facts = [
            strict_json(row[0])
            for row in self.db.execute(
                "SELECT fact_json FROM gold_fact WHERE annotation_id=? ORDER BY fact_order",
                (annotation["annotation_id"],),
            )
        ]
        if len(facts) != annotation["fact_count"]:
            raise ValueError("Incomplete annotation revision")
        sample = self.db.execute(
            "SELECT text_sha256 FROM gold_sample_unit WHERE sample_id=? AND unit_id=?",
            (self.sample_id, annotation["unit_id"]),
        ).fetchone()
        return {
            "format": FORMAT,
            "sample_id": self.sample_id,
            "unit_id": annotation["unit_id"],
            "unit_text_sha256": sample[0],
            "config_sha256": self.config_sha256,
            **{
                field: annotation[field]
                for field in (
                    "annotation_id",
                    "revision",
                    "review_status",
                    "annotator",
                    "annotated_at",
                    "previous_annotation_id",
                )
            },
            "facts": facts,
        }

    def annotation(self, unit_id):
        row = self.db.execute(
            "SELECT * FROM gold_current_annotation WHERE sample_id=? AND unit_id=?",
            (self.sample_id, unit_id),
        ).fetchone()
        return (
            self._record(row)
            if row
            else {"annotation_id": None, "revision": 0, "review_status": "unreviewed", "facts": []}
        )

    def get_unit(self, unit_id):
        unit, _, issuer = self._context(unit_id)
        return {
            "unit": unit,
            "issuer": issuer,
            "annotation": self.annotation(unit_id),
            "sample_id": self.sample_id,
        }

    def list_units(self):
        rows = self.db.execute(
            "SELECT s.unit_id,s.sample_order,s.assigned_topic,v.code,v.report_year,v.effective_from,"
            "coalesce(a.review_status,'unreviewed') AS review_status,coalesce(a.revision,0) AS revision "
            "FROM gold_sample_unit s JOIN document_pit_version v USING(announcement_id) "
            "LEFT JOIN gold_current_annotation a ON a.sample_id=s.sample_id AND a.unit_id=s.unit_id "
            "WHERE s.sample_id=? ORDER BY s.sample_order,s.unit_id",
            (self.sample_id,),
        )
        result = []
        for row in rows:
            item = dict(row)
            time = self.db.execute(
                "SELECT time_evidence_json FROM document_admission WHERE announcement_id=(SELECT announcement_id FROM text_unit WHERE unit_id=?)",
                (row["unit_id"],),
            ).fetchone()
            days = strict_json(time[0]).get("observed_dates", []) if time else []
            disclosure_date = days[0] if len(days) == 1 else None
            name = self.db.execute(
                "SELECT name FROM security_name_interval WHERE code=? AND start_date<=? AND ?<end_date ORDER BY start_date,name LIMIT 1",
                (row["code"], disclosure_date, disclosure_date),
            ).fetchone()
            item["issuer_name"] = name[0] if name else None
            result.append(item)
        return result

    def validate(self, unit_id, fact):
        unit, full_text, issuer = self._context(unit_id)
        if not isinstance(fact, dict) or set(fact) - set(FACT_FIELDS_V4):
            raise ValueError("Only raw fact fields are accepted from the annotation client")
        return validate_fact(
            _raw_fact(fact), unit, full_text, issuer, config=self.config, human=True
        )

    def _persist(self, record):
        self.db.execute(
            "INSERT INTO gold_unit_annotation VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                record["annotation_id"],
                self.sample_id,
                record["unit_id"],
                record["revision"],
                record["review_status"],
                len(record["facts"]),
                record["annotator"],
                record["annotated_at"],
                record["previous_annotation_id"],
                self.run_id,
            ),
        )
        for index, fact in enumerate(record["facts"], 1):
            self.db.execute(
                "INSERT INTO gold_fact VALUES (?,?,?,?,?,?,?)",
                (
                    uuid4().hex,
                    record["annotation_id"],
                    index,
                    strict_json_dumps(fact),
                    strict_json_dumps(fact["original_fact"]),
                    fact["validation_status"],
                    strict_json_dumps(fact["reasons"]),
                ),
            )
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.fromisoformat(now()).strftime("%Y%m%dT%H%M%S%f")
        path = self.snapshot_dir / f"{stamp}_{uuid4().hex}.jsonl"
        raw = (strict_json_dumps(record) + "\n").encode("utf8")
        with path.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            import os

            os.fsync(stream.fileno())
        self.db.execute(
            "INSERT INTO gold_annotation_snapshot VALUES (?,?,?,?,?,?,?)",
            (
                uuid4().hex,
                record["annotation_id"],
                path.relative_to(data_root()).as_posix(),
                hashlib.sha256(raw).hexdigest(),
                len(raw),
                now(),
                self.run_id,
            ),
        )

    def save(self, unit_id, facts, review_status, annotator, base_revision):
        if type(base_revision) is not int or base_revision < 0:
            raise ValueError("base_revision must be a nonnegative integer")
        if not isinstance(annotator, str) or not annotator.strip():
            raise ValueError("An explicit human annotator name is required")
        unit, full_text, issuer = self._context(unit_id)
        current = self.annotation(unit_id)
        known = {strict_json_dumps(item) for item in current["facts"]}
        if not isinstance(facts, list):
            raise ValueError("facts must be an array")
        for item in facts:
            if (
                isinstance(item, dict)
                and set(item) - set(FACT_FIELDS_V4)
                and strict_json_dumps(item) not in known
            ):
                raise ValueError(
                    "Derived facts must be unchanged records from the current revision"
                )
        validated = _validated_facts(
            facts, unit, full_text, issuer, config=self.config, allow_derived=True
        )
        _check_status(review_status, validated)
        if self.db.in_transaction:
            raise ValueError("Save must own its annotation transaction")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            previous = self.annotation(unit_id)
            if previous["revision"] != base_revision:
                raise RevisionConflict("This unit has a newer saved revision; reload before saving")
            record = {
                "format": FORMAT,
                "sample_id": self.sample_id,
                "unit_id": unit_id,
                "unit_text_sha256": unit["text_sha256"],
                "config_sha256": self.config_sha256,
                "annotation_id": uuid4().hex,
                "revision": base_revision + 1,
                "review_status": review_status,
                "annotator": annotator.strip(),
                "annotated_at": now(),
                "previous_annotation_id": previous["annotation_id"],
                "facts": validated,
            }
            self._persist(record)
        return record

    def export_jsonl(self):
        rows = self.db.execute(
            "SELECT a.* FROM gold_unit_annotation a JOIN gold_sample_unit s "
            "ON s.sample_id=a.sample_id AND s.unit_id=a.unit_id WHERE a.sample_id=? "
            "ORDER BY s.sample_order,a.unit_id,a.revision",
            (self.sample_id,),
        )
        return "".join(strict_json_dumps(self._record(row)) + "\n" for row in rows)

    def import_jsonl(self, text):
        if not isinstance(text, str):
            raise ValueError("JSONL input must be text")
        records = [strict_json(line) for line in text.splitlines() if line.strip()]
        required = {
            "format",
            "sample_id",
            "unit_id",
            "unit_text_sha256",
            "config_sha256",
            "annotation_id",
            "revision",
            "review_status",
            "annotator",
            "annotated_at",
            "previous_annotation_id",
            "facts",
        }
        for record in records:
            if not isinstance(record, dict) or set(record) != required:
                raise ValueError("Unknown or missing JSONL record field")
            if (
                record["format"] != FORMAT
                or record["sample_id"] != self.sample_id
                or record["config_sha256"] != self.config_sha256
            ):
                raise ValueError("JSONL format, sample or frozen configuration differs")
            for name in ("unit_id", "annotation_id", "annotator", "annotated_at"):
                if not isinstance(record[name], str) or not record[name].strip():
                    raise ValueError(f"Invalid {name}")
            if type(record["revision"]) is not int or record["revision"] < 1:
                raise ValueError("Invalid revision")
            if datetime.fromisoformat(record["annotated_at"]).utcoffset() is None:
                raise ValueError("Annotation timestamp needs a timezone")
            unit, full_text, issuer = self._context(record["unit_id"])
            if record["unit_text_sha256"] != unit["text_sha256"]:
                raise ValueError("JSONL source hash differs")
            validated = _validated_facts(
                record["facts"], unit, full_text, issuer, config=self.config, allow_derived=True
            )
            if strict_json_dumps(validated) != strict_json_dumps(record["facts"]):
                raise ValueError("JSONL contains altered derived fact fields")
            _check_status(record["review_status"], validated)
        if self.db.in_transaction:
            raise ValueError("Import must own its annotation transaction")
        pending, existing, heads, seen = [], 0, {}, set()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            for record in records:
                if record["annotation_id"] in seen:
                    raise ValueError("Duplicate annotation revision in JSONL")
                seen.add(record["annotation_id"])
                prior = self.db.execute(
                    "SELECT * FROM gold_unit_annotation WHERE annotation_id=?",
                    (record["annotation_id"],),
                ).fetchone()
                if prior:
                    if prior["sample_id"] != self.sample_id or strict_json_dumps(
                        self._record(prior)
                    ) != strict_json_dumps(record):
                        raise ValueError("Imported revision conflicts with immutable history")
                    existing += 1
                    continue
                unit_id = record["unit_id"]
                head = heads.setdefault(unit_id, self.annotation(unit_id))
                if (
                    record["revision"] != head["revision"] + 1
                    or record["previous_annotation_id"] != head["annotation_id"]
                ):
                    raise RevisionConflict("Import must extend each current revision in order")
                heads[unit_id] = record
                pending.append(record)
            for record in pending:
                self._persist(record)
        return {"imported": len(pending), "existing": existing}


def export_gold(db, sample_id="extract_v4", *, config_sha256, **kwargs):
    return AnnotationStore(db, sample_id, config_sha256=config_sha256, **kwargs).export_jsonl()


def import_gold(db, text, sample_id="extract_v4", *, config_sha256, **kwargs):
    return AnnotationStore(db, sample_id, config_sha256=config_sha256, **kwargs).import_jsonl(text)


def make_gold_server(
    db_path,
    sample_id="extract_v4",
    *,
    config_sha256,
    port=0,
    run_id=None,
    snapshot_dir=None,
    context_loader=load_unit_context,
):
    """Return a local HTTPServer; tests may run it in their own managed thread."""
    if type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("Invalid loopback port")
    db_path = Path(db_path).resolve(strict=True)
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _reply(self, code, payload, *, html=False):
            raw = payload.encode("utf8") if html else strict_json_dumps(payload).encode("utf8")
            self.send_response(code)
            self.send_header(
                "Content-Type",
                "text/html; charset=utf-8" if html else "application/json; charset=utf-8",
            )
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(raw)

        def _handle(self):
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                self._reply(403, {"error": "Only the loopback origin is accepted"})
                return
            location = urlsplit(self.path)
            if self.command == "GET" and location.path == "/":
                html = Path(__file__).with_name("gold_annotation.html").read_text("utf8")
                self._reply(200, html.replace("__GOLD_TOKEN__", json.dumps(token)), html=True)
                return
            if self.headers.get("X-Gold-Token") != token:
                self._reply(403, {"error": "Open the local annotation page before using its API"})
                return
            if location.path == "/api/shutdown" and self.command == "POST":
                self._reply(200, {"status": "completed"})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            db = sqlite3.connect(db_path, timeout=30)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            try:
                store = AnnotationStore(
                    db,
                    sample_id,
                    config_sha256=config_sha256,
                    run_id=run_id,
                    snapshot_dir=snapshot_dir,
                    context_loader=context_loader,
                )
                if self.command == "GET":
                    query = parse_qs(location.query)
                    if location.path == "/api/units":
                        result = {"units": store.list_units()}
                    elif location.path == "/api/unit":
                        result = store.get_unit(query.get("unit_id", [None])[0])
                    elif location.path == "/api/export":
                        result = {"jsonl": store.export_jsonl()}
                    else:
                        self._reply(404, {"error": "Unknown endpoint"})
                        return
                else:
                    if self.headers.get_content_type() != "application/json":
                        raise ValueError("Only JSON request bodies are accepted")
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 32 * 1024 * 1024:
                        raise ValueError("Request body is empty or exceeds 32 MiB")
                    body = strict_json(self.rfile.read(size).decode("utf8"))
                    if not isinstance(body, dict):
                        raise ValueError("Request body must be an object")
                    if location.path == "/api/validate" and self.command == "POST":
                        result = store.validate(body["unit_id"], body["fact"])
                    elif location.path == "/api/import" and self.command == "POST":
                        result = store.import_jsonl(body["jsonl"])
                    elif location.path == "/api/annotation" and self.command == "PUT":
                        result = store.save(
                            body["unit_id"],
                            body["facts"],
                            body["review_status"],
                            body["annotator"],
                            body["base_revision"],
                        )
                    elif location.path == "/api/fact" and self.command in {"POST", "PUT", "DELETE"}:
                        current = store.get_unit(body["unit_id"])["annotation"]
                        if current["revision"] != body["base_revision"]:
                            raise RevisionConflict(
                                "Reload the newer revision before changing facts"
                            )
                        facts = list(current["facts"])
                        if self.command == "POST":
                            facts.append(body["fact"])
                        else:
                            index = body.get("index")
                            if type(index) is not int or not 0 <= index < len(facts):
                                raise ValueError("Unknown fact index")
                            if self.command == "PUT":
                                facts[index] = body["fact"]
                            else:
                                facts.pop(index)
                        result = store.save(
                            body["unit_id"],
                            facts,
                            "draft",
                            body["annotator"],
                            body["base_revision"],
                        )
                    else:
                        self._reply(404, {"error": "Unknown endpoint or method"})
                        return
                self._reply(200, result)
            except RevisionConflict as error:
                self._reply(409, {"error": str(error)})
            except (ValueError, KeyError, TypeError, UnicodeError) as error:
                self._reply(400, {"error": str(error)})
            except (sqlite3.Error, OSError) as error:
                self._reply(
                    500, {"error": "Save failed; history was not overwritten: " + str(error)}
                )
            finally:
                db.close()

        do_GET = do_POST = do_PUT = do_DELETE = _handle

    return HTTPServer(("127.0.0.1", port), Handler)


def serve_gold(db_path, sample_id="extract_v4", *, config_sha256, port=0, **kwargs):
    server = make_gold_server(db_path, sample_id, config_sha256=config_sha256, port=port, **kwargs)
    print(f"Human annotation: http://127.0.0.1:{server.server_port}/", flush=True)
    old_handlers = {}
    if threading.current_thread() is threading.main_thread():

        def stop(signum, frame):
            threading.Thread(target=server.shutdown, daemon=True).start()

        for signum in (signal.SIGINT, signal.SIGTERM):
            old_handlers[signum] = signal.signal(signum, stop)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        for signum, handler in old_handlers.items():
            signal.signal(signum, handler)
