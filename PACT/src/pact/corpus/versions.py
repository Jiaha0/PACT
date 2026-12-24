"""Select document versions using disclosure time and the question cutoff."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime

from pact.corpus.normalization import BEIJING, earliest_available_at, ms_to_beijing_date
from pact.serialization import canonical_json


def _time_result(source, references, observations, forced_conflict=False, identity_conflict=False):
    """Validate primary observations, without promoting missing precision."""
    dates, milliseconds, issues = set(), set(), []
    for item in observations:
        day, ms = item["disclosure_date"], item["disclosure_ms"]
        try:
            earliest_available_at(day)
            if ms is not None:
                if ms_to_beijing_date(ms) != day:
                    raise ValueError("official milliseconds do not match the explicit date")
                milliseconds.add(ms)
            dates.add(day)
        except (ValueError, OverflowError) as exc:
            issues.append({"code": "invalid_or_missing_primary_date", "message": str(exc)})
    timestamp_conflict = (
        len(dates) > 1 or len(milliseconds) > 1 or (forced_conflict and not identity_conflict)
    )
    conflicting = forced_conflict or timestamp_conflict or identity_conflict
    if identity_conflict:
        issues.append(
            {
                "code": "official_identity_conflict",
                "message": "The target announcement does not have one matching code/org identity",
            }
        )
    if timestamp_conflict:
        issues.append(
            {
                "code": "official_timestamp_conflict",
                "message": "Primary-source dates or known milliseconds conflict",
                "same_calendar_date": len(dates) == 1,
            }
        )
    if not observations:
        issues.append(
            {
                "code": "missing_primary_time_evidence",
                "message": "No primary-source time row is available",
            }
        )
    eligible = bool(observations) and len(dates) == 1 and not conflicting and not issues
    return {
        "eligible": eligible,
        "earliest_available_at": earliest_available_at(next(iter(dates))) if eligible else None,
        "source": source,
        "references": references,
        "conflicting": conflicting,
        "observed_dates": sorted(dates),
        "observed_milliseconds": sorted(milliseconds),
        "reasons": issues,
    }


def resolve_time_evidence(db, target):
    """Choose authoritative official time, then supplement, then S01 primary.

    A current official query can resolve an older index-date mismatch. Within
    the chosen primary source, multiple dates or distinct known milliseconds
    quarantine the document. Secondary discovery dates never cast a vote.
    All returned availability times are next-day Beijing midnight, including
    when the primary evidence has only a date and no millisecond timestamp.
    """
    aid = target["announcement_id"]
    check = db.execute(
        "SELECT * FROM official_time_check WHERE announcement_id=?", (aid,)
    ).fetchone()
    official = [
        dict(row)
        for row in db.execute(
            """SELECT l.* FROM official_annual_listing l
        JOIN official_company_record c USING(response_asset_id,line_number)
        WHERE l.announcement_id=? ORDER BY l.response_asset_id,l.line_number""",
            (aid,),
        )
    ]
    if official or (check is not None and check["official_present"]):
        references = [
            {
                "table": "official_annual_listing",
                **{
                    key: row[key]
                    for key in (
                        "response_asset_id",
                        "line_number",
                        "announcement_id",
                        "disclosure_date",
                        "disclosure_ms",
                    )
                },
            }
            for row in official
        ]
        if check is not None:
            references.append(
                {
                    "table": "official_time_check",
                    "announcement_id": aid,
                    "date_status": check["date_status"],
                    "index_disclosure_date": check["index_disclosure_date"],
                }
            )
        return _time_result(
            "s03_official",
            references,
            official,
            forced_conflict=check is not None and check["date_status"] == "conflicting_time",
        )

    supplement = db.execute(
        "SELECT * FROM official_time_supplement WHERE announcement_id=?", (aid,)
    ).fetchone()
    if supplement is not None:
        reference = {
            "table": "official_time_supplement",
            **{
                key: supplement[key]
                for key in (
                    "announcement_id",
                    "attempt_id",
                    "response_asset_id",
                    "status",
                    "disclosure_date",
                    "disclosure_ms",
                )
            },
            "evidence": json.loads(supplement["evidence_json"]),
        }
        observations = (
            [dict(supplement)]
            if supplement["status"] == "matched"
            else reference["evidence"].get("matches", [])
            if supplement["status"] == "conflicting"
            else []
        )
        return _time_result(
            "s04_official_supplement",
            [reference],
            observations,
            forced_conflict=supplement["status"] == "conflicting",
            identity_conflict=any(
                issue.get("code") == "official_identity_conflict"
                for issue in reference["evidence"].get("issues", [])
            ),
        )

    primary = [
        dict(row)
        for row in db.execute(
            """SELECT * FROM filing_index_row
        WHERE announcement_id=? AND source='cninfo_index' ORDER BY filename,line_number""",
            (aid,),
        )
    ]
    references = [
        {
            "table": "filing_index_row",
            **{
                key: row[key]
                for key in (
                    "source",
                    "filename",
                    "line_number",
                    "announcement_id",
                    "disclosure_date",
                    "disclosure_ms",
                )
            },
        }
        for row in primary
    ]
    return _time_result("s01_cninfo_index" if primary else "none", references, primary)


def _instant(value):
    if not isinstance(value, (str, datetime)):
        raise ValueError('A timezone-aware timestamp is required')
    stamp = datetime.fromisoformat(value) if isinstance(value, str) else value
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError('A timezone-aware timestamp is required')
    return stamp.astimezone(BEIJING)


def build_pit_versions(admitted_records, verified_byte_groups):
    """Build half-open versions and explicit, possibly chained, aliases.

    Input records have already passed admission. Byte groups must be verified
    by actual byte comparison, not inferred from equal hashes. Grouping never
    crosses company/year. Alias targets may themselves be same-day aliases;
    retaining that chain avoids claiming different bytes are identical.
    """
    records = {}
    for source in admitted_records:
        row = dict(source)
        aid = row['announcement_id']
        if not isinstance(aid, str) or not aid or aid in records:
            raise ValueError('Announcement IDs must be unique nonempty strings')
        if row.get('admitted', True) not in (True, 1) or row.get('time_eligible', True) not in (
            True,
            1,
        ):
            raise ValueError('Only admitted, time-eligible documents may form versions')
        if row['category'] not in ('full', 'revised_full'):
            raise ValueError('Version category must be full or revised_full')
        if not isinstance(row['report_year'], int) or isinstance(row['report_year'], bool):
            raise ValueError('Report year must be an integer')
        if not isinstance(row['company_key'], str) or not row['company_key']:
            raise ValueError('Company key is required')
        if not isinstance(row['code'], str) or len(row['code']) != 6 or not row['code'].isdigit():
            raise ValueError('Security code must be a six-character string')
        if row['in_scope'] not in (True, False, 0, 1) or row['official_present'] not in (
            True,
            False,
            0,
            1,
        ):
            raise ValueError('Scope and official-presence indicators must be boolean')
        row['effective_from'] = _instant(row['earliest_available_at']).isoformat()
        records[aid] = row

    groups = []
    seen = set()
    for group in verified_byte_groups:
        if group.get('bytes_verified') is not True:
            raise ValueError('Identical bytes require actual byte verification')
        ids = group.get('announcement_ids', [])
        if len(set(ids)) != len(ids) or len(ids) < 2 or seen.intersection(ids):
            raise ValueError('Byte groups must have unique, nonoverlapping members')
        seen.update(ids)
        by_company = defaultdict(list)
        for aid in ids:
            if aid not in records:
                continue
            row = records[aid]
            if row['sha256'] != group['sha256'] or row['byte_count'] != group['byte_count']:
                raise ValueError('Verified byte group disagrees with its input record')
            by_company[row['company_key'], row['report_year']].append(aid)
        groups.extend(sorted(ids) for ids in by_company.values())
    grouped = {aid for ids in groups for aid in ids}
    groups.extend([aid] for aid in sorted(set(records) - grouped))

    aliases = []
    representatives = []
    for ids in sorted(groups):
        candidates = [records[aid] for aid in ids]
        representative = min(
            candidates, key=lambda r: (-int(r['official_present']), r['announcement_id'])
        )
        rep = dict(representative)
        earliest = min(_instant(r['effective_from']) for r in candidates).isoformat()
        rep['effective_from'] = earliest
        rep['byte_members'] = sorted(ids)
        representatives.append(rep)
        for row in candidates:
            if row['announcement_id'] == rep['announcement_id']:
                continue
            aliases.append(
                {
                    'announcement_id': row['announcement_id'],
                    'representative_announcement_id': rep['announcement_id'],
                    'reason': 'same_bytes',
                    'evidence_json': canonical_json(
                        {
                            'rule_version': 'annual_versions_v1',
                            'announcement_ids': sorted(ids),
                            'sha256': row['sha256'],
                            'byte_count': row['byte_count'],
                            'comparison': 'byte_for_byte',
                            'effective_from': earliest,
                            'representative_rule': 'official_present_desc_then_announcement_id_asc',
                        }
                    ),
                }
            )

    by_instant = defaultdict(list)
    for row in representatives:
        by_instant[row['company_key'], row['report_year'], row['effective_from']].append(row)
    winners = defaultdict(list)
    for (company, year, instant), candidates in sorted(by_instant.items()):
        selected = max(
            candidates,
            key=lambda r: (
                int(r['official_present']),
                r['category'] == 'revised_full',
                r['announcement_id'],
            ),
        )
        winner = dict(selected)
        winner['same_time_candidates'] = sorted(r['announcement_id'] for r in candidates)
        winners[company, year].append(winner)
        for row in candidates:
            if row['announcement_id'] != winner['announcement_id']:
                aliases.append(
                    {
                        'announcement_id': row['announcement_id'],
                        'representative_announcement_id': winner['announcement_id'],
                        'reason': 'same_effective_from',
                        'evidence_json': canonical_json(
                            {
                                'rule_version': 'annual_versions_v1',
                                'effective_from': instant,
                                'candidates': winner['same_time_candidates'],
                                'selection_rule': 'official_present_desc_revised_full_desc_announcement_id_desc',
                            }
                        ),
                    }
                )

    versions = []
    for (company, year), candidates in sorted(winners.items()):
        ordered = sorted(candidates, key=lambda r: _instant(r['effective_from']))
        for index, row in enumerate(ordered):
            versions.append(
                {
                    'announcement_id': row['announcement_id'],
                    'company_key': company,
                    'code': row['code'],
                    'report_year': year,
                    'in_scope': int(row['in_scope']),
                    'effective_from': row['effective_from'],
                    'effective_to': ordered[index + 1]['effective_from']
                    if index + 1 < len(ordered)
                    else None,
                    'is_initial_primary': int(index == 0),
                    'is_latest_primary': int(index == len(ordered) - 1),
                    'evidence_json': canonical_json(
                        {
                            'rule_version': 'annual_versions_v1',
                            'byte_members': row['byte_members'],
                            'same_time_candidates': row['same_time_candidates'],
                            'representative_original_available_at': row['earliest_available_at'],
                            'official_present': bool(row['official_present']),
                            'category': row['category'],
                        }
                    ),
                }
            )
    return {'versions': versions, 'aliases': sorted(aliases, key=lambda r: r['announcement_id'])}


def select_documents_as_of(db, text_cutoff):
    """Return one active version of the latest available year per in-scope firm.

    A mandatory aware cutoff is compared as instants, not as timezone-dependent
    strings. This also preserves exact microsecond boundaries without SQLite's
    floating-point date conversion. The connection is used only for SELECT.
    """
    cutoff = _instant(text_cutoff)
    cursor = db.execute(
        'SELECT * FROM document_pit_version WHERE in_scope=1 ORDER BY company_key,report_year,announcement_id'
    )
    fields = [column[0] for column in cursor.description]
    active = {}
    active_years = set()
    for values in cursor:
        row = dict(zip(fields, values))
        start = _instant(row['effective_from'])
        end = _instant(row['effective_to']) if row['effective_to'] else None
        if end is not None and end <= start:
            raise ValueError('Invalid point-in-time version interval')
        if start <= cutoff and (end is None or cutoff < end):
            key = (row['company_key'], row['report_year'])
            if key in active_years:
                raise ValueError('Overlapping active versions for a company/year')
            active_years.add(key)
            prior = active.get(row['company_key'])
            if prior is None or row['report_year'] > prior['report_year']:
                active[row['company_key']] = row
    return [active[key] for key in sorted(active)]
