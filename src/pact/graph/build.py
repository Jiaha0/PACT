"""Align entity names and construct disclosure-linked edges."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, localcontext

from pact.extraction.annotation import load_issuer_metadata
from pact.graph.config import BUILD_ID, load_kg_config
from pact.serialization import strict_json_dumps

BEIJING = timezone(timedelta(hours=8))


ENTITY_TYPES = ('company', 'product_or_service', 'raw_material', 'industry', 'region')


LEGAL_NAME_TIER1 = frozenset(
    ('cover_binding', 'report_chinese_name_label', 'report_cover_or_header')
)


LEGAL_NAME_DIRTY_MARKERS = (
    '及其',
    '子公司',
    '附属公司',
    '控股股东',
    '关联方',
    '统称',
    '年度报告',
    '主要控股',
    '合并报表',
    '简称',
)


def clean_report_legal_name(name):
    """Apply only the S11 kg_v2 candidate rules; old metadata stays untouched."""
    if not isinstance(name, str):
        return False
    compact = ''.join(unicodedata.normalize('NFKC', name).split())
    if (
        not 4 <= len(compact) <= 40
        or compact.startswith(('年', '与'))
        or compact.endswith(('集团有限公司', '集团有限责任公司'))
        or any(marker in compact for marker in LEGAL_NAME_DIRTY_MARKERS)
        or re.search(r'(?:公司|本行|集团|联交所|国资委|香港|统称).*指', compact)
    ):
        return False
    depth = 0
    for char in compact:
        depth += (char == '(') - (char == ')')
        if depth < 0:
            return False
    return depth == 0


def select_report_legal_names(references):
    """Prefer clean Tier 1 per report; use clean Tier 2 only as a fallback."""
    tiers = {1: [], 2: []}
    for reference in references:
        name = reference.get('normalized_name') or reference.get('cover_name', {}).get(
            'normalized_name'
        )
        method = reference.get('method')
        if method is None and 'cover_name' in reference:
            method = 'cover_binding'
        tier = (
            1 if method in LEGAL_NAME_TIER1 else 2 if method == 'report_self_definition' else None
        )
        if tier is not None and clean_report_legal_name(name):
            tiers[tier].append((name, reference))
    if tiers[1]:
        return tiers[1]
    candidates = tiers[2]
    if len(candidates) > 1:
        shares = [
            (name, reference)
            for name, reference in candidates
            if ''.join(unicodedata.normalize('NFKC', name).split()).endswith(
                ('股份有限公司', '股份公司')
            )
        ]
        if shares:
            return shares
    return candidates


def normalize_entity(text):
    """Orthography only: no case folding, stemming, suffix removal or synonyms."""
    if not isinstance(text, str):
        raise ValueError('Entity text must be a string')
    value = ''.join(unicodedata.normalize('NFKC', text).split()).rstrip('.,;:!?、。…')
    return value or ''.join(unicodedata.normalize('NFKC', text).split()) or text


def instant(value):
    if not isinstance(value, str):
        raise ValueError('A timezone-aware timestamp is required')
    result = datetime.fromisoformat(value)
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError('A timezone-aware timestamp is required')
    return result.astimezone(BEIJING).isoformat()


def date_instant(value):
    value = str(value)
    if len(value) == 8 and value.isdigit():
        value = f'{value[:4]}-{value[4:6]}-{value[6:]}'
    return instant(value + 'T00:00:00+08:00')


def split_components(text, config):
    parts = [normalize_entity(part) for part in text.split('、')]
    if (
        2 <= len(parts) <= config['split_component_max_count']
        and all(part and len(part) <= config['split_component_max_chars'] for part in parts)
        and all(not re.search(r'[，,；;。\n]', part) for part in parts)
    ):
        return sorted(set(parts))
    return []


def decimal_text(value):
    if value is None:
        return None
    value = Decimal(str(value))
    if not value.is_finite():
        raise ValueError('Exposure must be a finite Decimal')
    return format(value, 'f')


def convert_exposure(metric, value, unit):
    """Return exact (share_01, amount_yuan); reasonable negative shares survive."""
    if metric is None:
        if value is not None or unit is not None:
            raise ValueError('Partially specified exposure')
        return None, None
    decimal = Decimal(str(value))
    if not decimal.is_finite():
        raise ValueError('Exposure must be finite')
    with localcontext() as context:
        context.prec = max(
            50, len(decimal.as_tuple().digits) + abs(decimal.as_tuple().exponent) + 12
        )
        if unit == '%' and metric != 'amount_cny':
            return decimal_text(decimal / Decimal(100)), None
        if metric == 'amount_cny' and unit in ('yuan', '10k_yuan', '100m_yuan'):
            factor = {
                'yuan': Decimal(1),
                '10k_yuan': Decimal(10000),
                '100m_yuan': Decimal(100000000),
            }[unit]
            return None, decimal_text(decimal * factor)
    raise ValueError('Unsupported exposure unit/metric')


def exposure_weight(share, amount, config=None):
    """Monotonic nonnegative enhancement; missing/negative exposure retains 1."""
    config = config or load_kg_config()[0]
    fraction = max(Decimal(0), Decimal(str(share))) if share is not None else Decimal(0)
    cash = max(Decimal(0), Decimal(str(amount))) if amount is not None else Decimal(0)
    return (
        1.0
        + float(fraction)
        + math.log1p(float(cash / Decimal(config['exposure_amount_scale_yuan'])))
    )


@dataclass(frozen=True)
class Alias:
    company_key: str
    text: str
    source: str
    effective_from: str
    effective_to: str | None
    reference: str = '{}'

    @property
    def normalized(self):
        return normalize_entity(self.text)

    @property
    def alias_id(self):
        payload = [
            BUILD_ID,
            'company:' + self.company_key,
            self.text,
            self.source,
            self.effective_from,
            self.effective_to,
        ]
        return 'alias:' + hashlib.sha256(strict_json_dumps(payload).encode('utf8')).hexdigest()


class AliasIndex:
    """Match only exact, currently effective names, without transitive guessing."""

    def __init__(self, aliases, config):
        self.by_name = defaultdict(list)
        self.config = config
        for alias in aliases:
            self.by_name[alias.normalized].append(alias)

    def resolve(self, surface, disclosed_at):
        name, at = normalize_entity(surface), instant(disclosed_at)
        if any(marker in name for marker in self.config['group_markers']):
            return None, 'group_entity', []
        if name.endswith(('集团有限公司', '集团有限责任公司')):
            return None, 'parent_company', []
        candidates = [
            alias
            for alias in self.by_name.get(name, [])
            if alias.effective_from <= at
            and (alias.effective_to is None or at < alias.effective_to)
        ]
        companies = sorted({alias.company_key for alias in candidates})
        if len(companies) > 1:
            return None, 'ambiguous', companies
        if companies:
            alias = min(
                candidates,
                key=lambda item: (
                    item.source != 'report_legal_name',
                    item.effective_from,
                    item.alias_id,
                ),
            )
            return alias, 'matched_' + alias.source, companies
        return None, 'unlisted', []


def load_aliases(db, config, progress=print):
    """Read accepted identity intervals and report-local verified legal names."""
    aliases = {}
    intervals = defaultdict(list)
    for row in db.execute('SELECT * FROM security_name_interval ORDER BY code,start_date'):
        intervals[row['code']].append(dict(row))
    for row in db.execute(
        'SELECT * FROM security_market_map WHERE version=? ORDER BY security_id',
        (config['identity_version'],),
    ):
        listed = date_instant(row['listing'])
        delisted = None if row['delisting'] == 99999999 else date_instant(row['delisting'])
        changed = date_instant(row['change_date']) if row['change_date'] is not None else None
        for code, lower, upper in [
            (row['security_id'], max(listed, changed) if changed else listed, delisted),
            (row['old_code'], listed, changed),
        ]:
            if code is None:
                continue
            for item in intervals.get(code, []):
                start = max(date_instant(item['start_date']), lower)
                end = date_instant(item['end_date'])
                if upper is not None:
                    end = min(end, upper)
                if start >= end:
                    continue
                alias = Alias(
                    row['company_key'],
                    item['name'],
                    'security_name_interval',
                    start,
                    end,
                    strict_json_dumps(
                        {
                            'code': code,
                            'start_date': item['start_date'],
                            'end_date': item['end_date'],
                            'asset_id': item['asset_id'],
                            'identity_version': config['identity_version'],
                        }
                    ),
                )
                aliases[alias.alias_id] = alias
    reports = [
        dict(row)
        for row in db.execute(
            'SELECT * FROM document_pit_version ORDER BY company_key,effective_from,announcement_id'
        )
    ]
    times = defaultdict(set)
    for row in reports:
        times[row['company_key']].add(instant(row['effective_from']))
    ends = {}
    for company, values in times.items():
        ordered = sorted(values)
        for index, start in enumerate(ordered):
            ends[company, start] = ordered[index + 1] if index + 1 < len(ordered) else None
    for count, report in enumerate(reports, 1):
        issuer = load_issuer_metadata(db, report['announcement_id'])
        if issuer['company_key'] != report['company_key'] or instant(
            issuer['disclosed_at']
        ) != instant(report['effective_from']):
            raise ValueError('Report legal name PIT identity differs')
        start = instant(report['effective_from'])
        for name, reference in select_report_legal_names(issuer['name_references']):
            alias = Alias(
                report['company_key'],
                name,
                'report_legal_name',
                start,
                ends[report['company_key'], start],
                strict_json_dumps(
                    {'announcement_id': report['announcement_id'], 'evidence': reference}
                ),
            )
            aliases.setdefault(alias.alias_id, alias)
        if progress is not None and count % 500 == 0:
            progress(
                strict_json_dumps(
                    {'phase': 'kg_aliases', 'reports': count, 'total_reports': len(reports)}
                )
            )
    return sorted(aliases.values(), key=lambda alias: alias.alias_id)


def _insert(db, table, values):
    db.execute(
        'INSERT INTO '
        + table
        + '('
        + ','.join(values)
        + ') VALUES('
        + ','.join('?' for _ in values)
        + ')',
        tuple(values.values()),
    )


def _linearize(fact):
    """Use source surface forms, never a later canonical company name."""
    labels = [
        ('主体', fact['subject_text']),
        ('关系', fact['relation_type']),
        ('客体', fact['object_text']),
        ('状态', fact['fact_status']),
        ('报告年度', str(fact['report_year'])),
        ('披露时间', fact['disclosed_at']),
        ('事实起始', fact.get('fact_valid_from')),
        ('事实结束', fact.get('fact_valid_to')),
        ('敞口指标', fact.get('exposure_metric')),
        ('敞口值', decimal_text(fact.get('exposure_value'))),
        ('敞口单位', fact.get('exposure_unit')),
        ('敞口原句', fact.get('exposure_quote')),
        ('限定产品', fact.get('qualifier_product')),
        ('限定地区', fact.get('qualifier_region')),
        ('原句证据', fact['evidence_quote']),
    ]
    return '\n'.join(label + '：' + value for label, value in labels if value is not None)


def graph_summary(db, config):
    valid = db.execute(
        "SELECT count(*) FROM extracted_fact WHERE extraction_run_id=? AND validation_status='valid'",
        (config['extraction_run_id'],),
    ).fetchone()[0]
    counts = {
        table: db.execute('SELECT count(*) FROM ' + table).fetchone()[0]
        for table in ('kg_node', 'kg_node_alias', 'kg_edge', 'kg_fact_text', 'kg_alignment_audit')
    }
    if counts['kg_edge'] != valid or counts['kg_fact_text'] != valid:
        raise ValueError('KG valid fact / edge / fact-text denominator differs')
    by_type = {
        row[0]: row[1]
        for row in db.execute('SELECT entity_type,count(*) FROM kg_node GROUP BY entity_type')
    }
    decisions = {
        row[0]: row[1]
        for row in db.execute('SELECT decision,count(*) FROM kg_alignment_audit GROUP BY decision')
    }
    return {
        'build_id': BUILD_ID,
        'source_valid_facts': valid,
        **counts,
        'nodes_by_type': by_type,
        'alignment_decisions': decisions,
        'listed_nodes': db.execute('SELECT count(*) FROM kg_node WHERE is_listed=1').fetchone()[0],
        'split_component_aliases': db.execute(
            "SELECT count(*) FROM kg_node_alias WHERE alias_source='split_component'"
        ).fetchone()[0],
        'external_calls': 0,
        'new_cost_cny': '0.00',
    }


def build_kg(db, run_id, counts, config, config_sha, progress=print):
    """One append-only transaction; retry after interruption safely resumes empty.

    The command caller owns migrations, run registration, history validation,
    and offline_network_guard. Completed reruns validate counts and write zero
    rows. An interrupted transaction leaves no partly committed graph.
    """
    if config['version'] != 'kg_v2' or config['build_id'] != BUILD_ID:
        raise ValueError('Only the kg_v2 build may write canonical KG tables')
    expected = config['expected_valid_facts']
    source_count = db.execute(
        "SELECT count(*) FROM extracted_fact WHERE extraction_run_id=? AND validation_status='valid'",
        (config['extraction_run_id'],),
    ).fetchone()[0]
    if source_count != expected:
        raise ValueError('Frozen S10 valid fact denominator differs')
    prior = db.execute('SELECT * FROM kg_build WHERE build_id=?', (BUILD_ID,)).fetchone()
    if prior is not None:
        if (
            prior['config_sha256'] != config_sha
            or prior['extraction_run_id'] != config['extraction_run_id']
            or prior['status'] != 'completed'
        ):
            raise ValueError('Existing KG build identity/status differs')
        summary = json.loads(prior['statistics_json'])
        current = graph_summary(db, config)
        if any(summary[key] != value for key, value in current.items()):
            raise ValueError('Completed KG counts differ from frozen build')
        counts.update(
            summary, input_facts=source_count, output_edges=source_count, inserted_edges=0
        )
        return summary
    aliases = load_aliases(db, config, progress)
    index = AliasIndex(aliases, config)
    node_ids, alias_ids = set(), set()
    diagnostics = Counter()
    earliest = {}
    for alias in aliases:
        earliest[alias.company_key] = min(
            earliest.get(alias.company_key, alias.effective_from), alias.effective_from
        )
    for row in db.execute(
        'SELECT company_key,min(effective_from) FROM document_pit_version GROUP BY company_key'
    ):
        earliest[row[0]] = min(earliest.get(row[0], row[1]), row[1])

    def node(entity_type, text, disclosed_at, *, company_key=None):
        norm = company_key if company_key is not None else normalize_entity(text)
        identity = (
            'company:' + company_key
            if company_key is not None
            else ('company:named:' if entity_type == 'company' else entity_type + ':') + norm
        )
        if identity not in node_ids:
            _insert(
                db,
                'kg_node',
                dict(
                    node_id=identity,
                    build_id=BUILD_ID,
                    entity_type=entity_type,
                    canonical_name=company_key if company_key is not None else norm,
                    normalized_key=norm,
                    is_listed=int(company_key is not None),
                    company_key=company_key,
                    earliest_disclosed_at=earliest[company_key]
                    if company_key is not None
                    else disclosed_at,
                ),
            )
            node_ids.add(identity)
            if company_key is None:
                if len(norm) <= 1:
                    diagnostics['single_character_nodes_preserved'] += 1
                if len(norm) > 80:
                    diagnostics['long_surface_nodes_preserved'] += 1
        return identity

    def surface_alias(identity, text, at, source='fact_surface'):
        normalized = normalize_entity(text)
        key = (identity, text, source)
        if key in alias_ids:
            return
        alias_ids.add(key)
        payload = [BUILD_ID, identity, text, source, at, None]
        aid = 'alias:' + hashlib.sha256(strict_json_dumps(payload).encode('utf8')).hexdigest()
        _insert(
            db,
            'kg_node_alias',
            dict(
                alias_id=aid,
                build_id=BUILD_ID,
                node_id=identity,
                alias_text=text,
                normalized_alias=normalized,
                alias_source=source,
                effective_from=at,
                effective_to=None,
                source_reference_json='{}',
            ),
        )

    def ordinary(entity_type, text, at):
        identity = node(entity_type, text, at)
        surface_alias(identity, text, at)
        if entity_type != 'company':
            for part in split_components(text, config):
                surface_alias(identity, part, at, 'split_component')
        return identity

    def company(surface, fact, role):
        alias, decision, candidates = index.resolve(surface, fact['disclosed_at'])
        identity = (
            'company:' + alias.company_key
            if alias is not None
            else ordinary('company', surface, fact['disclosed_at'])
        )
        audit = dict(
            audit_id=fact['_fact_id'] + ':' + role,
            build_id=BUILD_ID,
            edge_id='edge:' + fact['_fact_id'],
            fact_id=fact['_fact_id'],
            mention_role=role,
            surface_text=surface,
            normalized_surface=normalize_entity(surface),
            disclosed_at=fact['disclosed_at'],
            decision=decision,
            node_id=identity,
            candidate_company_keys_json=strict_json_dumps(candidates),
            matched_alias_id=alias.alias_id if alias else None,
            details_json=strict_json_dumps(
                {'rule': 'exact_current_alias_only', 'candidate_count': len(candidates)}
            ),
        )
        return identity, audit

    if db.in_transaction:
        raise ValueError('KG build requires a clean transaction boundary')
    db.execute('BEGIN IMMEDIATE')
    try:
        _insert(
            db,
            'kg_build',
            dict(
                build_id=BUILD_ID,
                version=config['version'],
                config_sha256=config_sha,
                extraction_run_id=config['extraction_run_id'],
                created_run_id=run_id,
                status='building',
                statistics_json='{}',
            ),
        )
        for company_key, at in sorted(earliest.items()):
            node('company', company_key, at, company_key=company_key)
        for alias in aliases:
            _insert(
                db,
                'kg_node_alias',
                dict(
                    alias_id=alias.alias_id,
                    build_id=BUILD_ID,
                    node_id='company:' + alias.company_key,
                    alias_text=alias.text,
                    normalized_alias=alias.normalized,
                    alias_source=alias.source,
                    effective_from=alias.effective_from,
                    effective_to=alias.effective_to,
                    source_reference_json=alias.reference,
                ),
            )
        cursor = db.execute(
            """SELECT f.fact_id FROM extracted_fact f JOIN text_unit u USING(unit_id)
            JOIN document_pit_version v USING(announcement_id)
            WHERE f.extraction_run_id=? AND f.validation_status='valid' ORDER BY v.effective_from,f.fact_id""",
            (config['extraction_run_id'],),
        )
        for position, source in enumerate(cursor, 1):
            original = db.execute(
                '''SELECT f.fact_json,u.text,u.char_start FROM extracted_fact f
                JOIN text_unit u USING(unit_id) WHERE f.fact_id=?''',
                (source[0],),
            ).fetchone()
            fact = json.loads(original[0], parse_float=Decimal)
            start = fact['doc_char_start'] - original[2]
            end = fact['doc_char_end'] - original[2]
            if (
                not 0 <= start < end <= len(original[1])
                or original[1][start:end] != fact['evidence_quote']
            ):
                raise ValueError(
                    'KG source evidence differs at Python codepoint offsets: ' + source[0]
                )
            fact['_fact_id'] = source[0]
            audit_rows = []
            if fact['subject_role'] == 'issuer':
                subject = 'company:' + fact['issuer_company_key']
            else:
                subject, audit = company(fact['subject_text'], fact, 'subject')
                audit_rows.append(audit)
            if fact['object_type'] == 'company':
                target, audit = company(fact['object_text'], fact, 'object')
                audit_rows.append(audit)
            else:
                target = ordinary(fact['object_type'], fact['object_text'], fact['disclosed_at'])
            qualifiers = {
                name: ordinary(kind, fact[name], fact['disclosed_at']) if fact.get(name) else None
                for name, kind in [
                    ('qualifier_product', 'product_or_service'),
                    ('qualifier_region', 'region'),
                ]
            }
            share, amount = convert_exposure(
                fact.get('exposure_metric'), fact.get('exposure_value'), fact.get('exposure_unit')
            )
            edge = {
                key: fact.get(key)
                for key in (
                    'unit_id',
                    'announcement_id',
                    'issuer_company_key',
                    'subject_role',
                    'relation_type',
                    'disclosed_at',
                    'report_year',
                    'fact_status',
                    'fact_valid_from',
                    'fact_valid_to',
                    'exposure_metric',
                    'exposure_unit',
                    'exposure_quote',
                    'evidence_quote',
                    'doc_char_start',
                    'doc_char_end',
                )
            }
            edge.update(
                edge_id='edge:' + source[0],
                build_id=BUILD_ID,
                fact_id=source[0],
                subject_node_id=subject,
                object_node_id=target,
                exposure_value=decimal_text(fact.get('exposure_value')),
                exposure_share_01=share,
                exposure_amount_yuan=amount,
                qualifier_product_node_id=qualifiers['qualifier_product'],
                qualifier_region_node_id=qualifiers['qualifier_region'],
            )
            _insert(db, 'kg_edge', edge)
            text = _linearize(fact)
            _insert(
                db,
                'kg_fact_text',
                dict(
                    edge_id=edge['edge_id'],
                    fact_id=source[0],
                    announcement_id=fact['announcement_id'],
                    disclosed_at=fact['disclosed_at'],
                    text=text,
                    text_sha256=hashlib.sha256(text.encode('utf8')).hexdigest(),
                ),
            )
            for audit in audit_rows:
                _insert(db, 'kg_alignment_audit', audit)
            if progress is not None and position % 10000 == 0:
                progress(
                    strict_json_dumps(
                        {'phase': 'kg_edges', 'edges': position, 'total_valid_facts': source_count}
                    )
                )
        summary = graph_summary(db, config)
        summary['surface_diagnostics'] = dict(sorted(diagnostics.items()))
        # Report the local sample at build time. The public config has no annotation ledger.
        completed, total = db.execute("""
            SELECT count(a.annotation_id), count(*) FROM gold_sample_unit s
            LEFT JOIN gold_completed_annotation a USING(sample_id,unit_id)
            WHERE s.sample_id='extract_v4'""").fetchone()
        summary['human_gold'] = {
            'completed': completed,
            'denominator': total,
            'precision_recall_measured': False,
        }
        db.execute(
            "UPDATE kg_build SET status='completed',statistics_json=? WHERE build_id=?",
            (strict_json_dumps(summary), BUILD_ID),
        )
        db.commit()
    except BaseException:
        db.rollback()
        raise
    counts.update(
        summary, input_facts=source_count, output_edges=source_count, inserted_edges=source_count
    )
    return summary
