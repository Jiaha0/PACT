"""Normalize entity mentions and check offsets against the source quotation."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from copy import deepcopy
from datetime import date, datetime

from pact.extraction.schema import (
    FACT_FIELDS_V4,
    FACT_STATUSES,
    MAX_OFFSET_CORRECTION_CHARS,
    RELATION_OBJECT_TYPES_V4,
    SUBJECT_ROLES,
)


def normalize_entity(text):
    """Text normalization only; never infer aliases or remove legal-name suffixes."""
    if not isinstance(text, str):
        raise TypeError('Entity text must be a string')
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text)).casefold()


_SELF_NAMES = frozenset(
    (
        '本公司',
        '本集团',
        '本行',
        '本企业',
        '本院',
        '本所',
        '我公司',
        '我集团',
        '我行',
        '公司',
        '集团',
        '我们',
    )
)


_ANONYMOUS = re.compile(
    r'^(?:第?[一二三四五六七八九十百0-9]+大?(?:客户|供应商)|'
    r'(?:客户|供应商|企业|公司)[A-Za-z甲乙丙丁一二三四五0-9]+|'
    r'某.*|.*(?:知名|主要|重要|大型|头部|领先)(?:企业|厂商|车企|客户|供应商)|'
    r'(?:上游|下游|国内|国外|同业|同行|其他|其它).*(?:企业|公司|厂商|客户|供应商))$'
)


_GENERIC_NAMES = _SELF_NAMES | frozenset(
    (
        '客户',
        '供应商',
        '企业',
        '厂商',
        '车企',
        '同行',
        '竞争对手',
        '相关企业',
        '股份有限公司',
        '有限公司',
        '控股股东',
        '子公司',
        '关联公司',
    )
)


_UNCERTAIN = re.compile(
    r'拟(?:建|生产|提供|采购|向|为|在|进入|开展)|计划|规划|在建|筹建|建设中|尚未投产'
)


_HISTORICAL = re.compile(
    r'已(?:经)?(?:终止|停止|停产|剥离|退出|转让)|不再(?:生产|经营|供应|提供|采购)'
)


def _specific_company(text):
    name = normalize_entity(text)
    return (
        len(name) >= 2
        and name not in _GENERIC_NAMES
        and not _ANONYMOUS.fullmatch(name)
        and not name.isnumeric()
    )


def _date_in_quote(value, quote, field):
    day = date.fromisoformat(value)
    alternatives = (
        value,
        f'{day.year}年{day.month}月{day.day}日',
        f'{day.year}年{day.month:02}月{day.day:02}日',
        f'{day.year}/{day.month}/{day.day}',
        f'{day.year}/{day.month:02}/{day.day:02}',
        f'{day.year}.{day.month}.{day.day}',
        f'{day.year}.{day.month:02}.{day.day:02}',
    )
    for candidate in alternatives:
        for found in re.finditer(r'(?<!\d)' + re.escape(candidate) + r'(?!\d)', quote):
            before = quote[max(0, found.start() - 16) : found.start()]
            after = re.split(r'[。；;\n]', quote[found.end() : found.end() + 24])[0]
            if field == 'fact_valid_from':
                if re.search(r'(?:自|从|始于|起于|生效日为|开始日期为)\s*$', before) or re.search(
                    r'^(?:日)?(?:起|开始|正式投产|投产|生效)', after
                ):
                    return True
            else:
                if re.search(
                    r'(?:有效期至|终止于|结束于|终止日期为|到期日为)\s*$', before
                ) or re.search(r'^(?:日)?(?:止|到期|终止|停止|停产|剥离|退出|转让)', after):
                    return True
                if re.search(r'(?<!截)(?:至|到)\s*$', before) and re.search(
                    r'(?:自|从)\d{4}', quote[: found.start()]
                ):
                    return True
    return False


def _trade_support(quote, subject, object_, relation):
    """Recognize explicit, directed lexical evidence; never infer from co-occurrence.

    Deliberately conservative. Unrecognized wording remains a rejected candidate,
    not a semantic claim that a real-world trading relationship does not exist.
    """
    s, o = re.escape(subject), re.escape(object_)
    lead = r'(?:\s|主要|长期|直接|持续|已经|已|拟|计划|将|正在|仍|定期|累计|曾|此前|继续|开始)*'
    gap = r'[^，。；;\n]{0,32}?'
    selling = r'(?:供货|供应|销售|提供(?:产品|服务|设备|原料|零部件))'
    buying = r'(?:采购|购买|购入)'
    patterns = {
        'supplies_to': (
            s + lead + r'(?:向|为|对)' + o + lead + selling,
            s
            + r'(?:的)?(?:主要)?(?:客户|销售对象)(?:包括|包含|有|为|是|主要为|主要有|：|:)'
            + gap
            + o,
            s + lead + r'是' + o + r'的' + r'(?:主要|核心|重要)?供应商',
            o + lead + r'是' + s + r'的' + r'(?:主要|核心|重要)?客户',
            o + lead + r'(?:向|从)' + s + lead + buying,
        ),
        'purchases_from': (
            s + lead + r'(?:向|从)' + o + lead + buying,
            s + r'(?:的)?(?:主要)?供应商(?:包括|包含|有|为|是|主要为|主要有|：|:)' + gap + o,
            s + lead + r'是' + o + r'的' + r'(?:主要|核心|重要)?客户',
            o + lead + r'是' + s + r'的' + r'(?:主要|核心|重要)?供应商',
            o + lead + r'(?:向|为|对)' + s + lead + selling,
        ),
    }
    return any(re.search(pattern, quote) for pattern in patterns[relation])


def _source_context(unit, full_text, issuer):
    unit = dict(unit)
    issuer = dict(issuer)
    text = unit['text']
    start, end = unit['char_start'], unit['char_end']
    if not isinstance(text, str) or not isinstance(full_text, str):
        raise ValueError('Source texts must be unmodified Unicode strings')
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(full_text):
        raise ValueError('Invalid source unit offsets')
    if end - start != len(text) or full_text[start:end] != text:
        raise ValueError('Source unit differs from the document slice')
    digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
    if unit.get('text_sha256') != digest:
        raise ValueError('Source unit SHA256 differs')
    if not isinstance(issuer.get('company_key'), str) or not issuer['company_key']:
        raise ValueError('Issuer identity must come from the source PIT version')
    if not isinstance(issuer.get('disclosed_at'), str) or not issuer['disclosed_at']:
        raise ValueError('Unknown disclosure availability cannot be bound')
    try:
        disclosed = datetime.fromisoformat(issuer['disclosed_at'])
        if disclosed.tzinfo is None or disclosed.utcoffset() is None:
            raise ValueError('Missing timezone')
    except ValueError as error:
        raise ValueError(
            'Disclosure availability requires a valid timezone-aware PIT timestamp'
        ) from error
    if type(issuer.get('report_year')) is not int:
        raise ValueError('Report year must come from the source PIT version')
    if not unit.get('unit_id') or not unit.get('announcement_id'):
        raise ValueError('Source occurrence identifiers are required')
    return unit, issuer, digest


def bind_evidence(fact, unit, full_text, issuer):
    """Bind one candidate to one immutable source occurrence without doing I/O.

    Source corruption raises ValueError. Invalid candidates are retained with a
    rejected status, never silently dropped. Grounding is Python Unicode slicing
    (including U+0000), not SQLite length(), byte offsets or normalized strings.
    """
    fields = FACT_FIELDS_V4
    relation_types = RELATION_OBJECT_TYPES_V4
    unit, issuer, unit_digest = _source_context(unit, full_text, issuer)
    result = {key: deepcopy(fact.get(key)) if isinstance(fact, dict) else None for key in fields}
    result.update(
        original_fact=deepcopy(fact),
        validation_status='valid',
        reasons=[],
        offset_corrected=False,
        offset_correction=None,
        doc_char_start=None,
        doc_char_end=None,
        normalized_subject=None,
        normalized_object=None,
        subject_key=None,
        evidence_sha256=None,
        unit_text_sha256=unit_digest,
        unit_id=unit['unit_id'],
        announcement_id=unit['announcement_id'],
        issuer_company_key=issuer['company_key'],
        disclosed_at=issuer['disclosed_at'],
        report_year=issuer['report_year'],
    )
    schema_reasons, grounding_reasons = [], []
    if not isinstance(fact, dict):
        schema_reasons.append('fact_not_object')
    else:
        if set(fact) - set(fields):
            schema_reasons.append('unexpected_fields')
        if (set(fields) - {'unit_char_start', 'unit_char_end'}) - set(fact):
            schema_reasons.append('missing_required_fields')
        for field in ('subject_text', 'object_text', 'evidence_quote'):
            if not isinstance(result[field], str) or not result[field].strip():
                schema_reasons.append(f'{field}_not_nonempty_text')
        if result['subject_type'] != 'company':
            schema_reasons.append('type_mismatch')
        relation = result['relation_type']
        if not isinstance(relation, str) or relation not in relation_types:
            schema_reasons.append('unknown_relation_type')
        elif result['object_type'] != relation_types[relation]:
            schema_reasons.append('type_mismatch')
        if result['subject_role'] not in SUBJECT_ROLES:
            schema_reasons.append('unknown_subject_role')
        if result['fact_status'] not in FACT_STATUSES:
            schema_reasons.append('unknown_fact_status')
        for field in ('unit_char_start', 'unit_char_end'):
            if result[field] is not None and type(result[field]) is not int:
                schema_reasons.append('offset_not_integer')
        for field in ('fact_valid_from', 'fact_valid_to'):
            value = result[field]
            if value is None:
                continue
            try:
                if not isinstance(value, str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
                    raise ValueError('Not an ISO date')
                date.fromisoformat(value)
            except (ValueError, TypeError):
                schema_reasons.append('invalid_fact_date')
        if (
            'invalid_fact_date' not in schema_reasons
            and result['fact_valid_from']
            and result['fact_valid_to']
        ):
            if result['fact_valid_from'] > result['fact_valid_to']:
                schema_reasons.append('reversed_fact_interval')

    quote, text = result['evidence_quote'], unit['text']
    if isinstance(quote, str) and quote:
        start, end = result['unit_char_start'], result['unit_char_end']
        if not (
            type(start) is int
            and type(end) is int
            and 0 <= start < end <= len(text)
            and text[start:end] == quote
        ):
            found = text.find(quote)
            if found < 0:
                grounding_reasons.append('quote_not_found')
            elif text.find(quote, found + 1) >= 0:
                grounding_reasons.append('quote_ambiguous')
            elif 'offset_not_integer' not in schema_reasons:
                limits = ((start, found), (end, found + len(quote)))
                if any(
                    original is not None and abs(original - corrected) > MAX_OFFSET_CORRECTION_CHARS
                    for original, corrected in limits
                ):
                    grounding_reasons.append('offset_correction_exceeds_limit')
                else:
                    result['unit_char_start'], result['unit_char_end'] = found, found + len(quote)
                    result['offset_corrected'] = True
                    result['offset_correction'] = {
                        'original_start': start,
                        'original_end': end,
                        'corrected_start': found,
                        'corrected_end': found + len(quote),
                    }
        if not grounding_reasons and 'offset_not_integer' not in schema_reasons:
            start, end = result['unit_char_start'], result['unit_char_end']
            if type(start) is int and type(end) is int:
                result['doc_char_start'] = unit['char_start'] + start
                result['doc_char_end'] = unit['char_start'] + end
                if full_text[result['doc_char_start'] : result['doc_char_end']] != quote:
                    raise ValueError('Document evidence differs despite a matching source unit')
                result['evidence_sha256'] = hashlib.sha256(quote.encode('utf-8')).hexdigest()

    if not schema_reasons:
        result['normalized_subject'] = normalize_entity(result['subject_text'])
        result['normalized_object'] = normalize_entity(result['object_text'])
        result['subject_key'] = (
            issuer['company_key']
            if result['subject_role'] == 'issuer'
            else 'named:' + result['normalized_subject']
        )
        for field in ('fact_valid_from', 'fact_valid_to'):
            if result[field] and not _date_in_quote(result[field], quote, field):
                grounding_reasons.append('fact_date_not_explicit')
    return result, schema_reasons, grounding_reasons


def qualified_fact_key(fact):
    """Group evidence only for the same triple and product/region qualifiers."""
    return (
        fact['unit_id'],
        fact['subject_key'],
        fact['relation_type'],
        fact['normalized_object'],
        normalize_entity(fact.get('qualifier_product') or ''),
        normalize_entity(fact.get('qualifier_region') or ''),
    )
