"""Verify exposure units, quantities and their supporting text."""

from __future__ import annotations

import math
import re
from decimal import Decimal

from pact.extraction.evidence import normalize_entity
from pact.extraction.relations import _NUMBER_LITERAL
from pact.extraction.schema import EXPOSURE_FIELDS, EXPOSURE_METRICS


def exposure_unit_supported(unit_name, context, *, exposure_quote=None):
    """Check explicit unit words without changing the source evidence.

    Currency names ending in 元 are not the standalone CNY unit. Whitespace is
    compacted only in this auxiliary money-unit check, so a PDF break inside
    美\n元 cannot turn it into yuan. An explicitly foreign exposure quote may
    not borrow a CNY unit from an earlier table header.
    """
    if not isinstance(unit_name, str) or not isinstance(context, str):
        return False
    if unit_name == '%':
        return bool(re.search(r'%|％|占比|比例|比重|持股', context))
    patterns = {
        'yuan': r'(?:人民币|rmb|cny|单位(?:为)?[：:]?)元|(?<![\u3400-\u9fffA-Za-z])元',
        '10k_yuan': r'万元',
        '100m_yuan': r'亿元',
    }
    if unit_name not in patterns:
        return False
    foreign_names = (
        r'(?:美|港|日|欧|澳|加|新加坡|新西兰|加拿大|澳大利亚|新台|台)元|'
        r'美金|港币|新台币|台币|英镑|瑞士法郎|韩元|韩币|泰铢|卢布|卢比'
    )
    foreign_codes = (
        r'(?<![a-z])(?:usd|hkd|jpy|eur|aud|cad|sgd|nzd|gbp|chf|krw|twd|thb|rub|inr)(?![a-z])'
    )
    foreign = re.compile(foreign_names + '|' + foreign_codes + r'|[$€£₩฿₹₽]')
    literal = normalize_entity(exposure_quote) if isinstance(exposure_quote, str) else ''
    if foreign.search(literal):
        return False
    compact = normalize_entity(context)
    currency_token = re.compile(
        r'(?:千|万|亿)?(?:'
        + foreign.pattern
        + r'|(?:人民币|rmb|cny)(?:亿元|万元|元)?|亿元|万元|元)'
    )
    for label in re.finditer(
        r'(?:货币单位|货币种类|币种|币别|币別|幣別|单位)(?:为|是|包括|包含)?[:=（(]?', compact
    ):
        tail = compact[label.end() :]
        while token := currency_token.match(tail):
            if foreign.search(token.group()):
                return False
            tail = tail[token.end() :]
            connector = re.match(r'[,，、/|&及和或（(]+', tail)
            if not connector:
                break
            tail = tail[connector.end() :]
    return bool(re.search(patterns[unit_name], compact))


def _exposure_validation(result, unit):
    schema, grounding = [], []
    values = [result[field] for field in EXPOSURE_FIELDS]
    if all(value is None for value in values):
        return schema, grounding
    if any(value is None for value in values):
        return ['exposure_fields_must_be_all_null_or_filled'], grounding
    metric, value, unit_name, quote = values
    if metric not in EXPOSURE_METRICS:
        schema.append('unknown_exposure_metric')
    if (
        type(value) not in (int, float)
        or (type(value) is float and not math.isfinite(value))
        or (type(value) is int and abs(value) > 1.7976931348623157e308)
    ):
        schema.append('exposure_value_not_finite_number')
    elif (
        metric in ('revenue_share_pct', 'cost_or_purchase_share_pct', 'equity_share_pct')
        and not 0 <= value <= 100
    ):
        schema.append('exposure_value_out_of_range')
    elif metric == 'amount_cny' and value < 0:
        schema.append('exposure_value_out_of_range')
    if (metric == 'amount_cny' and unit_name not in ('yuan', '10k_yuan', '100m_yuan')) or (
        metric in EXPOSURE_METRICS and metric != 'amount_cny' and unit_name != '%'
    ):
        schema.append('exposure_metric_unit_mismatch')
    if metric == 'equity_share_pct' and result['relation_type'] != 'holds_equity_in':
        schema.append('equity_share_requires_equity_relation')
    if not isinstance(quote, str) or not quote.strip():
        schema.append('exposure_quote_not_nonempty_text')
    if schema:
        return schema, grounding
    if quote not in result['evidence_quote']:
        grounding.append('exposure_quote_not_in_evidence')
    literals = [
        Decimal(match.group().replace(',', '').replace('，', ''))
        for match in _NUMBER_LITERAL.finditer(quote)
    ]
    if Decimal(str(value)) not in literals:
        grounding.append('exposure_value_not_literal')
    start = result['unit_char_start']
    context = result['evidence_quote']
    if type(start) is int:
        context = unit['text'][:start] + context
    if not exposure_unit_supported(unit_name, context, exposure_quote=quote):
        grounding.append('exposure_unit_not_explicit')
    return schema, grounding
