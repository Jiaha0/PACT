"""Check document availability, report year, completeness and issuer identity."""

from __future__ import annotations

import re
import unicodedata
from copy import deepcopy
from datetime import datetime

REASONS = (
    'time_ineligible',
    'unparsable_or_scan',
    'summary_or_non_full',
    'h_share_or_overseas_version',
    'wrong_issuer',
    'wrong_report_year',
)


YEAR_REPORT = re.compile(r'(?P<year>20\d{2}|[二〇○零一二三四五六七八九]{4})(?:年?年度报告|年报)')


COMPANY = re.compile(r'[\u3400-\u9fffA-Za-z·]+?(?:股份有限公司|有限责任公司|有限公司)')


CODE_LABEL = re.compile(r'(?:A股(?:证券|股票)?|公司|证券|股票)代码[:：]?([036]\d{5})(?!\d)', re.I)


def _normalize_for_admission(text):
    """Normalize for matching while mapping every character to its source."""
    chars, positions = [], []
    for index, original in enumerate(text):
        for char in unicodedata.normalize('NFKC', original):
            if not char.isspace():
                chars.append(char)
                positions.append(index)
    return ''.join(chars), positions


def _quote(part, start, end, **details):
    begin, finish = part['positions'][start], part['positions'][end - 1] + 1
    return {
        'source': 'full_text',
        'page_number': part['page_number'],
        'char_start': part['char_start'] + begin,
        'char_end': part['char_start'] + finish,
        'quote': part['text'][begin:finish],
        **details,
    }


def _parts(parsed, limit):
    text = parsed.get('full_text', '')
    if not isinstance(text, str):
        raise ValueError('Parsed full_text must be text')
    result = []
    last_end = 0
    for index, page in enumerate(parsed.get('pages', [])):
        number, start, end = page['page_number'], page['char_start'], page['char_end']
        if number != index + 1 or not 0 <= last_end <= start <= end <= len(text):
            raise ValueError('Page numbering or character interval is invalid')
        if 'text' in page and page['text'] != text[start:end]:
            raise ValueError('Page text disagrees with full_text offsets')
        last_end = end
        if number <= limit:
            raw = text[start:end]
            normalized, positions = _normalize_for_admission(raw)
            result.append(
                {
                    'page_number': number,
                    'char_start': start,
                    'text': raw,
                    'normalized': normalized,
                    'positions': positions,
                }
            )
    if text and not parsed.get('pages'):
        raise ValueError('Nonempty full_text requires page offsets')
    return result


def _outline_evidence(outline, front_pages):
    result = []
    for index, item in enumerate(outline):
        if isinstance(item, dict):
            title = item.get('title', '')
            page = item.get('page_number', item.get('page'))
        else:
            _, title, page = item[:3]
        if isinstance(title, str) and isinstance(page, int) and 1 <= page <= front_pages:
            normalized, _ = _normalize_for_admission(title)
            if re.search(r'年度报告|年报|重要提示|摘要|议案|annualreport', normalized, re.I):
                result.append(
                    {
                        'source': 'outline',
                        'outline_index': index,
                        'page_number': page,
                        'title_char_start': 0,
                        'title_char_end': len(title),
                        'quote': title,
                    }
                )
    return result


def _year(text):
    if text.isascii():
        return int(text)
    digits = {
        '二': '2',
        '〇': '0',
        '○': '0',
        '零': '0',
        '一': '1',
        '三': '3',
        '四': '4',
        '五': '5',
        '六': '6',
        '七': '7',
        '八': '8',
        '九': '9',
    }
    return int(''.join(digits[c] for c in text))


def _assess_v1(target, parsed, time_evidence, config):
    """Apply S04 exclusions only when backed by text or source metadata.

    `time_evidence` is resolved by the caller from primary-source records. The
    function neither infers official time from attachment paths nor guesses
    issuer identity from differences between a full name and a short name.
    `issuer_names`, if supplied, must be supported by contemporaneous primary
    evidence. S03 title flags are deliberately not admission decisions.
    """
    options = config['admission']
    front_pages, minimum = options['front_matter_pages'], options['min_non_whitespace_chars']
    if (
        not isinstance(front_pages, int)
        or front_pages < 1
        or not isinstance(minimum, int)
        or minimum < 1
    ):
        raise ValueError('Admission page/text thresholds must be positive integers')
    if not isinstance(target['code'], str) or not re.fullmatch(r'\d{6}', target['code']):
        raise ValueError('Security codes must be six-character strings')
    if not isinstance(target['report_year'], int) or isinstance(target['report_year'], bool):
        raise ValueError('Report year must be an integer')

    parts = _parts(parsed, front_pages)
    full_text = parsed.get('full_text', '')
    actual_chars = sum(not char.isspace() for char in full_text)
    if parsed.get('non_whitespace_chars', actual_chars) != actual_chars:
        raise ValueError('Parsed non-whitespace count disagrees with full_text')
    evidence = {
        'rule_version': 'annual_admission_v1',
        'target': {
            k: target.get(k)
            for k in (
                'announcement_id',
                'code',
                'company_key',
                'report_year',
                'title',
                'short_name',
            )
        },
        'time': dict(time_evidence),
        'parse': {
            'status': parsed.get('status'),
            'non_whitespace_chars': actual_chars,
            'minimum': minimum,
            'front_matter_pages': front_pages,
            'error': parsed.get('error'),
        },
        'outline': _outline_evidence(parsed.get('outline', []), front_pages),
        'findings': {},
        'checks': {},
    }
    findings = evidence['findings']

    available = time_evidence.get('earliest_available_at')
    eligible = time_evidence.get('eligible') is True or time_evidence.get('eligible') == 1
    eligible = (
        eligible
        and not time_evidence.get('conflicting', False)
        and bool(time_evidence.get('source'))
    )
    try:
        instant = datetime.fromisoformat(available) if isinstance(available, str) else None
        eligible = (
            eligible
            and instant is not None
            and instant.tzinfo is not None
            and instant.utcoffset() is not None
        )
    except ValueError:
        eligible = False
    if not eligible:
        findings['time_ineligible'] = [
            {
                'source': 'official_time_evidence',
                'reason': 'missing_or_conflicting_primary_time',
                'references': time_evidence.get('references', []),
            }
        ]
    if parsed.get('status') != 'success' or actual_chars < minimum:
        findings['unparsable_or_scan'] = [dict(evidence['parse'], source='parser_metadata')]

    covers = [part for part in parts if re.search(r'[\u3400-\u9fffA-Za-z]{2}', part['normalized'])][
        :2
    ]
    headers = []
    for part in covers:
        prefix = part['normalized'][:700]
        marker = re.search(r'(?:第一[节章])?重要提示', prefix)
        if marker:
            prefix = prefix[: marker.start()]
        headers.append((part, prefix))

    summary = []
    for part, prefix in headers:
        for match in re.finditer(
            r'年度报告摘要|年报摘要|一图读懂|图解|长图|英文版|英文版本|议案[一二三四五六七八九十\d]+|关于审议[^。]{0,60}年度报告[^。]{0,20}议案',
            prefix,
        ):
            summary.append(_quote(part, match.start(), match.end(), marker=match.group()))
    has_chinese_report = any(re.search(r'年度报告|年报', prefix) for _, prefix in headers)
    if not has_chinese_report:
        for part, prefix in headers:
            for match in re.finditer(r'annualreport', prefix, re.I):
                summary.append(
                    _quote(part, match.start(), match.end(), marker='english_annual_report')
                )
    if summary:
        findings['summary_or_non_full'] = summary

    overseas = []
    pattern = (
        r'股份代[號号][:：]?[0-9]{1,5}(?!\d)|stockcode[:：]?[0-9]{1,5}(?!\d)'
        r'|香港聯合交易所|(?:H股|港股(?!份))(?:版|版本|[（(]?[0-9]{4}年[）)]?)?(?:年度报告|年报)'
        r'|(?:年度报告|年报)[（(](?:H股|港股)[）)]'
    )
    for part, prefix in headers:
        for match in re.finditer(pattern, prefix, re.I):
            overseas.append(_quote(part, match.start(), match.end(), marker=match.group()))
    if overseas:
        findings['h_share_or_overseas_version'] = overseas

    years = []
    for part, prefix in headers:
        for match in YEAR_REPORT.finditer(prefix):
            years.append(_quote(part, match.start(), match.end(), report_year=_year(match['year'])))
    evidence['checks']['report_year'] = {'observed': years, 'target': target['report_year']}
    if years and years[0]['report_year'] != target['report_year']:
        findings['wrong_report_year'] = [years[0]]

    primary = None
    for part, prefix in headers:
        match = COMPANY.search(prefix)
        if match:
            primary = _quote(part, match.start(), match.end(), normalized_name=match.group())
            break
    issuer_codes = []
    if primary:
        own_code = re.compile(
            re.escape(primary['normalized_name']) + r'[（(]([036]\d{5})[.．](?:SH|SZ)(?=[，,）)])',
            re.I,
        )
        for part in parts:
            for match in own_code.finditer(part['normalized']):
                issuer_codes.append(
                    _quote(
                        part,
                        match.start(),
                        match.end(),
                        code=match[1],
                        method='cover_name_exchange_code',
                    )
                )
    if not issuer_codes:
        for part in parts:
            matches = list(CODE_LABEL.finditer(part['normalized']))
            if matches:
                issuer_codes.extend(
                    _quote(part, m.start(), m.end(), code=m[1], method='explicit_security_code')
                    for m in matches
                )
                break
    expected_codes = set(target.get('issuer_codes') or [target['code']])
    expected_codes.add(target['code'])
    observed_codes = {item['code'] for item in issuer_codes}
    evidence['checks']['issuer'] = {
        'cover_name': primary,
        'explicit_codes': issuer_codes,
        'expected_codes': sorted(expected_codes),
        'historical_short_name': target.get('short_name'),
        'short_name_mismatch_is_exclusion': False,
    }
    if observed_codes and not observed_codes.intersection(expected_codes):
        findings['wrong_issuer'] = ([primary] if primary else []) + issuer_codes
    names = target.get('issuer_names') or []
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError('Historical issuer_names must contain nonempty strings')
    if (
        primary
        and names
        and primary['normalized_name'] not in {_normalize_for_admission(name)[0] for name in names}
    ):
        findings.setdefault('wrong_issuer', []).append(
            {
                **primary,
                'method': 'contemporaneous_primary_issuer_name',
                'expected_names': names,
                'identity_references': target.get('issuer_name_references', []),
            }
        )

    reasons = [reason for reason in REASONS if reason in findings]
    return {
        'admitted': not reasons,
        'time_eligible': bool(eligible),
        'exclusion_reasons': reasons,
        'evidence': evidence,
    }


def _refresh_result(result):
    findings = result['evidence']['findings']
    result['exclusion_reasons'] = [reason for reason in REASONS if findings.get(reason)]
    result['admitted'] = not result['exclusion_reasons']
    return result


def _reliable_full_name(name):
    normalized = _normalize_for_admission(name)[0]
    suffix = next(
        (
            suffix
            for suffix in ('股份有限公司', '有限责任公司', '有限公司')
            if normalized.endswith(suffix)
        ),
        None,
    )
    if not suffix:
        return False
    prefix = normalized[: -len(suffix)]
    if re.search(r'注册成立|註冊成立', prefix) or prefix in (
        '公司',
        '本公司',
        '该公司',
        '本集团',
        '发行人',
    ):
        return False
    return len(re.findall(r'[\u3400-\u9fffA-Za-z]', prefix)) >= 2 and prefix.count(
        '('
    ) == prefix.count(')')


def _v2_headers(parts):
    covers = [part for part in parts if re.search(r'[\u3400-\u9fffA-Za-z]{2}', part['normalized'])][
        :2
    ]
    headers = []
    for part in covers:
        prefix = part['normalized'][:700]
        marker = re.search(r'(?:第[一二三四五六七八九十\d]+[节章])?(?:重要提示|目录|释义)', prefix)
        if marker:
            prefix = prefix[: marker.start()]
        headers.append((part, prefix))
    return headers


def _v2_issuer(target, headers, evidence):
    company = re.compile(r'[\u3400-\u9fffA-Za-z·()]+?(?:股份有限公司|有限责任公司|有限公司)')
    primary = None
    for part, prefix in headers:
        for match in company.finditer(prefix):
            if _reliable_full_name(match.group()):
                primary = _quote(part, match.start(), match.end(), normalized_name=match.group())
                break
        if primary:
            break
    codes = [
        _quote(part, match.start(), match.end(), code=match[1], method='issuer_header_code')
        for part, prefix in headers
        for match in CODE_LABEL.finditer(prefix)
    ]
    expected = set(target.get('issuer_codes') or [target['code']]) | {target['code']}
    observed = {item['code'] for item in codes}
    evidence['checks']['issuer'] = {
        'cover_name': primary,
        'explicit_codes': codes,
        'expected_codes': sorted(expected),
        'issuer_code_references': deepcopy(target.get('issuer_code_references', [])),
        'historical_short_name': target.get('short_name'),
        'short_name_mismatch_is_exclusion': False,
        'status': 'header_code_match' if observed.intersection(expected) else 'unconfirmed',
    }
    evidence['findings'].pop('wrong_issuer', None)
    if observed and not observed.intersection(expected):
        evidence['checks']['issuer']['status'] = 'other_header_code'
        evidence['findings']['wrong_issuer'] = ([primary] if primary else []) + codes


def _v2_overseas(target, parsed, parts, front_pages, evidence):
    overseas = list(evidence['findings'].get('h_share_or_overseas_version', []))
    title = target.get('title') or ''
    normalized, positions = _normalize_for_admission(title)
    for match in re.finditer(r'H股|境内同步披露|港股(?!份)', normalized, re.I):
        start, end = positions[match.start()], positions[match.end() - 1] + 1
        overseas.append(
            {
                'source': 'announcement_title',
                'title_char_start': start,
                'title_char_end': end,
                'quote': title[start:end],
                'marker': match.group(),
            }
        )
    pattern = re.compile(
        r'香港聯合交易所|香港联合交易所|股份代號|StockCode|於中華人民共和國註冊成立'
        r'|在中華人民共和國註冊成立|獨立核數師報告|企業管治報告',
        re.I,
    )
    for part in parts:
        for match in pattern.finditer(part['normalized']):
            overseas.append(
                _quote(
                    part,
                    match.start(),
                    match.end(),
                    marker=match.group(),
                    method='front_matter_overseas_marker',
                )
            )
    for index, item in enumerate(parsed.get('outline', [])):
        if isinstance(item, dict):
            title = item.get('title', '')
            page = item.get('page_number', item.get('page'))
        else:
            _, title, page = item[:3]
        if not isinstance(title, str) or not isinstance(page, int) or not 1 <= page <= front_pages:
            continue
        normalized, positions = _normalize_for_admission(title)
        for match in pattern.finditer(normalized):
            start, end = positions[match.start()], positions[match.end() - 1] + 1
            overseas.append(
                {
                    'source': 'outline',
                    'outline_index': index,
                    'page_number': page,
                    'title_char_start': start,
                    'title_char_end': end,
                    'quote': title[start:end],
                    'marker': match.group(),
                    'method': 'front_matter_overseas_marker',
                }
            )
    if overseas:
        evidence['findings']['h_share_or_overseas_version'] = overseas


def _aware_datetime(value):
    try:
        instant = datetime.fromisoformat(value) if isinstance(value, str) else None
    except ValueError:
        return None
    return (
        instant
        if instant is not None and instant.tzinfo is not None and instant.utcoffset() is not None
        else None
    )


def apply_identity_evidence(target, result, identities):
    """Add a contemporaneous, uniquely bound full-name identity to v2 results.

    Each identity supplies full_name, code, company_key, org_id,
    earliest_available_at and nonempty primary-source references. The caller
    constructs those bindings from the main database; this function never
    turns a mere short-name difference into an issuer mismatch.
    """
    result = deepcopy(result)
    evidence = result['evidence']
    if evidence['rule_version'] == 'annual_admission_v3':
        return _apply_v3_identity(target, result, identities)
    if evidence['rule_version'] != 'annual_admission_v2':
        return result
    check = evidence['checks']['issuer']
    primary = check['cover_name']
    cutoff = _aware_datetime(evidence['time'].get('earliest_available_at'))
    matching = []
    for item in identities:
        name = item.get('full_name')
        instant = _aware_datetime(item.get('earliest_available_at'))
        if (
            primary
            and isinstance(name, str)
            and _normalize_for_admission(name)[0] == primary['normalized_name']
            and _reliable_full_name(name)
            and re.fullmatch(r'\d{6}', str(item.get('code', '')))
            and isinstance(item.get('code'), str)
            and item.get('company_key')
            and isinstance(item.get('references'), list)
            and item['references']
            and cutoff is not None
            and instant is not None
            and instant <= cutoff
        ):
            matching.append(deepcopy(item))
    previous = evidence['findings'].get('wrong_issuer', [])
    previous = [
        item
        for item in previous
        if item.get('method') != 'contemporaneous_independent_security_name'
    ]
    if previous:
        evidence['findings']['wrong_issuer'] = previous
    else:
        evidence['findings'].pop('wrong_issuer', None)
    companies = {item['company_key'] for item in matching}
    check['name_identity'] = {'status': 'unconfirmed', 'matches': matching}
    if len(companies) == 1:
        company_key = next(iter(companies))
        if company_key == target['company_key']:
            check['name_identity']['status'] = 'same_company'
        elif all(item['code'] not in check['expected_codes'] for item in matching):
            check['name_identity']['status'] = 'other_independent_security'
            evidence['findings'].setdefault('wrong_issuer', []).append(
                {
                    **primary,
                    'method': 'contemporaneous_independent_security_name',
                    'identity_references': matching,
                }
            )
    elif len(companies) > 1:
        check['name_identity']['status'] = 'conflicting_company_bindings'
    return _refresh_result(result)


def apply_graphic_peer_rule(target, result, peers):
    """Exclude a v2 graphic edition only with an admitted standard-full peer.

    Peers contain target fields plus admitted=True after all other admission
    checks. This pure second pass does not infer a peer from its title alone.
    """
    result = deepcopy(result)
    evidence = result['evidence']
    if evidence['rule_version'] not in ('annual_admission_v2', 'annual_admission_v3'):
        return result
    title = target.get('title') or ''
    start = title.find('图文版')
    if start < 0:
        return result
    valid = [
        peer
        for peer in peers
        if peer.get('admitted') is True
        and peer.get('announcement_id') != target['announcement_id']
        and peer.get('company_key') == target['company_key']
        and peer.get('report_year') == target['report_year']
        and peer.get('category') in ('full', 'revised_full')
        and '图文版' not in (peer.get('title') or '')
    ]
    summary = [
        item
        for item in evidence['findings'].get('summary_or_non_full', [])
        if item.get('marker') != 'graphic_edition_with_standard_peer'
    ]
    if valid:
        peers_by_id = {
            peer['announcement_id']: {
                key: peer.get(key)
                for key in ('announcement_id', 'company_key', 'report_year', 'title', 'category')
            }
            for peer in valid
        }
        summary.append(
            {
                'source': 'announcement_title',
                'title_char_start': start,
                'title_char_end': start + len('图文版'),
                'quote': title[start : start + len('图文版')],
                'marker': 'graphic_edition_with_standard_peer',
                'peers': [peers_by_id[key] for key in sorted(peers_by_id)],
            }
        )
    if summary:
        evidence['findings']['summary_or_non_full'] = summary
    else:
        evidence['findings'].pop('summary_or_non_full', None)
    return _refresh_result(result)


def assess_admission(target, parsed, time_evidence, config):
    """Assess the selected research version; preserve the archived v1 result."""
    result = _assess_v1(target, parsed, time_evidence, config)
    if config.get('version') == 'parse_v3':
        return _assess_v3(target, parsed, config, result)
    if config.get('version') != 'parse_v2':
        return result
    evidence = result['evidence']
    evidence['rule_version'] = 'annual_admission_v2'
    front_pages = config['admission']['front_matter_pages']
    parts = _parts(parsed, front_pages)
    _v2_issuer(target, _v2_headers(parts), evidence)
    _v2_overseas(target, parsed, parts, front_pages, evidence)
    result = _refresh_result(result)
    if 'issuer_name_identities' in target:
        result = apply_identity_evidence(target, result, target['issuer_name_identities'])
    return result


_V3_COMPANY = r'[\u3400-\u9fffA-Za-z·()]+?(?:股份有限公司|有限责任公司|有限公司)'


_V3_CHINESE_REPORT = r'年[|｜丨/·•]?度[|｜丨/·•]?[报報][|｜丨/·•]?告|年[|｜丨/·•]?[报報]'


_V3_CODE = re.compile(
    r'(?:A股|公司|[证證]券|股票|股份)代[码碼号號][|｜:：]?([036]\d{5})(?!\d)'
    r'|(?<!\d)([036]\d{5})[.．](?:SH|SZ)',
    re.I,
)


def _v3_issuer(target, parts, headers, evidence):
    names = []
    for part, prefix in headers:
        end = part['positions'][len(prefix) - 1] + 1 if prefix else 0
        for line in re.finditer(r'[^\r\n]+', part['text'][:end]):
            normalized, positions = _normalize_for_admission(line.group())
            line_part = {
                **part,
                'text': line.group(),
                'normalized': normalized,
                'positions': positions,
                'char_start': part['char_start'] + line.start(),
            }
            for match in re.finditer(_V3_COMPANY, normalized):
                if _reliable_full_name(match.group()):
                    names.append(
                        _quote(
                            line_part,
                            match.start(),
                            match.end(),
                            normalized_name=match.group(),
                            method='header_line_full_name',
                        )
                    )
    self_names = []
    self_pattern = re.compile(r'(?:公司|本公司)[、，,][^指]{0,15}指(?P<name>' + _V3_COMPANY + ')')
    for part in parts:
        for match in self_pattern.finditer(part['normalized']):
            if _reliable_full_name(match['name']):
                self_names.append(
                    _quote(
                        part,
                        match.start('name'),
                        match.end('name'),
                        normalized_name=match['name'],
                        method='body_self_definition',
                        self_reference=_quote(part, match.start(), match.end()),
                    )
                )
    codes = [
        _quote(
            part, match.start(), match.end(), code=match[1] or match[2], method='issuer_header_code'
        )
        for part, prefix in headers
        for match in _V3_CODE.finditer(prefix)
    ]
    expected = set(target.get('issuer_codes') or [target['code']]) | {target['code']}
    observed = {item['code'] for item in codes}
    evidence['checks']['issuer'] = {
        'cover_name': names[0] if names else None,
        'cover_names': names,
        'body_self_names': self_names,
        'explicit_codes': codes,
        'expected_codes': sorted(expected),
        'issuer_code_references': deepcopy(target.get('issuer_code_references', [])),
        'historical_short_name': target.get('short_name'),
        'short_name_mismatch_is_exclusion': False,
        'conflicting_explicit_code': bool(observed - expected),
        'status': 'header_code_match' if observed.intersection(expected) else 'unconfirmed',
    }
    evidence['findings'].pop('wrong_issuer', None)
    if observed and not observed.intersection(expected):
        evidence['checks']['issuer']['status'] = 'other_header_code'
        evidence['findings']['wrong_issuer'] = codes


def _apply_v3_identity(target, result, identities):
    evidence = result['evidence']
    check = evidence['checks']['issuer']
    cutoff = _aware_datetime(evidence['time'].get('earliest_available_at'))
    by_name = {}
    for item in identities:
        name, instant = item.get('full_name'), _aware_datetime(item.get('earliest_available_at'))
        if (
            isinstance(name, str)
            and _reliable_full_name(name)
            and isinstance(item.get('code'), str)
            and re.fullmatch(r'\d{6}', item['code'])
            and item.get('company_key')
            and isinstance(item.get('references'), list)
            and item['references']
            and cutoff is not None
            and instant is not None
            and instant <= cutoff
        ):
            by_name.setdefault(_normalize_for_admission(name)[0], []).append(deepcopy(item))
    bindings, same, others = [], [], []
    for cover in check['cover_names']:
        matching = by_name.get(cover['normalized_name'], [])
        companies = {item['company_key'] for item in matching}
        status = 'unconfirmed'
        if len(companies) == 1:
            if target['company_key'] in companies:
                status = 'same_company'
                same.append({'cover_name': cover, 'matches': matching})
            elif all(item['code'] not in check['expected_codes'] for item in matching):
                status = 'other_independent_security'
                others.append(
                    {
                        **cover,
                        'method': 'contemporaneous_independent_security_name',
                        'identity_references': matching,
                    }
                )
        elif len(companies) > 1:
            status = 'conflicting_company_bindings'
        bindings.append({'cover_name': cover, 'status': status, 'matches': matching})
    previous = [
        item
        for item in evidence['findings'].get('wrong_issuer', [])
        if item.get('method') != 'contemporaneous_independent_security_name'
    ]
    protection = []
    if not check['conflicting_explicit_code']:
        if same:
            protection.append({'method': 'header_name_bound_to_target', 'bindings': same})
        for cover in check['cover_names']:
            same_page = {
                item['normalized_name']
                for item in check['cover_names']
                if item['page_number'] == cover['page_number']
            }
            self_names = [
                item
                for item in check['body_self_names']
                if item['normalized_name'] == cover['normalized_name']
            ]
            if len(same_page) > 1 and self_names:
                protection.append(
                    {
                        'method': 'header_name_confirmed_by_self_definition',
                        'cover_name': cover,
                        'body_self_names': self_names,
                    }
                )
    check['name_identity'] = {
        'status': 'template_name_protected'
        if protection
        else 'other_independent_security'
        if others
        else 'unconfirmed',
        'cover_bindings': bindings,
        'protections': protection,
        'matches': [item for binding in bindings for item in binding['matches']],
    }
    if not protection:
        previous.extend(others)
    if previous:
        evidence['findings']['wrong_issuer'] = previous
    else:
        evidence['findings'].pop('wrong_issuer', None)
    return _refresh_result(result)


def _v3_overseas(target, parsed, parts, headers, front_pages, evidence):
    overseas = []
    title = target.get('title') or ''
    normalized, positions = _normalize_for_admission(title)
    for match in re.finditer(r'H股|境内同步披露|港股(?!份)|海外监管', normalized, re.I):
        start, end = positions[match.start()], positions[match.end() - 1] + 1
        overseas.append(
            {
                'source': 'announcement_title',
                'title_char_start': start,
                'title_char_end': end,
                'quote': title[start:end],
                'marker': match.group(),
                'method': 'explicit_overseas_title',
            }
        )
    structural = re.compile(
        r'獨立核數師報告|企業管治報告|香港交易及[結结]算所有限公司及香港[聯联]合交易所有限公司[對对]本'
    )
    for part in parts:
        for match in structural.finditer(part['normalized']):
            overseas.append(
                _quote(
                    part,
                    match.start(),
                    match.end(),
                    marker=match.group(),
                    method='overseas_report_structure',
                )
            )
    for index, item in enumerate(parsed.get('outline', [])):
        if isinstance(item, dict):
            text, page = item.get('title', ''), item.get('page_number', item.get('page'))
        else:
            _, text, page = item[:3]
        if not isinstance(text, str) or not isinstance(page, int) or not 1 <= page <= front_pages:
            continue
        normalized, positions = _normalize_for_admission(text)
        for match in structural.finditer(normalized):
            start, end = positions[match.start()], positions[match.end() - 1] + 1
            overseas.append(
                {
                    'source': 'outline',
                    'outline_index': index,
                    'page_number': page,
                    'title_char_start': start,
                    'title_char_end': end,
                    'quote': text[start:end],
                    'marker': match.group(),
                    'method': 'overseas_report_structure',
                }
            )
    issuer = evidence['checks']['issuer']
    expected = set(issuer['expected_codes'])
    protection = [item for item in issuer['explicit_codes'] if item['code'] in expected]
    csrc = []
    for part in parts:
        for match in re.finditer(r'第[一二三][节章]重要提示', part['normalized']):
            csrc.append(
                _quote(part, match.start(), match.end(), method='mainland_notice_structure')
            )
    header_signals = []
    hk_code = re.compile(
        r'(?<!H股)(?<!H)(?:股份代[號号]|StockCode)[:：]?0?[0-9]{1,4}(?![0-9.])', re.I
    )
    registration = re.compile(
        r'香港聯合交易所|於中華人民共和國註冊成立|在中華人民共和國註冊成立'
        r'|於開曼群島註冊成立|根據瑞士法律註冊成立'
    )
    for part, prefix in headers:
        for match in hk_code.finditer(prefix):
            header_signals.append(
                _quote(
                    part,
                    match.start(),
                    match.end(),
                    marker=match.group(),
                    method='header_hong_kong_code',
                )
            )
        for match in registration.finditer(prefix):
            header_signals.append(
                _quote(
                    part,
                    match.start(),
                    match.end(),
                    marker=match.group(),
                    method='header_overseas_registration',
                )
            )
    if not protection:
        overseas.extend(
            item for item in header_signals if item['method'] == 'header_hong_kong_code' or not csrc
        )
    evidence['checks']['overseas'] = {
        'expected_header_code_protection': protection,
        'mainland_notice_structure': csrc,
        'header_signals': header_signals,
    }
    evidence['findings'].pop('h_share_or_overseas_version', None)
    if overseas:
        evidence['findings']['h_share_or_overseas_version'] = overseas


def _assess_v3(target, parsed, config, result):
    evidence = result['evidence']
    evidence['rule_version'] = 'annual_admission_v3'
    parts = _parts(parsed, config['admission']['front_matter_pages'])
    headers = _v2_headers(parts)
    _v3_issuer(target, parts, headers, evidence)
    _v3_overseas(
        target, parsed, parts, headers, config['admission']['front_matter_pages'], evidence
    )
    has_chinese = any(re.search(_V3_CHINESE_REPORT, prefix) for _, prefix in headers)
    summary = [
        item
        for item in evidence['findings'].get('summary_or_non_full', [])
        if item.get('marker') != 'english_annual_report'
    ]
    if not has_chinese:
        for part, prefix in headers:
            for match in re.finditer('annualreport', prefix, re.I):
                summary.append(
                    _quote(part, match.start(), match.end(), marker='english_annual_report')
                )
    if summary:
        evidence['findings']['summary_or_non_full'] = summary
    else:
        evidence['findings'].pop('summary_or_non_full', None)
    years = []
    report_year = re.compile(
        r'(?P<year>20\d{2}|[二〇○零一二三四五六七八九]{4})年?(?:' + _V3_CHINESE_REPORT + ')'
    )
    for part, prefix in headers:
        for match in report_year.finditer(prefix):
            years.append(_quote(part, match.start(), match.end(), report_year=_year(match['year'])))
    evidence['checks']['report_year'] = {'observed': years, 'target': target['report_year']}
    evidence['findings'].pop('wrong_report_year', None)
    if years and all(item['report_year'] != target['report_year'] for item in years):
        evidence['findings']['wrong_report_year'] = years
    return apply_identity_evidence(
        target, _refresh_result(result), target.get('issuer_name_identities', [])
    )
