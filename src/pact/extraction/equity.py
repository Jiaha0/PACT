"""Match ownership statements against evidence and reject conflicting holders."""

from __future__ import annotations

import re

from pact.extraction.evidence import _HISTORICAL, _SELF_NAMES, _UNCERTAIN, normalize_entity
from pact.extraction.relations import (
    _ACTOR_LEGAL_SUFFIX,
    _EQUITY_ACQUIRED,
    _EQUITY_COLUMN,
    _EQUITY_DISPOSED,
    _EQUITY_FUTURE,
    _EQUITY_NAME_HEADER,
    _EQUITY_ROLE,
    _EQUITY_SELF,
    _EQUITY_TABLE_END,
    _EQUITY_TABLE_SIGNAL,
    _compact_with_positions,
    _entity_spans,
)
from pact.extraction.schema import _unit_topics


def _equity_owner_conflict(scopes, issuer_names):
    """An explicit third-party table owner never inherits the report issuer."""
    for scope in scopes:
        compact = normalize_entity(scope)
        if re.search(
            r'(?:控股股东|母公司|第三方|其他公司|该公司)(?:的|所属)?(?:下属)?(?:子公司|附属公司|联营公司|合营公司)',
            compact,
        ):
            return True
        for owner in re.findall(
            r'([\u3400-\u9fffA-Za-z0-9（）()·&.]{1,90}?(?:公司|集团|银行))(?:的|及其|所属)?'
            r'(?:主要|重要|全资|控股|参股)*(?:子公司|附属公司|联营公司|合营公司)',
            compact,
        ):
            if owner not in issuer_names and owner not in _SELF_NAMES:
                return True
    return False


def _equity_active_conflict(text, object_, *, include_future=True):
    """Bind a status to this named target, including its own table footnote.

    Numeric rows are not prose topics. A named target's explicit state clause
    may continue across commas, but a new named company/acquisition resets it.
    This avoids applying another company's 注销/拟收购 to the current edge.
    """
    name = normalize_entity(object_)
    for sentence in re.split(r'[。；;]', normalize_entity(text)):
        clauses = re.split(r'[，,]', sentence)
        for index, clause in enumerate(clauses):
            for found in re.finditer(re.escape(name), clause):
                before, after = clause[: found.start()], clause[found.end() :]
                if include_future and re.search(
                    _EQUITY_FUTURE
                    + r'[^。；;]{0,100}(?:收购|受让|设立|成立|新设|出资|控股|参股)[^。；;]{0,30}$',
                    before,
                ):
                    return True
                if re.search(_EQUITY_DISPOSED + r'(?:了|其|所持|持有的|全部|对)?$', before):
                    return True
                if re.search(
                    r'(?:不再|未|不|没有|并未)(?:直接|间接)?(?:持有|持股于|控股|参股|拥有)$', before
                ):
                    return True
                if re.match(r'(?:已|已经)?(?:不是|并非|不属于|不再是)', after):
                    return True
                state_lead = re.match(
                    r'^(?:的|全部|部分|[0-9.%]|股权|股份|表决权)*'
                    r'(?:已|已经|未|正在|现|目前|于|注销|转让|出售|处置|清算|吸收合并)',
                    after,
                )
                prose_owner = re.search(
                    r'(?:持有|拥有|设立|成立|收购|受让|子公司)[^。；;]{0,30}$', before
                ) or re.match(r'(?:的(?:股权|股份|表决权)|为|是|系|属于)', after)
                if not state_lead and not prose_owner:
                    continue
                local = after
                for following in clauses[index + 1 : index + 4]:
                    referenced = bool(
                        re.search(r'该公司|该子公司|该企业|其股权|其全部股权', following)
                    )
                    if (
                        name not in following
                        and not referenced
                        and re.search(
                            r'公司|集团|银行|合作社|收购|受让|设立|成立|持有|拥有', following
                        )
                    ):
                        break
                    local += ',' + following
                if re.search(_ACTOR_LEGAL_SUFFIX, after):
                    transition = re.search(r'(?:并|且|后)?(?:由|与|向|对)|以及|及|和', after)
                    if not transition:
                        continue
                    local = after[: transition.start()]
                if (
                    re.search(_EQUITY_DISPOSED, local)
                    or _HISTORICAL.search(local)
                    or re.search(r'(?:不再|未|不|没有|并未)(?:持有|持股|控股|参股|拥有)', local)
                    or (
                        include_future
                        and (
                            _UNCERTAIN.search(local)
                            or re.search(
                                r'(?:尚未|仍未)(?:完成|交割|生效)|(?:交易|收购|受让|交割)未(?:完成|生效)',
                                local,
                            )
                        )
                    )
                ):
                    return True
    return False


def _equity_table_support(result, unit, issuer_names):
    """Bind a name row to its own statutory equity table and action/number cell."""
    if result['subject_role'] != 'issuer':
        return None
    text = unit['text']
    start, end = result['unit_char_start'], result['unit_char_end']
    if type(start) is not int or type(end) is not int:
        return None
    compact, positions = _compact_with_positions(text)
    headers = list(_EQUITY_NAME_HEADER.finditer(compact))
    for left, right in _entity_spans(result['object_text'], text):
        if not start <= left < right <= end:
            continue
        row_prefix = text[text.rfind('\n', 0, left) + 1 : left].strip()
        if row_prefix and not re.fullmatch(r'[（(\[]?\d{1,2}[）)\].、]?', row_prefix):
            continue
        preceding = [h for h in headers if positions[h.end() - 1] < left]
        if not preceding:
            continue
        header = preceding[-1]
        header_start = positions[header.start()]
        header_end = positions[header.end() - 1] + 1
        before_row = text[header_end:left]
        if _EQUITY_TABLE_END.search(before_row):
            continue
        caption = text[max(0, header_start - 600) : header_start]
        scopes = [unit.get('section_path', '')] + caption.splitlines()
        if _equity_owner_conflict(scopes, issuer_names):
            continue
        block = normalize_entity(text[header_start : min(left, header_end + 360)])
        scope = normalize_entity(
            unit.get('section_path', '') + '\n' + caption + '\n' + header.group()
        )
        transaction = bool(re.search(r'取得和处置子公司(?:的情况|方式)', block))
        if transaction:
            if not re.search(r'报告期内取得和处置子公司的情况|主要控股参股公司分析', scope):
                continue
            action_text = text[right : right + 180]
            tail, action_positions = _compact_with_positions(action_text)
            action = re.match(
                r'(?:'
                + _EQUITY_ACQUIRED
                + '|'
                + _EQUITY_DISPOSED
                + r'|新|新增|发起|投资|共同|非同一控制下企业合并|企业合并'
                r'|拟|计划|将|通过|完成|了|后|并|及|和|或|[/、,])*',
                tail,
            ).group()
            if not re.search(_EQUITY_ACQUIRED, action):
                continue
            if re.search(_EQUITY_DISPOSED, action):
                continue
            if result['fact_status'] == 'active' and re.search(_EQUITY_FUTURE, action):
                continue
            action_start = right + action_positions[0]
            action_end = right + action_positions[len(action) - 1] + 1
            return {
                'method': 'statutory_equity_acquisition_table',
                'unit_char_start': header_start,
                'unit_char_end': left,
                'quote': text[header_start:left],
                'row_char_start': left,
                'row_char_end': action_end,
                'row_quote': text[left:action_end],
                'action_cell': action,
                'action_char_start': action_start,
                'action_char_end': action_end,
                'action_quote': text[action_start:action_end],
            }
        if not _EQUITY_TABLE_SIGNAL.search(scope + block) or not _EQUITY_COLUMN.search(block):
            continue
        tail = text[right : min(len(text), right + 800)]
        number = re.search(
            r'(?<![A-Za-z0-9.])[-+]?\d[\d,]*(?:\.\d*)?[%％]?(?=$|[\s万亿元美港日欧澳加])', tail
        )
        if not number:
            continue
        business = tail[: number.start()]
        compact_business = normalize_entity(business)
        if (
            len(compact_business) > 400
            or _EQUITY_TABLE_END.search(business)
            or _EQUITY_NAME_HEADER.search(compact_business)
            or re.search(_ACTOR_LEGAL_SUFFIX, compact_business)
            or len(re.findall(r'子公司|参股公司|联营公司|合营公司', compact_business)) > 1
        ):
            continue
        if result['fact_status'] == 'active' and (
            re.search(_EQUITY_DISPOSED, compact_business)
            or re.search(
                _EQUITY_FUTURE + r'.{0,50}(?:收购|受让|设立|新设|控股|参股)', compact_business
            )
        ):
            continue
        remaining_business = re.sub(r'^\s*' + _EQUITY_ROLE, '', business)
        if re.search(r'(?m)^\s*[^\n]{1,70}?(?:公司|集团|银行)\s*$', remaining_business):
            continue
        return {
            'method': 'statutory_equity_table',
            'unit_char_start': header_start,
            'unit_char_end': left,
            'quote': text[header_start:left],
            'row_char_start': left,
            'row_char_end': right + number.end(),
            'row_quote': text[left : right + number.end()],
        }
    return None


def _equity_acquisition_target_tail(tail):
    """The acquired object must be the company, not assets held by that seller.

    A parenthesized alias is part of the company mention, so inspect the noun
    phrase after it as well. Evidence itself is never rewritten.
    """
    tail = re.sub(r'^[（(](?:简称|以下简称|下称|即)[^（）()]{1,80}[）)]', '', tail)
    if re.match(r'(?:的)?(?:所持(?:有)?|持有|所拥有|拥有)', tail):
        return False
    return not re.match(r'[A-Za-z\u3400-\u9fff]*(?:产品|债券|债权|资产|设备|业务)', tail)


def _equity_support(result, unit, issuer):
    names = {normalize_entity(name) for name in issuer.get('names', [])}
    quote = normalize_entity(result['evidence_quote'])
    object_ = re.escape(normalize_entity(result['object_text']))
    if result['fact_status'] == 'active' and (
        _equity_active_conflict(result['evidence_quote'], result['object_text'])
        or _equity_active_conflict(unit['text'], result['object_text'], include_future=False)
    ):
        return None
    subject_patterns = (
        [re.escape(name) for name in sorted(names, key=len, reverse=True)] + [_EQUITY_SELF]
        if result['subject_role'] == 'issuer'
        else [re.escape(normalize_entity(result['subject_text']))]
    )
    lead = r'(?:目前|现|现有|直接|间接|合计|累计|已|已经|仍|共|的|持有的|投资的)*'
    sentences = [part for part in re.split(r'[。；;]', quote) if re.search(object_, part)]
    for sentence in sentences:
        if result['subject_role'] == 'issuer':
            reported = re.findall(
                r'([^，,。；;：:“”"‘’]{1,100}?(?:公司|集团|银行))'
                r'(?:表示|公告称|称|指出|介绍)[:：]?',
                sentence,
            )
            if any(owner not in names and owner not in _SELF_NAMES for owner in reported):
                continue
        for subject_pattern in subject_patterns:
            left = '(?:' + subject_pattern + ')'
            location = r'(?:在[\u3400-\u9fffA-Za-z]{1,20})?'
            target_prefix = (
                r'(?:(?:境外|境内|匈牙利|新加坡|香港|美国|德国|英国)(?:公司)?)?(?:公司)?'
            )
            affiliate = r'(?:全资|控股|境外|境内|下属)*(?:子公司|附属公司)?'
            patterns = (
                left
                + lead
                + r'(?:持有|拥有)'
                + object_
                + r'(?:的)?(?:全部|部分)?(?:[-+]?\d[\d.,]*[%％]?的?)?(?:股权|股份|股本|表决权|出资份额)',
                left + lead + r'(?:持股于|控股|参股|控制|出资设立|投资设立)' + object_,
                left + lead + r'对' + object_ + r'(?:的)?(?:持股|出资|股权|表决权)',
                left + r'的?' + _EQUITY_ROLE + r'(?:包括|包含|有|为|是|：|:)?' + object_,
                object_ + r'(?:为|是|系|属于)' + left + r'的?' + _EQUITY_ROLE,
                object_
                + r'的(?:股权|股份|表决权)(?:全部|部分|均|主要|现|已)*(?:由|为)'
                + left
                + r'(?:持有|控制)',
                left
                + lead
                + location
                + r'(?:新设|设立|成立|投资设立|出资设立)'
                + affiliate
                + object_,
                left
                + lead
                + r'(?:与|和)[^，,。；;]{1,150}?(?:共同|合资)(?:投资|出资)?(?:设立|成立)'
                + affiliate
                + object_,
                left
                + lead
                + r'通过其?(?:全资|控股)?子公司[^，,。；;]{1,60}?(?:完成|已完成)对'
                + target_prefix
                + object_
                + r'的(?:收购|受让)',
            )
            if any(re.search(pattern, sentence) for pattern in patterns):
                return {'method': 'explicit_equity_prose', 'target_sentence': sentence}
            acquisition = re.search(
                left + lead + r'(?:收购完成|完成收购|完成受让|收购|受让)' + target_prefix + object_,
                sentence,
            )
            if acquisition and _equity_acquisition_target_tail(sentence[acquisition.end() :]):
                return {'method': 'explicit_equity_prose', 'target_sentence': sentence}
    if result['subject_role'] == 'issuer':
        path = unit.get('section_path', '')
        quote_start = result['unit_char_start']
        caption = (
            unit['text'][max(0, quote_start - 600) : quote_start]
            if type(quote_start) is int
            else ''
        )
        if (
            'major_subsidiaries' in _unit_topics(unit)
            and not _equity_owner_conflict([path] + caption.splitlines(), names)
            and any(
                re.search(r'^' + _EQUITY_ROLE + object_, sentence)
                and not (
                    result['fact_status'] == 'active'
                    and re.search(_EQUITY_DISPOSED + '|' + _EQUITY_FUTURE, sentence)
                )
                for sentence in sentences
            )
        ):
            return {'method': 'explicit_subsidiary_in_issuer_section'}
    return _equity_table_support(result, unit, names)
