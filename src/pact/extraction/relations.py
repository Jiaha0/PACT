"""Resolve subject roles, supported trade relations and ambiguous object mentions."""

from __future__ import annotations

import re

from pact.extraction.evidence import (
    _HISTORICAL,
    _SELF_NAMES,
    _UNCERTAIN,
    _specific_company,
    _trade_support,
    normalize_entity,
)
from pact.extraction.schema import _unit_topics


def _compact_with_positions(text):
    positions = [index for index, character in enumerate(text) if not character.isspace()]
    return ''.join(text[index] for index in positions), positions


def _entity_spans(entity, text):
    """Locate entity characters through PDF whitespace only; quote stays intact."""
    needle = ''.join(character for character in entity if not character.isspace())
    compact, positions = _compact_with_positions(text)
    if not needle:
        return []
    result, cursor = [], 0
    while (found := compact.find(needle, cursor)) >= 0:
        result.append((positions[found], positions[found + len(needle) - 1] + 1))
        cursor = found + 1
    return result


_ANONYMOUS_V2 = re.compile(
    r'^(?:第[一二三四五六七八九十百0-9]+名(?:客户|供应商)?|'
    r'(?:客户|供应商|单位|公司|企业|关联方|集团|对象)[a-z0-9一二三四五六七八九十甲乙丙丁戊己庚辛壬癸]+|'
    r'前[一二三四五六七八九十0-9]+(?:大|名).*(?:客户|供应商).*)$'
)


_SELF_PREFIX_EXCLUSIONS = (
    '子',
    '孙',
    '母',
    '分',
    '外',
    '他',
    '各',
    '某',
    '该',
    '参股',
    '控股',
    '联营',
    '合营',
    '关联',
    '目标',
    '标的',
    '对手',
    '客户',
    '上述',
    '其他',
    '其它',
    '同业',
    '同行',
    '下游',
    '上游',
    '竞争',
    '友商',
    '有限',
    '股份',
    '责任',
    '集团',
    '证券',
    '基金',
    '期货',
    '保险',
    '信托',
    '财务',
    '租赁',
    '银行',
    '供应商',
    '被投资',
)


_SELF_REFERENCE = re.compile(
    r'本公司|本集团|本行|本企业|本院|本所|我公司|我集团|我行|'
    + ''.join('(?<!' + prefix + ')' for prefix in _SELF_PREFIX_EXCLUSIONS)
    + r'(?:公司(?!名称|类型|简称|代码)|集团|我们)'
)


_SUMMARY_NAME = re.compile(r'^(?:合计|小计|总计|总计金额|汇总|其他|其余|合并)(?:[（(].*[)）])?$')


_ACTOR_ROLE = (
    r'(?:(?:全资|控股|参股|重要|主要|下属)?(?:子公司|孙公司|母公司|分公司|'
    r'参股公司|关联公司|联营公司|合营公司|目标公司|标的公司|对手方|竞争对手|友商|客户|供应商))+'
)


_ACTOR_LEGAL_SUFFIX = (
    r'(?:股份有限公司|股份公司|有限责任公司|有限公司|集团公司|农村商业银行|商业银行|合伙企业)'
)


_ACTOR_NAME_CHARS = r'[\u3400-\u9fffA-Za-z0-9（）()·&.]'


_BUSINESS_PREDICATE = re.compile(
    r'的主营业务(?:为|是)|主要产品|主营|生产|销售|提供|采购|使用|经营|从事|开展|供应|供货|向|从|对|在|为|产品'
)


_ACTOR_BOUNDARY = r'(?=$|也|亦|目前|正在|已经|已|计划|拟|主要|主营|的|生产|销售|提供|采购|使用|经营|从事|开展|供应|供货|向|从|对|在|产品|成立|注册|设立|位于|为|是|拥有)'


_LEGAL_ACTOR = re.compile(
    r'^(' + _ACTOR_NAME_CHARS + r'{1,100}?' + _ACTOR_LEGAL_SUFFIX + r')' + _ACTOR_BOUNDARY
)


_ROLE_ACTOR = re.compile(
    r'^' + _ACTOR_ROLE + r'(' + _ACTOR_NAME_CHARS + r'{1,60}?)' + _ACTOR_BOUNDARY
)


_SHORT_ACTOR = re.compile(
    r'^(' + _ACTOR_NAME_CHARS + r'{1,12}?(?:公司|集团|银行))' + _ACTOR_BOUNDARY
)


_NON_NAME_PREFIX = re.compile(
    r'了|的|是|系|从而|进而|同时|助力|提升|完善|彰显|推动|促进|支持|帮助|带动|有利于|导致|使得|'
    r'生产|销售|提供|采购|使用|经营|从事|开展|供应|供货|报告期|目前|当前|期间|截至|业务情况|'
    r'^也为|^(?:为|对|使|及|或|与|和|也)(?:公司|集团|银行)?$'
)


_ACTOR_PREAMBLE = re.compile(
    r'^(?:(?:报告期内|报告期|当前|目前|本期|期内|期间|期末|截至目前)|\d+)+'
)


_ACTOR_POSSESSIVE = re.compile(
    r'^(?:\(?(?:本公司|公司|本集团|集团)\)?的?)?(?=' + _ACTOR_ROLE + r')'
)


_INHERITED_ACTION = re.compile(
    r'^(?:其|该公司|该子公司|该企业|该客户|该供应商)?(?:的)?'
    r'(?:也|亦|目前|正在|已经|已|计划|拟|仍|继续|主要|同时|并且|并|则|将|现|积极|进一步|重点|持续)*'
    + r'(?:'
    + _BUSINESS_PREDICATE.pattern
    + r')'
)


_ISSUER_SECTIONS = re.compile(
    r'公司(?:所)?从事|主要业务|主要产品|经营模式|业务综述|业务回顾|公司金融|零售金融|个人金融|投资银行|县域金融|金融市场|分行业|研发|核心竞争力|发展战略|经营计划|产业发展|所处行业|境外资产|主营业务|经营情况|业务情况|经营业务|分产品|分地区|收入|成本|主要销售客户|主要客户|主要供应商|前[五5].*(?:客户|供应商)'
)


def _named_company(text):
    name = normalize_entity(text)
    return (
        _specific_company(text)
        and not _SUMMARY_NAME.fullmatch(name)
        and not _ANONYMOUS_V2.fullmatch(name)
        and not re.search(
            r'某|知名|头部|领先.*(?:企业|厂商|车企|客户|供应商|公司)(?:之一|等)?$', name
        )
    )


def _clause_actor(clause, issuer_names):
    """Return an explicit actor and its end; bare 公司 is never a proper name."""
    head = _ACTOR_PREAMBLE.sub('', clause)
    head = _ACTOR_POSSESSIVE.sub('', head)
    offset = len(clause) - len(head)
    if re.match(r'^(?:其|该公司|该子公司|该企业|该客户|该供应商)', head):
        return None, 0
    role = _ROLE_ACTOR.match(head)
    legal = _LEGAL_ACTOR.match(head)
    short = _SHORT_ACTOR.match(head)
    match = role or legal or short
    if match:
        actor = match.group(1)
        proper_suffix = re.search(_ACTOR_LEGAL_SUFFIX + r'$', actor)
        if (proper_suffix or not _NON_NAME_PREFIX.search(actor)) and not re.fullmatch(
            r'\d+(?:公司|集团|银行)', actor
        ):
            return actor, offset + match.end()
    for name in sorted(issuer_names, key=len, reverse=True):
        if head.startswith(name):
            return name, offset + len(name)
    self_match = _SELF_REFERENCE.match(head)
    if self_match:
        return self_match.group(), offset + self_match.end()
    return None, 0


def _other_actor(quote, object_, issuer_names):
    """Track a sentence's speaker/topic across quotes and omitted subjects."""
    lines = []
    for line in quote.replace('\f', '\n\f\n').split('\n'):
        stripped = line.strip(' \t\r')
        if not stripped or re.fullmatch(r'\d+\s*/\s*\d+|-\s*\d+\s*-|第\s*\d+\s*页', stripped):
            continue
        if re.search(r'20\d{2}\s*年\s*(?:年度)?报告|ANNUAL\s*REPORT', stripped, re.I):
            continue
        if re.match(r'^[（(]?[一二三四五六七八九十0-9]+[）).、]', stripped) and not re.search(
            r'公司.*(?:生产|销售|提供|采购|经营|从事)', stripped
        ):
            continue
        if re.fullmatch(r'(?:公司)?(?:所?从事)?的?业务情况', normalize_entity(stripped)):
            continue
        lines.append(stripped)
    target = normalize_entity(object_)
    other = None
    for sentence in re.split(r'[。；;\f]', '\n'.join(lines)):
        topic = None
        for clause in re.split(r'[，,：:]|表示|指出|介绍|称', normalize_entity(sentence)):
            actor, end = _clause_actor(clause, issuer_names)
            if actor:
                topic = actor
            body = clause[end:]
            action = _BUSINESS_PREDICATE.search(body) if actor else _INHERITED_ACTION.match(body)
            if topic and action and target in body[action.end() :]:
                if topic in issuer_names or topic in _SELF_NAMES:
                    return None
                other = topic
    return other


def _role_owner_conflict(context, issuer_names):
    """The latest explicit owner of a customer/supplier block must be the issuer.

    Generic captions inherit the source report. Explicit subsidiary/third-party
    captions do not. The caller provides the local table caption or one sentence,
    not a whole report whose other sections could describe unrelated companies.
    """
    owners = []
    pattern = re.compile(
        r'([\u3400-\u9fffA-Za-z0-9（）()·&.]{0,90}?(?:公司|集团|银行))'
        r'(?:的)?(?:主要|销售|前[一二三四五六七八九十0-9]+(?:大|名)?)*(?:客户|供应商)'
    )
    lines = re.split(r'[\n。；;]', context)
    for index, line in enumerate(lines):
        if index and re.match(r'^\s*(?:股份有限公司|有限责任公司|有限公司|公司)', line):
            line = lines[index - 1] + line
        for found in pattern.finditer(normalize_entity(line)):
            owner = re.sub(r'^(?:[a-z][.、])?(?:报告期内|报告期|其中|本报告)?', '', found.group(1))
            for issuer_name in sorted(issuer_names | _SELF_NAMES, key=len, reverse=True):
                if owner.endswith(('为' + issuer_name, '是' + issuer_name)):
                    owner = issuer_name
                    break
            if '子公司' in owner or '该公司' in owner:
                owners.append(False)
            else:
                owners.append(owner in issuer_names or owner in _SELF_NAMES)
    return bool(owners and not owners[-1])


def _issuer_scope(unit, quote, issuer_names):
    scope_text = re.sub(
        r'主要子公司及对公司净利润影响达[0-9.]+%以上的参股公司情况', '', normalize_entity(quote)
    )
    if _SELF_REFERENCE.search(scope_text) or any(
        _entity_spans(name, quote) for name in issuer_names
    ):
        return True
    path = unit.get('section_path', '')
    return bool(
        _unit_topics(unit)
        and _ISSUER_SECTIONS.search(normalize_entity(path))
        and not re.search(r'(?:子公司|关联公司).*(?:主营|业务|产品|经营)', normalize_entity(path))
    )


def _direction_label(text):
    compact = normalize_entity(text)
    customer = bool(re.search(r'(?:前[五5](?:大|名)?|主要(?:销售)?)?客户', compact))
    supplier = '供应商' in compact
    if customer == supplier:
        return None
    return 'customer' if customer else 'supplier'


def _table_role(unit, result, counterparty, issuer_names):
    """Use the local name-column header and a numeric row, never a mixed title."""
    if not _named_company(counterparty):
        return None
    text = unit['text']
    quote_start, quote_end = result['unit_char_start'], result['unit_char_end']
    if type(quote_start) is not int or type(quote_end) is not int:
        return None
    compact, positions = _compact_with_positions(text)
    headers = []
    for match in re.finditer(r'客户名称|供应商名称', compact):
        start, end = positions[match.start()], positions[match.end() - 1] + 1
        line_start, line_end = text.rfind('\n', 0, start) + 1, text.find('\n', end)
        line = text[line_start : line_end if line_end >= 0 else len(text)]
        if _direction_label(line) is not None:
            headers.append((start, end, 'customer' if match.group() == '客户名称' else 'supplier'))
    for start, end in _entity_spans(counterparty, text):
        if not quote_start <= start < end <= quote_end:
            continue
        prefix = text[text.rfind('\n', 0, start) + 1 : start].strip()
        if prefix and not re.fullmatch(r'[（(\[]?\d{1,2}[）)\].、]?', prefix):
            continue
        if not re.match(
            r'^\s*(?:[（(][^）)\n]{1,50}[）)])?\s*[-+]?\d[\d,.]*(?:%|％)?', text[end : end + 120]
        ):
            continue
        preceding = [header for header in headers if header[1] <= start]
        if preceding:
            left, right, role = preceding[-1]
            local_caption = text[max(0, left - 260) : right]
            if _role_owner_conflict(local_caption, issuer_names) or _role_owner_conflict(
                unit.get('section_path', ''), issuer_names
            ):
                continue
            between = text[right:start]
            if re.search(
                r'(?m)^\s*(?:合计|小计|总计|总计金额|汇总|其他|其余|合并|项目(?:名称)?|科目|被投资单位)\s*$',
                between,
            ):
                continue
            amount_word = '销售' if role == 'customer' else '采购'
            header_window = text[right : min(start, right + 180)]
            if amount_word not in normalize_entity(header_window):
                continue
            return {
                'role': role,
                'method': 'statutory_table_name_column',
                'unit_char_start': left,
                'unit_char_end': min(start, right + 180),
                'quote': text[left : min(start, right + 180)],
            }
        role = _direction_label(unit.get('section_path', ''))
        path = normalize_entity(unit.get('section_path', ''))
        if (
            role
            and not _role_owner_conflict(path, issuer_names)
            and re.search(r'前[五5](?:大|名)?(?:客户|供应商)|主要(?:销售)?客户|主要供应商', path)
        ):
            return {
                'role': role,
                'method': 'statutory_table_section',
                'section_path': unit['section_path'],
            }
    return None


def _compound_role(quote, counterparty, issuer_names):
    """Explicit named customer/supplier prose, including coordinated long names."""
    if not _named_company(counterparty):
        return None
    blocks = []
    current = []
    for line in quote.splitlines():
        value = normalize_entity(line)
        is_number = bool(re.fullmatch(r'[\d\s.,%％+\-()（）/]+', value))
        is_total = bool(
            re.match(
                r'^(?:合计|小计|总计|总计金额|汇总)(?:[（(].*[)）])?(?:[\d\s.,%％+\-()（）/]*$)',
                value,
            )
        )
        is_checkbox = bool(
            re.fullmatch(r'(?:适用|不适用|是|否|[□☑☐√✓✔■●○\ue000-\uf8ff\s])*', value)
        )
        if is_number or is_total or is_checkbox:
            if current:
                blocks.append(normalize_entity('\n'.join(current)))
                current = []
        else:
            current.append(line)
    if current:
        blocks.append(normalize_entity('\n'.join(current)))
    name = re.escape(normalize_entity(counterparty))
    for sentence in (s for block in blocks for s in re.split(r'[。；;]', block)):
        if not re.search(name, sentence):
            continue
        if _role_owner_conflict(sentence, issuer_names):
            continue
        for label, role in (('客户', 'customer'), ('供应商', 'supplier')):
            if re.search(
                label + r'[^。；;]*' + name + r'[^。；;]*(?:为|是)[^。；;]*' + label, sentence
            ):
                return {'role': role, 'method': 'named_role_compound'}
            if re.search(
                r'(?:本公司|公司|本集团|集团|主要)(?:的)?(?:主要)?'
                + label
                + r'(?:包括|包含|有|为|是|：|:)[^。；;]*'
                + name,
                sentence,
            ):
                return {'role': role, 'method': 'named_role_list'}
            if re.search(
                name + r'(?:为|是)(?:本公司|公司|本集团|集团)的?(?:主要|重要|核心)?' + label,
                sentence,
            ):
                return {'role': role, 'method': 'named_role_predicate'}
    return None


def _target_negated(quote, counterparty):
    text, name = normalize_entity(quote), re.escape(normalize_entity(counterparty))
    negative = r'(?:不存在|从未|并未|没有|未曾|未|不再|不)'
    verbs = r'(?:供货|供应|采购|销售|购买|交易|提供)(?!比例|占比|额|金额|总额)'
    patterns = (
        negative + r'(?:曾|直接)?(?:向|从|对|为)' + name + r'[^，。；;]{0,30}' + verbs,
        r'(?:向|从|对|为)' + name + negative + r'[^，。；;]{0,20}' + verbs,
        negative + r'(?:与|和)' + name + r'(?:发生|建立|存在)?[^，。；;]{0,20}' + verbs,
        negative + verbs + name,
        r'(?:与|和)' + name + r'(?:没有|无|不存在)(?:任何)?' + verbs,
        name
        + r'(?:已|已经)?(?:并非|不是|不再是|不再为)(?:本公司|公司|本集团|集团)?的?(?:主要|重要)?(?:客户|供应商)',
    )
    return any(re.search(pattern, text) for pattern in patterns)


def _issuer_mentions(quote, names):
    matches = [name for name in names if _entity_spans(name, quote)]
    matches.extend(match.group() for match in _SELF_REFERENCE.finditer(normalize_entity(quote)))
    return list(dict.fromkeys(matches))


def _direct_trade(quote, subject, object_, relation, issuer_names, subject_issuer, object_issuer):
    subjects = _issuer_mentions(quote, issuer_names) if subject_issuer else [subject]
    objects = _issuer_mentions(quote, issuer_names) if object_issuer else [object_]
    compact = normalize_entity(quote)
    for left in subjects:
        for right in objects:
            if _trade_support(compact, normalize_entity(left), normalize_entity(right), relation):
                return True
    return False


def check_relations(result, unit, issuer):
    schema, grounding = [], []
    subject, object_, quote, role, relation = (
        result[key]
        for key in (
            'subject_text',
            'object_text',
            'evidence_quote',
            'subject_role',
            'relation_type',
        )
    )
    names = [name for name in issuer.get('names', []) if isinstance(name, str) and name]
    normalized_names = {normalize_entity(name) for name in names}
    subject_issuer = role == 'issuer'
    object_issuer = (
        relation in ('supplies_to', 'purchases_from')
        and not subject_issuer
        and (normalize_entity(object_) in normalized_names or object_ in _SELF_NAMES)
    )
    subject_spans, object_spans = _entity_spans(subject, quote), _entity_spans(object_, quote)
    result.update(
        normalized_subject=normalize_entity(subject),
        normalized_object=normalize_entity(object_),
        subject_key=issuer['company_key']
        if subject_issuer
        else 'named:' + normalize_entity(subject),
        entity_evidence={
            'subject_quote_spans': [list(span) for span in subject_spans],
            'object_quote_spans': [list(span) for span in object_spans],
        },
    )
    if subject_issuer:
        if normalize_entity(subject) not in normalized_names and subject not in _SELF_NAMES:
            schema.append('issuer_name_not_supported')
        if not subject_spans and not _issuer_scope(unit, quote, names):
            grounding.append('issuer_section_not_supported')
        if _other_actor(quote, object_, normalized_names):
            grounding.append('issuer_is_not_explicit_subject')
        result['subject_binding'] = {
            'method': 'verified_report_issuer',
            'section_path': unit.get('section_path', ''),
            'company_key': issuer['company_key'],
        }
    else:
        if not _named_company(subject):
            schema.append('anonymous_subject')
        if not subject_spans:
            grounding.append('subject_not_in_quote')
        if role == 'named_subsidiary_or_affiliate':
            text, name = normalize_entity(unit['text']), re.escape(normalize_entity(subject))
            bound = re.search(
                r'(?:子公司|附属公司|关联公司|参股公司|控股公司)'
                + name
                + r'|'
                + name
                + r'(?:为|是)(?:本公司|本集团|公司|集团)的(?:全资|控股|参股|联营|合营)?(?:子公司|附属公司|关联公司)',
                text,
            )
            if not bound and 'major_subsidiaries' not in _unit_topics(unit):
                grounding.append('affiliate_role_not_supported')
    if not object_spans and not object_issuer:
        grounding.append('object_not_in_quote')
    if relation in ('supplies_to', 'purchases_from'):
        if (not subject_issuer and not _named_company(subject)) or (
            not object_issuer and not _named_company(object_)
        ):
            schema.append('anonymous_counterparty')
        if not subject_issuer and not object_issuer and (not subject_spans or not object_spans):
            grounding.append('trade_names_not_in_quote')
        counterpart = object_ if subject_issuer else subject
        role_evidence = None
        if subject_issuer or object_issuer:
            role_evidence = _table_role(
                unit, result, counterpart, normalized_names
            ) or _compound_role(quote, counterpart, normalized_names)
        desired_role = (
            ('customer' if relation == 'supplies_to' else 'supplier')
            if subject_issuer
            else ('supplier' if relation == 'supplies_to' else 'customer')
        )
        direct = _direct_trade(
            quote, subject, object_, relation, names, subject_issuer, object_issuer
        )
        inverse = 'purchases_from' if relation == 'supplies_to' else 'supplies_to'
        if _target_negated(quote, counterpart):
            grounding.append('negated_trade')
        elif role_evidence and role_evidence['role'] != desired_role:
            grounding.append('trade_direction_not_supported')
        elif not direct and not role_evidence:
            grounding.append(
                'trade_direction_not_supported'
                if _direct_trade(
                    quote, subject, object_, inverse, names, subject_issuer, object_issuer
                )
                else 'cooccurrence_or_no_explicit_trade'
            )
        if role_evidence:
            result['trade_evidence'] = role_evidence
        elif direct:
            result['trade_evidence'] = {'method': 'explicit_directed_prose'}
        if role == 'named_counterparty' and not role_evidence and not (object_issuer and direct):
            bound = re.search(
                r'(?:客户|供应商)(?:包括|有|为|是|：|:)?' + re.escape(normalize_entity(subject)),
                normalize_entity(unit['text']),
            )
            if not bound:
                grounding.append('counterparty_role_not_supported')
    elif role == 'named_counterparty':
        name = re.escape(normalize_entity(subject))
        if not re.search(
            r'(?:客户|供应商)(?:包括|有|为|是|：|:)?' + name, normalize_entity(unit['text'])
        ):
            grounding.append('counterparty_role_not_supported')
    local = '。'.join(
        part
        for part in re.split(r'[。；;]', normalize_entity(quote))
        if normalize_entity(object_) in part
    )
    if result['fact_status'] == 'active' and _HISTORICAL.search(local):
        grounding.append('status_conflicts_with_termination')
    elif result['fact_status'] == 'active' and _UNCERTAIN.search(local):
        grounding.append('status_conflicts_with_uncertainty')
    return schema, grounding


ACCOUNTING_COST_ITEMS = frozenset(
    (
        '人工',
        '直接人工',
        '人工成本',
        '人工费用',
        '职工薪酬',
        '工资薪酬',
        '工资及福利',
        '折旧',
        '折旧费',
        '摊销',
        '折旧及摊销',
        '制造费用',
        '管理费用',
        '销售费用',
        '财务费用',
        '研发费用',
        '税费',
        '税金及附加',
        '运费',
        '运输费',
        '物流费',
        '仓储费',
        '装卸费',
        '租赁费',
        '房租',
        '租金',
        '物业费',
        '保险费',
        '劳务费',
        '加工费',
        '委外加工费',
        '外协加工费',
        '外包费',
        '差旅费',
        '办公费',
        '广告费',
        '宣传费',
        '业务招待费',
        '衍生业务成本',
        '营业成本',
        '主营业务成本',
        '其他成本',
        '其他费用',
        '水电费',
        '水电暖费',
        '动力费用',
        '能源费用',
        '直接材料',
        '原材料',
        '原辅材料',
        '主要原材料',
        '辅助材料',
        '材料成本',
        '材料费',
        '物料成本',
        '其他材料',
        '燃料动力',
        '其他',
    )
)


_EQUITY_ROLE = r'(?:全资|控股|参股|直接|间接|主要|重要|下属|境内|境外)*(?:子公司|附属公司|附属企业|联营公司|合营公司|参股公司|控股公司|子企业)'


_EQUITY_SELF = (
    r'本公司|本集团|本行|本企业|本院|本所|我公司|我集团|我行|'
    r'(?<![\u3400-\u9fffA-Za-z0-9])(?:公司|集团|我们)'
)


_NUMBER_LITERAL = re.compile(r'(?<![\d.])[-+]?(?:\d{1,3}(?:[,，]\d{3})+|\d+)(?:\.\d+)?(?![\d.])')


_EQUITY_NAME_HEADER = re.compile(
    r'控股子公司名称|主要子公司名称|参股公司名称|子公司全称|子公司名称|公司全称|'
    r'被投资单位名称|被投资单位|单位名称|公司名称|企业名称'
)


_EQUITY_COLUMN = re.compile(
    r'公司类型|业务性质|主营业务|主要业务|注册资本|持股比例|拥有股权比例|总资产|表决权比例'
)


_EQUITY_TABLE_SIGNAL = re.compile(r'子公司|附属公司|联营|合营|参股|持股|股权|表决权|出资比例|控股')


_EQUITY_TABLE_END = re.compile(
    r'(?m)^\s*(?:(?:合计|小计|总计|汇总|其他|其余|合并)(?:\s|[（(]|$)|'
    r'注\s*[:：（(]|(?:主要控股参股|主要控股|主要|控股|参股)?(?:子)?公司情况说明|其他说明|报告期内取得和处置子公司的情况|'
    r'[（(][一二三四五六七八九十0-9]+[）)]\s*公司控制的结构化主体)'
)


_EQUITY_ACQUIRED = (
    r'(?:新投资成立|新增投资设立|投资设立|发起设立|共同设立|新设成立|新设|设立|成立|收购|增资)'
)


_EQUITY_DISPOSED = r'(?:注销|转让|出售|处置|清算|吸收合并)'


_EQUITY_FUTURE = r'(?:拟|拟议|计划|将|尚未|正在筹划|拟通过)'
