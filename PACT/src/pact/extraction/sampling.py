"""Filter out empty forms and running headers before extracting facts."""

import re

_EMPTY = re.compile(
    r'^(?:不适用|适用|是|否|[\s□☑☐√✓✔■●○\ue000-\uf8ff:：;；.,，。()/（）\-–—])*$', re.UNICODE
)


_HEADING_PREFIX = re.compile(r'^(?:[（(]?[一二三四五六七八九十百零0-9]+[）).．、]\s*)+')


_CHECKED = r'[√☑✓✔■●\uf052\uf0fe]'


_POSITIVE_FORM = re.compile(_CHECKED + r'\s*(?:适用|是)(?![/／])')


_NEGATIVE_FORM = re.compile(_CHECKED + r'\s*(?:不适用|否)(?![/／])')


_REPORT_HEADER = re.compile(r'(?:20\d{2}\s*年\s*(?:年度)?报告(?:全文)?|ANNUAL\s*REPORT)', re.I)


_PAGE_LINE = re.compile(r'^(?:\d+\s*/\s*\d+|-\s*\d+\s*-|第\s*\d+\s*页)$')


_NAMED_TABLE_COMPANY = re.compile(
    r'股份有限公司|股份公司|有限责任公司|有限公司|集团公司|Co\.,?\s*Ltd|\bLLC\b', re.I
)


_TEMPLATE_HEADING = re.compile(
    r'(?:情况|说明|分析|信息|变动|变化|构成|原因|措施|事项|业务|模式|概况|简介|概述|综述|介绍|风险|优势|能力|计划|战略|规划|发展|趋势|前景|产能|产量|销量|储量|订单|资质|渠道|政策|建设|项目|研发|投入|人员|团队|成果|进展|合作|投资|资产|产品|材料|服务|客户|供应商|子公司|关联方|行业|领域|地区|地域|区域|市场|销售|采购|生产|经营|财务|指标|比例|占比|收入|成本|毛利率|费用|利润|金额|数量|名称|单位|币种|是否|适用|报告期|本期|上期|同期|年度)$'
)


_TABLE_HEADER = re.compile(
    r'^(?:产品|所属细分行业|所属细|分行业|主要上游原材料|主要下游应用领域|价格主要影响因素|价格主要影响|因素|公司名称|名称|变动原因|报告期内取得和处置子公司方式|对整体生产经营和业绩的影响)$'
)


_BUSINESS_STATEMENT = re.compile(
    r'(?:本公司|本集团|公司|集团|本期|报告期内|客户|产品|业务|收入|资产)'
    r'(?:主要|目前|已经|已|仍|持续)?(?:生产|销售|采购|提供|经营|从事|实现|达到|增长|下降|包括|为|有|位于)'
)


def _form_content_lines(text):
    """Retain page boundaries while identifying a company/header pair."""
    lines = []
    for page, part in enumerate(text.split('\f')):
        part = re.sub(r'(?im)^\s*P\s*\n\s*A\s*\n\s*G\s*\n\s*E\s*$', '', part)
        lines.extend((page, line.strip()) for line in part.splitlines() if line.strip())
    running = set()
    for index, (page, line) in enumerate(lines):
        if _REPORT_HEADER.search(line):
            running.add(index)
            if index:
                previous_page, previous = lines[index - 1]
                if (
                    previous_page == page
                    and _NAMED_TABLE_COMPANY.search(previous)
                    and len(previous) < 100
                    and not re.search(r'[。；;!?！？]', previous)
                ):
                    running.add(index - 1)
            for neighbor in (index - 1, index + 1):
                if 0 <= neighbor < len(lines) and re.fullmatch(r'\d{1,4}', lines[neighbor][1]):
                    running.add(neighbor)
        if _PAGE_LINE.fullmatch(line) or re.fullmatch(r'PAGE', line, re.I):
            running.add(index)
    return [line for index, (_, line) in enumerate(lines) if index not in running]


def is_substantive(text: str) -> bool:
    """Classify the unit without modifying the text used for evidence offsets."""
    if not text.strip() or _EMPTY.fullmatch(text):
        return False
    lines = _form_content_lines(text)
    forms = [
        line
        for line in lines
        if _EMPTY.fullmatch(line) and ('适用' in line or '是' in line or '否' in line)
    ]
    if not forms:
        return bool(lines)
    positive = any(_POSITIVE_FORM.search(line) for line in forms)
    only_negative = not positive and any(_NEGATIVE_FORM.search(line) for line in forms)
    cells = []
    for line in lines:
        if _EMPTY.fullmatch(line):
            continue
        content = _HEADING_PREFIX.sub('', line).strip(' .．')
        if not content:
            continue
        if re.search(r'[。；;!?！？]', content):
            return True
        numeric = re.sub(r'(?:19|20)\d{2}\s*(?:年度|年)', '', content)
        template = bool(_TEMPLATE_HEADING.search(content) or _TABLE_HEADER.fullmatch(content))
        if template:
            numeric = re.sub(
                r'\d+(?:\.\d+)?\s*[%％](?:以上|以下|及以上|及以下)?|前\s*[一二三四五六七八九十0-9]+\s*(?:大|名)?|第\s*[一二三四五六七八九十0-9]+\s*号',
                '',
                numeric,
            )
        if re.search(r'\d|[一二三四五六七八九十百千万亿]+(?:元|吨|台|件|家|人|%)', numeric):
            return True
        if not only_negative and _NAMED_TABLE_COMPANY.search(content):
            return True
        if not re.search(r'(?:情况|说明|分析|信息|原因)$', content) and _BUSINESS_STATEMENT.search(
            content
        ):
            return True
        if not template:
            cells.append(content)
    return not only_negative and len(cells) >= (2 if positive else 4)
