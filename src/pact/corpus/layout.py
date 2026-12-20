"""Recognize headings, financial tables and boundaries between evidence units."""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left, bisect_right

SECTION_DEFAULTS = {
    "top_heading_pattern": r"^(?:第[一二三四五六七八九十百零〇两0-9]+[节章]|[0-9]{1,2}[.．](?![0-9]))\s*(?P<title>[^\n]{0,100})$",
    "mda_title_pattern": r"管理层讨论与分析|经营情况讨论与分析|经营情况回顾|讨论与分析|业务回顾|业务概要|业务综述",
    "profile_title_pattern": r"公司(?:简介|概况|基本情况|信息)|企業概況",
    "important_title_pattern": r"重要事项|主要控股参股公司|董事会报告|行业情况|经营地区|主要客户[与及和]供应商|主要子公司",
    "boundary_title_pattern": r"释义|重要提示|公司简介和主要财务指标|公司基本情况简介|财务概要|财务报告|财务报表|财务报表及审计报告|公司治理|环境与社会责任|重要事项|股份变动及股东情况|优先股相关情况|债券相关情况|股本及股东情况|备查文件目录",
    "subheading_pattern": r"^(?:[一二三四五六七八九十百]+[、．.]|[（(][一二三四五六七八九十百0-9]+[)）][.．、]?|[0-9]{1,2}(?:\.[0-9]{1,2})+[、．. ]?|[0-9]{1,2}[、．.])\s*\S.{0,100}$",
}


TOPIC_DEFAULTS = {
    "main_business_and_products": r"主要业务|主营业务|从事的业务|业务概要|业务概述|业务综述|业务模式|产品|服务|经营模式|经营范围|经营业务",
    "industry": r"行业|产业|经济金融及监管环境",
    "operating_regions": r"地区|区域|地域|境内外|国内外|海外|境外|地域分布",
    "major_customers_and_suppliers": r"主要(?:销售)?客户|前[五5][大名]?客户|主要供应商|前[五5][大名]?供应商|客户和供应商|客户及供应商",
    "major_subsidiaries": r"主要.*(?:子公司|参股公司|控股公司)|主要控股参股|子公司.*分析",
}


SECTION_V3_DEFAULTS = {
    **SECTION_DEFAULTS,
    "top_heading_pattern": r"^(?:第[一二三四五六七八九十百零〇两0-9]+[节章]|[0-9]{1,2}[.．](?![0-9])|[一二三四五六七八九十]{1,3}、|(?:0[1-9]|1[0-2])\s+)\s*(?P<title>[^\n]{0,100})$",
    "mda_title_pattern": r"管理层讨论[与及和]分析|经营情况讨论[与及和]分析|经营情况回顾|讨论[与及和]分析|业务回顾|业务概要|业务综述",
    "boundary_title_pattern": SECTION_DEFAULTS["boundary_title_pattern"]
    + r"|审计报告|公司治理(?:、环境和社会)?(?:暨企业管治报告|报告)?|按(?:中国|国际)会计准则编制的财务报表|董事会报告[和及]重要事项",
    "subheading_pattern": r"^(?:[一二三四五六七八九十百]+[、．.]|[（(][一二三四五六七八九十百0-9]+[)）][.．、]?|[1-9][0-9]?(?:\.[1-9][0-9]?)+(?:[、．]\s*|\s+)(?=[\u4e00-\u9fffA-Za-z（(《“])|[0-9]{1,2}[、．.](?![0-9]))\s*\S.{0,100}$",
}


SECTION_V4_DEFAULTS = {
    **SECTION_V3_DEFAULTS,
    "top_heading_pattern": SECTION_V3_DEFAULTS["top_heading_pattern"].replace(
        "[节章]|", "[节章][/\\s]*|"
    ),
    "mda_title_pattern": r"(?:管理层|经营层|经营管理|经营情况)?(?:讨论|研讨)[与及和]分析|经营情况回顾|经营业绩(?:回顾[与及和]分析)?|业绩回顾|业务回顾|业务概要|业务概览|业务综述|报告期内公司所?从事的主要业务.*|报告期内公司所处行业[的]?情况",
    "important_title_pattern": SECTION_V3_DEFAULTS["important_title_pattern"]
    + r"|(?:其他)?重要事项|董事会报告书?",
    "boundary_title_pattern": SECTION_V3_DEFAULTS["boundary_title_pattern"]
    + r"|公司治理(?:的?(?:相关|基本)?(?:情况|状况)(?:说明)?)?|证券公司信息披露|备查文件|(?:重要提示[、和及]?)?(?:目录[、和及]?)?释义|致股东|财务摘要|董事长(?:致辞|报告书?)|行长致辞|监事会报告书?|可持续发展报告|企业管治报告",
}


_LEADER = re.compile(r"(?:\.[ \t]*){3,}|…{2,}|[·•．]{3,}")


_CHAPTER = re.compile(r"^第[一二三四五六七八九十百零〇两0-9]+[节章]")


_PREFIX_ONLY = re.compile(
    r"(?:第[一二三四五六七八九十百零〇两0-9]+[节章]|[一二三四五六七八九十百]+[、．.]|[（(][一二三四五六七八九十百0-9]+[)）][.．、]?|[0-9]{1,2}(?:\.[0-9]{1,2})+[.．、]?|[0-9]{1,2}[.．、])\s*$"
)


_LABEL = re.compile(
    r"^(?:第[一二三四五六七八九十百零〇两0-9]+[节章]|[一二三四五六七八九十百]+[、．.]|[（(][一二三四五六七八九十百0-9]+[)）][.．、]?|[0-9]{1,2}(?:\.[0-9]{1,2})+[.．、]?|[0-9]{1,2}[.．、])\s*"
)


_SENTENCE_END = re.compile(r"[。！？!?](?:\s*[”’\"'」』）》】])*|(?<![0-9A-Za-z])\.(?=\s|$)")


_CLOSING_END = re.compile(r"[。！？!?](?:\s*[”’\"'」』）》】])*$")


_PREFIX_ONLY_V3 = re.compile(
    r"(?:第[一二三四五六七八九十百零〇两0-9]+[节章]|[一二三四五六七八九十百]+[、．.]|[（(][一二三四五六七八九十百0-9]+[)）][.．、]?|[0-9]{1,2}[.．、])\s*$"
)


_FINANCIAL_HEADER = re.compile(
    r"财务报表附注|未经审计财务报表|合并及公司.*表|合并(?:现金流量|资产负债|利润)表"
)


_FINANCIAL_TOP = re.compile(r"财务报告|财务报表|审计报告")


_ACCOUNTING_TITLE = re.compile(r"会计准则|会计师事务所")


_TWO_DECIMAL_TOKEN = re.compile(r"^[+-]?[0-9]+\.[0-9]{2}(?![0-9.])")


def _normal(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def _bare(text):
    return _LABEL.sub("", " ".join(text.split())).strip()


def _valid_title(text, limit=120):
    text = text.strip()
    return bool(
        text
        and len(text) <= limit
        and not _LEADER.search(text)
        and not re.search(r"[。！？!?；;]", text)
        and re.search(r"[A-Za-z\u4e00-\u9fff]", _bare(text))
    )


def _page_range(pages, start, end):
    """Assign only pages containing actual characters, not separator whitespace."""
    starts = [page["char_start"] for page in pages]
    ends = [page["char_end"] for page in pages]
    first = min(len(pages) - 1, bisect_right(ends, start))
    last = max(first, bisect_left(starts, end) - 1)
    return pages[first]["page_number"], pages[last]["page_number"]


def _lines(text, pages):
    result = []
    for page in pages:
        position = page["char_start"]
        for raw in text[position : page["char_end"]].splitlines(keepends=True):
            line = raw.rstrip("\r\n")
            if line.strip():
                leading = len(line) - len(line.lstrip())
                trailing = len(line.rstrip())
                result.append(
                    {
                        "start": position + leading,
                        "end": position + trailing,
                        "text": line.strip(),
                        "page": page["page_number"],
                    }
                )
            position += len(raw)
    return result


def _combined(lines, index, text, prefix_only=_PREFIX_ONLY):
    """Titles whose ordinal is on its own line retain the complete raw span."""
    line = lines[index]
    if prefix_only.fullmatch(line["text"]) and index + 1 < len(lines):
        following = lines[index + 1]
        if line["page"] == following["page"]:
            return {**line, "end": following["end"], "text": text[line["start"] : following["end"]]}
    return line


def _bare_v3(title):
    title = re.sub(r"^(?:0[1-9]|1[0-2])\s+", "", title.strip())
    return _normal(_bare(title))


def _two_decimal_token(title):
    return bool(_TWO_DECIMAL_TOKEN.match(unicodedata.normalize("NFKC", title.strip())))


def _v3_toc_lines(lines):
    """Keep a split directory title and its ordinal out of heading evidence."""
    excluded = set()
    for index, line in enumerate(lines):
        if not _LEADER.search(line["text"]):
            continue
        excluded.add(line["start"])
        if re.fullmatch(r"[.．·•…\s]+[0-9]*", line["text"]) and index:
            previous = lines[index - 1]
            if _valid_title(previous["text"]) or _PREFIX_ONLY_V3.fullmatch(previous["text"]):
                excluded.add(previous["start"])
                if index > 1 and _PREFIX_ONLY_V3.fullmatch(lines[index - 2]["text"]):
                    excluded.add(lines[index - 2]["start"])
    return excluded


def _v3_financial_pages(lines_by_page, page_count):
    occurrences = {}
    for number, items in lines_by_page.items():
        for line in items[:8]:
            if _FINANCIAL_HEADER.search(line["text"]):
                occurrences.setdefault(_normal(line["text"]), set()).add(number)
    global_headers = {
        title for title, numbers in occurrences.items() if len(numbers) > page_count * 0.2
    }
    pages = set().union(
        *(numbers for title, numbers in occurrences.items() if title not in global_headers)
    )
    return pages, global_headers


def _outline_location(item, lines_by_page, text):
    if type(item.get("page_number")) is not int:
        return None
    wanted = _normal(item["title"])
    choices = []
    for page_number in (item["page_number"], item["page_number"] + 1, item["page_number"] - 1):
        lines = lines_by_page.get(page_number, [])
        for index, line in enumerate(lines):
            for width in range(1, 4):
                if index + width > len(lines):
                    break
                end = lines[index + width - 1]["end"]
                raw = text[line["start"] : end]
                normalized = _normal(raw)
                if normalized == wanted and not _LEADER.search(raw):
                    choices.append({**line, "end": end, "text": raw})
                    break
                if len(normalized) >= len(wanted):
                    break
        if choices:
            return choices[0]
    return None


def _sublevel(title):
    title = unicodedata.normalize("NFKC", title.strip())
    numbered = re.match(r"^[0-9]{1,2}(?:\.[0-9]{1,2})+", title)
    if numbered:
        return numbered[0].count(".")
    if re.match(r"^[一二三四五六七八九十百]+[、.]", title):
        return 1
    if re.match(r"^\([一二三四五六七八九十百]+\)", title):
        return 2
    if re.match(r"^[0-9]{1,2}[、.]", title):
        return 3
    if re.match(r"^\([0-9]+\)", title):
        return 4
    return 5


def _looks_like_table(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    numeric = sum(
        bool(
            re.fullmatch(r"[()（）+\-—–%.,，0-9/年月日:：百千万亿人民币元 ]+", line)
            and re.search(r"\d", line)
        )
        for line in lines
    )
    short = sum(len(line) <= 32 and not _CLOSING_END.search(line) for line in lines)
    return numeric >= 3 and short >= max(3, len(lines) * 0.45)


def _atoms(text, start, end, limit, diagnostics):
    """Prefer paragraph boundaries; preserve ambiguous table blocks intact."""
    raw = text[start:end]
    boundaries = [start]
    for match in re.finditer(r"\n[ \t]*\n", raw):
        before = raw[: match.start()].rstrip()
        if before and _CLOSING_END.search(before):
            boundaries.append(start + match.end())
    boundaries.append(end)
    atoms = []
    for left, right in zip(boundaries, boundaries[1:]):
        paragraph = text[left:right]
        if len(paragraph) <= limit:
            atoms.append((left, right))
            continue
        raw_lines = paragraph.splitlines(keepends=True)
        table_indices = [
            index for index, line in enumerate(raw_lines) if "\t" in line or "|" in line
        ]
        first_row = table_indices[0] if table_indices else None
        explicit_rows = len(table_indices) >= 2 and all(
            not line.strip() or "\t" in line or "|" in line for line in raw_lines[first_row:]
        )
        if explicit_rows:
            position = left
            prefix_end = left + sum(len(line) for line in raw_lines[: first_row + 1])
            atoms.append((left, prefix_end))
            position = prefix_end
            for row in raw_lines[first_row + 1 :]:
                atoms.append((position, position + len(row)))
                position += len(row)
            continue
        if _looks_like_table(paragraph):
            diagnostics.append(
                {
                    "kind": "ambiguous_table_boundary",
                    "char_start": left,
                    "char_end": right,
                    "reason": "Flat text has numeric cells but no reliable table-row delimiters",
                }
            )
            atoms.append((left, right))
            continue
        position = left
        for match in _SENTENCE_END.finditer(paragraph):
            boundary = left + match.end()
            atoms.append((position, boundary))
            position = boundary
        if position < right:
            atoms.append((position, right))
    merged = []
    for left, right in atoms:
        if merged and not text[left:right].strip():
            merged[-1] = (merged[-1][0], right)
        else:
            merged.append((left, right))
    return merged


def _unit_spans(text, start, end, limit, diagnostics):
    atoms = _atoms(text, start, end, limit, diagnostics)
    left = right = start
    for atom_start, atom_end in atoms:
        if atom_start != right:
            raise ValueError("Internal unit atoms are not contiguous")
        if right > left and atom_end - left > limit:
            yield left, right
            left = right
        right = atom_end
    if right > left:
        yield left, right
