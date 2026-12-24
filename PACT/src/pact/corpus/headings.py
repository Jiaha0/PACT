"""Identify section boundaries while excluding tables of contents and accounting notes."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from pact.corpus.layout import (
    _FINANCIAL_TOP,
    _LABEL,
    _PREFIX_ONLY_V3,
    SECTION_V4_DEFAULTS,
    _lines,
    _looks_like_table,
    _two_decimal_token,
    _v3_financial_pages,
)

_CONTROL_V4 = re.compile(r"__x000[0-9A-Fa-f]_|[\x00-\x08\x0b\x0c\x0e-\x1f\ufeff]")


_CHAPTER_TOKEN_V4 = r"第([一二三四五六七八九十百零〇两0-9]+)[节章]"


_WHITESPACE_V4 = re.compile(r"\s+")


_CHAPTER_START_V4 = re.compile(_CHAPTER_TOKEN_V4)


_CHAPTER_END_V4 = re.compile(_CHAPTER_TOKEN_V4 + r"/*$")


_CHAPTER_PREFIX_V4 = re.compile(r"^(?:" + _CHAPTER_TOKEN_V4 + r"[/\s丨|]*)+")


_CHAPTER_SUFFIX_V4 = re.compile(r"[\s丨|]*" + _CHAPTER_TOKEN_V4 + r"[/\s]*$")


_CHAPTER_ONLY_V4 = re.compile(_CHAPTER_TOKEN_V4 + r"[/\s]*")


_PADDED_PREFIX_V4 = re.compile(r"^(0[1-9]|1[0-2])\s+")


_PADDED_ONLY_V4 = re.compile(r"(?:0[1-9]|1[0-2])")


_PRINTED_PAGE_V4 = re.compile(r"0*[1-9][0-9]{0,3}")


_PAGE_SUFFIX_V4 = re.compile(r"(?<=[\u4e00-\u9fff）)])\s+[0-9]{1,3}$")


_BADGE_SUFFIX_V4 = re.compile(r"(?<=[\u4e00-\u9fff])(?:0[1-9]|1[0-2])$")


_TITLE_PUNCTUATION_V4 = re.compile(r"[。！？!?；;]")


_TITLE_LETTER_V4 = re.compile(r"[A-Za-z\u4e00-\u9fff]")


_LEADER_V4 = re.compile(r"(?:\.[ \t]*){3,}|…{2,}|[·•．]{3,}|[-—–─―_]{3,}")


_LEADER_PAGE_V4 = re.compile(r"[-—–\s]*[0-9IVXLCDMivxlcdm]{1,4}\s*[-—–]?\s*$")


_LEADER_ONLY_V4 = re.compile(r"[.．·•…\-—–─―_\s]+[0-9IVXLCDMivxlcdm]*")


_NOTE_COORDINATE_V4 = re.compile(
    r"^[一二三四五六七八九十0-9]{1,3}[.．、][0-9]{1,3}(?:[、,，][0-9]{1,3})*$"
)


_STANDARD_MDA_V4 = re.compile(
    r"^[一二三四五六七八九十]{1,2}、\s*(?:报告期内公司所?从事的主要业务|报告期内公司所处行业[的]?情况|核心竞争力分析|主营业务分析|非主营业务分析|资产及负债状况分析|投资状况分析|主要控股参股公司分析|公司未来发展的(?:讨论与分析|展望)|经营情况讨论与分析)"
)


@lru_cache(maxsize=8192)
def _clean_v4(title):
    return unicodedata.normalize("NFKC", _CONTROL_V4.sub("", title)).strip()


@lru_cache(maxsize=8192)
def _normal_v4(title):
    return _WHITESPACE_V4.sub("", _clean_v4(title))


def _number_v4(token):
    if token.isascii() and token.isdigit():
        return int(token)
    digits = dict(zip("零〇一二两三四五六七八九", (0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9)))
    digits.update({str(number): number for number in range(10)})
    if not any(char in token for char in "十百"):
        return int("".join(str(digits[char]) for char in token)) if token else 0
    result = digit = 0
    for char in token:
        if char in "十百":
            result += (digit or 1) * (10 if char == "十" else 100)
            digit = 0
        else:
            digit = digits[char]
    return result + digit


@lru_cache(maxsize=8192)
def chapter_number_v4(title):
    """Return a legal (1..25) leading or trailing 第X节/章 ordinal."""
    cleaned = _normal_v4(title)
    match = _CHAPTER_START_V4.match(cleaned) or _CHAPTER_END_V4.search(cleaned)
    if match:
        number = _number_v4(match[1])
        return number if 1 <= number <= 25 else None
    return None


@lru_cache(maxsize=8192)
def _bare_v4(title):
    title = _clean_v4(title)
    title = _CHAPTER_PREFIX_V4.sub("", title)
    title = _PADDED_PREFIX_V4.sub("", title)
    title = _LABEL.sub("", title)
    title = _CHAPTER_SUFFIX_V4.sub("", title)
    title = _PAGE_SUFFIX_V4.sub("", title)
    title = _BADGE_SUFFIX_V4.sub("", title)
    return _normal_v4(title)


def _ordinal_style_v4(title):
    cleaned = _clean_v4(title)
    if chapter_number_v4(title) is not None:
        return "chapter"
    if _PADDED_PREFIX_V4.match(cleaned):
        return "padded"
    if re.match(r"^[一二三四五六七八九十]{1,3}、", cleaned):
        return "chinese"
    if re.match(r"^[0-9]{1,2}[.．、](?![0-9])", cleaned):
        return "numeric"
    return None


def financial_tail_start_v4(sections, config):
    """Find the true financial tail among validated, ordered section evidence.

    Early unnumbered financial labels followed by core chapters and a later
    financial chapter do not end the business corpus. No text is rewritten.
    """
    settings = {**SECTION_V4_DEFAULTS, **config.get("sections", {})}
    mda = re.compile(settings["mda_title_pattern"])
    important = re.compile(settings["important_title_pattern"])
    for index, section in enumerate(sections):
        if not _FINANCIAL_TOP.search(_bare_v4(section["title"])):
            continue
        if _ordinal_style_v4(section["title"]) is not None:
            return section["char_start"]
        later = [_bare_v4(item["title"]) for item in sections[index + 1 :]]
        core_after = any(
            not _FINANCIAL_TOP.search(title)
            and (
                mda.search(title)
                or important.search(title)
                or re.search(r"公司治理|股份变动|股本变动", title)
            )
            for title in later
        )
        if core_after and any(_FINANCIAL_TOP.search(title) for title in later):
            continue
        return section["char_start"]
    return None


@lru_cache(maxsize=8192)
def _valid_title_v4(title):
    title = _clean_v4(title)
    return bool(
        title
        and len(title) <= 120
        and not _TITLE_PUNCTUATION_V4.search(title)
        and _TITLE_LETTER_V4.search(_bare_v4(title))
        and not _two_decimal_token(title)
    )


@lru_cache(maxsize=8192)
def _leader_v4(title):
    title = _clean_v4(title)
    return bool(
        _LEADER_V4.search(title)
        and (_LEADER_PAGE_V4.search(title) or _LEADER_ONLY_V4.fullmatch(title))
    )


def _outline_location_v4(item, by_page, text):
    if type(item.get("page_number")) is not int:
        return None
    wanted = _normal_v4(item["title"])
    for number in (item["page_number"], item["page_number"] + 1, item["page_number"] - 1):
        items = by_page.get(number, [])
        for index, line in enumerate(items):
            for width in (1, 2, 3):
                if index + width > len(items):
                    break
                end = items[index + width - 1]["end"]
                raw = text[line["start"] : end]
                normalized = _normal_v4(raw)
                if normalized == wanted and not _leader_v4(raw):
                    return {**line, "text": raw, "end": end}
                if len(normalized) >= len(wanted):
                    break
    return None


def _headings_v4(parsed, patterns, diagnostics):
    text, pages = parsed["full_text"], parsed["pages"]
    lines = [line for line in _lines(text, pages) if _clean_v4(line["text"])]
    by_page = {}
    for line in lines:
        line["page_line"] = len(by_page.setdefault(line["page"], []))
        by_page[line["page"]].append(line)

    @lru_cache(maxsize=8192)
    def known(title):
        bare = _bare_v4(title)
        return any(
            patterns[key].fullmatch(bare)
            for key in (
                "mda_title_pattern",
                "profile_title_pattern",
                "important_title_pattern",
                "boundary_title_pattern",
            )
        )

    toc_pages, toc_titles, toc_lines = set(), set(), set()
    for number, items in by_page.items():
        cleaned = [_clean_v4(line["text"]) for line in items]
        if number > 6 and sum(len(line) >= 25 and "。" in line for line in cleaned) >= 4:
            continue
        leaders = sum(_leader_v4(line) for line in cleaned)
        header = any(
            re.fullmatch(
                r"(?:目录|目錄|CONTENTS?|(?:目录|目錄)CONTENTS?|CONTENTS?(?:目录|目錄))/?",
                _normal_v4(line),
                re.I,
            )
            for line in cleaned
        )
        header = header or any(
            _normal_v4(a) == "目" and _normal_v4(b) in {"录", "錄"}
            for a, b in zip(cleaned, cleaned[1:])
        )
        ordinals = {chapter_number_v4(line) for line in cleaned} - {None}
        chapter_lines = sum(chapter_number_v4(line) is not None for line in cleaned)
        known_count = sum(known(line) for line in cleaned)
        page_numbers = sum(
            bool(re.fullmatch(r"(?:[-—–\s]*[0-9]{1,4}\s*[-—–]?|[IVXLCDM]{1,5})", line))
            for line in cleaned
        )
        is_toc = leaders >= 3 or header and (leaders >= 2 or chapter_lines >= 3 or known_count >= 3)
        if len(pages) >= 30 and number <= 25:
            is_toc = (
                is_toc
                or (len(ordinals) >= 4 and (page_numbers >= 3 or known_count >= 3 or leaders >= 1))
                or len(ordinals) >= 5
            )
            is_toc = is_toc or (number <= 6 and known_count >= 5 and page_numbers >= 4)
            is_toc = is_toc or (
                number - 1 in toc_pages
                and (chapter_lines >= 2 or known_count >= 2)
                and (page_numbers >= 2 or leaders >= 1)
            )
        if is_toc:
            toc_pages.add(number)
    for index, line in enumerate(lines):
        cleaned = _clean_v4(line["text"])
        if _leader_v4(cleaned):
            toc_lines.add(line["start"])
            if _LEADER_ONLY_V4.fullmatch(cleaned) and index:
                prior = lines[index - 1]
                if _valid_title_v4(prior["text"]):
                    toc_lines.add(prior["start"])
                    if index > 1 and _CHAPTER_ONLY_V4.fullmatch(
                        _clean_v4(lines[index - 2]["text"])
                    ):
                        toc_lines.add(lines[index - 2]["start"])
        if line["page"] in toc_pages or _leader_v4(cleaned):
            title = _LEADER_V4.split(cleaned, 1)[0] if _leader_v4(cleaned) else cleaned
            if _leader_v4(cleaned) or known(title) or chapter_number_v4(title) is not None:
                bare = _bare_v4(title)
                if bare:
                    toc_titles.add(bare)
            elif (
                index
                and chapter_number_v4(lines[index - 1]["text"]) is not None
                and _valid_title_v4(title)
            ):
                toc_titles.add(_bare_v4(title))
    diagnostics.append(
        {
            "kind": "toc_pages_excluded",
            "page_numbers": sorted(toc_pages),
            "leader_line_count": sum(_leader_v4(line["text"]) for line in lines),
        }
    )

    occurrences = {}
    if len(pages) >= 15:
        for number, items in by_page.items():
            if number in toc_pages:
                continue
            for line in items[:14] + items[-6:]:
                title = _normal_v4(line["text"])
                if chapter_number_v4(title) is None and 2 <= len(title) <= 40:
                    occurrences.setdefault(title, set()).add(number)
    navigation = {
        title
        for title, numbers in occurrences.items()
        if min(numbers) <= 5 and len(numbers) > max(6, 0.15 * len(pages))
    }
    financial_pages, global_headers = _v3_financial_pages(
        {
            n: [{**line, "text": _clean_v4(line["text"])} for line in items]
            for n, items in by_page.items()
        },
        len(pages),
    )
    navigation.update(global_headers)
    if navigation:
        diagnostics.append(
            {
                "kind": "global_navigation_ignored",
                "titles": sorted(navigation),
                "page_denominator": len(pages),
            }
        )

    padded_per_page, printed_offsets = {}, {}
    for number, items in by_page.items():
        if number in toc_pages:
            continue
        padded_per_page[number] = sum(
            bool(_PADDED_ONLY_V4.fullmatch(_clean_v4(line["text"]))) for line in items
        )
        if len(pages) >= 15:
            for line in items[:4] + items[-2:]:
                token = _clean_v4(line["text"])
                if _PRINTED_PAGE_V4.fullmatch(token):
                    printed_offsets.setdefault(number - int(token), set()).add(number)
    printed_page_offsets = {
        offset
        for offset, numbers in printed_offsets.items()
        if len(numbers) > max(6, 0.15 * len(pages))
    }

    def recognized(raw):
        return known(raw) or _bare_v4(raw) in toc_titles

    def standalone(line):
        return chapter_number_v4(line["text"]) is not None and _CHAPTER_ONLY_V4.fullmatch(
            _clean_v4(line["text"])
        )

    def span(left, right):
        first, last = lines[left], lines[right]
        return {**first, "end": last["end"], "text": text[first["start"] : last["end"]]}

    def combine(index):
        line = lines[index]
        cleaned = _clean_v4(line["text"])
        if _normal_v4(line["text"]) in navigation or len(cleaned) > 40:
            return line
        if standalone(line):
            if (
                index + 2 < len(lines)
                and lines[index + 2]["page"] == line["page"]
                and standalone(lines[index + 1])
            ):
                candidate = span(index, index + 2)
                if candidate["end"] - candidate["start"] <= 120 and recognized(candidate["text"]):
                    return candidate
            for width in (1, 2):
                if index + width < len(lines) and lines[index + width]["page"] == line["page"]:
                    candidate = span(index, index + width)
                    if candidate["end"] - candidate["start"] <= 120 and recognized(
                        candidate["text"]
                    ):
                        return candidate
            for width in (1, 2):
                if index >= width and lines[index - width]["page"] == line["page"]:
                    candidate = span(index - width, index)
                    if (
                        candidate["end"] - candidate["start"] <= 120
                        and _normal_v4(lines[index - width]["text"]) not in navigation
                        and recognized(candidate["text"])
                    ):
                        return candidate
            if index + 1 < len(lines) and lines[index + 1]["page"] == line["page"]:
                following = _clean_v4(lines[index + 1]["text"])
                if (
                    len(following) <= 40
                    and _valid_title_v4(following)
                    and not re.search(r"适用|年度报告|股份有限公司|有限公司|[0-9]{2,}", following)
                    and not _NOTE_COORDINATE_V4.fullmatch(_normal_v4(following))
                ):
                    candidate = span(index, index + 1)
                    if candidate["end"] - candidate["start"] <= 120:
                        return candidate
        elif _PADDED_ONLY_V4.fullmatch(cleaned):
            if (
                padded_per_page.get(line["page"], 0) < 3
                and line["page"] - int(cleaned) not in printed_page_offsets
                and index + 1 < len(lines)
                and lines[index + 1]["page"] == line["page"]
            ):
                following = lines[index + 1]["text"]
                if _valid_title_v4(following) and not _ordinal_style_v4(following):
                    candidate = span(index, index + 1)
                    if candidate["end"] - candidate["start"] <= 120 and recognized(
                        candidate["text"]
                    ):
                        return candidate
        elif not known(line["text"]) and not _clean_v4(line["text"]).isdigit():
            for width in (1, 2):
                if index + width < len(lines) and lines[index + width]["page"] == line["page"]:
                    candidate = span(index, index + width)
                    if (
                        candidate["end"] - candidate["start"] <= 120
                        and _valid_title_v4(candidate["text"])
                        and recognized(candidate["text"])
                    ):
                        return candidate
        return line

    index_by_start = {line["start"]: index for index, line in enumerate(lines)}

    def admissible(candidate):
        title = _clean_v4(candidate["text"])
        bare = _bare_v4(title)
        ordinal = chapter_number_v4(title)
        if (
            candidate["page"] in toc_pages
            or candidate["start"] in toc_lines
            or _leader_v4(title)
            or _normal_v4(title) in navigation
            or not _valid_title_v4(title)
        ):
            return False
        if (
            _CHAPTER_START_V4.match(_normal_v4(title)) or _CHAPTER_END_V4.search(_normal_v4(title))
        ) and ordinal is None:
            return False
        index = index_by_start[candidate["start"]]
        if _normal_v4(lines[index]["text"]) in navigation:
            return False
        last = index
        while last + 1 < len(lines) and lines[last + 1]["end"] <= candidate["end"]:
            last += 1
        if ordinal is not None:
            if re.search(r'''[“”‘’"',，:：《》]''', title) or re.search(
                r"(?:财务报告|财务报表)(?:[之中的]|附注|[一二三四五六七八九十0-9（(])|附注[一二三四五六七八九十0-9]|第[0-9一二三四五六七八九十百]+[条项款]|规定的|^[一二三四五六七八九十0-9]+[、.．(（][0-9]",
                bare,
            ):
                return False
            if (
                last + 1 < len(lines)
                and lines[last + 1]["page"] == candidate["page"]
                and _NOTE_COORDINATE_V4.fullmatch(_normal_v4(lines[last + 1]["text"]))
            ):
                return False
        else:
            if index and lines[index - 1]["page"] == candidate["page"]:
                previous = lines[index - 1]
                if text[previous["end"] : candidate["start"]].count("\n") == 1 and re.search(
                    r'''[的之及和与于见按由在向对把被从自](?:[“"《（(])?$''',
                    _clean_v4(previous["text"]),
                ):
                    return False
            context = [
                item
                for item in lines[max(0, index - 3) : last + 4]
                if item["page"] == candidate["page"]
            ]
            if any("非财务报告" in _normal_v4(item["text"]) for item in context):
                return False
            if _looks_like_table(
                "\n".join(
                    item["text"]
                    for item in lines[max(0, index - 4) : last + 7]
                    if item["page"] == candidate["page"]
                )
            ):
                return False
            if candidate["page"] in financial_pages and not _FINANCIAL_TOP.search(bare):
                return False
        return True

    def top_eligible(candidate, title):
        if chapter_number_v4(title) is not None:
            return True
        if patterns["top_heading_pattern"].fullmatch(title) and recognized(title):
            return True
        origin_index = index_by_start[candidate["start"]]
        after_prefix = (
            origin_index > 0
            and lines[origin_index - 1]["page"] == candidate["page"]
            and _PREFIX_ONLY_V3.fullmatch(_clean_v4(lines[origin_index - 1]["text"]))
        )
        return (
            known(title)
            and _ordinal_style_v4(title) is None
            and not _LABEL.match(title)
            and not after_prefix
        )

    candidates, occupied = {}, set()
    for index, line in enumerate(lines):
        if line["start"] in occupied:
            continue
        candidate = combine(index)
        title = " ".join(_clean_v4(candidate["text"]).split())
        if candidate["end"] > line["end"] or candidate["start"] < line["start"]:
            occupied.update(
                item["start"]
                for item in lines[max(0, index - 2) : index + 3]
                if candidate["start"] <= item["start"] < candidate["end"]
            )
            if chapter_number_v4(title) is not None:
                candidates = {
                    start: item
                    for start, item in candidates.items()
                    if not candidate["start"] <= start < candidate["end"]
                }
        if top_eligible(candidate, title) and admissible(candidate):
            candidates[candidate["start"]] = {**candidate, "method": "heading_regex"}
            occupied.update(
                item["start"]
                for item in lines[max(0, index - 2) : index + 3]
                if candidate["start"] <= item["start"] < candidate["end"]
            )
    for item in parsed.get("outline", []):
        if not (
            chapter_number_v4(item["title"]) is not None
            or item["level"] == 1
            and known(item["title"])
        ):
            continue
        candidate = _outline_location_v4(item, by_page, text)
        if (
            candidate is None
            or not top_eligible(candidate, " ".join(_clean_v4(candidate["text"]).split()))
            or not admissible(candidate)
        ):
            continue
        prior = candidates.get(candidate["start"])
        if (
            prior
            and chapter_number_v4(prior["text"]) is not None
            and chapter_number_v4(candidate["text"]) is None
        ):
            continue
        candidates[candidate["start"]] = {**candidate, "method": "outline"}

    ordered = sorted(candidates.values(), key=lambda item: (item["start"], -item["end"]))
    chapter_count = sum(chapter_number_v4(item["text"]) is not None for item in ordered)
    if chapter_count >= 3:
        filtered, maximum = [], 0
        for index, item in enumerate(ordered):
            number = chapter_number_v4(item["text"])
            later = [chapter_number_v4(other["text"]) for other in ordered[index + 1 :]]
            if (
                number is not None
                and maximum
                and number >= maximum + 3
                and number in later
                and any(value is not None and value < number for value in later)
            ):
                continue
            filtered.append(item)
            maximum = max(maximum, number or 0)
        ordered = filtered
    return ordered, lines, by_page, toc_pages, toc_lines, navigation, toc_titles


def _hierarchy_v4(ordered, page_count, toc_titles, patterns, diagnostics):
    def financial(item):
        return bool(_FINANCIAL_TOP.search(_bare_v4(item["text"])))

    def retain_tail(chosen):
        if not any(financial(item) for item in chosen):
            last = max(item["start"] for item in chosen)
            tail = next(
                (
                    item
                    for item in ordered
                    if item["start"] > last
                    and financial(item)
                    and _ordinal_style_v4(item["text"]) is None
                ),
                None,
            )
            if tail:
                chosen = [*chosen, tail]
        return sorted(chosen, key=lambda item: item["start"])

    chapters = [item for item in ordered if chapter_number_v4(item["text"]) is not None]
    if len(chapters) >= 2:
        ordered = retain_tail(chapters)
        diagnostics.append({"kind": "chapter_hierarchy_locked", "chapter_count": len(chapters)})
    elif len(chapters) == 1:
        only = chapters[0]
        if not (financial(only) and any(item["start"] < only["start"] for item in ordered)):
            ordered = [
                item
                for item in ordered
                if _ordinal_style_v4(item["text"]) not in {"chinese", "padded"}
            ]
    else:
        unnumbered = [item for item in ordered if _ordinal_style_v4(item["text"]) is None]
        padded = [item for item in ordered if _ordinal_style_v4(item["text"]) == "padded"]
        pad_numbers = [int(_PADDED_PREFIX_V4.match(_clean_v4(item["text"]))[1]) for item in padded]
        padded_increasing = all(a < b for a, b in zip(pad_numbers, pad_numbers[1:]))
        padded_consecutive = len(pad_numbers) >= 4 and all(
            b == a + 1 for a, b in zip(pad_numbers, pad_numbers[1:])
        )
        padded_mda = any(
            patterns["mda_title_pattern"].search(_bare_v4(item["text"]))
            and not _bare_v4(item["text"]).startswith("报告期内公司")
            for item in padded
        )
        padded_lock = (
            len(padded) >= 2
            and padded_increasing
            and pad_numbers[0] <= 2
            and padded_mda
            and (len(unnumbered) < 2 or padded_consecutive)
        )
        chinese = [item for item in ordered if _ordinal_style_v4(item["text"]) == "chinese"]
        numbers = [
            _number_v4(re.match(r"^([一二三四五六七八九十]{1,3})、", _clean_v4(item["text"]))[1])
            for item in chinese
        ]
        increasing = all(a < b for a, b in zip(numbers, numbers[1:]))
        consecutive = len(numbers) >= 4 and all(b == a + 1 for a, b in zip(numbers, numbers[1:]))
        chosen = (
            padded
            if padded_lock
            else (
                chinese
                if len(chinese) >= 2 and increasing and (len(unnumbered) < 2 or consecutive)
                else []
            )
        )
        if chosen:
            ordered = retain_tail(chosen)
            diagnostics.append(
                {
                    "kind": "alternative_hierarchy_locked",
                    "style": "padded" if padded_lock else "chinese",
                }
            )
        elif any(
            patterns["mda_title_pattern"].search(_bare_v4(item["text"]))
            and not _bare_v4(item["text"]).startswith("报告期内公司")
            for item in unnumbered
        ):
            ordered = [item for item in ordered if _ordinal_style_v4(item["text"]) != "chinese"]
            if len(toc_titles) >= 5 and any(_FINANCIAL_TOP.search(title) for title in toc_titles):
                official_financial = [
                    item["start"]
                    for item in ordered
                    if financial(item) and _bare_v4(item["text"]) in toc_titles
                ]
                if official_financial:
                    ordered = [
                        item
                        for item in ordered
                        if not (
                            _ordinal_style_v4(item["text"]) is None
                            and _bare_v4(item["text"]) == "财务报表"
                            and "财务报表" not in toc_titles
                            and item["start"] < min(official_financial)
                        )
                    ]
    headings, seen = [], set()
    for item in ordered:
        bare = _bare_v4(item["text"])
        if headings and (
            item["start"] < headings[-1]["end"] or bare == _bare_v4(headings[-1]["text"])
        ):
            continue
        if (
            page_count >= 20
            and chapter_number_v4(item["text"]) is None
            and not financial(item)
            and bare in seen
            and item["page_line"] < 8
        ):
            continue
        headings.append(item)
        seen.add(bare)
    return headings
