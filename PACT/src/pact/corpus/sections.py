"""Assemble the section hierarchy and split reports into evidence units."""

from __future__ import annotations

import hashlib
import re

from pact.corpus.headings import (
    _STANDARD_MDA_V4,
    _bare_v4,
    _clean_v4,
    _headings_v4,
    _hierarchy_v4,
    _leader_v4,
    _normal_v4,
    _outline_location_v4,
    _valid_title_v4,
    chapter_number_v4,
    financial_tail_start_v4,
)
from pact.corpus.layout import (
    _ACCOUNTING_TITLE,
    _CHAPTER,
    _FINANCIAL_TOP,
    _LABEL,
    _LEADER,
    _PREFIX_ONLY,
    _PREFIX_ONLY_V3,
    SECTION_DEFAULTS,
    SECTION_V3_DEFAULTS,
    SECTION_V4_DEFAULTS,
    TOPIC_DEFAULTS,
    _bare,
    _bare_v3,
    _combined,
    _lines,
    _looks_like_table,
    _normal,
    _outline_location,
    _page_range,
    _sublevel,
    _two_decimal_token,
    _unit_spans,
    _v3_financial_pages,
    _v3_toc_lines,
    _valid_title,
)


def _build_sections_v4(parsed, config):
    text, pages = parsed["full_text"], parsed["pages"]
    limit = config["units"]["max_unit_chars"]
    patterns = {
        key: re.compile(value)
        for key, value in {**SECTION_V4_DEFAULTS, **config.get("sections", {})}.items()
    }
    topics_patterns = {
        key: re.compile(value)
        for key, value in {**TOPIC_DEFAULTS, **config.get("topics", {})}.items()
    }
    diagnostics, sections, units = [], [], []
    candidates, lines, by_page, toc_pages, toc_lines, navigation, toc_titles = _headings_v4(
        parsed, patterns, diagnostics
    )
    headings = _hierarchy_v4(candidates, len(pages), toc_titles, patterns, diagnostics)
    for index, heading in enumerate(headings):
        start = heading["start"]
        end = headings[index + 1]["start"] if index + 1 < len(headings) else len(text)
        first, last = _page_range(pages, start, end)
        sections.append(
            {
                "section_order": index + 1,
                "title": heading["text"],
                "page_start": first,
                "page_end": last,
                "char_start": start,
                "char_end": end,
                "method": heading["method"],
                "evidence_char_start": start,
                "evidence_char_end": heading["end"],
            }
        )
    cutoff = financial_tail_start_v4(sections, config)
    if cutoff is not None:
        diagnostics.append(
            {
                "kind": "financial_tail_excluded",
                "char_start": cutoff,
                "page_start": next(
                    section["page_start"] for section in sections if section["char_start"] == cutoff
                ),
            }
        )
    for heading, section in zip(headings, sections):
        if cutoff is not None and heading["start"] >= cutoff:
            continue
        end = section["char_end"]
        bare = _bare_v4(heading["text"])
        is_mda = bool(patterns["mda_title_pattern"].search(bare))
        selective = bool(
            patterns["profile_title_pattern"].search(bare)
            or patterns["important_title_pattern"].search(bare)
        )
        relevant = [line for line in lines if heading["end"] <= line["start"] < end]
        if chapter_number_v4(heading["text"]) is not None and not (
            is_mda or selective or patterns["boundary_title_pattern"].search(bare)
        ):
            evidence = [
                line
                for line in relevant
                if line["page"] not in toc_pages and _STANDARD_MDA_V4.match(_clean_v4(line["text"]))
            ]
            if len(evidence) >= 2:
                is_mda = True
                diagnostics.append(
                    {
                        "kind": "mda_standard_subheadings_fallback",
                        "section_order": section["section_order"],
                        "evidence_char_starts": [line["start"] for line in evidence],
                    }
                )
        if not (is_mda or selective):
            continue
        top_topics = [topic for topic, pattern in topics_patterns.items() if pattern.search(bare)]
        subheadings = {}

        def allowed_sub(candidate, index):
            title = _clean_v4(candidate["text"])
            window = relevant[max(0, index - 4) : index + 7]
            return (
                candidate["page"] not in toc_pages
                and candidate["start"] not in toc_lines
                and _normal_v4(title) not in navigation
                and not _leader_v4(title)
                and _valid_title_v4(title)
                and "\t" not in title
                and "|" not in title
                and not _looks_like_table("\n".join(line["text"] for line in window))
            )

        for index, line in enumerate(relevant):
            candidate = _combined(relevant, index, text, _PREFIX_ONLY_V3)
            title = " ".join(_clean_v4(candidate["text"]).split())
            if not allowed_sub(candidate, index):
                continue
            numbered = (
                len(title) <= 80
                and not re.search(r"[，,:：]", _bare_v4(title))
                and patterns["subheading_pattern"].fullmatch(title)
            )
            previous = relevant[index - 1] if index else heading
            blank = text[previous["end"] : candidate["start"]].count("\n") >= 2
            customer = re.fullmatch(r"(?:公司)?主要(?:销售)?(?:客户|供应商)(?:情况)?", title)
            topic = (
                (blank or customer)
                and len(title) <= 45
                and not re.search(r"[，,:：。；;]", title)
                and re.search(
                    r"情况|分析|概况|业务|产品|供应商|客户|地区|区域|子公司|产业|行业|模式|收入|环境|综述",
                    title,
                )
                and any(pattern.search(title) for pattern in topics_patterns.values())
            )
            if numbered or topic:
                subheadings[candidate["start"]] = {**candidate, "level": _sublevel(title)}
        positions = {line["start"]: index for index, line in enumerate(relevant)}
        for item in parsed.get("outline", []):
            if (
                item["level"] <= 1
                or type(item.get("page_number")) is not int
                or not section["page_start"] - 1 <= item["page_number"] <= section["page_end"] + 1
            ):
                continue
            candidate = _outline_location_v4(item, by_page, text)
            if (
                candidate
                and candidate["start"] in positions
                and allowed_sub(candidate, positions[candidate["start"]])
            ):
                title = " ".join(_clean_v4(candidate["text"]).split())
                if re.match(r"^\d", title) and not patterns["subheading_pattern"].fullmatch(title):
                    continue
                subheadings[candidate["start"]] = {**candidate, "level": _sublevel(title)}
        subheads = []
        for item in sorted(subheadings.values(), key=lambda item: (item["start"], -item["end"])):
            if not subheads or item["start"] >= subheads[-1]["end"]:
                subheads.append(item)
        boundaries = [{**heading, "level": 0}, *subheads]
        stack, pending = [], None
        for index, boundary in enumerate(boundaries):
            left = boundary["start"]
            right = boundaries[index + 1]["start"] if index + 1 < len(boundaries) else end
            if index:
                while stack and stack[-1]["level"] >= boundary["level"]:
                    stack.pop()
                stack.append(boundary)
            topics = sorted(
                set(
                    top_topics
                    + [
                        topic
                        for item in stack
                        for topic, pattern in topics_patterns.items()
                        if pattern.search(_bare_v4(item["text"]))
                    ]
                )
            )
            if any(_ACCOUNTING_TITLE.search(_bare_v4(item["text"])) for item in [heading, *stack]):
                topics = [topic for topic in topics if topic != "operating_regions"]
            if not topics and not is_mda:
                pending = None
                continue
            if not text[boundary["end"] : right].strip():
                pending = left if pending is None else pending
                continue
            if pending is not None:
                left, pending = pending, None
            path = " > ".join(
                " ".join(_clean_v4(item["text"]).split()) for item in [heading, *stack]
            )
            for start, stop in _unit_spans(text, left, right, limit, diagnostics):
                raw = text[start:stop]
                if not raw.strip():
                    continue
                first, last = _page_range(pages, start, stop)
                units.append(
                    {
                        "unit_order": len(units) + 1,
                        "section_order": section["section_order"],
                        "section_path": path,
                        "topics": topics or ["other_mda"],
                        "page_start": first,
                        "page_end": last,
                        "char_start": start,
                        "char_end": stop,
                        "text": raw,
                        "text_sha256": hashlib.sha256(raw.encode("utf8")).hexdigest(),
                    }
                )
                if stop - start > limit:
                    diagnostics.append(
                        {
                            "kind": "overlong_unit",
                            "unit_order": len(units),
                            "char_start": start,
                            "char_end": stop,
                            "characters": stop - start,
                            "target_max_chars": limit,
                        }
                    )
    if not units:
        diagnostics.append({"kind": "business_section_missing", "section_count": len(sections)})
    missing = sorted(set(topics_patterns) - {topic for unit in units for topic in unit["topics"]})
    if missing:
        diagnostics.append({"kind": "business_topics_missing", "topics": missing})
    return {"sections": sections, "units": units, "diagnostics": diagnostics}


def build_sections_and_units(parsed, config):
    """Return sections, units and explicit gaps; never synthesize a chapter."""
    text, pages = parsed["full_text"], parsed["pages"]
    limit = config["units"]["max_unit_chars"]
    if not isinstance(text, str) or type(limit) is not int or limit < 1:
        raise ValueError("Full text must be a string and max_unit_chars a positive integer")
    previous = 0
    for number, page in enumerate(pages, 1):
        left, right = page["char_start"], page["char_end"]
        if page["page_number"] != number or not 0 <= previous <= left <= right <= len(text):
            raise ValueError("Page numbers or character intervals are invalid")
        if text[previous:left].strip():
            raise ValueError("Non-whitespace text lies outside page intervals")
        previous = right
    if text[previous:].strip() or (text and not pages):
        raise ValueError("Full text is not covered by the supplied pages")
    if config.get("version") == "parse_v4":
        return _build_sections_v4(parsed, config)
    v3 = config.get("version") == "parse_v3"
    prefix_only = _PREFIX_ONLY_V3 if v3 else _PREFIX_ONLY
    bare_title = _bare_v3 if v3 else _bare
    settings = {**(SECTION_V3_DEFAULTS if v3 else SECTION_DEFAULTS), **config.get("sections", {})}
    patterns = {key: re.compile(value) for key, value in settings.items()}
    topic_patterns = {
        key: re.compile(value)
        for key, value in {**TOPIC_DEFAULTS, **config.get("topics", {})}.items()
    }
    diagnostics, sections, units = [], [], []
    lines = _lines(text, pages)
    lines_by_page = {}
    for line in lines:
        lines_by_page.setdefault(line["page"], []).append(line)
    toc_pages = {
        number
        for number, items in lines_by_page.items()
        if sum(bool(_LEADER.search(line["text"])) for line in items) >= 3
        or (
            any(_normal(line["text"]) in {"目录", "目錄", "CONTENTS", "Contents"} for line in items)
            and sum(bool(_LEADER.search(line["text"])) for line in items) >= 2
        )
    }
    if config.get("version", "parse_v1") in {"parse_v2", "parse_v3"}:
        chapter_counts = {
            number: sum(
                bool(re.match(r"^第[一二三四五六七八九十0-9]+[节章]", line["text"]))
                for line in items
            )
            for number, items in lines_by_page.items()
        }
        clustered_toc_pages = {
            number
            for number, items in lines_by_page.items()
            if chapter_counts[number] >= 3
            and any(_normal(line["text"]).upper() in {"目录", "目錄", "CONTENTS"} for line in items)
        }
        newly_excluded = clustered_toc_pages - toc_pages
        if newly_excluded:
            diagnostics.append(
                {
                    "kind": "toc_heading_cluster_excluded",
                    "pages": [
                        {"page_number": number, "chapter_title_line_count": chapter_counts[number]}
                        for number in sorted(newly_excluded)
                    ],
                }
            )
        toc_pages.update(clustered_toc_pages)
    financial_pages = {
        number
        for number, items in lines_by_page.items()
        if any(
            re.search(
                r"财务报表附注|未经审计财务报表|合并及公司.*表|合并(?:现金流量|资产负债|利润)表",
                line["text"],
            )
            for line in items[:8]
        )
    }
    toc_line_starts = _v3_toc_lines(lines) if v3 else set()
    global_headers = set()
    if v3:
        financial_pages, global_headers = _v3_financial_pages(lines_by_page, len(pages))
        if global_headers:
            diagnostics.append(
                {
                    "kind": "global_financial_headers_ignored",
                    "titles": sorted(global_headers),
                    "page_denominator": len(pages),
                    "fraction_threshold": 0.2,
                }
            )
    toc_titles = set()
    leader_count = 0
    for index, line in enumerate(lines):
        if _LEADER.search(line["text"]):
            leader_count += 1
            title = _LEADER.split(line["text"], 1)[0]
            if (
                index
                and lines[index - 1]["page"] == line["page"]
                and prefix_only.fullmatch(lines[index - 1]["text"])
            ):
                title = lines[index - 1]["text"] + " " + title
            toc_titles.add(_normal(_bare(title)))

    def known_top(title):
        bare = bare_title(title)
        return any(
            patterns[key].fullmatch(bare)
            for key in (
                "mda_title_pattern",
                "profile_title_pattern",
                "important_title_pattern",
                "boundary_title_pattern",
            )
        )

    def combined(items, index):
        candidate = _combined(items, index, text, prefix_only)
        if v3 and not candidate["text"].isdigit() and not known_top(candidate["text"]):
            for width in (2, 3):
                if (
                    index + width > len(items)
                    or items[index + width - 1]["page"] != candidate["page"]
                ):
                    break
                end = items[index + width - 1]["end"]
                raw = text[candidate["start"] : end]
                if _valid_title(raw) and known_top(raw):
                    return {**candidate, "end": end, "text": raw}
        return candidate

    if v3:
        for number, items in lines_by_page.items():
            if (
                any(_normal(line["text"]).upper() in {"目录", "目錄", "CONTENTS"} for line in items)
                and sum(known_top(line["text"]) for line in items) >= 3
            ):
                toc_pages.add(number)

    candidates = {}
    for index, line in enumerate(lines):
        candidate = combined(lines, index)
        title = " ".join(candidate["text"].split())
        if (
            candidate["page"] in toc_pages
            or candidate["start"] in toc_line_starts
            or (
                candidate["page"] in financial_pages
                and not (
                    v3
                    and (
                        _CHAPTER.match(title)
                        or known_top(title)
                        and _FINANCIAL_TOP.search(bare_title(title))
                    )
                )
            )
            or (v3 and (_normal(title) in global_headers or _two_decimal_token(title)))
            or not _valid_title(title)
        ):
            continue
        if v3 and _CHAPTER.match(_normal(title)) and re.match(r'^[“"《「]', bare_title(title)):
            continue
        match = patterns["top_heading_pattern"].fullmatch(title)
        numbered = bool(
            match
            and (_CHAPTER.match(title) or _normal(_bare(title)) in toc_titles or known_top(title))
        )
        if v3 and re.match(r"^(?:[一二三四五六七八九十]{1,3}、|(?:0[1-9]|1[0-2])\s+)", title):
            numbered = bool(match and known_top(title))
        follows_subordinal = (
            index
            and lines[index - 1]["page"] == line["page"]
            and prefix_only.fullmatch(lines[index - 1]["text"])
        )
        unnumbered = not _LABEL.match(title) and not follows_subordinal and known_top(title)
        if numbered or unnumbered:
            candidates[candidate["start"]] = {**candidate, "method": "heading_regex"}
    for item in parsed.get("outline", []):
        title = " ".join(item["title"].split())
        numbered_top = patterns["top_heading_pattern"].fullmatch(title) and (
            _CHAPTER.match(title)
            or (item["level"] == 1 and (_normal(_bare(title)) in toc_titles or known_top(title)))
        )
        if (
            not _valid_title(title)
            or (v3 and _two_decimal_token(title))
            or not (numbered_top or (item["level"] == 1 and known_top(title)))
        ):
            continue
        candidate = _outline_location(item, lines_by_page, text)
        if (
            candidate is None
            or candidate["page"] in toc_pages
            or candidate["start"] in toc_line_starts
            or (
                candidate["page"] in financial_pages
                and not (
                    v3
                    and (
                        _CHAPTER.match(title)
                        or known_top(title)
                        and _FINANCIAL_TOP.search(bare_title(title))
                    )
                )
            )
            or (v3 and _normal(title) in global_headers)
        ):
            diagnostics.append(
                {
                    "kind": "outline_heading_unmatched",
                    "title": item["title"],
                    "page_number": item["page_number"],
                }
            )
            continue
        candidates[candidate["start"]] = {**candidate, "method": "outline"}

    if v3:
        chapter_count = sum(
            bool(_CHAPTER.match(_normal(item["text"]))) for item in candidates.values()
        )
        if chapter_count >= 2:
            candidates = {
                start: item
                for start, item in candidates.items()
                if _CHAPTER.match(_normal(item["text"]))
            }
            diagnostics.append({"kind": "chapter_hierarchy_locked", "chapter_count": chapter_count})
        elif chapter_count:
            candidates = {
                start: item
                for start, item in candidates.items()
                if not re.match(
                    r"^(?:[一二三四五六七八九十]{1,3}、|(?:0[1-9]|1[0-2])\s+)", item["text"]
                )
            }
        else:
            financial_boundaries = {
                start: item
                for start, item in candidates.items()
                if patterns["top_heading_pattern"].fullmatch(" ".join(item["text"].split()))
                and known_top(item["text"])
                and _FINANCIAL_TOP.search(bare_title(item["text"]))
            }
            for style in (r"^(?:0[1-9]|1[0-2])\s+", r"^[一二三四五六七八九十]{1,3}、"):
                matching = {
                    start: item
                    for start, item in candidates.items()
                    if re.match(style, item["text"])
                }
                if len(matching) >= 2:
                    retained = sorted(set(financial_boundaries) - set(matching))
                    candidates = {**matching, **financial_boundaries}
                    diagnostics.append(
                        {
                            "kind": "alternative_hierarchy_locked",
                            "pattern": style,
                            "retained_financial_starts": retained,
                        }
                    )
                    break

    headings = []
    for candidate in sorted(candidates.values(), key=lambda item: (item["start"], -item["end"])):
        if headings and (
            candidate["start"] < headings[-1]["end"]
            or _normal(_bare(candidate["text"])) == _normal(_bare(headings[-1]["text"]))
        ):
            continue
        headings.append(candidate)
    if leader_count:
        diagnostics.append(
            {
                "kind": "toc_leaders_excluded",
                "line_count": leader_count,
                "page_numbers": sorted(toc_pages),
            }
        )
    financial_started = False
    for index, heading in enumerate(headings):
        start = heading["start"]
        end = headings[index + 1]["start"] if index + 1 < len(headings) else len(text)
        page_start, page_end = _page_range(pages, start, end)
        section = {
            "section_order": index + 1,
            "title": heading["text"],
            "page_start": page_start,
            "page_end": page_end,
            "char_start": start,
            "char_end": end,
            "method": heading["method"],
            "evidence_char_start": start,
            "evidence_char_end": heading["end"],
        }
        sections.append(section)
        bare = bare_title(heading["text"])
        if v3 and _FINANCIAL_TOP.search(bare):
            if not financial_started:
                diagnostics.append(
                    {
                        "kind": "financial_tail_excluded",
                        "char_start": start,
                        "page_start": page_start,
                    }
                )
            financial_started = True
        if financial_started:
            continue
        is_mda = bool(patterns["mda_title_pattern"].search(bare))
        top_topics = [topic for topic, pattern in topic_patterns.items() if pattern.search(bare)]
        selective = bool(
            patterns["profile_title_pattern"].search(bare)
            or patterns["important_title_pattern"].search(bare)
        )
        if not (is_mda or selective):
            continue
        relevant = [line for line in lines if heading["end"] <= line["start"] < end]
        subheadings = {}
        for line_index, line in enumerate(relevant):
            candidate = combined(relevant, line_index)
            title = " ".join(candidate["text"].split())
            table_context = _looks_like_table(
                "\n".join(
                    item["text"] for item in relevant[max(0, line_index - 4) : line_index + 7]
                )
            )
            if (
                not _valid_title(title)
                or candidate["page"] in toc_pages
                or candidate["start"] in toc_line_starts
                or (
                    v3
                    and (
                        table_context
                        or "\t" in candidate["text"]
                        or "|" in title
                        or _two_decimal_token(title)
                    )
                )
            ):
                continue
            numbered = (
                len(title) <= 80
                and not re.search(r"[，,:：]", _bare(title))
                and bool(patterns["subheading_pattern"].fullmatch(title))
            )
            preceding = relevant[line_index - 1] if line_index else heading
            blank_before = text[preceding["end"] : candidate["start"]].count("\n") >= 2
            explicit_customer_title = bool(
                re.fullmatch(r"(?:公司)?主要(?:销售)?(?:客户|供应商)(?:情况)?", title)
            )
            topic_title = (
                (blank_before or explicit_customer_title)
                and len(title) <= 45
                and not re.search(r"[，,:：。；;]", title)
                and bool(
                    re.search(
                        r"情况|分析|概况|业务|产品|供应商|客户|地区|区域|子公司|产业|行业|模式|收入|环境|综述",
                        title,
                    )
                )
                and any(pattern.search(title) for pattern in topic_patterns.values())
            )
            if topic_title and table_context:
                topic_title = False
            if numbered or topic_title:
                subheadings[candidate["start"]] = {**candidate, "level": _sublevel(title)}
        for item in parsed.get("outline", []):
            if item["level"] <= 1 or not _valid_title(item["title"]):
                continue
            if (
                type(item.get("page_number")) is not int
                or not page_start - 1 <= item["page_number"] <= page_end + 1
            ):
                continue
            candidate = _outline_location(item, lines_by_page, text)
            if (
                candidate
                and heading["end"] <= candidate["start"] < end
                and candidate["page"] not in toc_pages
            ):
                if v3:
                    nearby = next(
                        (
                            index
                            for index, line in enumerate(relevant)
                            if line["start"] == candidate["start"]
                        ),
                        None,
                    )
                    context = (
                        relevant[max(0, nearby - 4) : nearby + 7] if nearby is not None else []
                    )
                    if (
                        candidate["start"] in toc_line_starts
                        or _two_decimal_token(candidate["text"])
                        or _looks_like_table("\n".join(line["text"] for line in context))
                        or not patterns["subheading_pattern"].fullmatch(
                            " ".join(candidate["text"].split())
                        )
                        and re.match(r"^\d", candidate["text"])
                    ):
                        continue
                subheadings[candidate["start"]] = {
                    **candidate,
                    "level": _sublevel(candidate["text"]),
                }
        subheads = []
        for item in sorted(subheadings.values(), key=lambda item: (item["start"], -item["end"])):
            if not subheads or item["start"] >= subheads[-1]["end"]:
                subheads.append(item)
        boundaries = [{**heading, "level": 0}, *subheads]
        stack = []
        pending_start = None
        for boundary_index, boundary in enumerate(boundaries):
            left = boundary["start"]
            right = (
                boundaries[boundary_index + 1]["start"]
                if boundary_index + 1 < len(boundaries)
                else end
            )
            if boundary_index:
                while stack and stack[-1]["level"] >= boundary["level"]:
                    stack.pop()
                stack.append(boundary)
            topics = sorted(
                set(
                    top_topics
                    + [
                        topic
                        for item in stack
                        for topic, pattern in topic_patterns.items()
                        if pattern.search(bare_title(item["text"]))
                    ]
                )
            )
            if v3 and any(
                _ACCOUNTING_TITLE.search(bare_title(item["text"])) for item in [heading, *stack]
            ):
                topics = [topic for topic in topics if topic != "operating_regions"]
            if not topics and not is_mda:
                pending_start = None
                continue
            if not text[boundary["end"] : right].strip():
                pending_start = left if pending_start is None else pending_start
                continue
            if pending_start is not None:
                left, pending_start = pending_start, None
            path = " > ".join(" ".join(item["text"].split()) for item in [heading, *stack])
            for unit_start, unit_end in _unit_spans(text, left, right, limit, diagnostics):
                unit_text = text[unit_start:unit_end]
                if not unit_text.strip():
                    continue
                first_page, last_page = _page_range(pages, unit_start, unit_end)
                units.append(
                    {
                        "unit_order": len(units) + 1,
                        "section_order": section["section_order"],
                        "section_path": path,
                        "topics": topics or ["other_mda"],
                        "page_start": first_page,
                        "page_end": last_page,
                        "char_start": unit_start,
                        "char_end": unit_end,
                        "text": unit_text,
                        "text_sha256": hashlib.sha256(unit_text.encode("utf-8")).hexdigest(),
                    }
                )
                if unit_end - unit_start > limit:
                    diagnostics.append(
                        {
                            "kind": "overlong_unit",
                            "unit_order": len(units),
                            "char_start": unit_start,
                            "char_end": unit_end,
                            "characters": unit_end - unit_start,
                            "target_max_chars": limit,
                        }
                    )
    if not units:
        diagnostics.append({"kind": "business_section_missing", "section_count": len(sections)})
    found_topics = {topic for unit in units for topic in unit["topics"]}
    missing = sorted(set(topic_patterns) - found_topics)
    if missing:
        diagnostics.append({"kind": "business_topics_missing", "topics": missing})
    return {"sections": sections, "units": units, "diagnostics": diagnostics}
