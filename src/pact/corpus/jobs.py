"""Validate parsed pages and load stored report sections and units."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata

from pact.corpus.headings import _bare_v4, _clean_v4, chapter_number_v4, financial_tail_start_v4
from pact.corpus.ingestion import asset_path
from pact.corpus.storage import load_parse_config

TOPICS = (
    'main_business_and_products',
    'industry',
    'operating_regions',
    'major_customers_and_suppliers',
    'major_subsidiaries',
)


def validate_pages(parsed):
    text = parsed['full_text']
    pages = parsed['pages']
    if parsed['outline_count'] != len(parsed['outline']):
        raise ValueError('Outline count differs from stored entries')
    if parsed['status'] == 'failed':
        if text or pages:
            raise ValueError('Failed parse must not expose partial text')
        return
    if len(pages) != parsed['page_count'] or len(text) != parsed['char_count']:
        raise ValueError('Parsed page/character count mismatch')
    end = 0
    for number, page in enumerate(pages, 1):
        start, stop = page['char_start'], page['char_end']
        if page['page_number'] != number or not end <= start <= stop <= len(text):
            raise ValueError('Invalid page offsets/order')
        if text[end:start] not in ('', '\n\f\n'):
            raise ValueError('Unexpected page separator')
        if sum(not c.isspace() for c in text[start:stop]) != page['non_whitespace_chars']:
            raise ValueError('Page non-whitespace count mismatch')
        end = stop
    if end != len(text):
        raise ValueError('Trailing text not assigned to a page')
    if parsed['non_whitespace_chars'] != sum(p['non_whitespace_chars'] for p in pages):
        raise ValueError('Document non-whitespace total differs from pages')
    if parsed['text_page_count'] != sum(p['non_whitespace_chars'] > 0 for p in pages):
        raise ValueError('Text page count differs from pages')


def load_parsed(row):
    row = dict(row)
    text = ''
    if row['text_path'] is not None:
        raw = asset_path('data', row['text_path']).read_bytes()
        if len(raw) != row['text_bytes'] or hashlib.sha256(raw).hexdigest() != row['text_sha256']:
            raise ValueError('Stored normalized text differs from registered bytes/hash')
        text = raw.decode('utf-8')
    parsed = {
        key: row[key]
        for key in (
            'parser_name',
            'parser_version',
            'page_count',
            'char_count',
            'non_whitespace_chars',
            'text_page_count',
            'outline_count',
            'status',
        )
    }
    parsed.update(
        full_text=text,
        pages=json.loads(row['pages_json']),
        outline=json.loads(row['outline_json']),
        reasons=json.loads(row['reasons_json']),
    )
    validate_pages(parsed)
    return parsed


def validate_units(parsed, sections, units):
    text = parsed['full_text']
    pages = parsed['pages']
    by_order = {s['section_order']: s for s in sections}

    def actual_pages(start, end):
        hits = [p['page_number'] for p in pages if p['char_end'] > start and p['char_start'] < end]
        if not hits:
            raise ValueError('Range contains no page text')
        return min(hits), max(hits)

    end = 0
    for section in sections:
        start, stop = section['char_start'], section['char_end']
        if not end <= start < stop <= len(text):
            raise ValueError('Overlapping or invalid section range')
        if actual_pages(start, stop) != (section['page_start'], section['page_end']):
            raise ValueError('Section page range differs from text offsets')
        evidence_start, evidence_end = section['evidence_char_start'], section['evidence_char_end']
        if (
            not start <= evidence_start < evidence_end <= stop
            or text[evidence_start:evidence_end] != section['title']
        ):
            raise ValueError('Section title is not an exact evidence slice within its section')
        end = stop
    end = 0
    for unit in units:
        section = by_order[unit['section_order']]
        start, stop = unit['char_start'], unit['char_end']
        if (
            not end <= start < stop <= len(text)
            or not section['char_start'] <= start < stop <= section['char_end']
        ):
            raise ValueError('Overlapping unit or range outside its section')
        if (
            text[start:stop] != unit['text']
            or hashlib.sha256(unit['text'].encode('utf-8')).hexdigest() != unit['text_sha256']
        ):
            raise ValueError('Unit is not an exact full_text slice')
        if actual_pages(start, stop) != (unit['page_start'], unit['page_end']):
            raise ValueError('Unit page range differs from text offsets')
        if not unit['topics'] or set(unit['topics']) - set((*TOPICS, 'other_mda')):
            raise ValueError('Invalid unit topic')
        end = stop


def validate_v4_boundaries(parsed, sections, units, diagnostics, config=None):
    """Check v4 output while retaining the historical v3 validator unchanged."""
    if config is None:
        config = load_parse_config('parse_v4')[0]
    text = parsed['full_text']
    numbered = [section for section in sections if chapter_number_v4(section['title']) is not None]
    bare = [section for section in sections if chapter_number_v4(section['title']) is None]
    financial = lambda section: bool(
        re.search(r'财务报告|财务报表|审计报告', _bare_v4(section['title']))
    )
    if len(numbered) >= 2 and bare:
        permitted = (
            not any(financial(section) for section in numbered)
            and len(bare) == 1
            and bare[0] is sections[-1]
            and financial(bare[0])
        )
        if not permitted:
            raise ValueError(
                'v4 top-level sections violate chapter hierarchy or its unique financial-tail exception'
            )
    cutoff = financial_tail_start_v4(sections, config)
    for item in diagnostics:
        if item.get('kind') == 'financial_tail_excluded':
            recorded = item.get('char_start')
            if type(recorded) is not int or not 0 <= recorded <= len(text) or recorded != cutoff:
                raise ValueError(
                    'v4 financial-tail diagnostic differs from the validated financial chapter'
                )

    def normalized(value):
        return re.sub(r'\s+', '', unicodedata.normalize('NFKC', _clean_v4(value)))

    for unit in units:
        for raw_component in unit['section_path'].split(' > '):
            component = normalized(raw_component)
            if re.search(r'\d', component) and re.fullmatch(r'[\d()\[\]+\-−—–%‰.,，/]+', component):
                raise ValueError('v4 section path contains a purely numeric component')
        if 'operating_regions' in unit['topics'] and re.search(
            r'会计准则|会计师事务所', normalized(unit['section_path'])
        ):
            raise ValueError('v4 accounting-title unit is labeled as operating regions')
        if cutoff is not None and unit['char_end'] > cutoff:
            raise ValueError('v4 business unit reaches the validated financial-report tail')
    boundaries = sorted(
        {record[key] for record in (*sections, *units) for key in ('char_start', 'char_end')}
    )
    pending = iter(boundaries)
    boundary = next(pending, None)
    for token in re.finditer(r'[+\-−]?\d+(?:[,，]\d+)*(?:[.．]\d+)?[%％‰]?', text):
        while boundary is not None and boundary <= token.start():
            boundary = next(pending, None)
        if boundary is None:
            break
        if boundary < token.end():
            raise ValueError('v4 boundary splits a continuous numeric token')
