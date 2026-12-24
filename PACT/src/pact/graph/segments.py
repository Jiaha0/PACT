"""Partition long inputs on UTF-8 boundaries for embedding requests."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal

from pact.serialization import sha256_text


def embedding_segments(text, maximum_bytes=8191):
    """UTF-8 byte ceiling, a conservative byte-token bound, not a tokenizer.

    Every byte-level token consumes at least one byte, hence tokens <= bytes.
    Provider-specific special-token overhead is not claimed here; S12 scout
    must verify the actual service tokenizer and accepted input lengths.
    """
    if maximum_bytes < 4:
        raise ValueError('Byte ceiling must permit a Unicode code point')
    start, byte_count = 0, 0
    for position, character in enumerate(text):
        size = len(character.encode('utf-8'))
        if byte_count + size > maximum_bytes:
            part = text[start:position]
            yield {
                'char_start': start,
                'char_end': position,
                'sha256': sha256_text(part),
                'characters': len(part),
                'utf8_bytes': byte_count,
                'token_upper_bound': byte_count,
            }
            start, byte_count = position, 0
        byte_count += size
    if start < len(text):
        part = text[start:]
        yield {
            'char_start': start,
            'char_end': len(text),
            'sha256': sha256_text(part),
            'characters': len(part),
            'utf8_bytes': byte_count,
            'token_upper_bound': byte_count,
        }


def embedding_plan(index, questions, config):
    """Exact content-addressed manifest: original texts and legal API segments.

    Source references reconstruct text from the derived index/frozen question;
    no literal payload duplication and no remote calls occur in this plan.
    Deduplication is global, with category membership retained per original.
    """
    records = {}
    category_sources = Counter()

    def add(category, source_id, text):
        if not text:
            return
        digest = sha256_text(text)
        category_sources[category] += 1
        row = records.get(digest)
        if row is None:
            row = {
                'sha256': digest,
                'characters': len(text),
                'utf8_bytes': len(text.encode('utf-8')),
                'source_category': category,
                'source_id': source_id,
                'categories': [],
                'segments': list(embedding_segments(text, int(config['embedding_max_tokens']) - 1)),
            }
            records[digest] = row
        elif row['characters'] != len(text) or row['utf8_bytes'] != len(text.encode('utf-8')):
            raise ValueError('Content digest collision')
        if category not in row['categories']:
            row['categories'].append(category)

    for table, key, category in (
        ('text_chunks', 'chunk_id', 'text_chunks'),
        ('fact_texts', 'edge_id', 'fact_texts'),
        ('kg_aliases', 'alias_id', 'entity_texts'),
    ):
        for row in index.connection.execute(f'SELECT {key},text FROM {table} ORDER BY {key}'):
            add(category, row[0], row[1])
    for question in sorted(questions, key=lambda row: row['question_id']):
        text = question['focus']['quote']
        context = [row['quote'] for row in question.get('context', []) if row.get('quote')]
        add('queries_719', question['question_id'], '\n'.join([text] + context))
    categories = {}
    for category in ('text_chunks', 'fact_texts', 'entity_texts', 'queries_719'):
        rows = [row for row in records.values() if category in row['categories']]
        categories[category] = {
            'source_records': category_sources[category],
            'unique_texts': len(rows),
            'characters': sum(row['characters'] for row in rows),
            'utf8_bytes': sum(row['utf8_bytes'] for row in rows),
            'planned_segments_before_global_dedup': sum(len(row['segments']) for row in rows),
        }
    segment_map = {}
    for row in records.values():
        for segment in row['segments']:
            segment_map.setdefault(segment['sha256'], segment)
    tokens_upper = sum(segment['token_upper_bound'] for segment in segment_map.values())
    tokens_lower = len(segment_map)
    price = Decimal(config['embedding_batch_price_cny_per_million'])
    return {
        'version': config['version'],
        'model': config['embedding_model'],
        'dimensions': config['embedding_dimensions'],
        'price_cny_per_million_tokens': str(price),
        'price_viewed_date': config['price_viewed_date'],
        'price_verified_online_this_run': False,
        'network_calls': 0,
        'paid_calls': 0,
        'token_estimator': 'UTF-8 byte upper bound for byte-level tokenization; not an exact model tokenizer',
        'tokenizer_verified': False,
        'provider_special_token_overhead_verified': False,
        's12_gate': 'Verify tokenizer and service limits with approved scout before Batch dispatch',
        'query_text_format': 'focus.quote plus allowed context.quote, joined by newline',
        'entity_text_definition': 'exact kg_node_alias.alias_text values, including time-bounded listed aliases',
        'categories': categories,
        'unique_original_texts': len(records),
        'unique_original_characters': sum(row['characters'] for row in records.values()),
        'unique_original_utf8_bytes': sum(row['utf8_bytes'] for row in records.values()),
        'original_texts_requiring_segmentation': sum(
            len(row['segments']) > 1 for row in records.values()
        ),
        'maximum_original_characters': max(
            (row['characters'] for row in records.values()), default=0
        ),
        'maximum_original_utf8_bytes': max(
            (row['utf8_bytes'] for row in records.values()), default=0
        ),
        'unique_api_input_segments': len(segment_map),
        'token_lower_bound': tokens_lower,
        'token_upper_bound': tokens_upper,
        'unique_api_input_characters': sum(
            segment['characters'] for segment in segment_map.values()
        ),
        'unique_api_input_utf8_bytes': sum(
            segment['utf8_bytes'] for segment in segment_map.values()
        ),
        'maximum_segment_token_upper_bound': max(
            (s['token_upper_bound'] for s in segment_map.values()), default=0
        ),
        'all_segments_strictly_below_limit': all(
            s['token_upper_bound'] < config['embedding_max_tokens'] for s in segment_map.values()
        ),
        'estimated_cost_cny_lower': str(Decimal(tokens_lower) * price / Decimal(1000000)),
        'estimated_cost_cny_upper': str(Decimal(tokens_upper) * price / Decimal(1000000)),
        'originals': [records[key] for key in sorted(records)],
    }
