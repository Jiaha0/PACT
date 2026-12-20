"""Rank fusion and query normalization for passage and flat-fact retrieval."""

from __future__ import annotations

import unicodedata

from pact.corpus.versions import _instant
from pact.serialization import sha256_text, strict_json_dumps

MODES = ('hybrid_rrf', 'bm25_only', 'dense_only')


def query_sha256(query):
    if not isinstance(query, str):
        raise ValueError('The retrieval query must be a string')
    return sha256_text(query)


def question_query(question):
    """The frozen embedding-plan text, excluding every annotation field."""
    quotes = [question['focus']['quote']]
    quotes.extend(row['quote'] for row in question.get('context', []) if row.get('quote'))
    if not all(isinstance(quote, str) for quote in quotes):
        raise ValueError('Question quotes must be strings')
    return '\n'.join(quotes)


def _positive_integer(value, name, *, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if allow_zero else 1):
        raise ValueError(f'{name} must be a {"nonnegative" if allow_zero else "positive"} integer')
    return value


def _alias_tie(row):
    return (
        row['node_id'],
        row['text'],
        _instant(row['effective_from']).isoformat(),
        row['alias_source'],
    )


def _public_alias(row):
    public = {
        key: row[key] for key in ('node_id', 'alias_source', 'text', 'text_sha256', 'token_count')
    }
    public['effective_from'] = _instant(row['effective_from']).isoformat()
    known = [public[key] for key in ('node_id', 'text', 'alias_source', 'effective_from')]
    public['pit_link_id'] = 'pit_link:' + sha256_text(strict_json_dumps(known))
    return public


def _mention_text(text):
    return ''.join(unicodedata.normalize('NFKC', text).casefold().split())


def fuse_rankings(bm25, dense, *, key, mode, rrf_k):
    """Fuse distinct source/node ranks; scores and per-branch provenance stay visible."""
    if mode not in MODES:
        raise ValueError('Unknown hybrid retrieval mode')
    _positive_integer(rrf_k, 'rrf_k')
    branches = (
        [('bm25', bm25)]
        if mode == 'bm25_only'
        else [('dense', dense)]
        if mode == 'dense_only'
        else [('bm25', bm25), ('dense', dense)]
    )
    output = {}
    for branch, rows in branches:
        seen = set()
        for rank, source in enumerate(rows, 1):
            identity = source[key]
            if identity in seen:
                raise ValueError('A ranking contains duplicate logical sources')
            seen.add(identity)
            item = output.setdefault(
                identity,
                {
                    **source,
                    'source_ranks': {},
                    'source_scores': {},
                    'retrieval_matches': {},
                    'score': 0.0,
                },
            )
            item['source_ranks'][branch] = rank
            item['source_scores'][branch] = float(source['score'])
            if key == 'node_id':
                item['retrieval_matches'][branch] = {
                    name: value for name, value in source.items() if name != 'score'
                }
            item['score'] += (
                1.0 / (rrf_k + rank) if mode == 'hybrid_rrf' else float(source['score'])
            )
    return sorted(output.values(), key=lambda row: (-row['score'], row[key]))
