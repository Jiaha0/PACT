"""Passage and flat-fact retrieval and no-news controls. B and F share a ranker."""

from __future__ import annotations

import heapq
import math
from collections import OrderedDict
from copy import deepcopy

import numpy as np

from pact.corpus.securities import PITSecurityResolver
from pact.corpus.versions import _instant
from pact.graph.index import RetrievalIndex, _microseconds
from pact.retrieval.context import CompactContextRenderer
from pact.retrieval.ranking import (
    MODES,
    _positive_integer,
    _public_alias,
    fuse_rankings,
    query_sha256,
)
from pact.storage import RETRIEVAL_VERSION


class TextAndFactRetrieval:
    """Shared passage and flat-fact ranker (B/F), with date-only controls (D/E)."""

    def __init__(self, db, config, dense_index, index=None, views=None):
        if config.get('version') != RETRIEVAL_VERSION:
            raise ValueError(f'Expected {RETRIEVAL_VERSION} settings')
        self.db, self.config, self.dense = db, dict(config), dense_index
        for name in (
            'rrf_k',
            'bm25_top_n',
            'dense_top_n',
            'context_max_chars',
            'news_link_seed_limit',
            'news_link_exact_min_chars',
        ):
            _positive_integer(self.config[name], name)
        self.index = index if index is not None else RetrievalIndex(db)
        self._owns_index = index is None
        self._views = views
        self._hashes = {}
        self._alias_rows = None
        self._node_availability = None
        self._link_cache = OrderedDict()
        self._fact_graph = None
        self._rank_cache = {}
        self._security = None
        self._renderer = None
        self._node_types = None
        _positive_integer(self.config['exact_max_pit_alias_nodes'], 'exact_max_pit_alias_nodes')
        for name in ('exact_company_boost', 'exact_fact_surface_boost'):
            value = self.config[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f'{name} must be finite and nonnegative')
        if (
            self.config.get('context_render_format') != 'compact_v4'
            or self.config.get('exact_two_char_requires_dense') is not True
            or self.config.get('background_round_robin_by_company') is not True
        ):
            raise ValueError('Invalid context rendering or linking settings')
        for key, value in (
            ('c_max_companies', 50),
            ('c_max_edges_per_company', 2),
            ('c_top_multi_edge_companies', 12),
            ('c_tail_edges_per_company', 1),
            ('context_max_chars', 12000),
            ('exact_max_pit_company_df', 80),
        ):
            if type(self.config.get(key)) is not int or self.config[key] != value:
                raise ValueError('Unapproved retrieval_v5 setting: ' + key)

    def close(self):
        if self._owns_index:
            self.index.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _context(self, text_cutoff):
        cutoff = _instant(text_cutoff)
        return self.index._context(cutoff)

    def _source_hashes(self, table):
        if table not in self._hashes:
            metadata = self.index._metadata(table)
            hashes = [None] * len(metadata['present'])
            column = 'chunk_sha256' if table == 'text_chunks' else 'text_sha256'
            for row in self.index.connection.execute(f'SELECT rowid,{column} FROM {table}'):
                hashes[row[0]] = row[1]
            self._hashes[table] = hashes
        return self._hashes[table]

    def _eligible_rows(self, table, eligible, cutoff, scope, allowed_aliases=None):
        metadata = self.index._metadata(table)
        if table == 'kg_aliases':
            mask = np.zeros(len(metadata['present']), dtype=bool)
            mask[[metadata['alias_rowids'][alias] for alias in allowed_aliases]] = True
        else:
            documents = np.zeros(len(metadata['ann_to_code']) + 1, dtype=bool)
            documents[
                [metadata['ann_to_code'][aid] for aid in eligible if aid in metadata['ann_to_code']]
            ] = True
            mask = metadata['present'] & ~metadata['blocked'] & documents[metadata['ann_codes']]
            if table == 'text_chunks' and scope == 'core_5_topics':
                mask &= metadata['core']
            elif table == 'fact_texts':
                mask &= metadata['disclosed_us'] <= _microseconds(cutoff)
        return np.flatnonzero(mask)

    def _dense_rank(
        self, table, query, eligible, cutoff, scope='core_5_topics', allowed_aliases=None
    ):
        rowids = self._eligible_rows(table, eligible, cutoff, scope, allowed_aliases)
        if not len(rowids):
            return []
        hashes = self._source_hashes(table)
        scores = np.asarray(
            self.dense.score_many(query_sha256(query), [hashes[int(row)] for row in rowids]),
            dtype=np.float64,
        )
        if scores.shape != rowids.shape or not np.isfinite(scores).all():
            raise ValueError('Local dense index returned malformed/nonfinite scores')
        if np.any(np.abs(scores) > 1.00001):
            raise ValueError('Local dense scores are not unit-vector cosines')
        count = self.config['dense_top_n']
        if table == 'kg_aliases':
            ties = self.index._metadata(table)['known_ties']
            best = {}
            for rowid, score in zip(rowids, scores):
                known = ties[int(rowid)]
                candidate = (-float(score), *known)
                if known[0] not in best or candidate < best[known[0]][0]:
                    best[known[0]] = (candidate, int(rowid))
            selected = heapq.nsmallest(count, best.values(), key=lambda pair: pair[0])
            results = []
            for tie, rowid in selected:
                row = dict(
                    self.index.connection.execute(
                        'SELECT * FROM kg_aliases WHERE rowid=?', (rowid,)
                    ).fetchone()
                )
                results.append({**_public_alias(row), 'score': -tie[0]})
            return results
        positions = np.arange(len(rowids))
        if len(positions) > count:
            threshold = np.partition(scores, len(scores) - count)[len(scores) - count]
            positions = positions[scores >= threshold]
        key = 'chunk_id' if table == 'text_chunks' else 'edge_id'
        candidates = []
        for position in positions:
            rowid = int(rowids[position])
            identity = self.index.connection.execute(
                f'SELECT {key} FROM {table} WHERE rowid=?', (rowid,)
            ).fetchone()[0]
            candidates.append((-float(scores[position]), identity, rowid))
        selected = heapq.nsmallest(count, candidates)
        results = []
        for negative_score, _, rowid in selected:
            row = dict(
                self.index.connection.execute(
                    f'SELECT * FROM {table} WHERE rowid=?', (rowid,)
                ).fetchone()
            )
            row.pop('tokens', None)
            row['score'] = -negative_score
            results.append(row)
        return results

    def _rank(
        self, table, query, eligible, cutoff, mode, *, scope='core_5_topics', allowed_aliases=None
    ):
        if mode not in MODES:
            raise ValueError('Unknown hybrid retrieval mode')
        digest = query_sha256(query)
        key = (
            digest,
            cutoff,
            mode,
            self.db.total_changes,
            self.db.execute('PRAGMA data_version').fetchone()[0],
        )
        cached = self._rank_cache.get((table, scope))
        if cached and cached[0] == key and cached[1] == eligible and cached[2] == allowed_aliases:
            return deepcopy(cached[3])
        bm25 = (
            []
            if mode == 'dense_only'
            else self.index._rank(
                table,
                query,
                eligible,
                cutoff=cutoff,
                budget=self.config['bm25_top_n'],
                scope=scope,
                allowed_aliases=allowed_aliases,
            )
        )
        dense = (
            []
            if mode == 'bm25_only'
            else self._dense_rank(table, query, eligible, cutoff, scope, allowed_aliases)
        )
        field = {'text_chunks': 'chunk_id', 'fact_texts': 'edge_id', 'kg_aliases': 'node_id'}[table]
        result = fuse_rankings(bm25, dense, key=field, mode=mode, rrf_k=self.config['rrf_k'])
        self._rank_cache[table, scope] = (
            key,
            frozenset(eligible),
            allowed_aliases,
            deepcopy(result),
        )
        return result

    def _result(self, condition, cutoff, active, eligible, items, records, **extra):
        if self._renderer is None:
            self._renderer = CompactContextRenderer(
                self.db,
                c_max_edges_per_company=self.config['c_max_edges_per_company'],
                resolver=self._pit_security(),
            )
        packed = self._renderer.pack(
            records, text_cutoff=cutoff, max_chars=self.config['context_max_chars']
        )
        return {
            'condition': condition,
            'text_cutoff': cutoff.isoformat(),
            'active_announcements': sorted(active),
            'eligible_announcements': sorted(eligible),
            'items': items,
            **extra,
            **packed,
        }

    def _pit_security(self):
        if self._security is None:
            self._security = PITSecurityResolver(self.db)
        return self._security

    def _text_query(self, condition, table, query, text_cutoff, mode, scope):
        cutoff, _, active, eligible = self._context(text_cutoff)
        if scope not in ('core_5_topics', 'all_mda'):
            raise ValueError('Unknown text scope')
        items = self._rank(table, query, eligible, cutoff, mode, scope=scope)
        key = 'chunk_id' if table == 'text_chunks' else 'edge_id'
        records = [
            {'record_id': row[key], 'record_type': condition, 'source': row} for row in items
        ]
        return self._result(
            condition,
            cutoff,
            active,
            eligible,
            items,
            records,
            mode=mode,
            scope=scope,
            query_sha256=query_sha256(query),
        )

    def query_b(self, query, *, text_cutoff, scope='core_5_topics', mode='hybrid_rrf'):
        return self._text_query('B', 'text_chunks', query, text_cutoff, mode, scope)

    def query_f(self, query, *, text_cutoff, mode='hybrid_rrf'):
        return self._text_query('F', 'fact_texts', query, text_cutoff, mode, 'core_5_topics')

    def _round_robin_background(self, condition, text_cutoff):
        cutoff, documents, active, eligible = self._context(text_cutoff)
        documents = sorted(
            (row for row in documents if row['announcement_id'] in eligible),
            key=lambda row: (_instant(row['effective_from']), row['announcement_id']),
            reverse=True,
        )
        budget = max(self.config['bm25_top_n'], self.config['dense_top_n'])
        blocked = self.index.blocked_unit_ids()
        iterators, items = {}, []
        while len(items) < budget:
            added = False
            for document in documents:
                aid = document['announcement_id']
                if aid not in iterators:
                    identity = self._pit_security().resolve(document['company_key'], cutoff)
                    if not identity['listed_as_of']:
                        iterators[aid] = iter(())
                    elif condition == 'D':
                        iterators[aid] = iter(
                            self.index.connection.execute(
                                '''SELECT chunk_id,unit_id,announcement_id,
                            is_core_topic,char_start,char_end,chunk_sha256,text FROM text_chunks
                            WHERE announcement_id=? AND blocked=0 AND is_core_topic=1 ORDER BY chunk_id''',
                                (aid,),
                            )
                        )
                    else:
                        iterators[aid] = iter(
                            self.db.execute(
                                'SELECT * FROM kg_edge WHERE announcement_id=? ORDER BY edge_id',
                                (aid,),
                            )
                        )
                for source in iterators[aid]:
                    row = dict(source)
                    if row['unit_id'] in blocked or (
                        condition == 'E' and _instant(row['disclosed_at']) > cutoff
                    ):
                        continue
                    items.append(row)
                    added = True
                    break
                if len(items) >= budget:
                    break
            if not added:
                break
        key = 'chunk_id' if condition == 'D' else 'edge_id'
        records = [
            {'record_id': row[key], 'record_type': condition, 'source': row} for row in items
        ]
        return self._result(
            condition,
            cutoff,
            active,
            eligible,
            items,
            records,
            mode='date_only',
            background_order='latest_disclosed_at_desc;announcement_id_desc;company_round_robin',
        )

    def background_d(self, *, text_cutoff):
        return self._round_robin_background('D', text_cutoff)

    def background_e(self, *, text_cutoff):
        return self._round_robin_background('E', text_cutoff)
