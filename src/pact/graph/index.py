"""Build and query the lexical index over passages, facts and aliases."""

from __future__ import annotations

import heapq
import json
import math
import re
import sqlite3
import unicodedata
from collections import OrderedDict, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pact.corpus.versions import _instant as parse_instant
from pact.corpus.versions import select_documents_as_of
from pact.extraction.schema import CORE_TOPICS
from pact.graph.config import load_kg_config
from pact.graph.masking import FocusMask
from pact.serialization import canonical_json, sha256_text
from pact.storage import data_root


def lexical_tokens(text):
    """NFKC lowercase; Chinese unigrams+bigrams and ASCII word/number tokens."""
    tokens = []
    for match in re.finditer(
        r'[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0003134f]+|[a-z0-9_]+',
        unicodedata.normalize('NFKC', text).lower(),
    ):
        term = match.group()
        if '\u3400' <= term[0] <= '\U0003134f':
            tokens.extend(term)
            tokens.extend(term[position : position + 2] for position in range(len(term) - 1))
        else:
            tokens.append(term)
    return tokens


def query_tokens(text):
    tokens = lexical_tokens(text)
    longer = {token for token in tokens if len(token) > 1}
    covered = {character for token in longer for character in token}
    return sorted(longer | {token for token in tokens if len(token) == 1 and token not in covered})


def iter_chunks(unit, max_chars=3500, overlap_chars=200):
    if not 0 <= overlap_chars < max_chars:
        raise ValueError('Chunk overlap must be nonnegative and smaller than max chars')
    text = unit['text']
    if not text or len(text) != unit['char_end'] - unit['char_start']:
        raise ValueError('Text-unit character bounds disagree with stored text')
    start, part = 0, 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        content = text[start:end]
        yield {
            'chunk_id': f"{unit['unit_id']}:c{part:05d}",
            'unit_id': unit['unit_id'],
            'announcement_id': unit['announcement_id'],
            'is_core_topic': int(bool(set(json.loads(unit['topics_json'])) & set(CORE_TOPICS))),
            'char_start': unit['char_start'] + start,
            'char_end': unit['char_start'] + end,
            'chunk_sha256': sha256_text(content),
            'text': content,
        }
        if end == len(text):
            break
        start, part = end - overlap_chars, part + 1


SCHEMA = '''
CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE text_chunks(
 rowid INTEGER PRIMARY KEY, chunk_id TEXT NOT NULL UNIQUE,unit_id TEXT NOT NULL,
 announcement_id TEXT NOT NULL,is_core_topic INTEGER NOT NULL CHECK(is_core_topic IN(0,1)),
 char_start INTEGER NOT NULL,char_end INTEGER NOT NULL,chunk_sha256 TEXT NOT NULL,
 text TEXT NOT NULL,tokens TEXT NOT NULL,token_count INTEGER NOT NULL,blocked INTEGER NOT NULL);
CREATE INDEX text_chunks_ann ON text_chunks(announcement_id,is_core_topic,blocked);
CREATE TABLE fact_texts(
 rowid INTEGER PRIMARY KEY,edge_id TEXT NOT NULL UNIQUE,fact_id TEXT NOT NULL,unit_id TEXT NOT NULL,
 announcement_id TEXT NOT NULL,disclosed_at TEXT NOT NULL,text_sha256 TEXT NOT NULL,
 text TEXT NOT NULL,tokens TEXT NOT NULL,token_count INTEGER NOT NULL,blocked INTEGER NOT NULL);
CREATE INDEX fact_texts_ann ON fact_texts(announcement_id,blocked);
CREATE TABLE kg_aliases(
 rowid INTEGER PRIMARY KEY,alias_id TEXT NOT NULL UNIQUE,node_id TEXT NOT NULL,alias_source TEXT NOT NULL,
 effective_from TEXT NOT NULL,effective_to TEXT,text TEXT NOT NULL,text_sha256 TEXT NOT NULL,
 tokens TEXT NOT NULL,token_count INTEGER NOT NULL);
CREATE INDEX kg_aliases_node ON kg_aliases(node_id);
CREATE TABLE mask_hits(unit_id TEXT NOT NULL,event_family_id TEXT NOT NULL,
 pattern_sha256 TEXT NOT NULL,unit_disclosed_at TEXT NOT NULL,family_earliest_at TEXT NOT NULL,
 unit_compact_start INTEGER NOT NULL CHECK(unit_compact_start>=0),
 pattern_compact_start INTEGER NOT NULL CHECK(pattern_compact_start>=0),
 overlap_chars INTEGER NOT NULL CHECK(overlap_chars>=40),matched_compact_sha256 TEXT NOT NULL,
 PRIMARY KEY(unit_id,event_family_id,pattern_sha256));
CREATE INDEX mask_family ON mask_hits(event_family_id);
CREATE TABLE masked_announcements(announcement_id TEXT PRIMARY KEY);
CREATE TABLE corpus_stats(kind TEXT NOT NULL,announcement_id TEXT NOT NULL,scope TEXT NOT NULL,
 known_at TEXT NOT NULL,records INTEGER NOT NULL,tokens INTEGER NOT NULL,
 PRIMARY KEY(kind,announcement_id,scope,known_at));
CREATE VIRTUAL TABLE text_chunks_fts USING fts5(tokens,content='text_chunks',content_rowid='rowid');
CREATE VIRTUAL TABLE fact_texts_fts USING fts5(tokens,content='fact_texts',content_rowid='rowid');
CREATE VIRTUAL TABLE kg_aliases_fts USING fts5(tokens,content='kg_aliases',content_rowid='rowid');
CREATE VIRTUAL TABLE text_chunks_vocab USING fts5vocab(text_chunks_fts,'instance');
CREATE VIRTUAL TABLE fact_texts_vocab USING fts5vocab(fact_texts_fts,'instance');
CREATE VIRTUAL TABLE kg_aliases_vocab USING fts5vocab(kg_aliases_fts,'instance');
'''


def _rows(cursor):
    fields = [item[0] for item in cursor.description]
    for row in cursor:
        yield dict(zip(fields, row))


def _connect_readonly(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Retrieval index has not been built: {path}')
    connection = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute('PRAGMA temp_store=MEMORY')
    status = connection.execute("SELECT value FROM metadata WHERE key='status'").fetchone()
    if status is None or status[0] != 'complete':
        connection.close()
        raise ValueError('Retrieval index is incomplete; do not reuse partial outputs')
    return connection


def _default_index_path():
    return data_root() / load_kg_config()[0]['output_root'] / 'retrieval_fts.sqlite'


def load_static_mask(index_path=None):
    connection = _connect_readonly(index_path or _default_index_path())
    try:
        units = frozenset(
            row[0] for row in connection.execute('SELECT DISTINCT unit_id FROM mask_hits')
        )
        announcements = frozenset(
            row[0] for row in connection.execute('SELECT announcement_id FROM masked_announcements')
        )
        return units, announcements
    finally:
        connection.close()


def build_retrieval_base(
    db, run_id, counts, config, config_sha, progress=print, *, output_path=None, mask=None
):
    """Create one new derived index; reopening a completed build writes nothing.

    The caller owns the registered run, clean-worktree gate, offline guard and
    historical-source fingerprints.  Existing incomplete files are preserved.
    """
    path = (
        Path(output_path)
        if output_path is not None
        else data_root() / config['output_root'] / 'retrieval_fts.sqlite'
    )
    source_counts = {
        'text_units': db.execute('SELECT count(*) FROM text_unit').fetchone()[0],
        'facts': db.execute('SELECT count(*) FROM kg_fact_text').fetchone()[0],
        'aliases': db.execute('SELECT count(*) FROM kg_node_alias').fetchone()[0],
    }
    mask = mask or FocusMask.from_benchmark()
    if path.exists():
        existing = _connect_readonly(path)
        try:
            metadata = dict(existing.execute('SELECT key,value FROM metadata'))
            if (
                metadata['config_sha256'] != config_sha
                or json.loads(metadata['source_counts']) != source_counts
                or json.loads(metadata['mask_policy']) != mask.metadata()
            ):
                raise ValueError(
                    'Existing retrieval index differs from the frozen source/configuration'
                )
            result = json.loads(metadata['summary'])
            counts.update(result)
            counts.update(index_reused=True, index_writes=0)
            return result
        finally:
            existing.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        connection.execute('PRAGMA temp_store=MEMORY')
        connection.executescript(SCHEMA)
        connection.execute('PRAGMA journal_mode=WAL')
        connection.execute('PRAGMA foreign_keys=ON')
        connection.executemany(
            'INSERT INTO metadata VALUES(?,?)',
            [
                ('status', 'building'),
                ('config_sha256', config_sha),
                ('run_id', str(run_id)),
                ('source_counts', canonical_json(source_counts)),
                ('mask_policy', canonical_json(mask.metadata())),
            ],
        )
        connection.commit()
        chunk_count, core_count, unit_count, masked_count = 0, 0, 0, 0
        blocked_units, blocked_announcements = set(), set()
        stats = defaultdict(lambda: [0, 0])
        for unit in _rows(
            db.execute('''SELECT u.*,v.effective_from AS unit_disclosed_at
                FROM text_unit u JOIN document_pit_version v USING(announcement_id) ORDER BY u.unit_id''')
        ):
            hits = mask.match_evidence(unit['text'], unit['unit_disclosed_at'])
            blocked = bool(hits)
            if blocked:
                blocked_units.add(unit['unit_id'])
                masked_count += 1
            connection.executemany(
                'INSERT INTO mask_hits VALUES(?,?,?,?,?,?,?,?,?)',
                [
                    (unit['unit_id'],)
                    + tuple(
                        hit[key]
                        for key in (
                            'event_family_id',
                            'pattern_sha256',
                            'unit_disclosed_at',
                            'family_earliest_at',
                            'unit_compact_start',
                            'pattern_compact_start',
                            'overlap_chars',
                            'matched_compact_sha256',
                        )
                    )
                    for hit in hits
                ],
            )
            for chunk in iter_chunks(
                unit, config['chunk_max_chars'], config['chunk_overlap_chars']
            ):
                tokens = lexical_tokens(chunk['text'])
                connection.execute(
                    '''INSERT INTO text_chunks(chunk_id,unit_id,announcement_id,is_core_topic,
                    char_start,char_end,chunk_sha256,text,tokens,token_count,blocked) VALUES(?,?,?,?,?,?,?,?,?,?,?)''',
                    tuple(
                        chunk[key]
                        for key in (
                            'chunk_id',
                            'unit_id',
                            'announcement_id',
                            'is_core_topic',
                            'char_start',
                            'char_end',
                            'chunk_sha256',
                            'text',
                        )
                    )
                    + (' '.join(tokens), len(tokens), int(blocked)),
                )
                chunk_count += 1
                core_count += chunk['is_core_topic']
                if not blocked:
                    for scope in (
                        ('all_mda', 'core_5_topics') if chunk['is_core_topic'] else ('all_mda',)
                    ):
                        value = stats['text_chunks', chunk['announcement_id'], scope, '']
                        value[0] += 1
                        value[1] += len(tokens)
            unit_count += 1
            if unit_count % 10000 == 0:
                connection.commit()
                progress(
                    f'S11 retrieval text units {unit_count}/{source_counts["text_units"]}; chunks {chunk_count}'
                )
        connection.executemany(
            'INSERT INTO masked_announcements VALUES(?)',
            [(value,) for value in sorted(blocked_announcements)],
        )
        fact_count = 0
        for fact in _rows(
            db.execute('''SELECT f.*,e.unit_id FROM kg_fact_text f
                                       JOIN kg_edge e ON e.edge_id=f.edge_id ORDER BY f.edge_id''')
        ):
            tokens = lexical_tokens(fact['text'])
            blocked = (
                fact['unit_id'] in blocked_units or fact['announcement_id'] in blocked_announcements
            )
            connection.execute(
                '''INSERT INTO fact_texts(edge_id,fact_id,unit_id,announcement_id,disclosed_at,
                text_sha256,text,tokens,token_count,blocked) VALUES(?,?,?,?,?,?,?,?,?,?)''',
                tuple(
                    fact[key]
                    for key in (
                        'edge_id',
                        'fact_id',
                        'unit_id',
                        'announcement_id',
                        'disclosed_at',
                        'text_sha256',
                        'text',
                    )
                )
                + (' '.join(tokens), len(tokens), int(blocked)),
            )
            if not blocked:
                value = stats[
                    'fact_texts', fact['announcement_id'], 'core_5_topics', fact['disclosed_at']
                ]
                value[0] += 1
                value[1] += len(tokens)
            fact_count += 1
            if fact_count % 25000 == 0:
                connection.commit()
                progress(f'S11 retrieval fact texts {fact_count}/{source_counts["facts"]}')
        alias_count = 0
        for alias in _rows(db.execute('SELECT * FROM kg_node_alias ORDER BY alias_id')):
            tokens = lexical_tokens(alias['alias_text'])
            connection.execute(
                '''INSERT INTO kg_aliases(alias_id,node_id,alias_source,effective_from,effective_to,
                text,text_sha256,tokens,token_count) VALUES(?,?,?,?,?,?,?,?,?)''',
                tuple(
                    alias[key]
                    for key in (
                        'alias_id',
                        'node_id',
                        'alias_source',
                        'effective_from',
                        'effective_to',
                    )
                )
                + (
                    alias['alias_text'],
                    sha256_text(alias['alias_text']),
                    ' '.join(tokens),
                    len(tokens),
                ),
            )
            alias_count += 1
            if alias_count % 50000 == 0:
                connection.commit()
                progress(f'S11 retrieval aliases {alias_count}/{source_counts["aliases"]}')
        for table in ('text_chunks', 'fact_texts', 'kg_aliases'):
            connection.execute(f"INSERT INTO {table}_fts({table}_fts) VALUES('rebuild')")
            connection.execute(
                f"INSERT INTO {table}_fts({table}_fts,rank) VALUES('integrity-check',1)"
            )
            connection.commit()
        if (
            unit_count != source_counts['text_units']
            or fact_count != source_counts['facts']
            or alias_count != source_counts['aliases']
        ):
            raise ValueError('Derived retrieval source counts are incomplete')
        connection.executemany(
            'INSERT INTO corpus_stats VALUES(?,?,?,?,?,?)',
            [key + tuple(value) for key, value in sorted(stats.items())],
        )
        summary = {
            **source_counts,
            'chunks': chunk_count,
            'core_chunks': core_count,
            'indexed_facts': fact_count,
            'indexed_aliases': alias_count,
            'masked_units': masked_count,
            'masked_announcements': len(blocked_announcements),
            'mask_hits': connection.execute('SELECT count(*) FROM mask_hits').fetchone()[0],
        }
        connection.execute('INSERT INTO metadata VALUES(?,?)', ('summary', canonical_json(summary)))
        connection.commit()
        if connection.execute('PRAGMA quick_check').fetchall() != [('ok',)]:
            raise ValueError('Derived FTS quick_check failed')
        connection.execute("UPDATE metadata SET value='complete' WHERE key='status'")
        connection.commit()
        connection.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        counts.update(summary)
        counts.update(index_reused=False, index_writes=1)
        return summary
    finally:
        connection.close()


def _budget(value):
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError('Budget must be a nonnegative integer record count')
    return value


def _microseconds(instant):
    """Exact UTC microseconds; never round timestamps through a float."""
    difference = instant - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (difference.days * 86400 + difference.seconds) * 1000000 + difference.microseconds


class RetrievalIndex:
    def __init__(self, db, index_path=None):
        self.db = db
        self.connection = _connect_readonly(index_path or _default_index_path())
        self._blocked_units = frozenset(
            row[0] for row in self.connection.execute('SELECT DISTINCT unit_id FROM mask_hits')
        )
        self._blocked_announcements = frozenset(
            row[0]
            for row in self.connection.execute('SELECT announcement_id FROM masked_announcements')
        )
        self._nodes_by_availability = None
        self._alias_intervals = None
        self._corpus_stats = [
            dict(row) for row in self.connection.execute('SELECT * FROM corpus_stats')
        ]
        for row in self._corpus_stats:
            row['known_at'] = parse_instant(row['known_at']) if row['known_at'] else None
        self._rank_metadata = {}
        self._posting_cache = OrderedDict()
        self._posting_cache_bytes = 0
        self._posting_cache_postings = 0
        self._posting_cache_max_bytes = 512 * 1024 * 1024
        self._posting_cache_max_postings = 32_000_000
        self._posting_cache_max_terms = 4096

    def close(self):
        self.connection.close()

    def blocked_unit_ids(self):
        return self._blocked_units

    def blocked_announcement_ids(self):
        return self._blocked_announcements

    def mask_hits_for_family(self, event_family_id):
        return [
            dict(row)
            for row in self.connection.execute(
                'SELECT * FROM mask_hits WHERE event_family_id=? ORDER BY unit_id,pattern_sha256',
                (event_family_id,),
            )
        ]

    def documents_as_of(self, text_cutoff):
        return select_documents_as_of(self.db, text_cutoff)

    def _context(self, text_cutoff):
        cutoff = parse_instant(text_cutoff)
        documents = self.documents_as_of(cutoff)
        active = {row['announcement_id'] for row in documents}
        eligible = active - self._blocked_announcements
        return cutoff, documents, active, eligible

    def _metadata(self, table):
        """Load immutable compact row metadata once, without source long text."""
        if table in self._rank_metadata:
            return self._rank_metadata[table]
        if table not in ('text_chunks', 'fact_texts', 'kg_aliases'):
            raise ValueError('Unknown retrieval table')
        maximum = self.connection.execute(f'SELECT coalesce(max(rowid),0) FROM {table}').fetchone()[
            0
        ]
        metadata = {
            'present': np.zeros(maximum + 1, dtype=bool),
            'token_count': np.zeros(maximum + 1, dtype=np.int64),
        }
        cursor = self.connection.cursor()
        cursor.row_factory = None
        if table == 'kg_aliases':
            metadata['alias_rowids'] = {}
            metadata['known_ties'] = [None] * (maximum + 1)
            starts = {}
            for rowid, length, alias_id, node, text, start, source in cursor.execute(
                'SELECT rowid,token_count,alias_id,node_id,text,effective_from,alias_source FROM kg_aliases'
            ):
                metadata['present'][rowid] = True
                metadata['token_count'][rowid] = length
                metadata['alias_rowids'][alias_id] = rowid
                if start not in starts:
                    starts[start] = parse_instant(start).isoformat()
                metadata['known_ties'][rowid] = (node, text, starts[start], source)
        else:
            metadata.update(
                ann_codes=np.zeros(maximum + 1, dtype=np.int32),
                ann_to_code={},
                blocked=np.zeros(maximum + 1, dtype=bool),
                core=np.ones(maximum + 1, dtype=bool),
            )
            if table == 'fact_texts':
                metadata['disclosed_us'] = np.zeros(maximum + 1, dtype=np.int64)
            last = 'is_core_topic' if table == 'text_chunks' else 'disclosed_at'
            times = {}
            for rowid, length, announcement, blocked, value in cursor.execute(
                f'SELECT rowid,token_count,announcement_id,blocked,{last} FROM {table}'
            ):
                metadata['present'][rowid] = True
                metadata['token_count'][rowid] = length
                code = metadata['ann_to_code'].setdefault(
                    announcement, len(metadata['ann_to_code']) + 1
                )
                metadata['ann_codes'][rowid] = code
                metadata['blocked'][rowid] = bool(blocked)
                if table == 'text_chunks':
                    metadata['core'][rowid] = bool(value)
                else:
                    if value not in times:
                        times[value] = _microseconds(parse_instant(value))
                    metadata['disclosed_us'][rowid] = times[value]
        self._rank_metadata[table] = metadata
        return metadata

    def _postings(self, table, term):
        """Only raw doc/tf postings are cached, never PIT-dependent df/scores."""
        key = table, term
        if key in self._posting_cache:
            self._posting_cache.move_to_end(key)
            return self._posting_cache[key]
        if table not in ('text_chunks', 'fact_texts', 'kg_aliases'):
            raise ValueError('Unknown retrieval table')
        cursor = self.connection.cursor()
        cursor.row_factory = None
        rows = cursor.execute(
            f'SELECT doc,count(*) FROM {table}_vocab WHERE term=? GROUP BY doc', (term,)
        )
        postings = np.fromiter(rows, dtype=np.dtype([('doc', np.int64), ('tf', np.int64)]))
        postings.flags.writeable = False
        if (
            postings.nbytes <= self._posting_cache_max_bytes
            and len(postings) <= self._posting_cache_max_postings
            and self._posting_cache_max_terms > 0
        ):
            while self._posting_cache and (
                self._posting_cache_bytes + postings.nbytes > self._posting_cache_max_bytes
                or self._posting_cache_postings + len(postings) > self._posting_cache_max_postings
                or len(self._posting_cache) >= self._posting_cache_max_terms
            ):
                _, old = self._posting_cache.popitem(last=False)
                self._posting_cache_bytes -= old.nbytes
                self._posting_cache_postings -= len(old)
            self._posting_cache[key] = postings
            self._posting_cache_bytes += postings.nbytes
            self._posting_cache_postings += len(postings)
        return postings

    def _rank(
        self, table, query, active, *, cutoff, budget, scope='core_5_topics', allowed_aliases=None
    ):
        terms = query_tokens(query)
        if not terms or not budget:
            return []
        metadata = self._metadata(table)
        if table == 'kg_aliases':
            eligible = np.zeros(len(metadata['present']), dtype=bool)
            eligible[[metadata['alias_rowids'][alias] for alias in allowed_aliases]] = True
        else:
            documents = np.zeros(len(metadata['ann_to_code']) + 1, dtype=bool)
            documents[
                [
                    metadata['ann_to_code'][announcement]
                    for announcement in active
                    if announcement in metadata['ann_to_code']
                ]
            ] = True
            eligible = metadata['present'] & ~metadata['blocked'] & documents[metadata['ann_codes']]
            if table == 'text_chunks' and scope == 'core_5_topics':
                eligible &= metadata['core']
            elif table == 'fact_texts':
                eligible &= metadata['disclosed_us'] <= _microseconds(cutoff)
        n = int(np.count_nonzero(eligible))
        total_tokens = int(metadata['token_count'][eligible].sum(dtype=np.int64))
        if not n:
            return []
        average = total_tokens / n
        scores = np.zeros(len(eligible), dtype=np.float64)
        for term in terms:
            postings = self._postings(table, term)
            permitted = eligible[postings['doc']]
            docs = postings['doc'][permitted]
            frequency = postings['tf'][permitted]
            df = len(docs)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            lengths = metadata['token_count'][docs]
            scores[docs] += (
                idf * frequency * 2.2 / (frequency + 1.2 * (0.25 + 0.75 * lengths / average))
            )
        candidates = np.flatnonzero(scores > 0)
        if table == 'kg_aliases':
            best_alias = {}
            for rowid in candidates:
                known_fields = metadata['known_ties'][rowid]
                key = (-float(scores[rowid]), *known_fields)
                previous = best_alias.get(known_fields[0])
                if previous is None or key < previous[0]:
                    best_alias[known_fields[0]] = (key, int(rowid))
            selected = heapq.nsmallest(budget, best_alias.values(), key=lambda item: item[0])
            results = []
            for key, rowid in selected:
                row = dict(
                    self.connection.execute(
                        'SELECT * FROM kg_aliases WHERE rowid=?', (rowid,)
                    ).fetchone()
                )
                public = {
                    name: row[name]
                    for name in ('node_id', 'alias_source', 'text', 'text_sha256', 'token_count')
                }
                public['effective_from'] = parse_instant(row['effective_from']).isoformat()
                public['pit_link_id'] = 'pit_link:' + sha256_text(
                    canonical_json(
                        [
                            public[name]
                            for name in ('node_id', 'text', 'alias_source', 'effective_from')
                        ]
                    )
                )
                public['score'] = -key[0]
                results.append(public)
            return results
        results = []
        selected = candidates[np.lexsort((candidates, -scores[candidates]))[:budget]]
        for rowid in selected:
            row = dict(
                self.connection.execute(
                    f'SELECT * FROM {table} WHERE rowid=?', (int(rowid),)
                ).fetchone()
            )
            row.pop('tokens')
            row['score'] = float(scores[rowid])
            results.append(row)
        return results

    @staticmethod
    def _result(active, eligible, items):
        return {
            'active_announcements': sorted(active),
            'eligible_announcements': sorted(eligible),
            'items': items,
        }

    def search_b(self, query, *, text_cutoff=None, budget=10, scope='core_5_topics'):
        cutoff, _, active, eligible = self._context(text_cutoff)
        if scope not in ('core_5_topics', 'all_mda'):
            raise ValueError('Unknown text scope')
        budget = _budget(budget)
        return self._result(
            active,
            eligible,
            self._rank('text_chunks', query, eligible, cutoff=cutoff, budget=budget, scope=scope),
        )

    def search_f(self, query, *, text_cutoff=None, budget=10):
        cutoff, _, active, eligible = self._context(text_cutoff)
        budget = _budget(budget)
        return self._result(
            active,
            eligible,
            self._rank('fact_texts', query, eligible, cutoff=cutoff, budget=budget),
        )

    def link_c(self, query, *, text_cutoff=None, budget=10):
        cutoff, _, active, eligible = self._context(text_cutoff)
        budget = _budget(budget)
        if not budget:
            return self._result(active, eligible, [])
        if self._nodes_by_availability is None:
            groups = defaultdict(lambda: defaultdict(set))
            for row in _rows(
                self.db.execute('''SELECT announcement_id,unit_id,disclosed_at,subject_node_id,object_node_id,
                                                qualifier_product_node_id,qualifier_region_node_id FROM kg_edge''')
            ):
                if (
                    row['unit_id'] not in self._blocked_units
                    and row['announcement_id'] not in self._blocked_announcements
                ):
                    group = groups[row['announcement_id']][parse_instant(row['disclosed_at'])]
                    group.update(
                        value for key, value in row.items() if key.endswith('node_id') and value
                    )
            self._nodes_by_availability = groups
            self._alias_intervals = [
                (
                    row['alias_id'],
                    row['node_id'],
                    parse_instant(row['effective_from']),
                    parse_instant(row['effective_to']) if row['effective_to'] else None,
                    row['token_count'],
                )
                for row in self.connection.execute(
                    'SELECT alias_id,node_id,effective_from,effective_to,token_count FROM kg_aliases'
                )
            ]
        nodes = set()
        for announcement_id in eligible:
            for available_at, values in self._nodes_by_availability.get(
                announcement_id, {}
            ).items():
                if available_at <= cutoff:
                    nodes.update(values)
        aliases = {}
        for alias_id, node_id, start, end, token_count in self._alias_intervals:
            if node_id in nodes and start <= cutoff and (end is None or cutoff < end):
                aliases[alias_id] = token_count
        ranked = self._rank(
            'kg_aliases', query, eligible, cutoff=cutoff, allowed_aliases=aliases, budget=budget
        )
        return self._result(active, eligible, ranked)

    def background_d(self, *, text_cutoff=None, budget=10):
        """No news or news-derived argument exists in this public signature."""
        cutoff, documents, active, eligible = self._context(text_cutoff)
        budget = _budget(budget)
        items = []
        for document in sorted(
            documents,
            key=lambda row: (
                parse_instant(row['effective_from']),
                row['announcement_id'],
            ),
            reverse=True,
        ):
            if document['announcement_id'] not in eligible:
                continue
            remaining = budget - len(items)
            if remaining <= 0:
                break
            rows = self.connection.execute(
                '''SELECT chunk_id,unit_id,announcement_id,is_core_topic,char_start,char_end,
                chunk_sha256,text FROM text_chunks WHERE announcement_id=? AND blocked=0 AND is_core_topic=1
                ORDER BY chunk_id LIMIT ?''',
                (document['announcement_id'], remaining),
            )
            items.extend(dict(row) for row in rows)
        return self._result(active, eligible, items)

    def background_e(self, *, text_cutoff=None, budget=10):
        """Deterministic graph facts with the same date-only background order."""
        cutoff, documents, active, eligible = self._context(text_cutoff)
        budget = _budget(budget)
        items = []
        for document in sorted(
            documents,
            key=lambda row: (
                parse_instant(row['effective_from']),
                row['announcement_id'],
            ),
            reverse=True,
        ):
            if document['announcement_id'] not in eligible:
                continue
            remaining = budget - len(items)
            if remaining <= 0:
                break
            for row in _rows(
                self.db.execute(
                    '''SELECT * FROM kg_edge WHERE announcement_id=? ORDER BY edge_id''',
                    (document['announcement_id'],),
                )
            ):
                if (
                    row['unit_id'] not in self._blocked_units
                    and parse_instant(row['disclosed_at']) <= cutoff
                ):
                    items.append(row)
                    if len(items) >= budget:
                        break
        return self._result(active, eligible, items)
