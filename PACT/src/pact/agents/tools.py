"""Search, company lookup and related-item tools with a shared session budget."""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter, OrderedDict, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from pact.assets import _safe_path
from pact.corpus.versions import _instant
from pact.extraction.schema import CORE_TOPICS, ENTITY_TYPES
from pact.retrieval.context import CompactContextRenderer
from pact.retrieval.facts import REL_W
from pact.retrieval.graph import HybridRetrieval
from pact.retrieval.ranking import _mention_text, question_query
from pact.retrieval.vectors import DenseIndex
from pact.serialization import canonical_json, sha256_text
from pact.storage import data_root, load_retrieval_config

BASE_CONDITIONS = ('B_agent', 'F_agent', 'C_agent')

# Maximum records per call, followed by the defaults for the three tools.
LIMITS = {'B_agent': (15, 8, 4, 6), 'F_agent': (20, 12, 10, 10), 'C_agent': (20, 12, 10, 12)}
LIMITS['B_agent_sym'] = LIMITS['C_agent']


def source_arm(condition):
    """Equal quotas change the record counts only. Both text systems read passages."""
    return 'B_agent' if condition == 'B_agent_sym' else condition


SIGNATURES = {
    'B_agent': [
        'search_text_chunks(query="", use_news_hybrid=False, topic=None, top_k=8)',
        'get_company_text_chunks(company, topic=None, top_k=4)',
        'find_similar_text_chunks(chunk_id, top_k=6)',
    ],
    'F_agent': [
        'search_fact_texts(query="", use_news_hybrid=False, relation_type=None, top_k=12)',
        'get_company_fact_texts(company, relation_type=None, top_k=10)',
        'find_similar_fact_texts(record_id, top_k=10)',
    ],
    'C_agent': [
        'search_kg(query="", use_news_hybrid=False, entity_type=None, top_k=12)',
        'get_company_kg_edges(company, relation_type=None, direction="both", top_k=10)',
        'expand_kg_neighbors(entity, relation_types=None, direction="both", max_hops=2, top_k=12)',
    ],
}


PARAMETER_HELP = {
    'B_agent': (
        'topic 可选 '
        + ', '.join(CORE_TOPICS)
        + '。chunk_id 须照抄已返回 JSON 的 record_id 原值，勿填 [B1] 序号。'
    ),
    'F_agent': (
        'relation_type 可选 '
        + ', '.join(REL_W)
        + '。record_id 须照抄已返回 JSON 的 record_id 原值，勿填 [B1] 序号。'
    ),
    'C_agent': (
        'entity_type 可选 '
        + ', '.join(ENTITY_TYPES)
        + '。relation_type 或 relation_types 列表元素可选 '
        + ', '.join(REL_W)
        + '。direction 可选 both, outbound, inbound。'
    ),
}


SIGNATURES['B_agent_sym'] = [
    re.sub(r'top_k=\d+', f'top_k={limit}', signature)
    for signature, limit in zip(SIGNATURES['B_agent'], LIMITS['B_agent_sym'][1:], strict=True)
]
PARAMETER_HELP['B_agent_sym'] = PARAMETER_HELP['B_agent']
_TOOLS = {key: tuple(s.split('(')[0] for s in values) for key, values in SIGNATURES.items()}


class BadCall(ValueError):
    """Only expected model argument errors become observations."""


def _parse(condition, call):
    limits = LIMITS[condition]
    condition = source_arm(condition)
    if (
        not isinstance(call, dict)
        or set(call) != {'tool', 'args'}
        or call['tool'] not in _TOOLS[condition]
        or not isinstance(call['args'], dict)
    ):
        raise BadCall('工具或参数格式错误')
    op = _TOOLS[condition].index(call['tool'])
    args = dict(call['args'])
    allowed = {'top_k'}
    if op == 0:
        allowed.update(('query', 'use_news_hybrid'))
    elif op == 1:
        allowed.add('company')
    elif condition == 'C_agent':
        allowed.update(('entity', 'relation_types', 'max_hops'))
    else:
        allowed.add('chunk_id' if condition == 'B_agent' else 'record_id')
    if op < 2:
        allowed.add(
            'topic'
            if condition == 'B_agent'
            else 'entity_type'
            if op == 0 and condition == 'C_agent'
            else 'relation_type'
        )
    if condition == 'C_agent' and op > 0:
        allowed.add('direction')
    if args.keys() - allowed:
        raise BadCall('未知参数')
    for field, default, maximum in [('top_k', limits[op + 1], limits[0]), ('max_hops', 2, 2)]:
        if field in allowed:
            value = args.get(field, default)
            if type(value) is not int:
                raise BadCall(field + ' 应为整数')
            args[field] = min(maximum, max(1, value))
    for field in ('company', 'chunk_id', 'record_id', 'entity', 'query'):
        if field in allowed:
            value = args.get(field, '')
            if not isinstance(value, str) or (field != 'query' and not value.strip()):
                raise BadCall('请提供字符串参数 ' + field)
            args[field] = value.strip()
    if type(args.get('use_news_hybrid', False)) is not bool:
        raise BadCall('use_news_hybrid 应为布尔值')
    for field, values in [
        ('topic', CORE_TOPICS),
        ('entity_type', ENTITY_TYPES),
        ('relation_type', tuple(REL_W)),
    ]:
        if args.get(field) is not None and args[field] not in values:
            args[field] = None
    if args.get('direction') in ('in', 'out'):
        args['direction'] += 'bound'
    if args.get('direction', 'both') not in ('both', 'outbound', 'inbound'):
        raise BadCall('direction 可选 both,outbound,inbound')
    relations = args.get('relation_types')
    if relations is not None:
        if not isinstance(relations, list):
            relations = [relations]
        args['relation_types'] = [v for v in relations if isinstance(v, str) and v in REL_W] or None
    return op, args


@dataclass
class _Scope:
    cutoff: object
    eligible: frozenset
    documents: dict
    listed: dict | None = None
    names: dict | None = None


def _remember(cache, key, value, limit):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > limit:
        cache.popitem(last=False)
    return value


def _company_input(name):
    value = name.removeprefix('company:').strip()
    return re.sub(r'^([0-9]{6})\.(?:SZ|SH)$', r'\1', value, flags=re.I)


def _search_hits(args, known, news, retrieve):
    """Switch only after the current filtered, nonempty hybrid prefix was actually returned."""
    custom = args['query']
    if not custom or args.get('use_news_hybrid'):
        hits = retrieve(news, 'hybrid_rrf')
        if not known or not custom:
            return hits
        hits = list(hits)
        if not hits or any(item['record_id'] not in known for item, _ in hits[: args['top_k']]):
            return hits
    return retrieve(custom, 'bm25_only')


def _visible(row, scope, index, table):
    if (
        row['blocked']
        or row['announcement_id'] not in scope.eligible
        or row['unit_id'] in index.blocked_unit_ids()
        or row['announcement_id'] in index.blocked_announcement_ids()
    ):
        return False
    if table == 'text_chunks':
        return bool(row['is_core_topic'])
    return _instant(row['disclosed_at']) <= scope.cutoff


def _steps(snapshot, node, direction, relations):
    """Directed subject/object incidences only. An issuer is not a substitute for an endpoint."""
    for edge in snapshot.index.by_node.get(node, ()):
        if not snapshot.visible(edge) or (relations is not None and edge.relation not in relations):
            continue
        if node == edge.subject and direction != 'inbound':
            other = edge.other
        elif node == edge.other and direction != 'outbound':
            other = edge.subject
        else:
            continue
        if other != node:
            yield other, edge


def _weight(edge):
    return edge.rel_w * edge.hop_exp * edge.status_mult


def _paths(snapshot, start, direction, relations, hops):
    """Best simple path per listed endpoint. Decay a second hop by C5's 0.30 and PIT specificity."""
    first, best = {}, {}
    for neighbor, edge in _steps(snapshot, start, direction, relations):
        candidate = (-_weight(edge), (edge.edge_id,))
        if neighbor not in first or candidate < first[neighbor]:
            first[neighbor] = candidate
    for node, (negative, ids) in first.items():
        if snapshot.listed(node):
            best[node] = (negative, ids)
    if hops == 2:
        for node, (negative, ids) in first.items():
            prior = 0.30 * (0.95 if snapshot.listed(node) else snapshot.idf(node))
            for target, edge in _steps(snapshot, node, direction, relations):
                if target == start or not snapshot.listed(target):
                    continue
                candidate = (negative * prior * _weight(edge), (*ids, edge.edge_id))
                if target not in best or candidate < best[target]:
                    best[target] = candidate
    return sorted((score, node, ids) for node, (score, ids) in best.items())


class AgentTools:
    """Use one synchronous session per worker. Never retain observations or seen IDs across episodes."""

    def __init__(self, db):
        self._stack = ExitStack()
        path = (
            db
            if isinstance(db, (str, Path))
            else next(r[2] for r in db.execute('PRAGMA database_list') if r[1] == 'main')
        )
        if not path:
            raise ValueError('Agent tools require a separate read-only database connection')
        try:
            self.db = sqlite3.connect(
                Path(path).resolve().as_uri() + '?mode=ro', uri=True, timeout=60
            )
            self._stack.callback(self.db.close)
            self.db.row_factory = sqlite3.Row
            self.db.execute('PRAGMA query_only=ON')
            self.db.execute('PRAGMA temp_store=MEMORY')
            self.config = load_retrieval_config()
            self._dense = None
            self.session = self._stack.enter_context(HybridRetrieval(self.db, self.config, self))
            self.index = self.session.index
            self.fts = self.index.connection
            self.fts.execute('PRAGMA busy_timeout=60000')
            self.resolver = self.session._pit_security()
            self.renderer = CompactContextRenderer(self.db, resolver=self.resolver)
            self._scopes, self._ranks, self._topics = OrderedDict(), OrderedDict(), OrderedDict()
            self._aliases = None
            self._mode = None
        except BaseException:
            self.close()
            raise

    def close(self):
        self._stack.close()
        if getattr(self, 'session', None) is not None:
            self.session.dense = None
            self.session = self.index = self._dense = self.renderer = self.resolver = None
            self._aliases = self._scopes = self._ranks = self._topics = None

    def score_many(self, query_sha256, original_sha256s):
        if self._dense is None:
            self._dense = self._stack.enter_context(
                DenseIndex(_safe_path(data_root(), self.config['dense_output_root']))
            )
            self._dense.cache_positions()
        return self._dense.score_many(query_sha256, original_sha256s)

    def _isolate(self, condition):
        if condition == self._mode:
            return

        def authorize(action, table, column, database, source):
            if action == sqlite3.SQLITE_READ:
                allowed = {
                    'document_pit_version',
                    'security_name_interval',
                    'security_market_map',
                    'kg_node_alias',
                }
                if condition == 'B_agent':
                    allowed.add('text_unit')
                elif condition == 'C_agent':
                    allowed.update(('kg_node', 'kg_edge', 'json_each', 'sqlite_master'))
                if table not in allowed:
                    return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        self.db.set_authorizer(authorize)
        self._mode = condition

    def _scope(self, question):
        if question.get('set') != 'main':
            raise PermissionError('Only main questions may call S18 tools')
        cutoff = _instant(question['_normalized_text_cutoff'])
        if cutoff not in self._scopes:
            _, docs, _, eligible = self.session._context(cutoff)
            mapping = {
                d['company_key']: d['announcement_id']
                for d in docs
                if d['announcement_id'] in eligible
            }
            _remember(self._scopes, cutoff, _Scope(cutoff, frozenset(eligible), mapping), 16)
        self._scopes.move_to_end(cutoff)
        return self._scopes[cutoff]

    def _companies(self, scope):
        if scope.listed is not None:
            return
        if self._aliases is None:
            self._aliases = defaultdict(list)
            for (
                key,
                text,
                start,
                end,
            ) in self.fts.execute("""SELECT node_id,text,effective_from,effective_to
                FROM kg_aliases WHERE alias_source='report_legal_name'"""):
                self._aliases[key.removeprefix('company:')].append(
                    (_mention_text(text), _instant(start), _instant(end) if end else None)
                )
        listed, names = {}, defaultdict(set)
        for key, aid in scope.documents.items():
            security = self.resolver.resolve(key, scope.cutoff)
            if security['listed_as_of']:
                listed[key] = aid
                names[security['pit_code']].add(key)
                names[_mention_text(security['pit_name'])].add(key)
                for alias, start, end in self._aliases.get(key, ()):
                    if start <= scope.cutoff and (end is None or scope.cutoff < end):
                        names[alias].add(key)
        scope.listed, scope.names = listed, names

    def _company(self, scope, name):
        self._companies(scope)
        value = _company_input(name)
        if value in scope.listed:
            return value
        keys = scope.names.get(_mention_text(value), ())
        return next(iter(keys)) if len(keys) == 1 else None

    def _company_node(self, scope, snapshot, name):
        if name.startswith('company:') and name in snapshot.df:
            return name
        key = self._company(scope, name)
        if key and 'company:' + key in snapshot.df:
            return 'company:' + key
        needle = _mention_text(_company_input(name))
        matches = set()
        for node in snapshot.df:
            if not node.startswith('company:') or not snapshot.listed(node):
                continue
            identity = self.resolver.resolve(node, scope.cutoff)
            if needle in (identity['pit_code'], _mention_text(identity['pit_name'])):
                matches.add(node)
        return next(iter(matches)) if len(matches) == 1 else None

    def _topic(self, unit):
        if unit not in self._topics:
            raw = self.db.execute(
                'SELECT topics_json FROM text_unit WHERE unit_id=?', (unit,)
            ).fetchone()
            if not raw:
                raise ValueError('Unbound B text unit')
            _remember(
                self._topics, unit, tuple(t for t in json.loads(raw[0]) if t in CORE_TOPICS), 16384
            )
        return self._topics[unit]

    def _company_rows(self, table, aid, query, cutoff):
        key = 'chunk_id' if table == 'text_chunks' else 'edge_id'
        source = self.fts.execute(
            f'SELECT * FROM {table} WHERE announcement_id=? AND blocked=0 ORDER BY {key}', (aid,)
        )
        rows = {r[key]: dict(r) for r in source}
        ranked = self.index._rank(table, query, {aid}, cutoff=cutoff, budget=len(rows))
        for row in ranked:
            yield rows.pop(row[key])
        yield from rows.values()

    def _similar(self, table, identity, scope, seen):
        if identity not in seen:
            raise BadCall('仅能使用已返回的记录编号')
        key = 'chunk_id' if table == 'text_chunks' else 'edge_id'
        row = self.fts.execute(f'SELECT * FROM {table} WHERE {key}=?', (identity,)).fetchone()
        if not row or not _visible(row, scope, self.index, table):
            raise BadCall('无可用的已检出记录')
        self._companies(scope)
        source = self.resolver.for_announcement(row['announcement_id'], scope.cutoff)
        if not source['listed_as_of']:
            raise BadCall('源记录须属于在市公司')
        own = scope.names[source['pit_code']]
        others = {aid for company, aid in scope.listed.items() if company not in own}
        return self.session._dense_rank(table, row['text'], others, scope.cutoff)

    def _flat(self, condition, op, args, scope, news, seen, known=None):
        table = 'text_chunks' if condition == 'B_agent' else 'fact_texts'
        if op == 0:

            def retrieve(query, mode):
                key = (scope.cutoff, table, query, mode)
                if key not in self._ranks:
                    hits = self.session._rank(table, query, scope.eligible, scope.cutoff, mode)
                    _remember(self._ranks, key, hits, 48)
                return self._flat_items(table, self._ranks[key], scope, args)

            yield from _search_hits(args, seen if known is None else known, news, retrieve)
            return
        if op == 1:
            key = self._company(scope, args['company'])
            if key is None:
                return
            rows = self._company_rows(table, scope.listed[key], news, scope.cutoff)
        else:
            field = 'chunk_id' if table == 'text_chunks' else 'record_id'
            rows = self._similar(table, args[field], scope, seen)
        yield from self._flat_items(table, rows, scope, args)

    def _flat_items(self, table, rows, scope, args):
        chunks = table == 'text_chunks'
        count = 0
        for row in rows:
            if not _visible(row, scope, self.index, table):
                continue
            security = self.resolver.for_announcement(row['announcement_id'], scope.cutoff)
            if not security['listed_as_of']:
                continue
            if chunks:
                topics = self._topic(row['unit_id'])
                if args.get('topic') is not None and args['topic'] not in topics:
                    continue
                rid = row['chunk_id']
                rendered = self.renderer.render_record(
                    dict(record_type='B', record_id=rid, source=dict(row)),
                    text_cutoff=scope.cutoff,
                    index=count + 1,
                )
                item = dict(
                    record_id=rid, chunk_id=rid, topics=topics, text=rendered['rendered_text']
                )
            else:
                relation = row['text'].partition('\n关系：')[2].partition('\n')[0]
                if relation not in REL_W:
                    raise ValueError('Unknown relation in a frozen flat fact')
                if args.get('relation_type') is not None and args['relation_type'] != relation:
                    continue
                item = dict(
                    record_id=row['edge_id'],
                    relation_type=relation,
                    text=security['pit_code'] + ' ' + security['pit_name'] + ' | ' + row['text'],
                )
            yield item, [security['pit_code']]
            count += 1
            if count == args['top_k']:
                break

    def _card(self, scope, record, index):
        rendered = self.renderer.render_record(record, text_cutoff=scope.cutoff, index=index)
        company = record['company']
        edges = rendered['rendered_evidence']
        if any(
            edge['announcement_id'] not in scope.eligible
            or edge['unit_id'] in self.index.blocked_unit_ids()
            or _instant(edge['disclosed_at']) > scope.cutoff
            for edge in edges
        ):
            raise ValueError('Masked or future evidence on a graph card')
        codes = [s['pit_code'] for s in rendered['pit_securities'] if s['listed_as_of']]
        return dict(
            record_id=record['record_id'],
            node_id=company['node_id'],
            edge_ids=rendered['rendered_edge_ids'],
            text=rendered['rendered_text'],
        ), codes

    def _search(self, scope, snapshot, news, args, known=()):
        def retrieve(query, mode):
            return self._graph_hits(scope, snapshot, args, query, mode)

        yield from _search_hits(args, known, news, retrieve)

    def _graph_hits(self, scope, snapshot, args, query, mode):
        kind = args.get('entity_type')
        key = (scope.cutoff, 'C5', query, mode, kind)
        if key not in self._ranks:
            links = self.session.link_companies(query, text_cutoff=scope.cutoff, mode=mode)
            seeds = [
                s
                for s in links['items']
                if not kind or snapshot.index.node_types[s['node_id']][0] == kind
            ]
            facts = self.session._rank('fact_texts', query, scope.eligible, scope.cutoff, mode)[
                :100
            ]
            if kind:
                nodes = {s['node_id'] for s in seeds}
                facts = [
                    r
                    for r in facts
                    if nodes.intersection(snapshot.index.by_id[r['edge_id']].endpoints())
                ]
            graph = snapshot.rank(seeds=seeds, facts=facts, config=self.config, max_hops=2)
            _remember(self._ranks, key, (seeds, self.session._graph_records(graph)), 48)
        seeds, cards = self._ranks[key]
        for index, record in enumerate(cards[: args['top_k']], 1):
            yield self._card(scope, record, index)
        for seed in seeds[: args['top_k']]:
            node = seed['node_id']
            counts = Counter(
                e.relation for e in snapshot.index.by_node.get(node, ()) if snapshot.visible(e)
            )
            if not counts:
                continue
            label = self.resolver.node_label(node, scope.cutoff)
            security = label['pit_security']
            codes = [security['pit_code']] if security and security['listed_as_of'] else []
            yield (
                dict(
                    record_id='seed:' + node,
                    node_id=node,
                    entity_type=snapshot.index.node_types[node][0],
                    name=label['label'],
                    visible_edges=dict(counts),
                ),
                codes,
            )

    def _entity(self, scope, snapshot, entity):
        if entity in snapshot.df:
            return entity
        company = self._company_node(scope, snapshot, entity)
        if company:
            return company
        needle = _mention_text(entity)
        matches = {
            r['node_id']
            for r in self.session._aliases_for_nodes(snapshot.df, scope.cutoff)
            if r['_mention'] == needle
        }
        return next(iter(matches)) if len(matches) == 1 else None

    def _graph(self, op, args, scope, news, known=()):
        snapshot = self.session._graph_snapshot(scope.eligible, scope.cutoff)
        if op == 0:
            yield from self._search(scope, snapshot, news, args, known)
            return
        direction = args.get('direction', 'both')
        if op == 1:
            node = self._company_node(scope, snapshot, args['company'])
            if not node:
                return
            relations = [args['relation_type']] if args.get('relation_type') else None
            paths = []
            for other, edge in _steps(snapshot, node, direction, relations):
                target = other if snapshot.listed(other) else node
                if snapshot.listed(target):
                    paths.append((-_weight(edge), target, (edge.edge_id,)))
            paths.sort(key=lambda path: (path[0], path[2]))
        else:
            node = self._entity(scope, snapshot, args['entity'])
            if not node:
                return
            paths = _paths(snapshot, node, direction, args.get('relation_types'), args['max_hops'])
        selected = paths[: args['top_k']]
        tags = {
            eid: dict(provenance_tag='关联边' if op == 1 else '邻居路径')
            for _, _, ids in selected
            for eid in ids
        }
        evidence = {row['edge_id']: row for row in snapshot.index.evidence(tags, set(tags))}
        for index, (score, target, ids) in enumerate(selected, 1):
            company = dict(
                node_id=target,
                company_key=target.removeprefix('company:'),
                listed_as_of=True,
                score=-score,
                supporting_edge_ids=list(ids),
            )
            rid = ids[0] if op == 1 else 'path:' + sha256_text(canonical_json([target, *ids]))
            record = dict(
                record_id=rid,
                record_type='C5',
                company=company,
                evidence=[evidence[e] for e in ids],
            )
            item, codes = self._card(scope, record, index)
            item['edges'] = [
                [e['subject_node_id'], e['relation_type'], e['object_node_id']]
                for e in record['evidence']
            ]
            yield item, codes

    def observe(self, question, condition, calls, seen, remaining):
        if (
            condition not in SIGNATURES
            or not isinstance(calls, list)
            or not 1 <= len(calls) <= 3
            or type(remaining) is not int
            or not 0 <= remaining <= 12000
        ):
            raise ValueError('Invalid tool protocol or budget')
        source = source_arm(condition)
        self._isolate(source)
        scope = self._scope(question)
        news = question_query(question)
        ids, companies, lines = [], set(), []
        known = set(seen)
        used = valid = 0

        def append(record):
            nonlocal used
            line = canonical_json(record)
            length = len(line) + bool(lines)
            if used + length > remaining:
                return False
            used += length
            lines.append(line)
            return True

        for call in calls:
            if used == remaining:
                break
            try:
                op, args = _parse(condition, call)
                records = (
                    self._graph(op, args, scope, news, known)
                    if condition == 'C_agent'
                    else self._flat(source, op, args, scope, news, seen, known)
                )
                emitted = False
                for item, codes in records:
                    rid = item['record_id']
                    if rid not in known and append(item):
                        known.add(rid)
                        ids.append(rid)
                        companies.update(codes)
                        emitted = True
                if emitted:
                    valid += 1
                else:
                    append({'hint': '无新命中'})
            except BadCall as exc:
                append({'hint': str(exc)})
        text = '\n'.join(lines)
        if len(text) != used or used > remaining:
            raise AssertionError('S18 atomic tool budget mismatch')
        return dict(text=text, record_ids=ids, company_ids=sorted(companies), valid_calls=valid)
