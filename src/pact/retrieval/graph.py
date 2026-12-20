"""Graph retrieval adds entity linking and propagation to the shared retrieval session."""

from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from copy import deepcopy

from pact.corpus.versions import _instant
from pact.graph.views import TemporalGraphViews
from pact.retrieval.facts import FactGraphIndex
from pact.retrieval.ranking import _alias_tie, _mention_text, _public_alias, query_sha256
from pact.retrieval.text import TextAndFactRetrieval
from pact.serialization import strict_json_dumps
from pact.storage import load_prediction_config


class HybridRetrieval(TextAndFactRetrieval):
    """Read-only retrieval session with injectable local vector/FTS indexes.

    ``dense_index.score_many(query_sha256, original_sha256s)`` must return
    aligned finite cosine scores, or raise when any cached vector is absent.
    F never constructs a graph view or calls the C entity linker.  D/E have
    no query, vector, seed or news-derived parameter in their signatures.
    """

    def _allowed_aliases(self, eligible, cutoff):
        if self._node_availability is None:
            groups = defaultdict(lambda: defaultdict(set))
            blocked = self.index.blocked_unit_ids()
            blocked_announcements = self.index.blocked_announcement_ids()
            cursor = self.db.execute('''SELECT announcement_id,unit_id,disclosed_at,subject_node_id,object_node_id,
                qualifier_product_node_id,qualifier_region_node_id FROM kg_edge''')
            for aid, unit, available_at, *nodes in cursor:
                if unit not in blocked and aid not in blocked_announcements:
                    groups[aid][_instant(available_at)].update(node for node in nodes if node)
            self._node_availability = groups
        nodes = set()
        for aid in eligible:
            for available_at, values in self._node_availability.get(aid, {}).items():
                if available_at <= cutoff:
                    nodes.update(values)
        return self._aliases_for_nodes(nodes, cutoff)

    def _aliases_for_nodes(self, nodes, cutoff):
        if self._alias_rows is None:
            self._alias_rows = []
            for row in self.index.connection.execute('SELECT * FROM kg_aliases'):
                value = dict(row)
                value['_start'] = _instant(value['effective_from'])
                value['_end'] = _instant(value['effective_to']) if value['effective_to'] else None
                value['_mention'] = _mention_text(value['text'])
                self._alias_rows.append(value)
        return [
            row
            for row in self._alias_rows
            if row['node_id'] in nodes
            and row['_start'] <= cutoff
            and (row['_end'] is None or cutoff < row['_end'])
        ]

    def link_c(self, query, *, text_cutoff, mode='hybrid_rrf'):
        cutoff, _, active, eligible = self._context(text_cutoff)
        digest = query_sha256(query)
        cache_key = (
            digest,
            cutoff.isoformat(),
            mode,
            self.db.total_changes,
            self.db.execute('PRAGMA data_version').fetchone()[0],
        )
        if cache_key in self._link_cache:
            self._link_cache.move_to_end(cache_key)
            return deepcopy(self._link_cache[cache_key])
        allowed = self._allowed_aliases(eligible, cutoff)
        ranked = self._rank(
            'kg_aliases',
            query,
            eligible,
            cutoff,
            mode,
            allowed_aliases={row['alias_id']: row['token_count'] for row in allowed},
        )
        items, exact_count = self._specific_links(query, cutoff, allowed, ranked)
        result = {
            'active_announcements': sorted(active),
            'eligible_announcements': sorted(eligible),
            'text_cutoff': cutoff.isoformat(),
            'query_sha256': digest,
            'mode': mode,
            'items': items,
            'eligible_alias_count': len(allowed),
            'exact_match_node_count': exact_count,
            'link_rule': 'PIT_active_alias_node_degree;selected_channel_RRF_plus_specific_exact_boost',
            'split_component_exact_match_count': 0,
        }
        self._link_cache[cache_key] = deepcopy(result)
        while len(self._link_cache) > 2:
            self._link_cache.popitem(last=False)
        return result

    def _types(self):
        if self._node_types is None:
            self._node_types = {
                row[0]: (row[1], bool(row[2]), row[3])
                for row in self.db.execute(
                    'SELECT node_id,entity_type,is_listed,company_key FROM kg_node'
                )
            }
        return self._node_types

    def _graph_snapshot(self, eligible, cutoff):
        if self._fact_graph is None:
            self._fact_graph = FactGraphIndex(
                self.db,
                self.index.blocked_unit_ids(),
                self.index.blocked_announcement_ids(),
                self._types(),
                self._pit_security(),
            )
        return self._fact_graph.snapshot(eligible, cutoff)

    def link_companies(self, query, *, text_cutoff, mode='hybrid_rrf'):
        cutoff, _, active, eligible = self._context(text_cutoff)
        digest = query_sha256(query)
        key = (
            'v4',
            digest,
            cutoff.isoformat(),
            mode,
            self.db.total_changes,
            self.db.execute('PRAGMA data_version').fetchone()[0],
        )
        if key in self._link_cache:
            self._link_cache.move_to_end(key)
            return deepcopy(self._link_cache[key])
        snapshot = self._graph_snapshot(eligible, cutoff)
        allowed = self._aliases_for_nodes(snapshot.df, snapshot.cutoff)
        ranked = self._rank(
            'kg_aliases',
            query,
            eligible,
            cutoff,
            mode,
            allowed_aliases={row['alias_id']: row['token_count'] for row in allowed},
        )
        items, count = self._specific_links(query, cutoff, allowed, ranked, snapshot=snapshot)
        result = {
            'active_announcements': sorted(active),
            'eligible_announcements': sorted(eligible),
            'text_cutoff': cutoff.isoformat(),
            'query_sha256': digest,
            'mode': mode,
            'items': items,
            'n_doc': snapshot.n_doc,
            'eligible_alias_count': len(allowed),
            'exact_match_node_count': count,
            'link_rule': 'link_c_v4',
            'split_component_exact_match_count': 0,
        }
        self._link_cache[key] = deepcopy(result)
        while len(self._link_cache) > 2:
            self._link_cache.popitem(last=False)
        return result

    def _specific_links(self, query, cutoff, allowed, ranked, *, snapshot=None):
        """Fuse PIT-only specificity with ranks, without exact-first starvation.

        Alias degree counts distinct currently active nodes, not stored aliases
        or future nodes.  A one-channel ablation uses only that channel's RRF
        contribution, preserving the additive boost's scale across modes.
        """
        self._types()
        by_alias, by_node = defaultdict(set), defaultdict(list)
        for row in allowed:
            by_alias[row.get('_mention') or _mention_text(row['text'])].add(row['node_id'])
            by_node[row['node_id']].append(row)
        dense_nodes = {row['node_id'] for row in ranked if 'dense' in row['source_ranks']}
        exact, identities = {}, {}
        normalized_query = _mention_text(query)

        def listed_identity(node):
            kind, listed, company_key = self._node_types[node]
            if kind != 'company' or not listed or not company_key:
                return None
            if node not in identities:
                identity = self._pit_security().resolve(company_key, cutoff)
                identities[node] = identity if identity['listed_as_of'] else None
            return identities[node]

        def offer(row, boost, degree, kind, *, security=None, matched_alias=None):
            public = _public_alias(row)
            if security is not None:
                public['pit_security'] = dict(security)
            if matched_alias is not None:
                public['matched_alias'] = _public_alias(matched_alias)
            candidate = {'public': public, 'boost': boost, 'degree': degree, 'kind': kind}
            previous = exact.get(row['node_id'])
            if previous is None or (-boost, *_alias_tie(public)) < (
                -previous['boost'],
                *_alias_tie(previous['public']),
            ):
                exact[row['node_id']] = candidate

        for row in allowed:
            alias = row.get('_mention') or _mention_text(row['text'])
            if not alias or alias not in normalized_query:
                continue
            degree = len(by_alias[alias])
            entity_type, _, _ = self._node_types[row['node_id']]
            minimum = {'security_name_interval': 3, 'report_legal_name': 6}.get(row['alias_source'])
            if entity_type == 'company' and minimum is not None and len(alias) >= minimum:
                identity = listed_identity(row['node_id'])
                if identity is not None:
                    offer(
                        row,
                        self.config['exact_company_boost'],
                        degree,
                        'authoritative_company_alias',
                        security=identity,
                    )
            elif (
                entity_type != 'company'
                and row['alias_source'] == 'fact_surface'
                and len(alias) >= 2
                and any(char.isalpha() and not char.isnumeric() for char in alias)
                and degree <= self.config['exact_max_pit_alias_nodes']
                and (len(alias) != 2 or row['node_id'] in dense_nodes)
            ):
                if (
                    snapshot is not None
                    and snapshot.df[row['node_id']] > self.config['exact_max_pit_company_df']
                ):
                    continue
                factor = snapshot.idf(row['node_id']) if snapshot is not None else 1.0
                boost = self.config['exact_fact_surface_boost'] * factor / math.log2(1 + degree)
                offer(row, boost, degree, 'specific_fact_surface')

        mentioned_codes = set(re.findall(r'(?<![0-9])([0-9]{6})(?![0-9])', query))
        if mentioned_codes:
            company_nodes = defaultdict(list)
            for node in by_node:
                kind, listed, company = self._node_types[node]
                if kind == 'company' and listed:
                    company_nodes[company].append(node)
            for code in sorted(mentioned_codes):
                matches = []
                for company in self._pit_security().company_keys_for_code(code):
                    for node in company_nodes.get(company, ()):
                        identity = listed_identity(node)
                        if identity is not None and identity['pit_code'] == code:
                            matches.append((node, identity))
                for node, identity in matches:
                    basis = min(by_node[node], key=_alias_tie)
                    row = {
                        **basis,
                        'text': code,
                        'text_sha256': query_sha256(code),
                        'alias_source': 'pit_security_code',
                        'token_count': 0,
                    }
                    offer(
                        row,
                        self.config['exact_company_boost'],
                        len(matches),
                        'pit_security_code',
                        security=identity,
                        matched_alias=basis,
                    )

        merged = {row['node_id']: deepcopy(row) for row in ranked}
        for node, candidate in exact.items():
            public = candidate['public']
            item = merged.setdefault(
                node, {**public, 'source_ranks': {}, 'source_scores': {}, 'retrieval_matches': {}}
            )
            item.update(public)
            item['retrieval_matches']['exact'] = public
        for node, item in merged.items():
            candidate = exact.get(node)
            item['rrf_score'] = sum(
                1.0 / (self.config['rrf_k'] + rank) for rank in item['source_ranks'].values()
            )
            item['exact_boost'] = candidate['boost'] if candidate else 0.0
            item['pit_alias_nodes'] = (
                candidate['degree'] if candidate else len(by_alias[_mention_text(item['text'])])
            )
            item['exact_mention'] = candidate is not None
            item['exact_match_kind'] = candidate['kind'] if candidate else None
            channel_score = item['rrf_score']
            if snapshot is not None:
                kind, idf = self._node_types[node][0], snapshot.idf(node)
                if kind != 'company':
                    channel_score *= 0.35 + 0.65 * idf
                item.update(
                    entity_type=kind,
                    listed_as_of=snapshot.listed(node),
                    idf=idf,
                    pit_company_df=snapshot.df[node],
                    adjusted_rrf_score=channel_score,
                )
            item['total_score'] = channel_score + item['exact_boost']
            item['score'] = item['total_score']
        items = sorted(merged.values(), key=lambda row: (-row['total_score'], *_alias_tie(row)))
        return items[: self.config['news_link_seed_limit']], len(exact)

    @staticmethod
    def _graph_records(graph):
        evidence = {row['edge_id']: row for row in graph['evidence']}
        if graph['view'] == 'C1':
            nodes = {row['node_id']: row for row in graph['nodes']}
            return [
                {
                    'record_id': 'path:'
                    + hashlib.sha256(strict_json_dumps(path).encode('utf-8')).hexdigest(),
                    'record_type': 'C1',
                    'path': path,
                    'nodes': [nodes[node] for node in dict.fromkeys(path['node_ids'])],
                    'evidence': [evidence[edge] for edge in path['edge_ids']],
                }
                for path in graph['paths']
            ]
        records, used_edges = [], set()
        for company in graph['companies']:
            ids = list(
                dict.fromkeys(
                    company['supporting_edge_ids'] + company.get('issuer_provenance_edge_ids', [])
                )
            )
            if not ids and not company.get('fallback_chunk'):
                continue
            records.append(
                {
                    'record_id': company['node_id'],
                    'record_type': graph['view'],
                    'company': company,
                    'evidence': [evidence[edge] for edge in ids],
                }
            )
            used_edges.update(ids)
        records.extend(
            {'record_id': edge['edge_id'], 'record_type': graph['view'], 'evidence': [edge]}
            for edge in graph['evidence']
            if edge['edge_id'] not in used_edges
        )
        return records

    def query_c(self, query, *, text_cutoff, view=None, mode='hybrid_rrf', max_hops=2):
        """Use the primary graph view unless an ablation explicitly selects another."""
        if view is None:
            view = load_prediction_config()['primary_c_view']
        cutoff = _instant(text_cutoff)
        if view in ('C5', 'C6'):
            return self._query_company_graph(query, cutoff, view, mode, max_hops)
        if view not in ('C1', 'C2', 'C3', 'C4'):
            raise ValueError('Unknown frozen graph view')
        linked = self.link_c(query, text_cutoff=cutoff, mode=mode)
        if self._views is None:
            self._views = TemporalGraphViews(
                self.db,
                blocked_unit_ids=self.index.blocked_unit_ids(),
                blocked_announcement_ids=self.index.blocked_announcement_ids(),
            )
        seeds = [row['node_id'] for row in linked['items']]
        arguments = {
            'text_cutoff': cutoff,
            'seed_node_ids': seeds,
            'limit': max(self.config['bm25_top_n'], self.config['dense_top_n']),
        }
        arguments['seed_weights'] = {row['node_id']: row['total_score'] for row in linked['items']}
        if view == 'C4':
            kinds = (
                dict(
                    self.db.execute(
                        'SELECT node_id,entity_type FROM kg_node '
                        'WHERE node_id IN (SELECT value FROM json_each(?))',
                        (strict_json_dumps(seeds),),
                    )
                )
                if seeds
                else {}
            )
            arguments.update(
                qualifier_product_node_ids=[
                    node for node in seeds if kinds[node] == 'product_or_service'
                ],
                qualifier_region_node_ids=[node for node in seeds if kinds[node] == 'region'],
            )
        graph = getattr(self._views, view.lower())(**arguments)
        if (
            graph['active_announcements'] != linked['active_announcements']
            or graph['eligible_announcements'] != linked['eligible_announcements']
        ):
            raise ValueError('Graph and linker selected different PIT documents')
        records = self._graph_records(graph)
        return self._result(
            view,
            cutoff,
            graph['active_announcements'],
            graph['eligible_announcements'],
            graph['evidence'],
            records,
            mode=mode,
            linked_seeds=linked['items'],
            entity_links=linked,
            graph=graph,
            query_sha256=query_sha256(query),
        )

    def query_c5_edge_permutation(self, query, *, text_cutoff, question_id):
        """Use identical v5 C5 links and anchors, with topology permuted only inside rank."""
        if self.config.get('version') != 'retrieval_v5' or not question_id:
            raise ValueError('Edge permutation requires retrieval_v5 and a question ID')
        return self._query_company_graph(
            query, _instant(text_cutoff), 'C5', 'hybrid_rrf', 2, permutation_question_id=question_id
        )

    def _query_company_graph(
        self, query, cutoff, view, mode, max_hops, *, rank_config=None, permutation_question_id=None
    ):
        links = self.link_companies(query, text_cutoff=cutoff, mode=mode)
        active, eligible = links['active_announcements'], set(links['eligible_announcements'])
        snapshot = self._graph_snapshot(eligible, cutoff)
        facts = self._rank('fact_texts', query, eligible, cutoff, mode=mode)[:100]
        chunks = None
        if view == 'C6':
            chunks = self._rank(
                'text_chunks', query, eligible, cutoff, mode=mode, scope='core_5_topics'
            )[:30]
        graph = snapshot.rank(
            seeds=links['items'],
            facts=facts,
            chunks=chunks,
            config=self.config if rank_config is None else rank_config,
            max_hops=max_hops,
            permutation_question_id=permutation_question_id,
        )
        graph.update(
            active_announcements=active,
            eligible_announcements=sorted(eligible),
            text_cutoff=cutoff.isoformat(),
        )
        return self._result(
            view,
            cutoff,
            active,
            eligible,
            graph['evidence'],
            self._graph_records(graph),
            mode=mode,
            linked_seeds=links['items'],
            entity_links=links,
            graph=graph,
            query_sha256=query_sha256(query),
        )
