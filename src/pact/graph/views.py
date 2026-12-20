"""Materialize ranked neighborhood and propagation views at a news cutoff."""

from __future__ import annotations

import hashlib
from bisect import bisect_right
from collections import OrderedDict, defaultdict
from datetime import date

import numpy as np

from pact.corpus.versions import _instant as parse_instant
from pact.corpus.versions import select_documents_as_of
from pact.graph.config import BUILD_ID, load_kg_config
from pact.graph.index import load_static_mask
from pact.graph.propagation import (
    GRAPH_COLUMNS,
    _extend_fact_path,
    _fetch_rows,
    _instant,
    _json_ids,
    _limit,
    _node_seed_weights,
    _seeds,
    _statuses,
    _Tripartite,
    personalized_pagerank,
)


class TemporalGraphViews:
    """A reusable, read-only query session with a bounded PIT topology cache.

    Omitted masks must be loaded from the completed shared retrieval index.
    An explicit empty mask is useful for isolated synthetic fixtures. Real
    retrieval callers pass the shared static mask, never a per-news mask.
    """

    def __init__(self, db, *, blocked_unit_ids=None, blocked_announcement_ids=None):
        self.db = db
        if blocked_unit_ids is None or blocked_announcement_ids is None:
            units, announcements = load_static_mask()
            if blocked_unit_ids is None:
                blocked_unit_ids = units
            if blocked_announcement_ids is None:
                blocked_announcement_ids = announcements
        self.blocked_units = frozenset(blocked_unit_ids)
        self.blocked_announcements = frozenset(blocked_announcement_ids)
        self.mask_sha256 = hashlib.sha256(
            (_json_ids(self.blocked_units) + '\n' + _json_ids(self.blocked_announcements)).encode()
        ).hexdigest()
        self.config, self.config_sha256 = load_kg_config()
        self._topologies = OrderedDict()
        self._source_version = None
        self._disclosure_instants = ()

    def _snapshot(self, text_cutoff, fact_statuses, valid_at):
        cutoff = parse_instant(text_cutoff)
        states = _statuses(fact_statuses)
        if valid_at is None:
            valid_day = None
        elif isinstance(valid_at, str) and len(valid_at) == 10:
            valid_day = date.fromisoformat(valid_at).isoformat()
        elif type(valid_at) is date:
            valid_day = valid_at.isoformat()
        else:
            valid_day = parse_instant(valid_at).date().isoformat()
        documents = select_documents_as_of(self.db, cutoff)
        active = tuple(sorted(row['announcement_id'] for row in documents))
        eligible = tuple(aid for aid in active if aid not in self.blocked_announcements)
        return {
            'text_cutoff': cutoff.isoformat(),
            'active_announcements': list(active),
            'eligible_announcements': list(eligible),
            'mask_sha256': self.mask_sha256,
            'fact_statuses': list(states),
            'fact_date_interval': 'inclusive_beijing_dates',
            'valid_at': valid_day,
            'build_id': BUILD_ID,
            'config_sha256': self.config_sha256,
            '_cutoff': cutoff,
            '_documents': documents,
        }

    def _edge_query(self, snapshot, *, node_ids=None, columns='e.*'):
        if not snapshot['eligible_announcements']:
            return []
        source = 'kg_edge e'
        parameters = []
        if node_ids is not None:
            nodes = _seeds(node_ids)
            if not nodes:
                return []
            node_json = _json_ids(nodes)
            issuer_json = _json_ids(
                node[len('company:') :] for node in nodes if node.startswith('company:')
            )
            source += ''' JOIN (
                SELECT edge_id FROM kg_edge WHERE subject_node_id IN (SELECT value FROM json_each(?))
                UNION SELECT edge_id FROM kg_edge WHERE object_node_id IN (SELECT value FROM json_each(?))
                UNION SELECT edge_id FROM kg_edge WHERE issuer_company_key IN (SELECT value FROM json_each(?))
            ) neighbor USING(edge_id)'''
            parameters.extend((node_json, node_json, issuer_json))
        sql = f'''SELECT {columns} FROM {source}
            WHERE e.build_id=? AND e.announcement_id IN (SELECT value FROM json_each(?))
            AND e.fact_status IN (SELECT value FROM json_each(?))'''
        parameters.extend(
            (
                BUILD_ID,
                _json_ids(snapshot['eligible_announcements']),
                _json_ids(snapshot['fact_statuses']),
            )
        )
        if snapshot['valid_at'] is not None:
            sql += ''' AND (e.fact_valid_from IS NULL OR e.fact_valid_from<=?)
                AND (e.fact_valid_to IS NULL OR e.fact_valid_to>=?)'''
            parameters.extend((snapshot['valid_at'], snapshot['valid_at']))
        sql += ' ORDER BY e.edge_id'
        result = []
        for row in _fetch_rows(self.db, sql, parameters):
            if row['unit_id'] in self.blocked_units:
                continue
            if _instant(row['disclosed_at']) > snapshot['_cutoff']:
                continue
            result.append(row)
        return result

    def _topology(self, snapshot):
        source_version = (
            self.db.total_changes,
            self.db.execute('PRAGMA data_version').fetchone()[0],
        )
        if source_version != self._source_version:
            self._disclosure_instants = tuple(
                sorted(
                    {
                        _instant(row[0])
                        for row in self.db.execute(
                            'SELECT DISTINCT disclosed_at FROM kg_edge WHERE build_id=?',
                            (BUILD_ID,),
                        )
                    }
                )
            )
            self._source_version = source_version
            self._topologies.clear()
        frontier = bisect_right(self._disclosure_instants, snapshot['_cutoff'])
        key = (
            tuple(snapshot['eligible_announcements']),
            frontier,
            snapshot['valid_at'],
            tuple(snapshot['fact_statuses']),
            self.mask_sha256,
            source_version,
        )
        if key in self._topologies:
            self._topologies.move_to_end(key)
            return self._topologies[key]
        rows = self._edge_query(snapshot, columns=','.join('e.' + name for name in GRAPH_COLUMNS))
        graph = _Tripartite(rows)
        self._topologies[key] = graph
        if len(self._topologies) > 2:
            self._topologies.popitem(last=False)
        return graph

    def _nodes(self, node_ids, cutoff):
        if not node_ids:
            return {}
        node_json = _json_ids(node_ids)
        nodes = _fetch_rows(
            self.db,
            '''SELECT node_id,entity_type,normalized_key,
            is_listed,company_key,earliest_disclosed_at FROM kg_node
            WHERE build_id=? AND node_id IN (SELECT value FROM json_each(?))''',
            (BUILD_ID, node_json),
        )
        aliases = defaultdict(list)
        for alias in _fetch_rows(
            self.db,
            '''SELECT node_id,alias_text,alias_source,effective_from,effective_to
                FROM kg_node_alias WHERE build_id=? AND node_id IN (SELECT value FROM json_each(?))''',
            (BUILD_ID, node_json),
        ):
            if _instant(alias['effective_from']) <= cutoff and (
                alias['effective_to'] is None or cutoff < _instant(alias['effective_to'])
            ):
                aliases[alias['node_id']].append(alias)
        priority = {
            'security_name_interval': 0,
            'report_legal_name': 1,
            'fact_surface': 2,
            'split_component': 3,
        }
        result = {}
        for node in nodes:
            if _instant(node['earliest_disclosed_at']) > cutoff:
                continue
            available = aliases[node['node_id']]
            available.sort(
                key=lambda a: (
                    priority[a['alias_source']],
                    -_instant(a['effective_from']).timestamp(),
                    a['alias_text'],
                )
            )
            node['display_name'] = (
                available[0]['alias_text']
                if available
                else node['company_key'] or node['normalized_key']
            )
            result[node['node_id']] = node
        return result

    @staticmethod
    def _public(snapshot):
        return {key: value for key, value in snapshot.items() if not key.startswith('_')}

    def c1(
        self,
        *,
        text_cutoff=None,
        seed_node_ids=(),
        max_hops=2,
        fact_statuses=None,
        valid_at=None,
        limit=100,
        seed_weights=None,
    ):
        """Return typed one/two-fact paths, including shared-entity paths.

        The returned ``traversal`` records forward/reverse use separately from
        the original subject/relation/object. A subsidiary's reporting issuer
        is an explicitly labelled provenance endpoint, not an inferred fact.
        """
        snapshot = self._snapshot(text_cutoff, fact_statuses, valid_at)
        seeds, limit = _seeds(seed_node_ids), _limit(limit)
        if isinstance(max_hops, bool) or max_hops not in (1, 2):
            raise ValueError('C1 supports one or two fact hops')
        weights = _node_seed_weights(seeds, seed_weights)
        if weights is not None:
            return self._weighted_c1(snapshot, seeds, weights, max_hops, limit)
        nodes = self._nodes(seeds, snapshot['_cutoff'])
        edge_records = {}
        paths = []
        seen = set()
        frontier = [(seed, [seed], [], []) for seed in seeds if seed in nodes]
        truncated = False
        for _depth in range(max_hops):
            edges = self._edge_query(snapshot, node_ids=[entry[0] for entry in frontier])
            by_node = defaultdict(list)
            for edge in edges:
                edge_records[edge['edge_id']] = edge
                for node in {
                    edge['subject_node_id'],
                    edge['object_node_id'],
                    'company:' + edge['issuer_company_key'],
                }:
                    by_node[node].append(edge)
            nodes.update(self._nodes(set(by_node) - set(nodes), snapshot['_cutoff']))
            following = []
            for current, node_path, edge_path, traversal in frontier:
                for edge in by_node[current]:
                    extension = _extend_fact_path(
                        current, node_path, edge_path, traversal, edge, nodes
                    )
                    if extension is None:
                        continue
                    endpoint, next_nodes, next_edges, next_traversal, options = extension
                    following.append((endpoint, next_nodes, next_edges, next_traversal))
                    for target, sequence, steps in options:
                        signature = (tuple(sequence), tuple(next_edges))
                        if signature in seen:
                            continue
                        seen.add(signature)
                        paths.append(
                            {
                                'seed_node_id': node_path[0],
                                'target_node_id': target,
                                'node_ids': sequence,
                                'edge_ids': next_edges,
                                'fact_hops': len(next_edges),
                                'traversal': steps,
                            }
                        )
                        if len(paths) > limit:
                            truncated = True
                            break
                    if truncated:
                        break
                if truncated:
                    break
            if truncated:
                break
            frontier = following
        enumerated_paths = len(paths)
        paths = paths[:limit]
        return self._c1_result(
            snapshot,
            max_hops,
            paths,
            edge_records,
            nodes,
            enumerated_paths,
            truncated,
            'breadth_first_seed_then_edge_id',
        )

    def _weighted_c1(self, snapshot, seeds, weights, max_hops, limit):
        """Prefer specific seeds, listed targets and short paths before limiting.

        Each seed is traversed in breadth-first edge-ID order. Filtering that
        order into listed/unlisted target streams yields the exact requested
        ordering, so enumeration can stop once ``limit + 1`` preferred paths
        prove truncation. Nonlisted paths are retained only as a fallback; they
        cannot consume the limit ahead of later listed targets.
        """
        seeds = sorted(
            (seed for seed in seeds if weights.get(seed, 0) > 0),
            key=lambda seed: (-weights[seed], seed),
        )
        nodes = self._nodes(seeds, snapshot['_cutoff'])
        edge_records, paths = {}, []
        enumerated = 0
        for seed in seeds:
            if seed not in nodes:
                continue
            capacity = limit + 1 - len(paths)
            listed_paths, other_paths, seen = [], [], set()
            frontier = [(seed, [seed], [], [])]
            enough_listed = False
            for depth in range(max_hops):
                edges = self._edge_query(snapshot, node_ids=[entry[0] for entry in frontier])
                by_node = defaultdict(list)
                for edge in edges:
                    edge_records[edge['edge_id']] = edge
                    for node in {
                        edge['subject_node_id'],
                        edge['object_node_id'],
                        'company:' + edge['issuer_company_key'],
                    }:
                        by_node[node].append(edge)
                nodes.update(self._nodes(set(by_node) - set(nodes), snapshot['_cutoff']))
                following = []
                frontier.sort(key=lambda entry: (tuple(entry[2]), tuple(entry[1])))
                for current, node_path, edge_path, traversal in frontier:
                    for edge in by_node[current]:
                        extension = _extend_fact_path(
                            current, node_path, edge_path, traversal, edge, nodes
                        )
                        if extension is None:
                            continue
                        endpoint, next_nodes, next_edges, next_traversal, options = extension
                        if depth + 1 < max_hops:
                            following.append((endpoint, next_nodes, next_edges, next_traversal))
                        for target, sequence, steps in options:
                            signature = (tuple(sequence), tuple(next_edges))
                            if signature in seen:
                                continue
                            seen.add(signature)
                            enumerated += 1
                            candidate = {
                                'seed_node_id': seed,
                                'seed_weight': weights[seed],
                                'target_node_id': target,
                                'node_ids': sequence,
                                'edge_ids': next_edges,
                                'fact_hops': len(next_edges),
                                'traversal': steps,
                            }
                            bucket = listed_paths if nodes[target]['is_listed'] else other_paths
                            if len(bucket) < capacity:
                                bucket.append(candidate)
                            if len(listed_paths) == capacity:
                                enough_listed = True
                                break
                        if enough_listed:
                            break
                    if enough_listed:
                        break
                if enough_listed:
                    break
                frontier = following
            paths.extend((listed_paths + other_paths)[:capacity])
            if len(paths) > limit:
                break
        return self._c1_result(
            snapshot,
            max_hops,
            paths[:limit],
            edge_records,
            nodes,
            enumerated,
            enumerated > limit,
            'seed_weight_then_seed_id_then_listed_then_hops_then_edge_id',
        )

    def _c1_result(
        self,
        snapshot,
        max_hops,
        paths,
        edge_records,
        nodes,
        enumerated_paths,
        truncated,
        selection_order,
    ):
        used_edges = {eid for path in paths for eid in path['edge_ids']}
        evidence = [edge_records[eid] for eid in sorted(used_edges)]
        used_nodes = {node for path in paths for node in path['node_ids']}
        company_paths = defaultdict(list)
        for index, path in enumerate(paths):
            if nodes[path['target_node_id']]['is_listed']:
                company_paths[path['target_node_id']].append(index)
        companies = [
            {**nodes[node], 'path_indices': indexes}
            for node, indexes in sorted(company_paths.items())
        ]
        return {
            **self._public(snapshot),
            'view': 'C1',
            'max_hops': max_hops,
            'paths': paths,
            'total_paths': None if truncated else enumerated_paths,
            'enumerated_paths': enumerated_paths,
            'truncated': truncated,
            'selection_order': selection_order,
            'nodes': [nodes[node] for node in sorted(used_nodes)],
            'companies': companies,
            'edges': evidence,
            'evidence': evidence,
        }

    def _ppr(
        self,
        *,
        text_cutoff,
        seed_node_ids,
        seed_fact_ids,
        fact_statuses,
        valid_at,
        limit,
        view,
        use_exposure,
        use_qualifiers,
        qualifier_product_node_ids,
        qualifier_region_node_ids,
        seed_weights=None,
    ):
        snapshot = self._snapshot(text_cutoff, fact_statuses, valid_at)
        limit = _limit(limit)
        node_seeds, fact_seeds = _seeds(seed_node_ids), _seeds(seed_fact_ids)
        node_weights = _node_seed_weights(node_seeds, seed_weights)
        products, regions = (
            set(_seeds(qualifier_product_node_ids)),
            set(_seeds(qualifier_region_node_ids)),
        )
        graph = self._topology(snapshot)
        weights = graph.exposure_weights(bool(use_exposure), self.config)
        if use_qualifiers and (products or regions):
            weights = weights.copy()
            matched = np.fromiter(
                (
                    (not products or row['qualifier_product_node_id'] in products)
                    and (not regions or row['qualifier_region_node_id'] in regions)
                    for row in graph.rows
                ),
                dtype=bool,
                count=len(graph.rows),
            )
            weights[matched] *= self.config['qualifier_match_multiplier']
        if node_weights is None:
            seeds = {
                graph.entity_index[node]: 1.0 for node in node_seeds if node in graph.entity_index
            }
        else:
            seeds = {
                graph.entity_index[node]: node_weights[node]
                for node in node_seeds
                if node in graph.entity_index and node_weights.get(node, 0) > 0
            }
        seeds.update(
            {graph.fact_index[fact]: 1.0 for fact in fact_seeds if fact in graph.fact_index}
        )
        weight_key = (
            bool(use_exposure),
            bool(use_qualifiers),
            tuple(sorted(products)),
            tuple(sorted(regions)),
        )
        ranks, diagnostics = personalized_pagerank(
            graph.transition(weights, weight_key),
            seeds,
            damping=self.config['ppr_damping'],
            max_iter=self.config['ppr_max_iter'],
            tol=self.config['ppr_tol'],
        )
        if node_weights is not None:
            diagnostics['node_seed_weights'] = {
                node: node_weights[node]
                for node in node_seeds
                if node in graph.entity_index and node_weights.get(node, 0) > 0
            }
        listed = _fetch_rows(
            self.db, 'SELECT node_id FROM kg_node WHERE build_id=? AND is_listed=1', (BUILD_ID,)
        )
        candidate_ids = [
            row['node_id']
            for row in listed
            if row['node_id'] in graph.entity_index
            and ranks[graph.entity_index[row['node_id']]] > 0
        ]
        candidate_ids.sort(key=lambda node: (-ranks[graph.entity_index[node]], node))
        candidate_ids = candidate_ids[:limit]
        displayed = self._nodes(candidate_ids, snapshot['_cutoff'])
        evidence_indices = set()
        companies = []
        for node in candidate_ids:
            if node not in displayed:
                continue
            index = graph.entity_index[node]
            neighbors = graph.indices[graph.indptr[index] : graph.indptr[index + 1]]
            supporting = [
                int(value - graph.fact_offset)
                for value in neighbors
                if graph.fact_offset <= value < graph.unit_offset
            ]
            supporting.sort(
                key=lambda value: (-ranks[graph.fact_offset + value], graph.rows[value]['edge_id'])
            )
            supporting = supporting[:3]
            evidence_indices.update(supporting)
            companies.append(
                {
                    **displayed[node],
                    'score': float(ranks[index]),
                    'supporting_edge_ids': [graph.rows[value]['edge_id'] for value in supporting],
                    'issuer_provenance_edge_ids': [
                        graph.rows[value]['edge_id']
                        for value in supporting
                        if 'company:' + graph.rows[value]['issuer_company_key'] == node
                        and graph.rows[value]['subject_node_id'] != node
                    ],
                }
            )
        scored_facts = np.flatnonzero(ranks[graph.fact_offset : graph.unit_offset] > 0)
        if len(scored_facts):
            order = scored_facts[
                np.argsort(-ranks[graph.fact_offset + scored_facts], kind='stable')
            ]
            evidence_indices.update(int(i) for i in order[:limit])
        wanted = {graph.rows[index]['edge_id']: index for index in evidence_indices}
        evidence = (
            _fetch_rows(
                self.db,
                'SELECT * FROM kg_edge WHERE edge_id IN (SELECT value FROM json_each(?))',
                (_json_ids(wanted),),
            )
            if wanted
            else []
        )
        for edge in evidence:
            index = wanted[edge['edge_id']]
            edge['score'] = float(ranks[graph.fact_offset + index])
            edge['retrieval_weight'] = float(weights[index])
        evidence.sort(key=lambda edge: (-edge['score'], edge['edge_id']))
        units = []
        for unit_id in sorted({edge['unit_id'] for edge in evidence}):
            index = graph.unit_index[unit_id]
            units.append({'unit_id': unit_id, 'score': float(ranks[index])})
        return {
            **self._public(snapshot),
            'view': view,
            'companies': companies,
            'edges': evidence,
            'evidence': evidence,
            'units': units,
            'ppr': {
                **diagnostics,
                'entity_count': len(graph.entities),
                'fact_count': len(graph.rows),
                'unit_count': len(graph.units),
                'node_count': graph.size,
                'arc_count': len(graph.indices),
                'seed_count': len(seeds),
                'scope': 'full_permitted_pit_graph',
            },
            'use_exposure': bool(use_exposure),
            'use_qualifiers': bool(use_qualifiers),
        }

    def c2(
        self,
        *,
        text_cutoff=None,
        seed_node_ids=(),
        seed_fact_ids=(),
        fact_statuses=None,
        valid_at=None,
        limit=100,
        seed_weights=None,
    ):
        return self._ppr(
            text_cutoff=text_cutoff,
            seed_node_ids=seed_node_ids,
            seed_fact_ids=seed_fact_ids,
            fact_statuses=fact_statuses,
            valid_at=valid_at,
            limit=limit,
            view='C2',
            use_exposure=False,
            use_qualifiers=False,
            qualifier_product_node_ids=(),
            qualifier_region_node_ids=(),
            seed_weights=seed_weights,
        )

    def c3(
        self,
        *,
        text_cutoff=None,
        seed_node_ids=(),
        seed_fact_ids=(),
        fact_statuses=None,
        valid_at=None,
        limit=100,
        use_exposure=True,
        seed_weights=None,
    ):
        return self._ppr(
            text_cutoff=text_cutoff,
            seed_node_ids=seed_node_ids,
            seed_fact_ids=seed_fact_ids,
            fact_statuses=fact_statuses,
            valid_at=valid_at,
            limit=limit,
            view='C3',
            use_exposure=use_exposure,
            use_qualifiers=False,
            qualifier_product_node_ids=(),
            qualifier_region_node_ids=(),
            seed_weights=seed_weights,
        )

    def c4(
        self,
        *,
        text_cutoff=None,
        seed_node_ids=(),
        seed_fact_ids=(),
        fact_statuses=None,
        valid_at=None,
        limit=100,
        use_exposure=False,
        use_qualifiers=True,
        qualifier_product_node_ids=(),
        qualifier_region_node_ids=(),
        seed_weights=None,
    ):
        return self._ppr(
            text_cutoff=text_cutoff,
            seed_node_ids=seed_node_ids,
            seed_fact_ids=seed_fact_ids,
            fact_statuses=fact_statuses,
            valid_at=valid_at,
            limit=limit,
            view='C4',
            use_exposure=use_exposure,
            use_qualifiers=use_qualifiers,
            qualifier_product_node_ids=qualifier_product_node_ids,
            qualifier_region_node_ids=qualifier_region_node_ids,
            seed_weights=seed_weights,
        )
