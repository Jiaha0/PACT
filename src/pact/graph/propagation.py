"""Seed weighting, graph representations and personalized PageRank."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from numbers import Real

import numpy as np

from pact.corpus.versions import _instant as parse_instant
from pact.graph.build import exposure_weight

FACT_STATUSES = frozenset(('active', 'uncertain', 'historical_or_terminated'))


GRAPH_COLUMNS = (
    'edge_id',
    'fact_id',
    'unit_id',
    'announcement_id',
    'issuer_company_key',
    'subject_node_id',
    'object_node_id',
    'qualifier_product_node_id',
    'qualifier_region_node_id',
    'exposure_share_01',
    'exposure_amount_yuan',
    'disclosed_at',
)


def _json_ids(values):
    return json.dumps(sorted(set(values)), ensure_ascii=False, separators=(',', ':'))


def _fetch_rows(db, sql, parameters=()):
    cursor = db.execute(sql, parameters)
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row)) for row in cursor]


@lru_cache(maxsize=32768)
def _instant(value):
    return parse_instant(value)


def _statuses(values):
    if values is None:
        return tuple(sorted(FACT_STATUSES))
    result = tuple(sorted(set(values)))
    if not result or set(result) - FACT_STATUSES:
        raise ValueError('fact_statuses must be a nonempty subset of valid fact states')
    return result


def _limit(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError('limit must be a positive integer')
    return value


def _seeds(values):
    if isinstance(values, str):
        raise ValueError('Seeds must be a sequence of node/fact IDs, not a string')
    result = tuple(sorted(set(values)))
    if any(not isinstance(value, str) or not value for value in result):
        raise ValueError('Seed IDs must be nonempty strings')
    return result


def _node_seed_weights(node_seeds, values):
    """Validate an explicit node prior; omissions and zero mass never mean uniform.

    Fact seeds keep their separate, historical unit mass. Unknown graph nodes
    may be requested, but weights cannot silently add IDs absent from the
    explicit ``seed_node_ids`` input.
    """
    if values is None:
        return None
    if not isinstance(values, Mapping):
        raise ValueError('seed_weights must map requested node IDs to nonnegative weights')
    result = {}
    for node, value in values.items():
        if node not in node_seeds:
            raise ValueError('seed_weights contains an ID outside seed_node_ids')
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError('Node seed weight must be finite and nonnegative')
        try:
            weight = float(value)
        except (OverflowError, ValueError):
            raise ValueError('Node seed weight must be finite and nonnegative') from None
        if not np.isfinite(weight) or weight < 0:
            raise ValueError('Node seed weight must be finite and nonnegative')
        result[node] = weight
    if not np.isfinite(sum(result.values())):
        raise ValueError('Total node seed weight must be finite')
    return result


def _extend_fact_path(current, node_path, edge_path, traversal, edge, nodes):
    """Extend an evidence path without inventing reverse economic relations."""
    if edge['edge_id'] in edge_path:
        return None
    subject, object_ = edge['subject_node_id'], edge['object_node_id']
    issuer = 'company:' + edge['issuer_company_key']
    if current == subject:
        endpoint, direction, prefix = object_, 'forward', []
    elif current == object_:
        endpoint, direction, prefix = subject, 'reverse', []
    elif current == issuer:
        endpoint, direction = object_, 'forward'
        prefix = [
            {
                'kind': 'issuer_provenance',
                'from_node_id': issuer,
                'to_node_id': subject,
                'announcement_id': edge['announcement_id'],
            }
        ]
    else:
        return None
    if endpoint in node_path or endpoint not in nodes:
        return None
    step = {
        'kind': 'fact',
        'edge_id': edge['edge_id'],
        'relation_type': edge['relation_type'],
        'direction': direction,
        'subject_node_id': subject,
        'object_node_id': object_,
    }
    next_nodes = node_path + ([subject] if prefix else []) + [endpoint]
    next_edges = edge_path + [edge['edge_id']]
    next_traversal = traversal + prefix + [step]
    options = [(endpoint, next_nodes, next_traversal)]
    if issuer not in next_nodes and issuer in nodes:
        options.append(
            (
                issuer,
                next_nodes + [issuer],
                next_traversal
                + [
                    {
                        'kind': 'issuer_provenance',
                        'from_node_id': endpoint,
                        'to_node_id': issuer,
                        'announcement_id': edge['announcement_id'],
                    }
                ],
            )
        )
    return endpoint, next_nodes, next_edges, next_traversal, options


@dataclass(frozen=True)
class CSRGraph:
    """A row-stochastic sparse transition matrix, never a dense N by N array."""

    indptr: np.ndarray
    indices: np.ndarray
    data: np.ndarray

    @property
    def size(self):
        return len(self.indptr) - 1

    def transpose_multiply(self, values):
        return np.bincount(
            self.indices,
            weights=self.data * np.repeat(values, np.diff(self.indptr)),
            minlength=self.size,
        )


def personalized_pagerank(graph, seed_weights, *, damping=0.5, max_iter=50, tol=1e-8):
    """Solve p=(1-d)*s+d*P.T@p, returning dangling mass to s.

    ``seed_weights`` maps integer node offsets to nonnegative masses. Output
    mass sums to one when at least one positive seed exists. Convergence uses
    the absolute L1 difference; all configuration values are validated.
    """
    if not 0 < damping < 1 or isinstance(max_iter, bool) or max_iter < 1 or tol <= 0:
        raise ValueError('Invalid PPR configuration')
    seed = np.zeros(graph.size, dtype=np.float64)
    for index, weight in seed_weights.items():
        if not isinstance(index, (int, np.integer)) or not 0 <= index < graph.size:
            raise ValueError('PPR seed index outside graph')
        if not np.isfinite(weight) or weight < 0:
            raise ValueError('PPR seed weight must be finite and nonnegative')
        seed[index] += weight
    if not seed.sum():
        return seed, {
            'iterations': 0,
            'converged': True,
            'residual_l1': 0.0,
            'probability_mass': 0.0,
        }
    seed /= seed.sum()
    rank = seed.copy()
    dangling = np.diff(graph.indptr) == 0
    residual = float('inf')
    for iteration in range(1, max_iter + 1):
        propagated = graph.transpose_multiply(rank)
        next_rank = (1 - damping) * seed + damping * (propagated + rank[dangling].sum() * seed)
        residual = float(np.abs(next_rank - rank).sum())
        rank = next_rank
        if residual <= tol:
            break
    return rank, {
        'iterations': iteration,
        'converged': residual <= tol,
        'residual_l1': residual,
        'probability_mass': float(rank.sum()),
    }


class _Tripartite:
    """Compact reusable incidence topology for one permitted PIT snapshot."""

    def __init__(self, rows):
        self.rows = rows
        self.entities = sorted(
            {
                node
                for row in rows
                for node in (
                    row['subject_node_id'],
                    row['object_node_id'],
                    'company:' + row['issuer_company_key'],
                    row['qualifier_product_node_id'],
                    row['qualifier_region_node_id'],
                )
                if node
            }
        )
        self.entity_index = {node: index for index, node in enumerate(self.entities)}
        self.fact_offset = len(self.entities)
        self.fact_index = {
            row['fact_id']: self.fact_offset + index for index, row in enumerate(rows)
        }
        self.unit_offset = self.fact_offset + len(rows)
        self.units = sorted({row['unit_id'] for row in rows})
        unit_index = {unit: self.unit_offset + index for index, unit in enumerate(self.units)}
        self.unit_index = unit_index
        self.size = self.unit_offset + len(self.units)
        self._weights = {False: np.ones(len(rows), dtype=np.float64)}
        self._transitions = OrderedDict()
        sources, targets, facts = [], [], []
        for index, row in enumerate(rows):
            fact = self.fact_offset + index
            endpoints = {
                self.entity_index[node]
                for node in (
                    row['subject_node_id'],
                    row['object_node_id'],
                    'company:' + row['issuer_company_key'],
                    row['qualifier_product_node_id'],
                    row['qualifier_region_node_id'],
                )
                if node
            }
            endpoints.add(unit_index[row['unit_id']])
            for endpoint in sorted(endpoints):
                sources.extend((endpoint, fact))
                targets.extend((fact, endpoint))
                facts.extend((index, index))
        source = np.asarray(sources, dtype=np.int64)
        order = np.argsort(source, kind='stable')
        self.source = source[order]
        self.indices = np.asarray(targets, dtype=np.int64)[order]
        self.incidence_fact = np.asarray(facts, dtype=np.int64)[order]
        self.indptr = np.concatenate(
            (
                np.array([0], dtype=np.int64),
                np.cumsum(np.bincount(self.source, minlength=self.size), dtype=np.int64),
            )
        )

    def exposure_weights(self, enabled, config):
        if enabled not in self._weights:
            self._weights[enabled] = np.asarray(
                [
                    exposure_weight(row['exposure_share_01'], row['exposure_amount_yuan'], config)
                    for row in self.rows
                ],
                dtype=np.float64,
            )
        return self._weights[enabled]

    def transition(self, fact_weights, key=None):
        if key in self._transitions:
            self._transitions.move_to_end(key)
            return self._transitions[key]
        weights = fact_weights[self.incidence_fact]
        totals = np.bincount(self.source, weights=weights, minlength=self.size)
        probabilities = weights / totals[self.source]
        transition = CSRGraph(self.indptr, self.indices, probabilities)
        if key is not None:
            self._transitions[key] = transition
            if len(self._transitions) > 3:
                self._transitions.popitem(last=False)
        return transition
