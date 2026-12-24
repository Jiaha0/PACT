"""Relation weights, point-in-time fact snapshots and the permutation control."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache

from pact.corpus.versions import _instant
from pact.graph.build import exposure_weight
from pact.graph.config import BUILD_ID, load_kg_config

REL_W = {
    'supplies_to': 2.5,
    'purchases_from': 2.5,
    'uses_material': 1.8,
    'produces': 1.4,
    'holds_equity_in': 0.7,
    'operates_in_industry': 0.25,
    'operates_in_region': 0.05,
}


SUPPLY = ('supplies_to', 'purchases_from')


def specificity(n_doc, df, listed):
    """Issuer-level IDF. Distinct filings by one issuer contribute just one hit."""
    if listed:
        return 1.0
    base = math.log((n_doc + 1) / (df + 1)) / math.log(n_doc + 1)
    return base if df <= 40 else base * (40.0 / df) ** (0.75 if df <= 120 else 1.5)


@dataclass(slots=True, eq=False)
class Fact:
    edge_id: str
    announcement: str
    disclosed: object
    issuer: str
    subject: str
    other: str
    product: str | None
    region: str | None
    relation: str
    rel_w: float
    status_mult: float
    direct_exp: float
    hop_exp: float

    def endpoints(self):
        return (
            (self.subject, self.other, self.product) if self.product else (self.subject, self.other)
        )

    def qualifier_multiplier(self, qualifiers):
        return 1.30 if self.product in qualifiers or self.region in qualifiers else 1.0


def _derangement(size, seed):
    """Shuffle once, rotate fixed points, or swap the lone fixed point with its successor."""
    order = list(range(size))
    random.Random(seed).shuffle(order)
    fixed = [i for i, j in enumerate(order) if i == j]
    if size > 1 and len(fixed) == 1:
        i = fixed[0]
        j = (i + 1) % size
        order[i], order[j] = order[j], order[i]
    elif len(fixed) > 1:
        for i, j in zip(fixed, fixed[1:] + fixed[:1]):
            order[i] = j
    return order


class EdgePermutation:
    """PIT-local negative control. Never mutate the shared index or evidence.

    Map the original anchor to its donor topology. For propagation, use the
    inverse map on the donor's incidence lists. Moving issuer and endpoints
    together preserves the visible issuer/node DF sets. Only activated facts
    need copies, with disclosure, original evidence ID and status unchanged.
    """

    def __init__(self, snapshot, question_id):
        if not question_id:
            raise ValueError('Missing permutation question')
        raw = f'S17_edge_permutation_v1:{question_id}'.encode('utf8')
        self.seed = int.from_bytes(hashlib.sha256(raw).digest()[:8], 'big')
        edges = sorted(
            (e for e in snapshot.index.by_id.values() if snapshot.visible(e)),
            key=lambda e: e.edge_id,
        )
        order = _derangement(len(edges), self.seed)
        self.donors = {e: edges[j] for e, j in zip(edges, order)}
        self.sources = {donor: source for source, donor in self.donors.items()}
        self.fixed = sum(e is d for e, d in self.donors.items())
        if len(self.sources) != len(edges) or (len(edges) > 1 and self.fixed):
            raise ValueError('Invalid edge permutation')
        self._cache = {}

    def project(self, source):
        if source not in self._cache:
            d = self.donors[source]
            self._cache[source] = replace(
                source,
                issuer=d.issuer,
                subject=d.subject,
                other=d.other,
                product=d.product,
                region=d.region,
                relation=d.relation,
                rel_w=d.rel_w,
                direct_exp=d.direct_exp,
                hop_exp=d.hop_exp,
            )
        return self._cache[source]


class FactGraphIndex:
    """One read-only session index. Unit postings are consulted exclusively by C6."""

    def __init__(self, db, blocked_units, blocked_announcements, node_types, resolver):
        self.db, self.node_types, self.resolver = db, node_types, resolver
        self.by_id = {}
        self.by_node = defaultdict(list)
        self.by_unit = defaultdict(list)
        self.groups = defaultdict(dict)
        self.blocked_units = blocked_units
        self._snapshot = None
        kg_config = load_kg_config()[0]
        names = {}
        instant = lru_cache(maxsize=16384)(_instant)
        cursor = db.execute(
            '''SELECT edge_id,announcement_id,unit_id,disclosed_at,issuer_company_key,
            subject_node_id,object_node_id,qualifier_product_node_id,qualifier_region_node_id,
            relation_type,fact_status,exposure_share_01,exposure_amount_yuan FROM kg_edge WHERE build_id=?''',
            (BUILD_ID,),
        )
        for (
            eid,
            aid,
            unit,
            date,
            issuer,
            sub,
            obj,
            product,
            region,
            rel,
            status,
            share,
            amount,
        ) in cursor:
            if aid in blocked_announcements or unit in blocked_units:
                continue
            issuer = 'company:' + issuer
            aid, issuer, sub, obj, product, region, rel = (
                names.setdefault(v, v) for v in (aid, issuer, sub, obj, product, region, rel)
            )
            factor = exposure_weight(share, amount, kg_config)
            edge = Fact(
                eid,
                aid,
                instant(date),
                issuer,
                sub,
                obj,
                product,
                region,
                rel,
                1.10 if rel == 'operates_in_region' and product else REL_W[rel],
                1.0 if status == 'active' else 0.60,
                1.0 + 0.25 * math.log1p(max(0.0, factor - 1.0)),
                min(2.2, factor),
            )
            self.by_id[eid] = edge
            self.by_unit[unit].append(edge)
            for node in dict.fromkeys(edge.endpoints()):
                self.by_node[node].append(edge)
            group = self.groups[aid].setdefault((edge.disclosed, issuer), set())
            group.update(v for v in (sub, obj, issuer, product, region) if v)

    def snapshot(self, eligible, cutoff):
        cutoff = _instant(cutoff)
        current = self._snapshot
        if current is None or current.cutoff != cutoff or current.eligible != eligible:
            self._snapshot = FactSnapshot(self, frozenset(eligible), cutoff)
        return self._snapshot

    def evidence(self, scores, edge_ids):
        if not edge_ids:
            return []
        rows = self.db.execute(
            'SELECT * FROM kg_edge WHERE build_id=? AND edge_id IN (SELECT value FROM json_each(?)) ORDER BY edge_id',
            (BUILD_ID, json.dumps(sorted(edge_ids))),
        )
        keys = [col[0] for col in rows.description]
        result = []
        for row in rows:
            edge = dict(zip(keys, row))
            result.append({**edge, **scores[edge['edge_id']]})
        if len(result) != len(edge_ids):
            raise ValueError('Missing evidence for an activated graph edge')
        return result


class FactSnapshot:
    def __init__(self, index, eligible, cutoff):
        self.index, self.cutoff, self.eligible = index, cutoff, eligible
        self.n_doc = max(1, len(eligible))
        by_issuer = {}
        for aid in eligible:
            for (disclosed, issuer), nodes in index.groups.get(aid, {}).items():
                if disclosed <= cutoff:
                    by_issuer[issuer] = (
                        nodes if issuer not in by_issuer else by_issuer[issuer] | nodes
                    )
        self.df = Counter()
        for nodes in by_issuer.values():
            self.df.update(nodes)
        self._listed, self._idf = {}, {}

    def listed(self, node):
        if node not in self._listed:
            kind, listed, key = self.index.node_types.get(node, (None, False, None))
            self._listed[node] = bool(
                kind == 'company'
                and listed
                and key
                and self.index.resolver.resolve(key, self.cutoff)['listed_as_of']
            )
        return self._listed[node]

    def idf(self, node):
        if node not in self._idf:
            self._idf[node] = specificity(self.n_doc, self.df[node], self.listed(node))
        return self._idf[node]

    def visible(self, edge):
        return edge.announcement in self.eligible and edge.disclosed <= self.cutoff

    def _fact_priors(self, seeds, facts, max_hops, config, permutation=None):
        qualifiers = {
            s['node_id']
            for s in seeds
            if self.index.node_types[s['node_id']][0]
            in ('product_or_service', 'raw_material', 'region')
        }
        links = {
            s['node_id']: s['total_score']
            * (1.6 if s['exact_mention'] else 0.9)
            * self.idf(s['node_id'])
            for s in seeds
        }
        prior = defaultdict(float, links)
        anchors = {}
        for rank, source in enumerate(facts[:100], 1):
            edge = self.index.by_id.get(source['edge_id'])
            if (
                edge is None
                or not self.visible(edge)
                or source['announcement_id'] != edge.announcement
            ):
                raise ValueError('Fact ranking and unmasked PIT graph disagree')
            if permutation is not None:
                edge = permutation.project(edge)
            anchor = (
                (source['score'] + 0.025 / (12.0 + rank))
                * (0.85 + 0.15 * edge.rel_w)
                * edge.direct_exp
                * edge.qualifier_multiplier(qualifiers)
                * edge.status_mult
            )
            anchors[edge] = anchor
            if rank <= 25:
                for node in edge.endpoints():
                    if self.listed(node):
                        if node != edge.issuer:
                            prior[node] += 1.35 * anchor
                    elif max_hops == 2 and self.df[node] <= config['exact_max_pit_company_df']:
                        prior[node] += 0.45 * anchor * self.idf(node)
        return qualifiers, links, prior, anchors

    def _passages(self, chunks):
        """Only C6 activates edges through a unit, never through a shared report."""
        boosts, company_anchors = defaultdict(float), defaultdict(float)
        first, counts = {}, Counter()
        for rank, source in enumerate(chunks[:30], 1):
            aid, unit = source['announcement_id'], source['unit_id']
            if (
                aid not in self.eligible
                or unit in self.index.blocked_units
                or source.get('blocked')
                or not source['is_core_topic']
            ):
                raise ValueError('Passage is outside the unmasked core PIT corpus')
            anchor = source['score'] + 0.025 / (12.0 + rank)
            for edge in self.index.by_unit.get(unit, ()):
                if self.visible(edge) and edge.announcement == aid:
                    boosts[edge] += 0.55 * anchor * (0.75 + 0.25 * edge.rel_w) * edge.status_mult
            identity = self.index.resolver.for_announcement(aid, self.cutoff)
            if identity['listed_as_of']:
                node = 'company:' + identity['company_key']
                first.setdefault(node, source)
                if counts[node] < 2:
                    company_anchors[node] += (1.0, 0.30)[counts[node]] * anchor
                counts[node] += 1
        return boosts, company_anchors, first

    def rank(self, *, seeds, facts, config, max_hops=2, chunks=None, permutation_question_id=None):
        """C5 uses only fact/alias ranks. Passing C6's core chunks enables coupling."""
        if type(max_hops) is not int or max_hops not in (1, 2):
            raise ValueError('Graph propagation supports one or two hops')
        permutation = None
        if permutation_question_id is not None:
            if chunks is not None or max_hops != 2 or config.get('version') != 'retrieval_v5':
                raise ValueError('Permutation requires the two-hop pure C5 graph')
            permutation = EdgePermutation(self, permutation_question_id)
        qualifiers, links, prior, anchors = self._fact_priors(
            seeds, facts, max_hops, config, permutation
        )
        boosts, passages, first = ({}, {}, {}) if chunks is None else self._passages(chunks)
        candidates = set(anchors) | set(boosts)
        for node, mass in prior.items():
            if mass:
                visible = (e for e in self.index.by_node.get(node, ()) if self.visible(e))
                if permutation is None:
                    candidates.update(visible)
                else:
                    candidates.update(permutation.project(permutation.sources[e]) for e in visible)
        scores, attributed = {}, defaultdict(dict)
        for edge in candidates:
            anchor, boost = anchors.get(edge, 0.0), boosts.get(edge, 0.0)
            multiplier = edge.qualifier_multiplier(qualifiers)
            hop = math.fsum(
                prior[node] * (0.95 if self.listed(node) else self.idf(node))
                for node in dict.fromkeys(edge.endpoints())
                if node in prior
            )
            hop *= edge.rel_w * edge.hop_exp * multiplier * edge.status_mult * 0.30
            total = anchor + hop + boost
            if total <= 0:
                continue
            if boost > 0:
                tag = '文段+事实协同' if anchor + hop > 0 else '文段锚定事实'
            elif anchor > 0 and anchor >= hop:
                tag = '直连事实'
            elif edge.relation in SUPPLY:
                tag = '供应链传导'
            elif edge.relation in ('produces', 'uses_material') or edge.product in qualifiers:
                tag = '原料/产品传导'
            else:
                tag = '图谱关联'
            scores[edge.edge_id] = dict(
                score=total,
                anchor_f=anchor,
                hop_score=hop,
                unit_edge_boost=boost,
                rel_w=edge.rel_w,
                qual_mult=multiplier,
                status_mult=edge.status_mult,
                direct_exp=edge.direct_exp,
                hop_exp=edge.hop_exp,
                provenance_tag=tag,
            )
            if self.listed(edge.issuer):
                attributed[edge.issuer][edge.edge_id] = total * (
                    1.0 if edge.issuer == edge.subject else 0.85
                )
            for node in (edge.subject, edge.other):
                if node != edge.issuer and self.listed(node):
                    attributed[node][edge.edge_id] = total * (
                        1.15 if edge.relation in SUPPLY else 0.85
                    )

        companies = []
        for node in attributed.keys() | passages.keys():
            weights = attributed.get(node, {})
            ranked = sorted(weights, key=lambda eid: (-weights[eid], eid))[:3]
            direct = 1.20 * links.get(node, 0.0)
            graph_score = (
                math.fsum(weights[eid] * decay for eid, decay in zip(ranked, (1.0, 0.45, 0.20)))
                + direct
            )
            passage = passages.get(node, 0.0)
            synergy = 1.18 if passage > 0 and graph_score > 0 else 1.0
            companies.append(
                {
                    'node_id': node,
                    'company_key': node.removeprefix('company:'),
                    'listed_as_of': True,
                    'score': (graph_score + passage) * synergy,
                    'graph_score': graph_score,
                    'link_bonus': direct,
                    'passage_score': passage,
                    'synergy_multiplier': synergy,
                    'attribution_scores': {eid: weights[eid] for eid in ranked},
                    'supporting_edge_ids': ranked[: config['c_max_edges_per_company']],
                    'fallback_chunk': None if ranked else first[node],
                }
            )
        companies.sort(key=lambda row: (-row['score'], row['node_id']))
        companies = companies[: config['c_max_companies']]
        if config.get('version') == 'retrieval_v5':
            for company in companies[config['c_top_multi_edge_companies'] :]:
                company['supporting_edge_ids'] = company['supporting_edge_ids'][
                    : config['c_tail_edges_per_company']
                ]
        selected = {eid for company in companies for eid in company['supporting_edge_ids']}
        graph = {
            'view': 'C5' if chunks is None else 'C6',
            'max_hops': max_hops,
            'algorithm': 'fact_graph_v4' if chunks is None else 'tripartite_graph_v4',
            'companies': companies,
            'evidence': self.index.evidence(scores, selected),
            'n_doc': self.n_doc,
            'node_priors': dict(prior),
            'fact_anchor_count': len(anchors),
            'unit_boost_count': len(boosts),
        }
        if permutation is not None:
            graph['permutation'] = dict(
                seed=permutation.seed,
                visible_edges=len(permutation.donors),
                fixed_points=permutation.fixed,
            )
        return graph
