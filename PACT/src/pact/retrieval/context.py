"""Pack the ranked evidence into the common character budget."""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from copy import deepcopy

from pact.corpus.securities import BUILD_ID as SECURITY_BUILD_ID
from pact.corpus.securities import PITSecurityResolver, _rows
from pact.corpus.versions import _instant


class CompactContextRenderer:
    def __init__(self, db, *, c_max_edges_per_company=2, resolver=None):
        if (
            isinstance(c_max_edges_per_company, bool)
            or not isinstance(c_max_edges_per_company, int)
            or not 1 <= c_max_edges_per_company <= 2
        ):
            raise ValueError('Compact company cards support one or two evidence edges')
        self.db = db
        self.resolver = resolver if resolver is not None else PITSecurityResolver(db)
        self.c_max_edges_per_company = c_max_edges_per_company
        self._edges = OrderedDict()

    def _edge(self, row, cutoff):
        edge_id = row['edge_id']
        required = (
            'issuer_company_key',
            'subject_node_id',
            'object_node_id',
            'relation_type',
            'evidence_quote',
            'disclosed_at',
            'announcement_id',
        )
        if all(name in row for name in required):
            edge = deepcopy(row)
        else:
            if edge_id not in self._edges:
                matches = _rows(
                    self.db,
                    'SELECT * FROM kg_edge WHERE build_id=? AND edge_id=?',
                    (SECURITY_BUILD_ID, edge_id),
                )
                if len(matches) != 1:
                    raise ValueError('Missing or ambiguous compact evidence edge: ' + edge_id)
                self._edges[edge_id] = matches[0]
                while len(self._edges) > 8192:
                    self._edges.popitem(last=False)
            self._edges.move_to_end(edge_id)
            edge = {**self._edges[edge_id], **deepcopy(row)}
        if _instant(edge['disclosed_at']) > cutoff:
            raise ValueError('Future evidence cannot enter compact context')
        if not isinstance(edge['evidence_quote'], str) or not edge['evidence_quote']:
            raise ValueError('Compact evidence requires a complete original quote')
        document = self.resolver.document(edge['announcement_id'], cutoff)
        if document['company_key'] != edge['issuer_company_key']:
            raise ValueError('Evidence issuer differs from its PIT document')
        return edge

    def render_record(self, record, *, text_cutoff, index):
        """Return an independent record with an exact model-text audit binding."""
        cutoff = _instant(text_cutoff)
        if isinstance(index, bool) or not isinstance(index, int) or index < 1:
            raise ValueError('Compact record index must be positive')
        if not isinstance(record, dict) or 'record_id' not in record:
            raise ValueError('Context records require a record_id')
        result = deepcopy(record)
        kind = result.get('record_type')
        identities = {}

        def security_header(security, *, brackets=False):
            if security['pit_code'] is None or not security['pit_name']:
                raise ValueError('Cannot render a future or missing security identity')
            identities[security['company_key']] = security
            label = security['pit_code'] + ' ' + security['pit_name']
            if brackets:
                label = '[' + label + ']'
            if security['identity_status'] == 'after_delisting':
                label += '(已退市)'
            return label

        def node_label(node_id):
            label = self.resolver.node_label(node_id, cutoff)
            if label['pit_security'] is not None:
                identities[label['pit_security']['company_key']] = label['pit_security']
            return label['label']

        def edge_details(edge):
            details = []
            if edge.get('exposure_value') is not None:
                details.append(
                    '敞口:'
                    + str(edge.get('exposure_metric') or '')
                    + '='
                    + str(edge['exposure_value'])
                    + ' '
                    + str(edge.get('exposure_unit') or '')
                )
            if edge.get('exposure_quote'):
                details.append('敞口原句:' + edge['exposure_quote'])
            for name, title in (
                ('qualifier_product_node_id', '产品'),
                ('qualifier_region_node_id', '地区'),
            ):
                if edge.get(name):
                    details.append(title + ':' + node_label(edge[name]))
            if edge.get('fact_status') and edge['fact_status'] != 'active':
                details.append('状态:' + edge['fact_status'])
            if edge.get('fact_valid_from') or edge.get('fact_valid_to'):
                details.append(
                    '有效期:'
                    + str(edge.get('fact_valid_from') or '未知')
                    + '..'
                    + str(edge.get('fact_valid_to') or '未知')
                )
            return (' (' + '; '.join(details) + ')') if details else ''

        def edge_summary(edge):
            return (
                node_label(edge['subject_node_id'])
                + ' -'
                + edge['relation_type']
                + '-> '
                + node_label(edge['object_node_id'])
                + edge_details(edge)
            )

        def issuer_header(edge):
            return security_header(
                self.resolver.for_announcement(edge['announcement_id'], cutoff), brackets=True
            )

        edges = []
        if kind in ('B', 'B_core', 'B_all_mda', 'D'):
            source = result['source']
            doc = self.resolver.document(source['announcement_id'], cutoff)
            security = self.resolver.resolve(doc['company_key'], cutoff)
            text = source['text']
            if not isinstance(text, str) or not text:
                raise ValueError('Compact text requires a complete original block')
            result['source_document'] = doc
            tag = 'D' if kind == 'D' else 'B'
            rendered = (
                f'[{tag}{index}] '
                + security_header(security)
                + ' | 披露:'
                + _instant(doc['effective_from']).date().isoformat()
                + f" | FY{doc['report_year']} | "
                + text
            )
        elif kind in ('F', 'E'):
            source = result['source']
            edge = self._edge(source, cutoff)
            edges = [edge]
            header = security_header(
                self.resolver.for_announcement(edge['announcement_id'], cutoff)
            )
            rendered = (
                f'[{kind}{index}] '
                + header
                + ' | 披露:'
                + _instant(edge['disclosed_at']).date().isoformat()
                + ' | '
                + edge_summary(edge)
                + ' | 原句:'
                + edge['evidence_quote']
            )
        elif kind == 'C1':
            edges = [self._edge(edge, cutoff) for edge in result['evidence']]
            by_id = {edge['edge_id']: edge for edge in edges}
            path = result['path']
            if set(path['edge_ids']) != set(by_id):
                raise ValueError('C1 path and complete evidence differ')
            summaries = []
            for step in path['traversal']:
                if step['kind'] == 'issuer_provenance':
                    summaries.append(
                        node_label(step['from_node_id'])
                        + ' -披露来源-> '
                        + node_label(step['to_node_id'])
                    )
                elif step['kind'] == 'fact':
                    edge = by_id[step['edge_id']]
                    if step['direction'] == 'forward':
                        summaries.append(edge_summary(edge))
                    elif step['direction'] == 'reverse':
                        summaries.append(
                            node_label(edge['object_node_id'])
                            + ' <-'
                            + edge['relation_type']
                            + '- '
                            + node_label(edge['subject_node_id'])
                            + edge_details(edge)
                        )
                    else:
                        raise ValueError('Unknown C1 traversal direction')
                else:
                    raise ValueError('Unknown C1 traversal kind')
            if not summaries:
                raise ValueError('C1 requires explicit typed path traversal')
            dates, quotes = [], []
            for edge in edges:
                dates.append(
                    issuer_header(edge) + ' ' + _instant(edge['disclosed_at']).date().isoformat()
                )
                quotes.append(edge['evidence_quote'])
            rendered = (
                f'[C1-{index}] '
                + '；'.join(summaries)
                + ' | 披露:'
                + '；'.join(dates)
                + ' | 原句:'
                + '\n'.join(quotes)
            )
        elif kind in ('C5', 'C6'):
            company = result['company']
            security = self.resolver.resolve(company['company_key'], cutoff)
            score = float(company['score'])
            if (
                not security['listed_as_of']
                or not company['listed_as_of']
                or not math.isfinite(score)
                or company['node_id'] != 'company:' + company['company_key']
            ):
                raise ValueError('Compact graph targets must be listed at the query cutoff')
            rendered = f'[{kind}-{index}] ' + security_header(security) + f' (score={score:.4f})'
            fallback = company.get('fallback_chunk')
            edges = [self._edge(source, cutoff) for source in result['evidence']]
            ids = [edge['edge_id'] for edge in edges]
            if (
                ids != company['supporting_edge_ids']
                or len(ids) != len(set(ids))
                or len(ids) > self.c_max_edges_per_company
                or bool(edges) == bool(fallback)
            ):
                raise ValueError(
                    'A company card requires complete distinct edges or one fallback passage'
                )
            if fallback:
                text = fallback['text']
                doc = self.resolver.document(fallback['announcement_id'], cutoff)
                if (
                    kind != 'C6'
                    or doc['company_key'] != company['company_key']
                    or fallback.get('blocked')
                    or not fallback['is_core_topic']
                    or not text
                    or hashlib.sha256(text.encode('utf8')).hexdigest() != fallback['chunk_sha256']
                ):
                    raise ValueError('Invalid core passage fallback for C6')
                result['source_document'] = doc
                date = _instant(doc['effective_from']).date().isoformat()
                rendered += f" | 文段证据({date}, FY{doc['report_year']}, [文段直连]): " + text
            for number, edge in enumerate(edges, 1):
                date = _instant(edge['disclosed_at']).date().isoformat()
                identity = self.resolver.for_announcement(edge['announcement_id'], cutoff)
                issuer = (
                    security_header(identity, brackets=True)
                    if identity['pit_code'] is not None
                    else node_label('company:' + edge['issuer_company_key'])
                )
                tag = edge['provenance_tag']
                rendered += (
                    f' | 证据{number}({date}, [{tag}], {issuer}, '
                    + edge_summary(edge)
                    + '): '
                    + edge['evidence_quote']
                )
        elif kind in ('C2', 'C3', 'C4'):
            evidence = {}
            for source in result['evidence']:
                edge = self._edge(source, cutoff)
                score = float(edge.get('score', 0.0))
                if not math.isfinite(score):
                    raise ValueError('Evidence score must be finite')
                previous = evidence.get(edge['edge_id'])
                if previous is None or score > float(previous.get('score', 0.0)):
                    evidence[edge['edge_id']] = edge
            edges = sorted(
                evidence.values(),
                key=lambda edge: (-float(edge.get('score', 0.0)), edge['edge_id']),
            )[: self.c_max_edges_per_company]
            if not edges:
                raise ValueError('Compact company cards require evidence')
            company = result.get('company')
            if company is not None:
                security = self.resolver.resolve(company['company_key'], cutoff)
                score = float(company['score'])
                if not math.isfinite(score):
                    raise ValueError('Company score must be finite')
                rendered = (
                    f'[{kind}-{index}] ' + security_header(security) + f' (score={score:.4f})'
                )
            else:
                rendered = f'[{kind}-{index}] ' + issuer_header(edges[0])
            for number, edge in enumerate(edges, 1):
                date = _instant(edge['disclosed_at']).date().isoformat()
                issuer = issuer_header(edge)
                rendered += (
                    f' | 证据{number}({date}, '
                    + issuer
                    + ', '
                    + edge_summary(edge)
                    + '): '
                    + edge['evidence_quote']
                )
        else:
            raise ValueError('Unknown compact context record type: ' + str(kind))
        result['pit_securities'] = [identities[key] for key in sorted(identities)]
        result['rendered_evidence'] = edges
        result['rendered_edge_ids'] = [edge['edge_id'] for edge in edges]
        result['rendered_text'] = rendered
        result['rendered_sha256'] = hashlib.sha256(rendered.encode('utf-8')).hexdigest()
        return result

    def pack(self, records, *, text_cutoff, max_chars):
        """Pack complete records; an oversized record never truncates evidence."""
        _instant(text_cutoff)
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 0:
            raise ValueError('max_chars must be a nonnegative integer')
        packed, skipped, fragments = [], [], []
        used = 0
        for position, record in enumerate(records):
            rendered = self.render_record(record, text_cutoff=text_cutoff, index=len(packed) + 1)
            text = rendered['rendered_text']
            additional = len(text) + bool(fragments)
            if used + additional > max_chars:
                skipped.append(
                    {
                        'record_id': record['record_id'],
                        'position': position,
                        'record_chars': len(text),
                        'reason': 'atomic_record_does_not_fit',
                    }
                )
                continue
            packed.append(rendered)
            fragments.append(text)
            used += additional
        context = '\n'.join(fragments)
        if len(context) != used or used > max_chars:
            raise AssertionError('Compact context budget accounting failed')
        return {
            'context': context,
            'used_chars': used,
            'max_chars': max_chars,
            'packed_records': packed,
            'skipped_records': skipped,
            'packed_record_count': len(packed),
            'candidate_record_count': len(packed) + len(skipped),
        }
