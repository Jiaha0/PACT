"""Resolve a company's security identity at the requested cutoff."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import OrderedDict, defaultdict
from copy import deepcopy
from datetime import date

from pact.corpus.versions import _instant

BUILD_ID = 'S11_kg_v2'


CACHE_LIMIT = 32768


def _rows(db, sql, parameters=()):
    cursor = db.execute(sql, parameters)
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row)) for row in cursor]


def _cache_put(cache, key, value):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > CACHE_LIMIT:
        cache.popitem(last=False)
    return deepcopy(value)


class PITSecurityResolver:
    """A bounded, reusable identity cache over four immutable source tables.

    No eligible-pool, current security snapshot, graph canonical name, or
    outcome input is consulted. A missing stable identity or historical short
    name is an explicit error rather than a guessed code/name.
    """

    def __init__(self, db):
        self.db = db
        self._identities = {}
        for row in _rows(
            db,
            '''SELECT security_id,old_code,change_date,company_key,
                listing,delisting FROM security_market_map WHERE version='answers_v2' ''',
        ):
            if row['company_key'] in self._identities:
                raise ValueError('Ambiguous PIT security identity: ' + row['company_key'])
            self._identities[row['company_key']] = row
        self._names = defaultdict(list)
        for row in _rows(db, 'SELECT code,name,start_date,end_date FROM security_name_interval'):
            date.fromisoformat(row['start_date'])
            self._names[row['code']].append(row)
        for rows in self._names.values():
            rows.sort(key=lambda row: (row['start_date'], row['name']))
        self._name_starts = {
            code: [row['start_date'] for row in rows] for code, rows in self._names.items()
        }
        self._documents = {
            row['announcement_id']: row
            for row in _rows(
                db,
                '''SELECT announcement_id,company_key,code,report_year,effective_from,effective_to
               FROM document_pit_version''',
            )
        }
        missing_codes = defaultdict(set)
        for row in self._documents.values():
            if row['company_key'] not in self._identities:
                missing_codes[row['company_key']].add(row['code'])
        self.identity_bridges = {}
        bridge_targets = set()
        for company_key, codes in sorted(missing_codes.items()):
            if len(codes) != 1:
                raise ValueError('Ambiguous PIT identity bridge codes: ' + company_key)
            code = next(iter(codes))
            if not isinstance(code, str) or re.fullmatch(r'[0-9]{6}', code) is None:
                raise ValueError('Invalid PIT identity bridge code: ' + company_key)
            target = 'code:' + code
            identity = self._identities.get(target)
            if identity is None or identity['security_id'] != code:
                raise ValueError('Missing exact PIT identity bridge target: ' + company_key)
            if target in bridge_targets:
                raise ValueError('PIT identity bridge is not one-to-one: ' + target)
            bridge_targets.add(target)
            self.identity_bridges[company_key] = target
            self._identities[company_key] = identity
        self._code_keys = defaultdict(set)
        for company_key, row in self._identities.items():
            self._code_keys[row['security_id']].add(company_key)
            if row['old_code']:
                self._code_keys[row['old_code']].add(company_key)
        self._resolved = OrderedDict()
        self._labels = OrderedDict()

    def company_keys_for_code(self, code):
        """Candidate stable keys; the caller must still resolve at its cutoff."""
        return tuple(sorted(self._code_keys.get(code, ())))

    def _aliases(self, node_id, cutoff):
        rows = _rows(
            self.db,
            '''SELECT alias_text,alias_source,effective_from,effective_to
            FROM kg_node_alias WHERE build_id=? AND node_id=?''',
            (BUILD_ID, node_id),
        )
        return [
            row
            for row in rows
            if _instant(row['effective_from']) <= cutoff
            and (row['effective_to'] is None or cutoff < _instant(row['effective_to']))
        ]

    def resolve(self, company_key, text_cutoff):
        cutoff = _instant(text_cutoff)
        if not isinstance(company_key, str) or not company_key:
            raise ValueError('A stable company_key is required')
        if company_key.startswith('company:'):
            company_key = company_key[len('company:') :]
        key = (company_key, cutoff.isoformat())
        if key in self._resolved:
            self._resolved.move_to_end(key)
            return deepcopy(self._resolved[key])
        identity = self._identities.get(company_key)
        if identity is None:
            raise ValueError('Missing answers_v2 PIT security identity: ' + company_key)
        day = cutoff.date().isoformat()
        numeric_day = int(day.replace('-', ''))
        listed = identity['listing'] <= numeric_day < identity['delisting']
        before_listing = numeric_day < identity['listing']
        code = identity['security_id']
        if identity['change_date'] is not None and numeric_day < identity['change_date']:
            code = identity['old_code']
        if not isinstance(code, str) or re.fullmatch(r'[0-9]{6}', code) is None:
            raise ValueError('PIT security code must contain six ASCII digits')
        name, source, start = None, None, None
        name_code = None
        for candidate_code in dict.fromkeys((code, identity['old_code'])):
            if candidate_code is None:
                continue
            position = bisect_right(self._name_starts.get(candidate_code, []), day) - 1
            if position >= 0:
                row = self._names[candidate_code][position]
                name, source, start = row['name'], 'security_name_interval', row['start_date']
                name_code = candidate_code
                break
        if name is None:
            aliases = [
                row
                for row in self._aliases('company:' + company_key, cutoff)
                if row['alias_source'] == 'security_name_interval'
            ]
            aliases.sort(
                key=lambda row: (-_instant(row['effective_from']).timestamp(), row['alias_text'])
            )
            if aliases:
                row = aliases[0]
                name, source = row['alias_text'], 'kg_node_alias:security_name_interval'
                start = _instant(row['effective_from']).date().isoformat()
        if not name and not before_listing:
            raise ValueError('Missing historical PIT short name: ' + company_key + ' at ' + day)
        result = {
            'company_key': company_key,
            'pit_code': None if before_listing else code,
            'pit_name': name,
            'name_source': source,
            'name_start_date': start,
            'name_code': name_code,
            'identity_company_key': identity['company_key'],
            'cutoff_date': day,
            'listed_as_of': listed,
            'identity_status': 'before_listing'
            if before_listing
            else 'listed'
            if listed
            else 'after_delisting',
        }
        return _cache_put(self._resolved, key, result)

    def document(self, announcement_id, text_cutoff):
        cutoff = _instant(text_cutoff)
        row = self._documents.get(announcement_id)
        if row is None:
            raise ValueError('Missing PIT document: ' + str(announcement_id))
        if _instant(row['effective_from']) > cutoff:
            raise ValueError('Future document cannot supply a PIT security header')
        return dict(row)

    def for_announcement(self, announcement_id, text_cutoff):
        row = self.document(announcement_id, text_cutoff)
        return self.resolve(row['company_key'], text_cutoff)

    def node_label(self, node_id, text_cutoff):
        """PIT endpoint text, retaining historical codes after known delisting."""
        cutoff = _instant(text_cutoff)
        key = (node_id, cutoff.isoformat())
        if key in self._labels:
            self._labels.move_to_end(key)
            return deepcopy(self._labels[key])
        if node_id.startswith('company:') and node_id[len('company:') :] in self._identities:
            security = self.resolve(node_id, cutoff)
            if security['identity_status'] != 'before_listing':
                result = {
                    'label': '[' + security['pit_code'] + ' ' + security['pit_name'] + ']',
                    'pit_security': security,
                }
                if security['identity_status'] == 'after_delisting':
                    result['label'] += '(已退市)'
                return _cache_put(self._labels, key, result)
        aliases = self._aliases(node_id, cutoff)
        priority = {
            'security_name_interval': 0,
            'report_legal_name': 1,
            'fact_surface': 2,
            'split_component': 3,
        }
        aliases.sort(
            key=lambda row: (
                priority[row['alias_source']],
                -_instant(row['effective_from']).timestamp(),
                row['alias_text'],
            )
        )
        if not aliases:
            raise ValueError('Missing disclosed PIT endpoint name: ' + node_id)
        result = {'label': aliases[0]['alias_text'], 'pit_security': None}
        return _cache_put(self._labels, key, result)


def resolve_pit_security(db, company_key, text_cutoff):
    return PITSecurityResolver(db).resolve(company_key, text_cutoff)


def resolve_pit_security_for_announcement(db, announcement_id, text_cutoff):
    return PITSecurityResolver(db).for_announcement(announcement_id, text_cutoff)
