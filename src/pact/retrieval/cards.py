"""Flat issuer cards. All three conditions use separate read-only SQLite connections.

Only ranked, unmasked, in-time sources reach an issuer bucket. No condition
receives graph IDs as candidates or an entity-linking/adjacency object.
"""

import math
import re
import sqlite3
from collections import defaultdict
from contextlib import ExitStack, contextmanager

from pact.corpus.securities import PITSecurityResolver
from pact.corpus.versions import _instant
from pact.retrieval.text import TextAndFactRetrieval
from pact.serialization import canonical_json, sha256_text

TABLES = {'B_card': 'text_chunks', 'B_card_long': 'text_chunks', 'F_card': 'fact_texts'}
SENTENCE = re.compile(r'[^。；！？\n]+[。；！？]?')
MAIN_READS = frozenset(('document_pit_version', 'security_market_map', 'security_name_interval'))
LIMIT = 200
CARD_DEPTH = 300
COMPANY_WEIGHTS = (1.0, 0.45, 0.20)
MAX_COMPANIES = 50
MULTI_EVIDENCE_COMPANIES = 12
BUDGET = 12000
LEXEMES = re.compile(r'[a-zA-Z0-9_]+')


def isolate(connection, table, *, fts=False):
    """Separate whitelists for main and FTS, including SQLite's FTS5 shadow tables."""
    if table not in TABLES.values():
        raise ValueError('Unknown flat retrieval table')
    allowed = (
        {table, table + '_fts', table + '_vocab', 'sqlite_master', 'sqlite_schema'}
        if fts
        else MAIN_READS
    )
    seen = set()

    def guard(action, name, column, database, source):
        if action == sqlite3.SQLITE_READ:
            # SQLite also emits a READ(name, '', None) for rowid aggregates
            # (e.g. max(rowid)). Keep the same table whitelist for that event.
            aggregate = column == '' and database is None and name == table and fts
            if (database != 'main' and not aggregate) or (
                name not in allowed and not (fts and name.startswith(table + '_fts_'))
            ):
                return sqlite3.SQLITE_DENY
            seen.add(name)
        if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    connection.set_authorizer(guard)
    return seen


class IssuerResolver(PITSecurityResolver):
    # A future first name must not cause a lookup in kg_node_alias. The base
    # resolver still rejects missing names for any already-listed issuer.
    def _aliases(self, node_id, cutoff):
        return ()


@contextmanager
def flat_session(path, config, dense, arm):
    """Use the standard retrieval settings with the paper's deeper flat hit lists."""
    table = TABLES[arm]
    config = dict(config, bm25_top_n=CARD_DEPTH, dense_top_n=CARD_DEPTH, rrf_k=60)
    with ExitStack() as stack:
        db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=60)
        stack.callback(db.close)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA query_only=ON')
        db.execute('PRAGMA temp_store=MEMORY')
        main = isolate(db, table)
        session = stack.enter_context(TextAndFactRetrieval(db, config, dense))
        fts = session.index.connection
        fts.execute('PRAGMA busy_timeout=60000')
        fts.execute('PRAGMA query_only=ON')
        index = isolate(fts, table, fts=True)
        yield session, IssuerResolver(db), (main, index)


def _terms(query):
    return (
        {(a.lower(), b.lower()) for a, b in zip(query, query[1:]) if a.isalnum() and b.isalnum()},
        {m[0].lower() for m in LEXEMES.finditer(query)},
    )


def best_window(line, terms):
    """Exact lexical score for every candidate 200-character window in O(line length).

    Each matched alphanumeric bigram occurrence and each whole ASCII query
    word/number adds one. A hit [a,b) contributes to starts in [b-L,a].
    Natural short spans use the same scoring function. Ties use earliest start.
    """
    pairs, words = terms
    width = min(LIMIT, len(line))
    last = len(line) - width
    diff = [0] * (last + 2)

    def hit(a, b):
        lo, hi = max(0, b - width), min(last, a)
        if lo <= hi:
            diff[lo] += 1
            diff[hi + 1] -= 1

    for i, (a, b) in enumerate(zip(line, line[1:])):
        if (a.lower(), b.lower()) in pairs:
            hit(i, i + 2)
    for m in LEXEMES.finditer(line):
        if m[0].lower() in words:
            hit(*m.span())
    score = offset = best = 0
    for i in range(last + 1):
        score += diff[i]
        if score > best:
            offset, best = i, score
    return best, offset, line[offset : offset + width]


def _spans(text, consecutive):
    """Keep original offsets, punctuation and whitespace between adjacent sentences.

    A long candidate starts at each nonblank sentence and ends at the furthest
    complete sentence that fits in LIMIT. An overlong first sentence is passed
    intact to best_window, which clips it using the same rule as a short card.
    """
    pieces = []
    for match in SENTENCE.finditer(text):
        raw = match[0]
        line = raw.strip()
        if not line:
            continue
        start = match.start() + len(raw) - len(raw.lstrip())
        if consecutive:
            pieces.append((start, start + len(line)))
        elif any(c.isalnum() for c in line):
            yield start, line
    last = 0
    for i, (start, _) in enumerate(pieces):
        last = max(i, last)
        while last + 1 < len(pieces) and pieces[last + 1][1] - start <= LIMIT:
            last += 1
        yield start, text[start : pieces[last][1]]


def excerpts(rows, terms, maximum, *, consecutive=False, prior=()):
    """Choose verbatim, non-overlapping excerpts in lexical score order."""
    candidates = []
    for rank, r in enumerate(rows):
        text = r['text']
        for origin, line in _spans(text, consecutive):
            score, offset, excerpt = best_window(line, terms)
            start = origin + offset
            if text[start : start + len(excerpt)] != excerpt or not 0 < len(excerpt) <= LIMIT:
                raise ValueError('Non-literal or overlength B excerpt')
            candidates.append((-score, rank, start, excerpt))
    chosen = []
    for _, rank, start, excerpt in sorted(candidates):
        r = rows[rank]
        lo = r['char_start'] + start
        hi = lo + len(excerpt)
        if hi > r['char_end'] or r['char_end'] - r['char_start'] != len(r['text']):
            raise ValueError('Inconsistent source offsets')
        if any(
            x['excerpt'] == excerpt
            or (
                x['announcement_id'] == r['announcement_id']
                and x['doc_char_start'] < hi
                and lo < x['doc_char_end']
            )
            for x in (*prior, *chosen)
        ):
            continue
        chosen.append(
            dict(
                chunk_id=r['chunk_id'],
                unit_id=r['unit_id'],
                announcement_id=r['announcement_id'],
                chunk_sha256=r['chunk_sha256'],
                chunk_char_start=start,
                doc_char_start=lo,
                doc_char_end=hi,
                excerpt=excerpt,
                excerpt_sha256=sha256_text(excerpt),
            )
        )
        if len(chosen) == maximum:
            break
    return chosen


def issuer_groups(rows, resolver, cutoff, eligible, blocked, table):
    """RRF ranking within an issuer, then sum w_j RRF_j over its best three sources."""
    ids = 'edge_id' if table == 'fact_texts' else 'chunk_id'
    digests = 'text_sha256' if table == 'fact_texts' else 'chunk_sha256'
    groups, identities = defaultdict(dict), {}
    for r in rows:
        aid = r['announcement_id']
        if (
            aid not in eligible
            or r['unit_id'] in blocked
            or r['blocked']
            or sha256_text(r['text']) != r[digests]
            or (table == 'fact_texts' and _instant(r['disclosed_at']) > cutoff)
            or (table == 'text_chunks' and not r['is_core_topic'])
        ):
            raise ValueError('PIT, source, scope or event-mask violation')
        ranks = r['source_ranks']
        if (
            not ranks
            or not ranks.keys() <= {'bm25', 'dense'}
            or any(not 1 <= rank <= CARD_DEPTH for rank in ranks.values())
            or r['score'] != sum(1 / (60 + rank) for rank in ranks.values())
        ):
            raise ValueError('Invalid top-300 RRF source')
        security = resolver.for_announcement(aid, cutoff)
        if not security['listed_as_of']:
            continue
        key = security['company_key']
        identities[key] = security
        groups[key].setdefault(r[ids], r)
    ranked = []
    for key, sources in groups.items():
        top = sorted(sources.values(), key=lambda r: (-r['score'], r[ids]))[:3]
        score = math.fsum(r['score'] * w for r, w in zip(top, COMPANY_WEIGHTS))
        ranked.append((score, key, identities[key], top))
    return sorted(ranked, key=lambda t: (-t[0], t[1]))[:MAX_COMPANIES]


def flat_evidence(rows, maximum):
    """The stored linearization already carries source names, qualifications and verbatim quotes."""
    items = []
    for r in rows[:maximum]:
        details, sep, quote = r['text'].partition('\n原句证据：')
        if not sep or not quote or '\n关系：' not in details:
            raise ValueError('Malformed frozen fact text')
        items.append(
            dict(
                edge_id=r['edge_id'],
                unit_id=r['unit_id'],
                announcement_id=r['announcement_id'],
                text_sha256=r['text_sha256'],
                disclosed_at=r['disclosed_at'],
                details=details,
                evidence_quote=quote,
            )
        )
    return items


def render_card(arm, index, security, evidence, resolver, cutoff):
    name = security['pit_code'] + ' ' + security['pit_name']
    if arm == 'F_card':
        rendered = f'[FC-{index}] ' + name
        for j, item in enumerate(evidence, 1):
            date = _instant(item['disclosed_at']).date().isoformat()
            rendered += f" | 证据{j}({date}, {item['details']}): {item['evidence_quote']}"
    elif arm in ('B_card', 'B_card_long'):
        rendered = f'[BC-{index}] ' + name
        last = None
        for j, item in enumerate(evidence, 1):
            aid = item['announcement_id']
            if aid != last:
                doc = resolver.document(aid, cutoff)
                date = _instant(doc['effective_from']).date().isoformat()
                rendered += f" | 披露:{date} | FY{doc['report_year']}"
                last = aid
            rendered += f" | 原文摘录{j}: {item['excerpt']}"
    else:
        raise ValueError('Unknown attribution arm')
    return rendered


def flat_cards(state, arm, query, cutoff, reference):
    """Pack a passage or fact context after checking the shared time-eligible document IDs."""
    session, resolver, _ = state
    table = TABLES[arm]
    cutoff, _, active, eligible = session._context(cutoff)
    if (
        sha256_text(canonical_json(sorted(active))) != reference['active_announcements_sha256']
        or sha256_text(canonical_json(sorted(eligible)))
        != reference['eligible_announcements_sha256']
    ):
        raise ValueError('Baseline and flat-arm PIT sets differ')
    rows = session._rank(table, query, eligible, cutoff, 'hybrid_rrf', scope='core_5_topics')
    counts = {
        branch: sum(branch in r['source_ranks'] for r in rows) for branch in ('bm25', 'dense')
    }
    if not rows or counts['dense'] != CARD_DEPTH or not 0 <= counts['bm25'] <= CARD_DEPTH:
        raise ValueError('Incomplete hybrid ranking')
    groups = issuer_groups(
        rows, resolver, cutoff, eligible, session.index.blocked_unit_ids(), table
    )
    result = pack_cards(groups, arm, query, resolver, cutoff)
    result['retrieved_counts'] = counts
    return result


def pack_cards(groups, arm, query, resolver, cutoff):
    """Pack the fixed issuer ranking, without replacing a skipped issuer.

    Long cards also exclude excerpts that duplicate or overlap earlier cards.
    A rejected over-budget card consumes neither space nor source spans.
    """
    if arm not in TABLES or len(groups) > MAX_COMPANIES:
        raise ValueError('Unknown card condition or too many ranked companies')
    terms = _terms(query)
    cards, packed, skipped = [], [], []
    prior, exhausted = [], []
    consecutive = arm == 'B_card_long'
    used = 0
    for rank, (_, key, security, sources) in enumerate(groups, 1):
        maximum = 2 if rank <= MULTI_EVIDENCE_COMPANIES else 1
        if arm == 'F_card':
            evidence = flat_evidence(sources, maximum)
        else:
            evidence = excerpts(sources, terms, maximum, consecutive=consecutive, prior=prior)
        if not evidence:
            if not consecutive:
                raise ValueError('No citable evidence in selected source')
            skipped.append(key)
            exhausted.append(
                dict(
                    company_key=key,
                    company_rank=rank,
                    chunk_ids=[r['chunk_id'] for r in sources],
                    reason='no_distinct_nonoverlapping_excerpt',
                )
            )
            continue
        rendered = render_card(arm, len(cards) + 1, security, evidence, resolver, cutoff)
        if used + len(rendered) + bool(cards) > BUDGET:
            skipped.append(key)
            continue
        used += len(rendered) + bool(cards)
        cards.append(rendered)
        identity = 'edge_id' if arm == 'F_card' else 'chunk_id'
        packed.append(
            dict(
                company_key=key,
                pit_code=security['pit_code'],
                company_rank=rank,
                ranked_sources=[dict(id=r[identity], ranks=r['source_ranks']) for r in sources],
                rendered_sha256=sha256_text(rendered),
                evidence=evidence,
            )
        )
        if consecutive:
            prior.extend(evidence)
            packed[-1]['pit_name'] = security['pit_name']
    context = '\n'.join(cards)
    if not 0 < len(context) == used <= BUDGET or len({r['company_key'] for r in packed}) != len(
        cards
    ):
        raise ValueError('Unverified flat context')
    result = dict(
        context=context,
        context_sha256=sha256_text(context),
        packed_records=packed,
        skipped_company_keys=skipped,
    )
    if exhausted:
        result['exhausted_sources'] = exhausted
    return result


def hide_graph_scores(result, *, resolver, cutoff, expected_sha256, expected_count):
    """No re-packing. Remove precisely the original header and preserve every following codepoint."""
    records = result['packed_records']
    if (
        sha256_text(result['context']) != expected_sha256
        or len(records) != expected_count
        or '\n'.join(r['rendered_text'] for r in records) != result['context']
    ):
        raise ValueError('C5 replay differs in text, SHA256 or packed count')
    cards, proof = [], []
    for i, record in enumerate(records, 1):
        company = record['company']
        security = resolver.resolve(company['company_key'], cutoff)
        label = f"{security['pit_code']} {security['pit_name']}"
        prefix = f"[C5-{i}] {label} (score={company['score']:.4f})"
        original = record['rendered_text']
        if not security['listed_as_of'] or not original.startswith(prefix + ' | 证据1('):
            raise ValueError('C5 header mismatch')
        suffix = original[len(prefix) :]
        text = f'[C5N-{i}] {label}' + suffix
        edges = record['rendered_evidence']
        if (
            [e['edge_id'] for e in edges] != company['supporting_edge_ids']
            or not edges
            or any(e['evidence_quote'] not in suffix for e in edges)
        ):
            raise ValueError('C5 support mismatch')
        cards.append(text)
        proof.append(
            dict(
                company_key=company['company_key'],
                pit_code=security['pit_code'],
                scored_sha256=sha256_text(original),
                rendered_sha256=sha256_text(text),
                suffix_sha256=sha256_text(suffix),
                evidence=[
                    dict(
                        edge_id=e['edge_id'],
                        unit_id=e['unit_id'],
                        announcement_id=e['announcement_id'],
                        quote_sha256=sha256_text(e['evidence_quote']),
                    )
                    for e in edges
                ],
            )
        )
    context = '\n'.join(cards)
    old = [r['company']['company_key'] for r in records]
    if (
        not 0 < len(context) <= BUDGET
        or old != [r['company_key'] for r in proof]
        or len(old) != len(set(old))
        or re.search(r'(?m)^\[C5N-\d+\] .+? \(score=', context)
    ):
        raise ValueError('C5 without scores lost a company or retained a score')
    return dict(
        context=context,
        context_sha256=sha256_text(context),
        packed_records=proof,
        scored_context_sha256=expected_sha256,
        packed_company_keys=old,
    )
