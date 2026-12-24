"""Align stock selections with the eligible pool and paired event outcomes."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from contextlib import contextmanager
from decimal import Decimal

import pyarrow.parquet as pq

from pact.assets import _safe_path
from pact.benchmark import windows as benchmark_windows
from pact.benchmark.scoring import date_block_bootstrap, pair_selection_scores, read_labels
from pact.corpus.issuers import classify_code
from pact.evaluation.storage import POOL_SCHEMA, artifact_path
from pact.retrieval.safety import _score_paths
from pact.storage import DEV_IDS, benchmark_root, data_root, main_questions

MODES = ('strict', 'fence_stripped_diagnostic', 'suffix_stripped_diagnostic')


PAIRS = ('C-B', 'C-E', 'B-D', 'F-B', 'C-F', 'B-A', 'C-A', 'F-A')


H2 = ('C-E', 'B-D', '(C-E)-(B-D)')


METRICS = ('score', 'lower', 'upper', 'coverage', 'invalid_rate', 'n_unknown', 'n_invalid')


SCORE_COLUMNS = (
    'request_hash',
    'window_code',
    'k',
    'scoring_mode',
    *METRICS,
    'label_fingerprint',
    'result_json',
)


INVALID_REASONS = (
    'suffix_SH',
    'suffix_SZ',
    'suffix_SS',
    'non_six_digit',
    'beijing_exchange',
    'not_yet_listed',
    'delisted',
    'nonexistent_or_unmapped',
    'outside_eligible_pool',
    'duplicate_security_id',
    'invalid_direction',
    'missing_prediction',
)


C5_PAIRS = {'C5-F': ('C5', 'F'), 'C6-C5': ('C', 'C5'), 'C5-B': ('C5', 'B'), 'C5-A': ('C5', 'A')}


@contextmanager
def prediction_label_access(question_ids, *, scope='pilot_30'):
    """The default remains dev-only. The full scorer must supply the exact main set."""
    try:
        question_ids = tuple(question_ids)
    except TypeError as exc:
        raise PermissionError('Expected frozen dev_30 question IDs') from exc
    if scope == 'main_719':
        main = {row['question_id'] for row in main_questions() if row['set'] == 'main'}
        if (
            len(main) != 719
            or len(question_ids) != 719
            or any(
                not isinstance(q, str) or not re.fullmatch(r'Q[0-9]{4}', q) for q in question_ids
            )
            or set(question_ids) != main
        ):
            raise PermissionError('Full scoring requires precisely the 719 frozen main IDs')
    elif (
        scope != 'pilot_30'
        or not question_ids
        or any(not isinstance(q, str) or q not in DEV_IDS for q in question_ids)
    ):
        raise PermissionError('Only frozen dev_30 label files may be read')
    allowed = frozenset(
        _safe_path(
            data_root(), 'derived/answers/answers_v2/labels/main/' + window + '/' + q + '.parquet'
        )
        for q in question_ids
        for window in ('A60', 'A5d')
    )
    token = _score_paths.set(allowed)
    try:
        yield
    finally:
        _score_paths.reset(token)


def _calendar(config, *, path=None):
    if path is None:
        path = benchmark_root() / 'data' / 'calendar.json'
    days = json.loads(path.read_text(encoding='utf-8'))['days']
    start, end = config['first_trading_day'], config['last_trading_day']
    dates = [day for day in days if start <= day <= end]
    if len(dates) != 345 or dates != sorted(set(dates)) or (dates[0], dates[-1]) != (start, end):
        raise ValueError('Incomplete frozen trading calendar')
    return dates


def _inputs(db, qid, window, cutoff, *, scope='pilot_30'):
    """Require both the S06 binding and exact agreement with its five-column pool."""
    if scope == 'main_719':
        if (
            not isinstance(qid, str)
            or not re.fullmatch(r'Q[0-9]{4}', qid)
            or window not in ('A60', 'A5d')
            or data_root() / f'derived/answers/answers_v2/labels/main/{window}/{qid}.parquet'
            not in _score_paths.get()
        ):
            raise PermissionError('Missing full main label binding')
    elif scope != 'pilot_30' or qid not in DEV_IDS:
        raise PermissionError('Question is outside the label whitelist')
    manifest = db.execute(
        """
        SELECT reaction_date,calc_status,n_eligible,pool_relpath,pool_sha256,label_relpath,label_sha256
        FROM answer_question_manifest WHERE build_key='S06_answers_v2' AND question_set='main'
        AND question_id=? AND window_code=?""",
        (qid, window),
    ).fetchone()
    if not manifest or not re.fullmatch(r'Q[0-9]{4}', qid) or window not in ('A60', 'A5d'):
        raise ValueError('Missing or invalid pilot answer identity')

    def verified(prefix, folder):
        relative = f'derived/answers/answers_v2/{folder}/main/{window}/{qid}.parquet'
        if manifest[prefix + '_relpath'] != relative:
            raise ValueError(f'Answer path mismatch for {qid}/{window}/{folder}')
        path = artifact_path(relative)
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[prefix + '_sha256']:
            raise ValueError(f'Answer SHA256 mismatch for {qid}/{window}/{folder}')
        return path

    pool_table = pq.read_table(verified('pool', 'eligible_pools'))
    if pool_table.column_names != POOL_SCHEMA.names:
        raise ValueError('Unexpected eligible pool schema')
    pool = pool_table.to_pylist()
    labels = read_labels(verified('label', 'labels'))
    date = manifest['reaction_date']
    if any(
        (r['question_id'], r['question_set'], r['window_code']) != (qid, 'main', window)
        for rows in (pool, labels)
        for r in rows
    ):
        raise ValueError('Pool/label question binding mismatch')
    if any(
        r['reaction_date'] != date or benchmark_windows.local_time(r['text_cutoff']) != cutoff
        for r in labels
    ):
        raise ValueError('Label reaction_date or text_cutoff mismatch')
    eligible = {r['security_id']: r['code'] for r in pool}
    if (
        len(pool) != len(eligible)
        or len(pool) != manifest['n_eligible']
        or eligible != {r['security_id']: r['code'] for r in labels if r['eligible']}
        or manifest['calc_status'] != ('completed' if len(pool) >= 10 else 'not_supported')
    ):
        raise ValueError('Frozen support and eligible pool disagree')
    projected = [
        {key: row[key] for key in ('security_id', 'eligible', 'Z', 'AR', 'MAR')} for row in labels
    ]
    return date, eligible, projected


def _invalid_reason(sid, intervals, cutoff_day):
    """Subdivide only the reference scorer's invalid_security_id, without repairing it."""
    if isinstance(sid, str):
        suffix = re.search(r'\.(SH|SZ|SS)\Z', sid, re.IGNORECASE)
        if suffix:
            return 'suffix_' + suffix[1].upper()
    if not isinstance(sid, str) or not re.fullmatch(r'[0-9]{6}', sid):
        return 'non_six_digit'
    if classify_code(sid)['exchange'] == 'BSE':
        return 'beijing_exchange'
    if sid not in intervals:
        return 'nonexistent_or_unmapped'
    listing, delisting = intervals[sid]
    if cutoff_day < listing:
        return 'not_yet_listed'
    if cutoff_day >= delisting:
        return 'delisted'
    return 'outside_eligible_pool'


def _count_positions(counts, score, eligible, intervals, cutoff_day):
    invalid = 0
    for position in score['positions']:
        status, sid = position['status'], position['security_id']
        counts['positions'] += 1
        if isinstance(sid, str) and sid in eligible:
            counts['eligible_id'] += 1
        if status in ('ok', 'future_label_missing'):
            counts['valid_selection'] += 1
        else:
            reason = (
                _invalid_reason(sid, intervals, cutoff_day)
                if status == 'invalid_security_id'
                else status
            )
            counts[reason] += 1
            invalid += 1
    if invalid != score['n_invalid']:
        raise ValueError('Invalid position totals disagree with reference')


def _rate(n, total):
    return {'count': n, 'denominator': total, 'rate': n / total if total else None}


def _quality_counts(score):
    """On valid known slots, sign(d*clip(Z)/3) equals sign(d*Z)."""
    counts, seen = Counter(), set()
    for p in score['positions']:
        counts['slots'] += 1
        if p['status'] == 'ok':
            counts['known_z'] += 1
            counts['correct'] += p['contribution'] > 0
            counts['zero_z'] += p['contribution'] == 0
        if p['status'] == 'duplicate_security_id':
            counts['duplicates'] += 1
        sid = p['security_id']
        if isinstance(sid, str) and re.fullmatch('[0-9]{6}', sid):
            counts['repeated_six_digit'] += sid in seen
            seen.add(sid)
    return counts


def _quality(counts):
    return {
        'directional_accuracy': _rate(counts['correct'], counts['known_z']),
        'zero_z': counts['zero_z'],
        'nonzero_z_directional_accuracy': _rate(
            counts['correct'], counts['known_z'] - counts['zero_z']
        ),
        'duplicate_rate': _rate(counts['duplicates'], counts['slots']),
        'repeated_six_digit_rate': _rate(counts['repeated_six_digit'], counts['slots']),
    }


def _position_summary(counts):
    n = counts['positions']
    reasons = {reason: counts[reason] for reason in INVALID_REASONS}
    if counts['valid_selection'] + sum(reasons.values()) != n:
        raise ValueError('Unclassified prediction position')
    return {
        **(_quality(counts) if counts['slots'] else {}),
        'eligible_pool_hit': _rate(counts['eligible_id'], n),
        'valid_selection': _rate(counts['valid_selection'], n),
        'invalid_positions': sum(reasons.values()),
        'invalid_reasons': reasons,
    }


def _distribution(values):
    known = sorted(v for v in values if v is not None)
    n = len(known)
    return {
        'n_known': n,
        'n_unknown': len(values) - n,
        'known_sum': sum(known),
        'mean': sum(known) / n if n else None,
        **{
            name: known[max(0, math.ceil(p * n) - 1)] if n else None
            for name, p in [('min', 0), ('p50', 0.5), ('p90', 0.9), ('p95', 0.95), ('max', 1)]
        },
    }


def _diagnose(rows, positions):
    n = len(rows)
    fees = [Decimal(row['cost_cny']) for row in rows if row['cost_cny'] is not None]
    known_fee = format(sum(fees, Decimal(0)), 'f')
    token_fields = ('prompt_tokens', 'completion_tokens', 'reasoning_tokens')
    if 'cached_tokens' in rows[0]:
        token_fields += ('cached_tokens',)
    return {
        'request_count': n,
        'http_200': _rate(sum(r['http_status'] == 200 for r in rows), n),
        'finish_reason': dict(Counter(r['finish_reason'] or 'missing' for r in rows)),
        'status': dict(Counter(r['status'] for r in rows)),
        'json_pass': {mode: _rate(sum(r[mode] is not None for r in rows), n) for mode in MODES},
        'exactly_30': _rate(sum(len(r['strict'] or []) == 30 for r in rows), n),
        **{f'top{k}': _position_summary(counts) for k, counts in positions.items()},
        'tokens': {field: _distribution([row[field] for row in rows]) for field in token_fields},
        'known_cost_cny': known_fee,
        'unknown_cost_count': n - len(fees),
        'cost_cny': known_fee if n == len(fees) else None,
    }


def _contrasts(scores):
    """Subtract the two H2 coefficient vectors before taking their L1 norm."""
    pairs = {name: pair_selection_scores(scores[name[0]], scores[name[2]]) for name in PAIRS}

    def increment(name):
        pair = pairs[name]
        return {
            **scores[name[0]],
            'score': pair['value'],
            'unknown_coefficients': pair['unknown_coefficients'],
        }

    pairs[H2[2]] = pair_selection_scores(increment('C-E'), increment('B-D'))
    if 'C5' in scores:
        for name, (left, right) in C5_PAIRS.items():
            pairs[name] = pair_selection_scores(scores[left], scores[right])
    return pairs


def _holm(p_values):
    """Holm adjusted p at rank i (zero-based) = max_{j<=i} min(1,(m-j)*p[j])."""
    adjusted, previous = {}, 0.0
    for rank, (name, p) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        if not 0 <= p <= 1:
            raise ValueError('Invalid bootstrap p-value')
        previous = max(previous, min(1.0, (len(p_values) - rank) * p))
        adjusted[name] = previous
    return adjusted


def _bootstrap(pairs, dates, config):
    """One family per window/k/block/statistic. Never retry a failed resample."""
    for length in config['block_lengths']:
        for statistic in ('value', 'lower'):
            tests = {}
            for name, pair in pairs.items():
                trial = date_block_bootstrap(
                    pair['questions'],
                    dates,
                    value_field=statistic,
                    block_length=length,
                    n_bootstrap=config['n_bootstrap'],
                    seed=config['bootstrap_seed'],
                )
                pair['bootstrap'].setdefault(str(length), {})[statistic] = trial
                if name in H2:
                    tests[name] = trial
            complete = all(t['status'] == 'ok' for t in tests.values())
            adjusted = _holm({name: t['p_value'] for name, t in tests.items()}) if complete else {}
            for name, trial in tests.items():
                trial['holm_status'] = 'ok' if complete else 'failed_family'
                trial['holm_adjusted_p_value'] = adjusted.get(name)


def _mean_for_pairing(rows):
    """A future unknown belongs to a stock/question, even across repeat seeds."""
    base = rows[0]
    if len(rows) == 1:
        return base
    for row in rows[1:]:
        pair_selection_scores(base, row)
    coefficients = defaultdict(list)
    for row in rows:
        for sid, coeff in row['unknown_coefficients'].items():
            coefficients[sid].append(coeff)
    return {
        **base,
        'score': math.fsum(r['score'] for r in rows) / len(rows),
        'unknown_coefficients': {
            sid: math.fsum(values) / len(rows) for sid, values in coefficients.items()
        },
    }
