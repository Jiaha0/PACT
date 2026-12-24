"""Paired results, ablations and category statistics for single-turn runs."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import combinations, groupby
from statistics import pstdev, stdev

from pact.benchmark import windows as benchmark_windows
from pact.benchmark.scoring import pair_selection_scores, score_selection
from pact.evaluation.prediction import (
    H2,
    METRICS,
    MODES,
    PAIRS,
    SCORE_COLUMNS,
    _bootstrap,
    _calendar,
    _contrasts,
    _count_positions,
    _diagnose,
    _inputs,
    _mean_for_pairing,
    _position_summary,
    _quality_counts,
    _rate,
    prediction_label_access,
)
from pact.experiments.design import SEEDS, V4_R5
from pact.experiments.design import VARIANTS as DESIGN_VARIANTS
from pact.experiments.inputs import parse_predictions
from pact.experiments.provenance import R2_REJECTED_HASH, V3, V4_R2, V4_R3, V4_R4, reuse_key
from pact.serialization import strict_json_dumps
from pact.storage import DEV_IDS, main_questions

VERSION = V4_R5


MAIN = tuple('ABCDEF')


SETS = ('rest_689', 'all_719', 'dev_30')


SUPPORT = {'rest_689': (660, 587), 'all_719': (690, 613), 'dev_30': (30, 26)}


WINDOWS = ('A60', 'A5d')


KS = (10, 30)


PREFIXES = (1, 3, 5, 10, 15, 20, 24, 30)


CATEGORIES = (
    'policy_macro',
    'industry_supply_chain',
    'company_operations_transactions',
    'credit_governance',
)


CARD_BANDS = ((0, 12), (13, 24), (25, 29), (30, 39), (40, 50))


ABLATIONS = (
    'C6',
    'C1',
    'C2',
    'B_bm25_only',
    'B_dense_only',
    'C5_bm25_only',
    'C5_dense_only',
    'C5_1hop',
    'C5_edge_permutation',
)


VARIANTS = MAIN + ABLATIONS


TABLE = 'prediction_realtime_score'


KEYS = ','.join(SCORE_COLUMNS)


def _matrix(db, config, metadata):
    """Fail closed before entering the label context, including on any in-flight row."""
    if (
        config['version'] != VERSION
        or config['scope'] != 'main_719'
        or config['answers_version'] != 'answers_v2'
        or config['primary_evaluation_set'] != SETS[0]
        or tuple(config['evaluation_sets']) != SETS
        or tuple(config['conditions']) != MAIN
        or config['primary_c_view'] != 'C5'
        or tuple(config['window_codes']) != WINDOWS
        or config['primary_window'] != 'A60'
        or (config['primary_k'], config['supplementary_k']) != KS
        or config['gamma'] != 0
        or config['clip'] != 3
        or config['repeats'] != 3
        or tuple(config['repeat_seeds']) != SEEDS
        or config['ablation_repeats'] != 1
        or config['ablation_seed'] != SEEDS[0]
        or tuple(config['block_lengths']) != (10, 5, 20)
        or config['n_bootstrap'] != 5000
        or config['bootstrap_seed'] != 20261213
    ):
        raise PermissionError('Wrong full experiment, scope, seeds or statistical protocol')
    frozen = {q['question_id']: q for q in main_questions() if q['set'] == 'main'}
    if (
        len(frozen) != 719
        or set(frozen) != set(metadata)
        or len(DEV_IDS) != 30
        or not DEV_IDS <= frozen.keys()
    ):
        raise PermissionError('Expected all and only the 719 main questions')
    for qid, q in frozen.items():
        meta = metadata[qid]
        if (
            meta['text_cutoff'] != q['_normalized_text_cutoff']
            or meta['category'] != q['category']
            or meta['category'] not in CATEGORIES
            or type(meta['c5_supply_chain']) is not bool
            or type(meta['c5_packed_cards']) is not int
            or not 0 <= meta['c5_packed_cards'] <= 50
        ):
            raise ValueError('Unbound context or stratum metadata')
    identities = {v: (v, config['views'][v], config['retrieval_modes'][v]) for v in MAIN}
    for item in config['ablation_views']:
        identities[item['name']] = item['condition'], item['view_name'], item['retrieval_mode']
    if (
        identities != DESIGN_VARIANTS
        or set(identities) != set(VARIANTS)
        or len(set(identities.values())) != 15
        or len(config['ablation_views']) != 9
    ):
        raise ValueError('Wrong variant keys')
    expected = {
        (q, *key, i, seed)
        for q in frozen
        for v, key in identities.items()
        for i, seed in enumerate(SEEDS if v in MAIN else SEEDS[:1])
    }
    for row in db.execute(
        """
            SELECT question_id,condition,view_name,retrieval_mode,repeat_idx,seed,text_cutoff,status
            FROM prediction_realtime_request WHERE experiment_version=?""",
        (VERSION,),
    ):
        if row['status'] not in ('success', 'invalid', 'missing', 'http_error'):
            raise ValueError('All 19,413 requests must be terminal before scoring')
        key = tuple(row)[:6]
        if key not in expected or row['text_cutoff'] != metadata[row['question_id']]['text_cutoff']:
            raise ValueError('Unexpected full prediction identity or time')
        expected.remove(key)
    if expected:
        raise ValueError('Incomplete full prediction rectangle')
    return {
        k: sorted(ids)
        for k, ids in zip(SETS, (frozen.keys() - DEV_IDS, frozen, DEV_IDS), strict=True)
    }


def _reuse_baseline(db):
    """Only the version, shard, request identity and execution bookkeeping may differ."""
    fields = ','.join('s.' + f for f in SCORE_COLUMNS[1:])
    expected = {}
    for row in db.execute(
        f"""
            SELECT n.request_hash, {fields} FROM prediction_realtime_request o
            JOIN prediction_realtime_request n
              USING(question_id,condition,view_name,retrieval_mode,repeat_idx,seed,text_cutoff,
                    context_sha256,prompt_sha256,body_json)
            JOIN prediction_realtime_score s ON s.request_hash=o.request_hash
            WHERE n.experiment_version=? AND o.experiment_version=? AND n.repeat_idx=0 AND n.seed=202601
              AND n.http_status=200 AND o.http_status=200 AND n.status='success' AND o.status='success'
              AND n.provider_request_id=o.provider_request_id AND n.content=o.content""",
        (VERSION, V3),
    ):
        expected[tuple(row)[:4]] = tuple(row)
    if len(expected) != 2520 or len({k[0] for k in expected}) != 210:
        raise ValueError('Missing v3 receipt or historical score binding')
    return expected


def _paid_reuse(db):
    """Assign each HTTP 200 to its earliest source, including all five invalid r4 responses."""
    sources = {
        v: set()
        for v in (
            V4_R2,
            V4_R3,
            V4_R4,
        )
    }
    for row in db.execute(
        """
            SELECT o.experiment_version, n.request_hash, n.question_id, n.condition, n.view_name, n.retrieval_mode,
                   n.repeat_idx, n.seed
            FROM prediction_realtime_request o
            JOIN prediction_realtime_request n
              USING(question_id,condition,view_name,retrieval_mode,repeat_idx,seed)
            WHERE n.experiment_version=? AND o.experiment_version IN (?,?,?)
              AND o.request_hash<>? AND o.http_status=200 AND n.http_status=200
              AND (o.status='success' OR (o.experiment_version=? AND o.status='invalid'))
              AND n.status=o.status AND n.provider_request_id IS o.provider_request_id
            """,
        (
            VERSION,
            *sources,
            R2_REJECTED_HASH,
            V4_R4,
        ),
    ):
        if reuse_key(row):
            continue
        sources[row['experiment_version']].add(row['request_hash'])
    r2, r3, r4 = sources.values()
    return r2, r3 - r2, r4 - r3 - r2


def _requests(db, paid_reuse=None):
    """Stream in condition/variant/repeat order, preserving failures in every denominator."""
    r2_reuse, r3_reuse, r4_reuse = _paid_reuse(db) if paid_reuse is None else paid_reuse
    names = {key: v for v, key in DESIGN_VARIANTS.items()}
    for row in db.execute(
        """
            SELECT request_hash, question_id, condition, view_name, retrieval_mode, repeat_idx,
                   seed, status, http_status, finish_reason, parse_status, content,
                   prompt_tokens, completion_tokens, reasoning_tokens, cached_tokens, cost_cny
            FROM prediction_realtime_request WHERE experiment_version=?
            ORDER BY question_id,condition,view_name,retrieval_mode,repeat_idx""",
        (VERSION,),
    ):
        item = dict(row)
        item['reused_from_v4_r2'] = row['request_hash'] in r2_reuse
        item['reused_from_v4_r3'] = row['request_hash'] in r3_reuse
        item['reused_from_v4_r4'] = row['request_hash'] in r4_reuse
        item['variant'] = names[row['condition'], row['view_name'], row['retrieval_mode']]
        content = item.pop('content')
        if row['http_status'] != 200:
            content = None
        for mode in MODES:
            item[mode] = parse_predictions(content, mode)
        if (item['strict'] is not None) != (item['parse_status'] == 'strict'):
            raise ValueError('Response and strict parse status disagree')
        if row['status'] != 'success':
            item['strict'] = None
        yield item


def _persist_question(db, qid, run_id, records, old_scores):
    """Compare full rows including unsupported result JSON. Never update an old score."""
    if len(records) != 324 or len({r[:4] for r in records}) != len(records):
        raise ValueError('Each question needs 27 x 2 x 2 x 3 distinct scores')
    active = {
        r[0]
        for r in db.execute(
            """
        SELECT request_hash FROM prediction_realtime_request
        WHERE experiment_version=? AND question_id=? AND status NOT IN ('prepared','in_flight')
        """,
            (VERSION, qid),
        )
    }
    if len(active) != 27 or {r[0] for r in records} != active:
        raise ValueError(f'Score hashes must belong to this terminal {VERSION} question')
    fields = ','.join('s.' + f for f in SCORE_COLUMNS)
    existing = {
        tuple(r)[:4]: tuple(r)
        for r in db.execute(
            f"""
        SELECT {fields} FROM prediction_realtime_request n
        JOIN {TABLE} s ON s.request_hash=n.request_hash
        WHERE n.experiment_version=? AND n.question_id=?""",
            (VERSION, qid),
        )
    }
    insert = []
    for row in records:
        key = row[:4]
        if key in old_scores and old_scores.pop(key) != row:
            raise ValueError('Recomputed score differs from reused v3 score')
        current = existing.pop(key, None)
        if current is None:
            insert.append((*row, run_id))
        elif current != row:
            raise ValueError(f'Recomputed score differs from immutable {VERSION} score')
    if existing:
        raise ValueError('Unexpected prior question score')
    if insert:
        values = ','.join('?' for _ in insert[0])
        db.executemany(f'INSERT INTO {TABLE}({KEYS},run_id) VALUES ({values})', insert)


def _mean(values):
    values = list(values)
    return math.fsum(values) / len(values) if values else None


def _mean_score(scores):
    """Average the signed unknowns first. Averaging per-run radii is not equivalent."""
    averaged = _mean_for_pairing(scores)
    unknown = {sid: coef for sid, coef in averaged['unknown_coefficients'].items() if coef}
    radius = math.fsum(abs(coef) for coef in unknown.values())
    result = {
        f: averaged[f]
        for f in ('qid', 'window', 'k', 'clip', 'status', 'allow_abstain', 'label_fingerprint')
    }
    return dict(
        result,
        score=averaged['score'],
        lower=averaged['score'] - radius,
        upper=averaged['score'] + radius,
        unknown_coefficients=unknown,
        **{field: _mean(r[field] for r in scores) for field in METRICS[3:]},
    )


def _prefix(scores, k):
    """Use the first k positions unchanged. Missing coefficients have weight direction/k."""
    values, coefficients = [], Counter()
    for row in scores:
        slots = row['positions'][:k]
        if len(slots) != k:
            raise ValueError('Missing scored prefix')
        values.append(math.fsum(s['contribution'] for s in slots) / k)
        for slot in slots:
            if slot['status'] == 'future_label_missing':
                coefficients[slot['security_id']] += slot['direction']
    value = _mean(values)
    radius = math.fsum(abs(n) for n in coefficients.values()) / (len(scores) * k)
    return {'score': value, 'lower': value - radius, 'upper': value + radius}


def _stability(scores):
    """Compare directions on overlapping valid stock IDs, including future missingness."""
    if len(scores) != 3:
        raise ValueError('Seed stability requires all three runs')
    valid = [
        {
            p['security_id']: p['direction']
            for p in row['positions']
            if p['status'] in ('ok', 'future_label_missing')
        }
        for row in scores
    ]
    values = [r['score'] for r in scores]
    pairs = {}
    for i, j in combinations(range(3), 2):
        ids = valid[i].keys() & valid[j].keys()
        agree = sum(valid[i][sid] == valid[j][sid] for sid in ids)
        pairs[f'{SEEDS[i]}-{SEEDS[j]}'] = _rate(agree, len(ids))
    return {
        'seed_scores': values,
        'population_sd': pstdev(values),
        'sample_sd': stdev(values),
        'pairwise_direction_agreement': pairs,
    }


def _raw_counts(scores):
    totals = Counter()
    for r in scores:
        for field, item in r['raw_metrics'].items():
            totals[field] += item['known_sum_over_k']
            totals[field + '_known'] += item['n_known']
    return totals


def _score_question(qid, rows, inputs, intervals, cutoff_day, config, records):
    """Native windows persist in 019. Common-stock rescoring is a separate diagnostic."""
    common = inputs['A60'][1].keys() & inputs['A5d'][1].keys()
    if inputs['A60'][0] != inputs['A5d'][0]:
        raise ValueError('Reaction day changed across windows')
    result = {}
    for window, (day, eligible, labels) in inputs.items():
        shared = [dict(label, eligible=label['security_id'] in common) for label in labels]
        for k in KS:
            cell = result[window, k] = dict(
                day=day, n_eligible=len(eligible), common_eligible=len(common)
            )
            variants = defaultdict(list)
            for row in rows:
                name = row['variant']
                scores = {}
                for mode in MODES:
                    if mode != 'strict' and row[mode] == row['strict']:
                        score = scores['strict']
                    else:
                        score = score_selection(
                            row[mode], labels, qid=qid, window=window, k=k, clip=config['clip']
                        )
                    scores[mode] = score
                    records.append(
                        (
                            row['request_hash'],
                            window,
                            k,
                            mode,
                            *(score.get(key) for key in METRICS),
                            score['label_fingerprint'],
                            strict_json_dumps(score),
                        )
                    )
                if len(common) >= k:
                    if len(common) == len(eligible):
                        scores['common'] = scores['strict']
                    else:
                        scores['common'] = score_selection(
                            row['strict'], shared, qid=qid, window=window, k=k, clip=config['clip']
                        )
                variants[name].append(scores)
            if len(eligible) < k:
                continue
            cell['variants'] = {}
            for name, outcomes in variants.items():
                strict = [r['strict'] for r in outcomes]
                counts = Counter()
                for score in strict:
                    _count_positions(counts, score, eligible, intervals, cutoff_day)
                    counts.update(_quality_counts(score))
                entry = cell['variants'][name] = {
                    'means': {
                        mode: _mean_score([r[mode] for r in outcomes]) for mode in outcomes[0]
                    },
                    'positions': counts,
                    'raw': _raw_counts(strict),
                    'prefix': {
                        n: _prefix(strict, n) for n in PREFIXES if n <= k and (k == 10 or n > 10)
                    },
                }
                if name in MAIN:
                    entry['seed_202601'] = _mean_score(strict[:1])
                    entry['stability'] = _stability(strict)
    return result


def _charge(rows):
    costs = [Decimal(row['cost_cny']) for row in rows if row['cost_cny'] is not None]
    return {
        'requests': len(rows),
        'known_cost_cny': format(sum(costs, Decimal(0)), 'f'),
        'invalid_requests': sum(row['status'] == 'invalid' for row in rows),
        'unknown_cost_count': len(rows) - len(costs),
    }


def _billing(rows):
    groups = {
        'reused_from_v3': [],
        'reused_from_v4_r2': [],
        'reused_from_v4_r3': [],
        'reused_from_v4_r4': [],
        'incremental': [],
    }
    for row in rows:
        if reuse_key(row):
            groups['reused_from_v3'].append(row)
        elif row.get('reused_from_v4_r2'):
            groups['reused_from_v4_r2'].append(row)
        elif row.get('reused_from_v4_r3'):
            groups['reused_from_v4_r3'].append(row)
        elif row.get('reused_from_v4_r4'):
            groups['reused_from_v4_r4'].append(row)
        else:
            groups['incremental'].append(row)
    return {source: _charge(group) for source, group in groups.items()}


def _stability_summary(questions):
    pairs = {}
    for i, j in combinations(SEEDS, 2):
        code = f'{i}-{j}'
        values = [q['pairwise_direction_agreement'][code] for q in questions.values()]
        pairs[code] = _rate(sum(v['count'] for v in values), sum(v['denominator'] for v in values))
    return {
        'mean_population_sd': _mean(q['population_sd'] for q in questions.values()),
        'mean_sample_sd': _mean(q['sample_sd'] for q in questions.values()),
        'pairwise_direction_agreement': pairs,
        'overall_direction_agreement': _rate(
            sum(p['count'] for p in pairs.values()), sum(p['denominator'] for p in pairs.values())
        ),
        'questions': questions,
    }


def _diagnostics(rows, cells, ids):
    """Quality uses native-window support, whereas format and bills count every request."""
    conditions = {}
    totals = {k: Counter() for k in KS}
    for name in VARIANTS:
        group = [r for r in rows if r['variant'] == name]
        positions, windows = {}, {}
        for window in WINDOWS:
            windows[window] = {}
            for k in KS:
                selected = {
                    q: cells[q][window, k]['variants'][name]
                    for q in ids
                    if 'variants' in cells[q][window, k]
                }
                counts, raw = Counter(), Counter()
                for cell in selected.values():
                    counts.update(cell['positions'])
                    raw.update(cell['raw'])
                if window == 'A60':
                    positions[k] = counts
                    totals[k].update(counts)
                n = len(selected) * (3 if name in MAIN else 1)
                metrics = {}
                for field in ('Z', 'AR', 'MAR'):
                    known = raw[field + '_known']
                    metrics[field] = {
                        'n_known': known,
                        'mean_signed_known_sum_over_k': raw[field] / n if n else None,
                        'mean_signed_known_slot': raw[field] * k / known if known else None,
                    }
                item = windows[window][f'top{k}'] = {
                    **_position_summary(counts),
                    'n_supported': len(selected),
                    'n_total': len(ids),
                    'raw_metrics': metrics,
                }
                if name in MAIN:
                    item['stability'] = _stability_summary(
                        {q: v['stability'] for q, v in selected.items()}
                    )
        conditions[name] = {
            **_diagnose(group, positions),
            'windows': windows,
            'billing': _billing(group),
        }
    return {
        'conditions': conditions,
        'overall': {**_diagnose(rows, totals), 'billing': _billing(rows)},
    }


def _means(samples, *, fields=METRICS):
    return {
        name: {
            'n_questions': len(samples),
            'n_runs': 3 if name in MAIN else 1,
            **{key: _mean(sample[name][key] for sample in samples.values()) for key in fields},
        }
        for name in VARIANTS
    }


def _summarize_pairs(pair_rows, dates, config):
    output = {}
    for name, records in pair_rows.items():
        value = {f: _mean(row[f] for row in records) for f in ('value', 'lower', 'upper')}
        output[name] = {**value, 'n_questions': len(records), 'questions': records, 'bootstrap': {}}
    _bootstrap(output, dates, config)
    return output


def _paired_contrasts(samples, dates, config, reaction, keys=(*PAIRS, H2[2])):
    pairs = {name: [] for name in keys}
    for q, values in samples.items():
        contrast = _contrasts(values)
        for name in keys:
            pairs[name].append(dict(contrast[name], D=reaction[q]))
    return _summarize_pairs(pairs, dates, config)


def _ablations(group, dates, config, reaction, *, same_seed):
    """Use B as baseline for B channel cuts and C5 for the seven graph ablations."""
    comparisons = {}
    for name in ABLATIONS:
        baseline = 'B' if name.startswith('B_') else 'C'
        rows = []
        for q, cell in group.items():
            left = cell[baseline]['seed_202601'] if same_seed else cell[baseline]['means']['strict']
            pair = pair_selection_scores(left, cell[name]['means']['strict'])
            rows.append(dict(pair, D=reaction[q]))
        comparisons[('B' if baseline == 'B' else 'C5') + '-' + name] = rows
    return _summarize_pairs(comparisons, dates, config)


def _subset(samples, ids):
    return {q: samples[q] for q in ids if q in samples}


def _strata(samples, metadata, ids, dates, config, reaction):
    """Coverage bins are fixed in advance, including bins with no supported observations."""
    categories, coverage = {}, {}
    for category in CATEGORIES:
        selected = [q for q in ids if metadata[q]['category'] == category]
        subset = _subset(samples, selected)
        categories[category] = {
            'n_supported': len(subset),
            'n_total': len(selected),
            'strict_means': _means(subset),
            'strict_contrasts': _paired_contrasts(
                subset,
                dates,
                dict(config, block_lengths=[10]),
                reaction,
                keys=('C-B', 'C-F', 'F-B'),
            ),
        }
    coverage['packed_cards'] = {
        f'{lo}-{hi}': [q for q in ids if lo <= metadata[q]['c5_packed_cards'] <= hi]
        for lo, hi in CARD_BANDS
    }
    coverage['named_supply_chain_or_material'] = {
        'present' if present else 'absent': [
            q for q in ids if metadata[q]['c5_supply_chain'] == present
        ]
        for present in (True, False)
    }
    for bands in coverage.values():
        for label, selected in bands.items():
            subset = _subset(samples, selected)
            bands[label] = {
                'n_supported': len(subset),
                'n_total': len(selected),
                'question_ids': selected,
                'strict_means': _means(subset),
            }
    return categories, coverage


def _window_results(cells, ids, window, k, dates, config, metadata):
    group = {q: cells[q][window, k]['variants'] for q in ids if 'variants' in cells[q][window, k]}
    reaction = {q: cells[q][window, k]['day'] for q in group}

    def by_question(mode):
        return {
            q: {v: by_name[v]['means'][mode] for v in VARIANTS}
            for q, by_name in group.items()
            if mode in by_name['A']['means']
        }

    strict = by_question('strict')
    common = by_question('common')
    scores = {
        'supported_qids': list(group),
        'unsupported_qids': [q for q in ids if q not in group],
        'n_total': len(ids),
        'n_supported': len(group),
        'not_supported': len(ids) - len(group),
        'strict_means': _means(strict),
        'diagnostic_means': {m: _means(by_question(m)) for m in MODES[1:]},
        'strict_contrasts': _paired_contrasts(strict, dates, config, reaction),
    }
    shared = {
        'supported_qids': list(common),
        'n_supported': len(common),
        'n_total': len(ids),
        'strict_means': _means(common),
        'strict_contrasts': _paired_contrasts(common, dates, config, reaction),
        'native_pool_same_questions': _means(_subset(strict, common)),
    }
    categories, coverage = _strata(strict, metadata, ids, dates, config, reaction)
    ablations = {
        'n_supported': len(group),
        'n_total': len(ids),
        'same_seed_202601': _ablations(group, dates, config, reaction, same_seed=True),
        'three_seed_mean': _ablations(group, dates, config, reaction, same_seed=False),
        'categories': categories,
        'coverage': coverage,
    }
    return scores, shared, ablations


def _curves(cells, ids, window):
    output = {}
    for n in PREFIXES:
        k = 10 if n <= 10 else 30
        selected = {
            q: cells[q][window, k]['variants'] for q in ids if 'variants' in cells[q][window, k]
        }
        samples = {
            q: {name: data['prefix'][n] for name, data in by_name.items()}
            for q, by_name in selected.items()
        }
        output[str(n)] = {
            'n_supported': len(samples),
            'n_total': len(ids),
            'means': _means(samples, fields=('score', 'lower', 'upper')),
        }
    return output


def _reports(cells, requests, sets, dates, config, metadata, progress):
    details = {
        field: config[field]
        for field in (
            'version',
            'scope',
            'config_sha256',
            'answers_version',
            'model',
            'transport',
            'stream',
            'pricing_note',
            'input_cny_per_million',
            'output_cny_per_million',
            'viewed_date',
            'primary_evaluation_set',
            'evaluation_sets',
            'primary_c_view',
            'primary_window',
            'primary_k',
            'supplementary_k',
            'clip',
            'gamma',
            'repeat_seeds',
            'ablation_seed',
        )
    }
    details.update(
        request_count=len(requests),
        primary_mode='strict',
        diagnostic_only=list(MODES[1:]),
        scope_note='rest_689 为独立盲测集。all_719 含全部主选题，其中 dev_30 已用于开发校准。'
        'A5d 为复用 A60 预测的诊断窗口。C 表示纯事实图 C5。',
        variants=DESIGN_VARIANTS,
    )
    bootstrap = dict(
        first_trading_day=dates[0],
        last_trading_day=dates[-1],
        n_trading_days=len(dates),
        block_lengths=config['block_lengths'],
        primary_block_length=config['block_lengths'][0],
        n_bootstrap=config['n_bootstrap'],
        seed=config['bootstrap_seed'],
        holm_family=H2,
        interval_kind='percentile_unadjusted',
        method='非循环移动交易日块含无题日，按日期重数带入所有题，新闻等权。空抽样标为失败，'
        '不补抽。H2 三项在各集合、窗口、k、块长与统计量内分别作 Holm 校正。',
    )
    diagnostics = dict(
        details,
        sets={},
        position_basis='顶层 top10 与 top30 为 A60。按各窗事前支持集合计槽，无效与失败计入分母。'
        '方向正确指 d×Z>0，另报排除 Z=0 的比率。原始指标均乘预测方向，不截尾，'
        '分别按全 k 槽和已知槽计算。重复率按冻结评分的重复位置数计。',
        stability_note='逐题列出三次主分的总体和样本标准差。对种子两两间共同有效的股票按代码比较方向，'
        '包括未来缺失的合法股票。方向一致率按一致数除以可比较数，分母为零时为空。',
        cost_basis='按 predict_v3、predict_v4_r2、predict_v4_r3、predict_v4_r4 顺序归属首份 HTTP 200 回执，'
        '其余计入 predict_v4_r5 新增请求。按 r5 解码后的供应商用量逐条计费，含 r4 五条格式无效输出。'
        '历史 429 拒绝不复用，跨版本预留另见审计报告。',
    )
    scores = dict(
        details,
        sets={},
        bootstrap=bootstrap,
        scoring_note='严格主分与两种独立诊断均按固定重复先取均值，再按支持题等权。相同未知股票在题内共享，'
        '对每个股票先合并有符号的系数再计算绝对值之和。失败按缺位计 −1，不支持题留空。',
        common_pool_note='按每题 A60 与 A5d 事前合法证券标识交集重新评分，原始预测不补位。'
        '同时列出同一组题各自按原生合法池计算的均值，不按未来可算性筛选。',
    )
    ablations = dict(
        details,
        sets={},
        bootstrap=bootstrap,
        method='同种子比较和相对主条件三次重复均值比较均为主条件减消融。置乱同时制造错事实，仅为负对照。'
        '题类对照使用 10 日块。图谱覆盖按主 C5 实装卡数和具名供应链或原料传导边分组。'
        '排名曲线取严格评分前 k 槽，前十沿用主分支持集，超过十沿用补充支持集。',
    )
    for label, ids in sets.items():
        allowed = set(ids)
        subset = [row for row in requests if row['question_id'] in allowed]
        diagnostics['sets'][label] = _diagnostics(subset, cells, ids)
        analysis = scores['sets'][label] = {'question_ids': ids, 'windows': {}, 'common_pool': {}}
        sensitivity = ablations['sets'][label] = {'windows': {}, 'prefix_curves': {}}
        for window in WINDOWS:
            original = analysis['windows'][window] = {}
            paired = analysis['common_pool'][window] = {}
            extra = sensitivity['windows'][window] = {}
            for k in KS:
                key = str(k)
                original[key], paired[key], extra[key] = _window_results(
                    cells, ids, window, k, dates, config, metadata
                )
                if progress:
                    progress(f'{label} {window} k={k} reference bootstrap completed')
            sensitivity['prefix_curves'][window] = _curves(cells, ids, window)
    result = scores['sets']['rest_689']['windows']['A60']['10']['strict_contrasts']['C-B']
    scores['headline'] = {
        'evaluation_set': 'rest_689',
        'window': 'A60',
        'k': 10,
        'contrast': 'C-B',
        'n_questions': result['n_questions'],
        'bootstrap': result['bootstrap']['10'],
        **{key: result[key] for key in ('value', 'lower', 'upper')},
    }
    return diagnostics, scores, ablations


def _check_support(cells, sets):
    """The three frozen populations are determined without filtering future outcomes."""
    for label, ids in sets.items():
        for window, expected in zip(WINDOWS, SUPPORT[label], strict=True):
            for k in KS:
                n = sum(cells[q][window, k]['n_eligible'] >= k for q in ids)
                common = sum(cells[q][window, k]['common_eligible'] >= k for q in ids)
                if n != expected or common != SUPPORT[label][1]:
                    raise ValueError(
                        f'Unexpected {label} {window} k={k} support: native={n}, common={common}'
                    )


def full_statistics(db, run_id, config, metadata, progress):
    sets = _matrix(db, config, metadata)
    old_scores = _reuse_baseline(db)
    paid_reuse = _paid_reuse(db)
    if tuple(map(len, paid_reuse)) != (1721, 1347, 6861):
        raise ValueError('Unexpected number of disjoint r2, r3 or r4 receipts')
    intervals = {
        sid: (listing, delisting)
        for sid, listing, delisting in db.execute(
            "SELECT security_id,listing,delisting FROM security_market_map WHERE version='answers_v2'"
        )
    }
    dates = _calendar(config)
    cells, requests = {}, []
    n_records = 0
    with prediction_label_access(sets['all_719'], scope='main_719'):
        for qid, group in groupby(_requests(db, paid_reuse), key=lambda row: row['question_id']):
            rows = list(group)
            cutoff = benchmark_windows.local_time(metadata[qid]['text_cutoff'])
            inputs = {
                window: _inputs(db, qid, window, cutoff, scope='main_719') for window in WINDOWS
            }
            records = []
            cells[qid] = _score_question(
                qid, rows, inputs, intervals, int(cutoff.strftime('%Y%m%d')), config, records
            )
            _persist_question(db, qid, run_id, records, old_scores)
            n_records += len(records)
            for row in rows:
                for mode in MODES:
                    if row[mode] is not None:
                        row[mode] = range(len(row[mode]))
                requests.append(row)
            if progress and (len(cells) % 10 == 0 or len(cells) == 719):
                progress(f'{len(cells)}/719 main questions scored, {n_records} rows')
    total = db.execute(
        f"""SELECT COUNT(*) FROM {TABLE} s JOIN prediction_realtime_request r
                           ON s.request_hash=r.request_hash WHERE r.experiment_version=?""",
        (VERSION,),
    ).fetchone()[0]
    if old_scores or n_records != total or total != 232956 or len(requests) != 19413:
        raise ValueError('Incomplete S17 scores or unmatched S16 precedents')
    _check_support(cells, sets)
    diagnostics, scores, ablations = _reports(
        cells, requests, sets, dates, config, metadata, progress
    )
    scores.update(score_rows=total, score_differences=0, reused_score_rows=2520)
    return diagnostics, scores, ablations
