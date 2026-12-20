"""Validate archived single-turn responses against their original request and ledger."""

import hashlib
from collections import Counter
from decimal import Decimal

from pact.assets import _safe_path
from pact.experiments.design import SCOUT_ID, SHARDS, V4_R5
from pact.experiments.inputs import request_hash
from pact.experiments.provenance import (
    ABLATION,
    CACHE_PREFIX,
    FULL_HISTORY,
    PILOT,
    R2_COST,
    R2_REUSE_COUNTS,
    R3_NETWORK,
    R4_NETWORK,
    R4_OVERFLOW_HASH,
    REUSED_COST,
    SOURCE_FIELDS,
    V2_R2,
    V3,
    V4_R2,
    V4_R3,
    V4_R4,
    receipt_path,
    replay_settings,
    request_identity,
    reuse_key,
)
from pact.experiments.realtime import _decode, _envelope, _timing
from pact.experiments.responses import SCOUT, PredictionGateError, _cost, classify
from pact.providers.client import BASE_URL, _strict_json
from pact.serialization import canonical_json
from pact.storage import DEV_IDS, data_root, load_prediction_config


def _pilot_rows(db, config):
    """Check all V3 request identities before binding the V2_R2 receipts."""
    required = dict(
        transport='realtime_chat_completions',
        model='qwen-plus-2025-04-28',
        base_url=BASE_URL,
        endpoint='/chat/completions',
        stream=True,
        stream_options={'include_usage': True},
        enable_thinking=True,
        thinking_budget=2048,
        temperature=0.3,
        top_p=0.95,
        repeats=1,
        repeat_seeds=[202601],
        concurrency=2,
        min_request_interval_seconds=2.0,
        timeout_seconds=240,
        max_retries=0,
        cache_prefix=CACHE_PREFIX[V3],
        input_cny_per_million='0.8',
        output_cny_per_million='8.0',
        price_input_band_max_tokens=128000,
        max_completion_tokens=4096,
        scope='pilot_30',
        evaluation_set='dev_30',
        primary_c_view='C6',
        views=dict(A='none', B='B_core', C='C6', D='D', E='E', F='F'),
        ablation_views=[
            dict(
                name='C5',
                condition='C',
                view_name='C5',
                retrieval_mode='hybrid',
                shard=ABLATION,
            )
        ],
    )
    if (
        config["version"] != V3
        or canonical_json({k: config.get(k) for k in required}) != canonical_json(required)
        or not 0 < Decimal(config['budget_limit_cny_total']) <= 35
        or not 0 < Decimal(config['scout_extrapolated_limit_cny']) <= 15
        or not 0 < Decimal(config['budget_limit_cny_new']) <= 12
        or not 0 < Decimal(config['scout_extrapolated_new_limit_cny']) <= 6
    ):
        raise PredictionGateError('Unexpected archived pilot configuration')
    groups = {SCOUT: [], PILOT: [], ABLATION: []}
    upper = _cost(config['price_input_band_max_tokens'], config['max_completion_tokens'], config)
    for entry in db.execute(
        'SELECT * FROM prediction_realtime_request WHERE experiment_version=? '
        'ORDER BY question_id,condition',
        (config['version'],),
    ):
        row = dict(entry)
        if row['shard'] not in groups or Decimal(row['upper_cost_cny']) != upper:
            raise PredictionGateError('Invalid realtime shard or price reserve')
        view = 'C5' if row['shard'] == ABLATION else config['views'][row['condition']]
        if (
            row['view_name'] != view
            or row['repeat_idx'] != 0
            or row['seed'] != 202601
            or row['retrieval_mode'] != config['retrieval_modes'][row['condition']]
        ):
            raise PredictionGateError('Unexpected prediction view, mode or repeat')
        row['payload'] = _envelope(row, config)
        groups[row['shard']].append(row)
    pilot_ids = {r['question_id'] for r in groups[PILOT]}
    if (
        len(groups[SCOUT]) != 6
        or len(groups[PILOT]) != 174
        or len(pilot_ids) != 29
        or {r['question_id'] for r in groups[SCOUT]} != {SCOUT_ID}
        or {r['condition'] for r in groups[SCOUT]} != set('ABCDEF')
        or SCOUT_ID in pilot_ids
        or {(r['question_id'], r['condition']) for r in groups[PILOT]}
        != {(qid, c) for qid in pilot_ids for c in 'ABCDEF'}
    ):
        raise PredictionGateError('Unexpected pilot split')
    if (
        pilot_ids | {SCOUT_ID} != DEV_IDS
        or len(groups[ABLATION]) != 30
        or {(r['question_id'], r['condition']) for r in groups[ABLATION]}
        != {(q, 'C') for q in DEV_IDS}
    ):
        raise PredictionGateError(
            'Only the frozen 30 dev questions and their C5 ablations may be sent'
        )
    _bind_v2_r2(db, groups, config)
    return groups


def _frozen_receipt(old, config):
    """Hash before parsing. The complete original response must reproduce its ledger."""
    relative = receipt_path(old)
    path = _safe_path(data_root(), relative)
    version = old['experiment_version']
    if version == V4_R4 and (
        config['version'] != version or 'usage_max_completion_tokens' in config
    ):
        raise PredictionGateError('R4 historical verification requires its original usage ceiling')
    if old['raw_cache_relpath'] != relative or not path.is_file():
        raise PredictionGateError(f'Missing frozen {version} receipt')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != old['raw_cache_sha256']:
        raise PredictionGateError(f'Frozen {version} receipt SHA256 mismatch')
    outcome = _decode(config, old, raw)
    if any(old[k] != v for k, v in outcome.items()):
        raise PredictionGateError(f'Frozen {version} ledger differs from raw receipt')
    line, _, body = raw.partition(b'\n')
    meta = _strict_json(line)
    if version in FULL_HISTORY:
        _timing(meta, outcome, version)
    provenance = {
        k: old[k]
        for k in (
            'experiment_version',
            'request_hash',
            'run_id',
            'started_at',
            'finished_at',
            'raw_cache_relpath',
            'raw_cache_sha256',
            'provider_request_id',
            'cost_cny',
        )
    }
    return dict(meta=meta, body=body, provenance=provenance)


def _bind_v2_r2(db, groups, config):
    """Require exactly the 150 successful non-graph sources. Never fall back to POST."""
    expected = {
        (r['question_id'], r['condition']): r
        for rows in groups.values()
        for r in rows
        if r['condition'] in 'ABDEF'
    }
    if len(expected) != 150:
        raise PredictionGateError('Unexpected v3 reuse denominator')
    fields = (*SOURCE_FIELDS, 'shard')
    for entry in db.execute(
        "SELECT * FROM prediction_realtime_request WHERE experiment_version=? AND condition<>'C'",
        (V2_R2,),
    ):
        old = dict(entry)
        row = expected.pop((old['question_id'], old['condition']), None)
        if (
            not row
            or any(old[k] != row[k] for k in fields)
            or old['custom_id'] != old['request_hash']
            or request_hash(old) != old['request_hash']
            or old['status'] != 'success'
            or old['http_status'] != 200
            or old['parse_status'] != 'strict'
            or old['finish_reason'] != 'stop'
            or not old['provider_request_id']
        ):
            raise PredictionGateError('Missing exact successful v2_r2 request or payload mismatch')
        row['source'] = _frozen_receipt(old, config)
    if expected:
        raise PredictionGateError('Incomplete v2_r2 source inventory')


def load_sources(db):
    """Replay both links for a v3 receipt that itself originated in v2_r2."""
    previous = replay_settings(V3)
    groups = _pilot_rows(db, previous)
    sources = {}
    for rows in groups.values():
        for row in rows:
            if (
                row['status'] != 'success'
                or row['http_status'] != 200
                or not row['provider_request_id']
                or row['finish_reason'] != 'stop'
                or row['parse_status'] != 'strict'
                or row['prompt_tokens'] > 20000
            ):
                raise PredictionGateError('Expected a complete successful v3 source')
            sources[request_identity(row)] = row, _frozen_receipt(row, previous)
    if (
        len(sources) != 210
        or sum(Decimal(r['cost_cny']) for r, _ in sources.values()) != REUSED_COST
    ):
        raise PredictionGateError('Unexpected v3 source count or price')
    previous = replay_settings(V4_R2)
    added = Counter()
    total = Decimal(0)
    for item in db.execute(
        "SELECT * FROM prediction_realtime_request WHERE experiment_version=? AND status='success'",
        (V4_R2,),
    ):
        row = dict(item)
        key = request_identity(row)
        if reuse_key(row):
            if key not in sources:
                raise PredictionGateError('Unexpected V3 source in R2 history')
            continue
        if (
            key in sources
            or row['http_status'] != 200
            or row['parse_status'] != 'strict'
            or row['finish_reason'] != 'stop'
            or not row['provider_request_id']
            or classify(row) != 'success'
        ):
            raise PredictionGateError('Invalid R2 source')
        sources[key] = row, _frozen_receipt(row, previous)
        added[row['shard']] += 1
        total += Decimal(row['cost_cny'])
    if total != R2_COST or added != Counter(dict(zip(SHARDS, R2_REUSE_COUNTS))):
        raise PredictionGateError('Unexpected R2 source count, shard or cost')
    previous = replay_settings(V4_R3)
    for item in db.execute(
        "SELECT * FROM prediction_realtime_request WHERE experiment_version=? AND status='success'",
        (V4_R3,),
    ):
        row = dict(item)
        key = request_identity(row)
        if key in sources:
            prior = sources[key][0]
            if any(prior[k] != row[k] for k in (*SOURCE_FIELDS, 'cost_cny', 'provider_request_id')):
                raise PredictionGateError('R3 copy does not match its original source')
            continue
        if (
            classify(row) != 'success'
            or not row['provider_request_id']
            or row['http_status'] != 200
            or row['parse_status'] != 'strict'
        ):
            raise PredictionGateError('Invalid R3 source')
        sources[key] = row, _frozen_receipt(row, previous)
    previous, active = replay_settings(V4_R4), load_prediction_config(V4_R5)
    for item in db.execute(
        "SELECT * FROM prediction_realtime_request WHERE experiment_version=? "
        "AND status<>'prepared'",
        (V4_R4,),
    ):
        row = dict(item)
        key = request_identity(row)
        if key in sources:
            prior = sources[key][0]
            if any(
                prior[k] != row[k]
                for k in (*SOURCE_FIELDS, 'cost_cny', 'provider_request_id', 'status')
            ):
                raise PredictionGateError('R4 copy does not match its original source')
            continue
        if (
            row['status'] not in ('success', 'invalid')
            or row['http_status'] != 200
            or not row['provider_request_id']
        ):
            raise PredictionGateError('Unexpected R4 attempt')
        source = _frozen_receipt(row, previous)
        if row['request_hash'] == R4_OVERFLOW_HASH:
            raw = canonical_json(source['meta']).encode('utf8') + b'\n' + source['body']
            result = _decode(active, row, raw)
            if (
                row['cost_cny'] is not None
                or row['error'] != 'Invalid or incomplete token usage'
                or result['cost_cny'] != '0.0411928'
                or result['parse_status'] != 'failed'
                or result['error'] != 'Strict JSON parse failed'
                or result['status'] != 'invalid'
                or (
                    result['prompt_tokens'],
                    result['completion_tokens'],
                    result['reasoning_tokens'],
                )
                != (8791, 4270, 3584)
            ):
                raise PredictionGateError('Q0783/B usage or strict classification mismatch')
        else:
            result = row
        if classify(result) not in ('success', 'invalid'):
            raise PredictionGateError('Invalid R4 source usage')
        source.update(replay_cost_cny=result['cost_cny'], replay_status=result['status'])
        sources[key] = row, source
    return sources


def group_sources(index, expected):
    """R2 tickets come first, followed by R3, R4 and finally the R5 requests."""
    groups = {shard: [] for shard in SHARDS}
    remaining = Counter(dict(zip(SHARDS, R2_REUSE_COUNTS)))
    for key, (shard, name) in expected.items():
        digest, source = index[key]
        origin = source['provenance']['experiment_version'] if source else None
        if origin != V3:
            if (origin == V4_R2) != (remaining[shard] > 0):
                raise PredictionGateError('R2 reuse must be an exact prefix of each original shard')
            remaining[shard] -= int(origin == V4_R2)
        groups[shard].append((digest, source, name))
    if any(remaining.values()):
        raise PredictionGateError('R2 reuse prefix incomplete')
    for shard, entries in groups.items():
        expected = []
        for version, sizes in ((V4_R3, R3_NETWORK), (V4_R4, R4_NETWORK)):
            expected.extend([version] * dict(zip(SHARDS, sizes)).get(shard, 0))
        origins = [
            src['provenance']['experiment_version'] if src else None for _, src, _ in entries
        ]
        actual = [v for v in origins if v not in (V3, V4_R2)]
        if actual != expected + [None] * (len(actual) - len(expected)):
            raise PredictionGateError('R3/R4 reuse is not the frozen dispatch prefix')
    return groups
