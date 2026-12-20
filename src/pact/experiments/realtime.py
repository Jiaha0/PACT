"""Bind, decode and verify single-turn model requests and cached responses."""

from __future__ import annotations

import hashlib
from collections import Counter
from datetime import datetime, timedelta

from pact.assets import _safe_path
from pact.experiments.design import SHARDS, V4_R5
from pact.experiments.inputs import PARAMETERS, request_hash
from pact.experiments.provenance import (
    FULL_VERSIONS,
    V3,
    V4_R3,
    V4_R4,
    binding,
    rebound,
    receipt_path,
)
from pact.experiments.responses import (
    SCOUT,
    PredictionGateError,
    _check,
    _outcome,
    classify,
)
from pact.graph.audit import load_eligible_pool
from pact.providers.batch import immutable_write
from pact.providers.client import (
    COMPLETED_HEADER,
    DUAL_KEY_ENV_VARS,
    SAFE_HEADERS,
    CredentialExposureError,
    DashScopeTransportError,
    _request_body,
    _sse_data,
    _strict_json,
    make_dual_transport,
    parse_provider_response,
    usage_details,
)
from pact.serialization import canonical_json
from pact.storage import data_root, now

ALLOWED_HEADERS = SAFE_HEADERS | {
    COMPLETED_HEADER,
    'x-pitkg-response-read-error',
    'x-pitkg-response-read-error-at',
}


def _client(config):
    if config['version'] != V4_R5:
        raise PredictionGateError('Historical prediction versions are read-only')
    if (
        config.get('key_slot_count') != 2
        or config.get('max_retries') != 0
        or config.get('endpoint') != '/chat/completions'
        or config.get('api_key_env_vars') != list(DUAL_KEY_ENV_VARS)
    ):
        raise PredictionGateError('Unexpected S17 credentials, endpoint or retry policy')
    return make_dual_transport(
        config['base_url'], config['timeout_seconds'], config['api_key_env_vars']
    )


def _envelope(row, config):
    body = _strict_json(row['body_json'])
    if (
        row['experiment_version'] != config['version']
        or config['version'] not in (V3, *FULL_VERSIONS)
        or request_hash(row) != row['request_hash']
        or row['custom_id'] != row['request_hash']
        or set(body) != {*PARAMETERS, 'messages', 'stream', 'stream_options', 'seed'}
        or body['stream'] is not True
        or canonical_json(body['stream_options']) != '{"include_usage":true}'
        or body['seed'] != row['seed']
        or any(body[k] != config[k] for k in PARAMETERS)
    ):
        raise PredictionGateError('Realtime payload differs from frozen plan')
    if (
        body['messages'][0] != {'role': 'system', 'content': config['system_prompt']}
        or hashlib.sha256(canonical_json(body['messages']).encode('utf8')).hexdigest()
        != row['prompt_sha256']
    ):
        raise PredictionGateError('Realtime system prompt or message binding changed')
    payload = canonical_json(
        {
            'model': body.pop('model'),
            'request': {'messages': body.pop('messages')},
            'parameters': body,
            'prompt_version': config['version'],
        }
    ).encode('utf8')
    if canonical_json(_request_body(payload)) != row['body_json']:
        raise PredictionGateError('Realtime transport would alter the precommitted payload')
    return payload


def _transition(db, row, expected, **fields):
    """Allow only the frozen R5 shards to advance, never the source receipts."""
    version = row['experiment_version']
    if version != V4_R5 or row['shard'] not in SHARDS:
        raise PredictionGateError('Historical prediction versions are read-only')
    with db:
        changed = db.execute(
            'UPDATE prediction_realtime_request SET '
            + ','.join(k + '=?' for k in fields)
            + ' WHERE experiment_version=? AND shard=? AND request_hash=? AND status=?',
            (*fields.values(), version, row['shard'], row['request_hash'], expected),
        )
        if changed.rowcount != 1:
            raise PredictionGateError('Realtime intent or terminal state already committed')
    row.update(fields)


def _parse_stream(response):
    """Require SSE even though the shared parser also supports non-streaming JSON."""
    body = parse_provider_response(response)
    text = response.decode('utf-8-sig')
    if text.lstrip().startswith(('{', '[')):
        raise ValueError('Expected an SSE response')
    previous = {}
    for event in _sse_data(text):
        if 'usage' not in event:
            continue
        usage = _strict_json(event).get('usage')
        if usage is None:
            continue
        counters = usage_details({'usage': usage})
        details = usage.get('prompt_tokens_details')
        details = details if isinstance(details, dict) else {}
        counters.update(
            total_tokens=usage.get('total_tokens'),
            cached_tokens=details.get('cached_tokens', usage.get('cached_tokens')),
        )
        for key, count in counters.items():
            if count is not None:
                if type(count) is not int or count < previous.get(key, 0):
                    raise ValueError('Invalid cumulative stream usage')
                previous[key] = count
    return body


def _decode(config, row, raw, secret=None):
    """Receipt = canonical metadata incl. the exact request body + LF + unmodified response."""
    _check(raw, secret)
    line, sep, response = raw.partition(b'\n')
    meta = _strict_json(line)
    expected = binding(row)
    if (
        not sep
        or any(meta.get(k) != v for k, v in expected.items())
        or set(meta['headers']) - ALLOWED_HEADERS
        or type(meta['elapsed_ms']) is not int
        or meta['elapsed_ms'] < 0
        or canonical_json(meta).encode('utf8') != line
    ):
        raise PredictionGateError('Unbound realtime receipt')
    if {k for k in meta if k.startswith('reused_from_')} != {
        k for k in expected if k.startswith('reused_from_')
    } or ('source' in row and raw != rebound(row, meta['finished_at'])):
        raise PredictionGateError(
            'Realtime receipt differs from original provenance, headers or SSE bytes'
        )
    _check(response, secret)
    status, headers = meta['http_status'], meta['headers']
    invalid_stream = False
    try:
        value = _parse_stream(response) if status == 200 else _strict_json(response)
        body = value if isinstance(value, dict) else {}
        canonical_json(body).encode('utf8')
    except (ValueError, UnicodeError, RecursionError):
        invalid_stream = status == 200
        body = {}
    item = {'response': {'body': body, 'status_code': status}}
    digest = hashlib.sha256(raw).hexdigest()
    result = _outcome(config, item, receipt_path(row), digest)
    choices = body.get('choices')
    choice = (
        choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    )
    message = choice.get('message')
    reasoning = message.get('reasoning_content') if isinstance(message, dict) else None
    request_id = (
        headers.get('x-request-id')
        or headers.get('x-dashscope-request-id')
        or headers.get('request-id')
        or body.get('request_id')
        or body.get('id')
    )
    usage = body.get('usage')
    usage = usage if isinstance(usage, dict) else {}
    details = usage.get('prompt_tokens_details')
    details = details if isinstance(details, dict) else {}
    cached = details.get('cached_tokens', usage.get('cached_tokens'))
    if status is None:
        result.update(status='missing', error=meta['transport_error'])
    elif invalid_stream:
        result.update(status='invalid', error='Invalid or incomplete realtime SSE stream')
    elif result['status'] == 'http_error':
        result['error'] = f'Realtime HTTP {status} or provider error'
    elif 'x-pitkg-response-read-error' in headers:
        result.update(status='invalid', error='Incomplete realtime response')
    elif body.get('model', config['model']) != config['model']:
        result.update(status='invalid', error='Provider returned another model')
    elif result['finish_reason'] in ('content_filter', 'refusal', 'error'):
        result.update(status='invalid', error='Provider refused the completion')
    if cached is not None and (
        type(cached) is not int or not 0 <= cached <= (result['prompt_tokens'] or 0)
    ):
        cached = None
        if result['http_status'] == 200:
            result.update(status='invalid', error='Invalid cached token usage')
    if row['experiment_version'] in FULL_VERSIONS:
        if status is not None and 500 <= status < 600:
            result.update(cost_cny=None)
        elif status == 200 and body.get('model') is not None and body['model'] != config['model']:
            result.update(status='invalid', error='Provider returned another model')
        elif status == 200 and 'x-pitkg-response-read-error' in headers:
            result.update(
                status='missing',
                cost_cny=None,
                error='Realtime transport read failure; charge unknown',
                parse_status='no_content',
                content=None,
                parsed_json=None,
            )
        elif status == 200 and (result['prompt_tokens'] or 0) > config['reserve_input_tokens']:
            result.update(status='invalid', error='Realtime prompt exceeds reserved tokens')
    result.update(
        cached_tokens=cached,
        elapsed_ms=meta['elapsed_ms'],
        finished_at=meta['finished_at'],
        reasoning_content=reasoning if isinstance(reasoning, str) else None,
        provider_request_id=request_id if isinstance(request_id, str) else None,
    )
    _check(canonical_json(result).encode('utf8'), secret)
    return result


def _post(config, row, transport, secret, clock, started, halt, key_slot=None):
    started_at = now()
    start = clock()
    status, headers, body, error = None, {}, b'', None
    if halt.is_set():
        started.put(None)
        return dict(
            status='missing',
            parse_status='no_content',
            finished_at=now(),
            error='Halted before POST; never transmitted',
        )
    if (
        config.get('version') != V4_R5
        or row.get('experiment_version') != V4_R5
        or type(key_slot) is not int
        or key_slot not in (0, 1)
        or not isinstance(secret, tuple)
        or len(secret) != 2
        or not all(secret)
        or secret[0] == secret[1]
    ):
        halt.set()
        started.put(None)
        raise PredictionGateError('Invalid S17 dispatch version, slot or redaction set')
    wire = None

    def sent():
        nonlocal wire
        if wire is not None:
            raise PredictionGateError('Duplicate S17 wire acknowledgement')
        wire = clock()
        started.put(wire)

    try:
        try:
            _check(row['payload'], secret)
            response = transport(row['payload'], key_slot, sent, halt)
            if response is None and wire is None and halt.is_set():
                started.put(None)
                wire = False
                return dict(
                    status='missing',
                    parse_status='no_content',
                    finished_at=now(),
                    error='Halted before POST; never transmitted',
                )
            if wire is None:
                raise PredictionGateError('Missing S17 wire acknowledgement')
        finally:
            if wire is None:
                halt.set()
                sent()
        if response.status_code != 200 and (
            row['shard'] == SCOUT or not 500 <= response.status_code < 600
        ):
            halt.set()
        _check(response.body, secret)
        _check(canonical_json(response.headers).encode('utf8'), secret)
        status, body = response.status_code, response.body
        headers = {
            k.lower(): v for k, v in response.headers.items() if k.lower() in ALLOWED_HEADERS
        }
    except CredentialExposureError:
        halt.set()
        error = 'Credential-bearing response withheld'
    except TimeoutError:
        error = 'Realtime timeout; charge unknown'
    except (DashScopeTransportError, OSError):
        error = 'Realtime transport failure; charge unknown'
    except Exception:
        error = 'Unexpected local dispatch failure'
        halt.set()
    if error and row['shard'] == SCOUT:
        halt.set()
    finish = clock()
    meta = dict(
        **binding(row),
        finished_at=now(),
        elapsed_ms=max(0, round(1000 * (finish - start))),
        post_started_at=started_at,
        post_started_ns=round(start * 1e9),
        post_finished_ns=round(finish * 1e9),
        headers=headers,
        http_status=status,
        transport_error=error,
    )
    meta.update(post_wire_sent_ns=round(wire * 1e9), key_slot=key_slot)
    raw = canonical_json(meta).encode('utf8') + b'\n' + body
    try:
        outcome = _decode(config, row, raw, secret)
    except CredentialExposureError:
        halt.set()
        meta.update(
            http_status=None, headers={}, transport_error='Credential-bearing response withheld'
        )
        raw = canonical_json(meta).encode('utf8') + b'\n'
        outcome = _decode(config, row, raw, secret)
    kind = classify(outcome)
    if kind == 'fatal' or (kind == 'transport' and row['shard'] == SCOUT):
        halt.set()
    immutable_write(_safe_path(data_root(), receipt_path(row)), raw, secret=secret)
    return outcome


def _timing(meta, outcome, version):
    start, end = meta.get('post_started_ns'), meta.get('post_finished_ns')
    try:
        stamp = datetime.fromisoformat(meta.get('post_started_at'))
    except (TypeError, ValueError):
        raise PredictionGateError('Invalid realtime UTC timestamp') from None
    if (
        type(start) is not int
        or type(end) is not int
        or not 0 <= start <= end
        or abs((end - start) / 1e6 - outcome['elapsed_ms']) > 0.501
        or stamp.utcoffset() != timedelta(0)
    ):
        raise PredictionGateError('Invalid realtime timing metadata')
    if version in (V4_R3, V4_R4, V4_R5):
        wire, slot = meta.get('post_wire_sent_ns'), meta.get('key_slot')
        if (
            type(wire) is not int
            or not start <= wire <= end
            or type(slot) is not int
            or slot not in (0, 1)
        ):
            raise PredictionGateError('Invalid S17 wire time or account slot')
        return start, end, stamp, wire, slot
    if 'post_wire_sent_ns' in meta or 'key_slot' in meta:
        raise PredictionGateError('Unexpected wire metadata in historical receipt')
    return start, end, stamp


def _inspect(db, rows, config, *, recover, secret=None):
    """Verify terminal rows and reconcile only in_flight rows with existing receipts."""
    directory = _safe_path(data_root(), config['cache_prefix'] + '/' + rows[0]['shard'])
    files = {}
    for row in rows:
        relative = receipt_path(row)
        path = _safe_path(data_root(), relative)
        if row['status'] in ('prepared', 'in_flight') and not path.exists():
            if recover:
                continue
            raise PredictionGateError('Unresolved realtime requests preclude scoring')
        if row['status'] == 'prepared' or not path.is_file():
            raise PredictionGateError('Unexpected or missing realtime receipt')
        raw = path.read_bytes()
        outcome = _decode(config, row, raw, secret)
        if 'source' not in row:
            meta = _strict_json(raw.partition(b'\n')[0])
            row['timing'] = _timing(meta, outcome, config['version'])
        if row['status'] == 'in_flight' and recover:
            _transition(db, row, 'in_flight', **outcome)
        if any(row[key] != v for key, v in outcome.items()):
            raise PredictionGateError('Realtime ledger differs from receipt replay')
        files[relative] = dict(size_bytes=len(raw), sha256=outcome['raw_cache_sha256'])
    if directory.exists() and {p.name for p in directory.iterdir()} != {
        k.split('/')[-1] for k in files
    }:
        raise PredictionGateError('Unexpected realtime cache files')
    return files


def _scout_pool(db):
    """Allow exactly the frozen ex-ante A60 pool. Never open outcome artifacts."""
    relative = 'derived/answers/answers_v2/eligible_pools/main/A60/Q0151.parquet'
    rows = db.execute("""SELECT question_set,pool_relpath,pool_sha256,n_eligible
                        FROM answer_question_manifest WHERE build_key='S06_answers_v2'
                        AND question_id='Q0151' AND window_code='A60'""").fetchall()
    if len(rows) != 1 or tuple(rows[0])[:2] != ('main', relative):
        raise PredictionGateError('Scout requires the exact Q0151 A60 main pool')
    _safe_path(data_root(), relative)
    pool = load_eligible_pool(db, 'Q0151', root=data_root())
    if (
        pool['status'] != 'available'
        or pool['pool_relpath'] != relative
        or pool['pool_sha256'] != rows[0][2]
        or len(pool['records']) != rows[0][3]
        or len(pool['records']) < 30
    ):
        raise PredictionGateError('Scout pool inventory is inconsistent')
    return frozenset(item['security_id'] for item in pool['records']), pool['pool_sha256']


def _summary(rows):
    done = [r for r in rows if r['status'] not in ('prepared', 'in_flight')]
    return dict(
        requests=len(rows),
        terminal=len(done),
        in_flight=sum(r['status'] == 'in_flight' for r in rows),
        prepared=sum(r['status'] == 'prepared' for r in rows),
        http_status_counts=dict(Counter(str(r['http_status']) for r in done)),
        finish_reason_counts=dict(Counter(str(r['finish_reason']) for r in done)),
        parse_status_counts=dict(Counter(r['parse_status'] for r in done)),
        token_totals={
            key: sum(r[key] or 0 for r in done)
            for key in ('prompt_tokens', 'completion_tokens', 'reasoning_tokens', 'cached_tokens')
        },
        cached_tokens_reported=sum(r['cached_tokens'] is not None for r in done),
        reasoning_content_retained=sum(r['reasoning_content'] is not None for r in done),
    )


def _reuse_sources(db, run_id, config, rows, counts, *, secret=None):
    """Bind sources locally after the intent commits, including interrupted copies.

    _inspect already reconciled any durable receipt. Only a local rebind can
    recover an intent without bytes. A graph intent must never be transmitted twice.
    """
    copied = counts['new_reused_receipts'] = 0
    for row in rows:
        if 'source' not in row or row['status'] not in ('prepared', 'in_flight'):
            continue
        if row['status'] == 'prepared':
            _transition(db, row, 'prepared', status='in_flight', run_id=run_id, started_at=now())
        raw = rebound(row, now())
        outcome = _decode(config, row, raw, secret)
        origin = row['source']['provenance']
        if config['version'] == V4_R5 and origin['experiment_version'] == V4_R4:
            if (
                classify(outcome) not in ('success', 'invalid')
                or outcome['provider_request_id'] != origin['provider_request_id']
                or (origin['cost_cny'] is not None and outcome['cost_cny'] != origin['cost_cny'])
            ):
                raise PredictionGateError('Invalid R4 receipt or inconsistent R5 usage price')
        elif outcome['status'] != 'success':
            raise PredictionGateError('Offline source reuse did not reproduce success')
        immutable_write(_safe_path(data_root(), receipt_path(row)), raw, secret=secret)
        _transition(db, row, 'in_flight', **outcome)
        copied += 1
        counts['new_reused_receipts'] = copied
