"""Submit, track and reconcile extraction batches against the request ledger."""

from __future__ import annotations

import base64
import hashlib
import time
from decimal import Decimal
from pathlib import Path

from pact.extraction.costs import request_sha256
from pact.extraction.planning import context_for_unit, dev_reuse_calls
from pact.extraction.responses import validate_candidates, validate_response
from pact.providers.batch import (
    BatchClient,
    BatchProtocolError,
    BatchResponse,
    BatchTransportError,
    immutable_write,
    remote_id,
    scan_bytes,
)
from pact.providers.client import _strict_json, parse_provider_response, usage_details
from pact.providers.ledger import _response_from_json
from pact.serialization import strict_json_dumps
from pact.storage import data_root, now

TERMINAL = frozenset(('completed', 'failed', 'expired', 'cancelled'))


ACTIVE = frozenset(('validating', 'in_progress', 'finalizing', 'cancelling'))


class BatchGateError(RuntimeError):
    """No new remote work may be scheduled after this failure."""


def _path(relative):
    root = data_root().resolve()
    result = (root / relative).resolve()
    if not result.is_relative_to(root) or result == root or '.env' in result.parts:
        raise BatchProtocolError('Batch cache path escapes the data root')
    return result


def _asset(job, name):
    return str(Path(job['input_cache_path']).parent / name).replace('\\', '/')


def _job(db, identity):
    value = db.execute('SELECT * FROM llm_batch_job WHERE batch_job_id=?', (identity,)).fetchone()
    if value is None:
        raise BatchProtocolError('Unknown prepared Batch shard')
    return dict(value)


def _update_job(db, identity, **values):
    db.execute(
        'UPDATE llm_batch_job SET '
        + ','.join(key + '=?' for key in values)
        + ' WHERE batch_job_id=?',
        (*values.values(), identity),
    )
    db.commit()


def _http_ok(response, operation):
    if response.status != 200:
        detail = response.body.decode('utf8', errors='replace')
        raise BatchGateError(f'{operation} HTTP {response.status}: {detail}')
    return response.json()


def _save_response(job, filename, response, client):
    relative = _asset(job, filename)
    scan_bytes(response.body, client.secret)
    payload = response.body
    if filename in ('upload_response.json', 'batch_create_response.json'):
        payload = (
            strict_json_dumps(
                {
                    'http_status': response.status,
                    'body_base64': base64.b64encode(response.body).decode('ascii'),
                    'body_sha256': hashlib.sha256(response.body).hexdigest(),
                    'body_byte_count': len(response.body),
                }
            )
            + '\n'
        ).encode('utf8')
    digest, size = immutable_write(_path(relative), payload, secret=client.secret)
    return relative, digest, size


def read_receipt(path):
    value = _strict_json(path.read_bytes())
    payload = base64.b64decode(value['body_base64'], validate=True)
    if (
        hashlib.sha256(payload).hexdigest() != value['body_sha256']
        or len(payload) != value['body_byte_count']
    ):
        raise BatchProtocolError('Batch HTTP receipt body hash/length differs')
    return BatchResponse(value['http_status'], payload, {})


def verify_input(job):
    path = _path(job['input_cache_path'])
    payload = path.read_bytes()
    if (
        len(payload) != job['input_byte_count']
        or hashlib.sha256(payload).hexdigest() != job['input_sha256']
    ):
        raise BatchProtocolError('Prepared Batch input changed')
    return payload


def register_pending(db, job, run_id, config):
    """Fsync/verify the entire immutable input before committing pending calls."""
    path = _path(job['input_cache_path'])
    payload = verify_input(job)
    with path.open('r+b') as handle:
        import os

        os.fsync(handle.fileno())
    started = now()
    for item in db.execute(
        'SELECT * FROM llm_batch_item WHERE batch_job_id=? ORDER BY input_line_no',
        (job['batch_job_id'],),
    ).fetchall():
        chunk = payload[
            item['input_byte_offset'] : item['input_byte_offset'] + item['input_byte_length']
        ]
        value = _strict_json(chunk)
        body = value.get('body', {})
        messages = body.get('messages', [])
        normalized = {entry['role']: entry['content'] for entry in messages}
        if (
            hashlib.sha256(chunk).hexdigest() != item['request_sha256']
            or value['custom_id'] != item['custom_id']
            or value['body'].get('enable_thinking') is not False
            or 'extra_body' in body
            or body.get('model') != config['model']
            or any(body.get(key) != expected for key, expected in config['parameters'].items())
            or value.get('method') != 'POST'
            or value.get('url') != '/v1/chat/completions'
            or set(normalized) != {'system', 'user'}
            or len(messages) != 2
            or request_sha256(normalized) != item['request_key']
        ):
            raise BatchProtocolError('Batch item differs from its frozen request')
        prior = db.execute(
            'SELECT * FROM llm_call WHERE request_sha256=?', (item['request_sha256'],)
        ).fetchone()
        if prior is None:
            values = {
                'request_sha256': item['request_sha256'],
                'task_id': 'S10',
                'run_id': run_id,
                'stage': 'full',
                'model': job['model'],
                'parameters_json': job['parameters_json'],
                'prompt_version': job['prompt_version'],
                'pricing_json': job['pricing_json'],
                'price_version': config['pricing']['price_version'],
                'status': 'pending',
                'request_cache_path': job['input_cache_path'],
                'request_byte_count': len(chunk),
                'outcome_cache_path': _asset(job, 'outcomes.jsonl'),
                'started_at': started,
            }
            cursor = db.execute(
                'INSERT INTO llm_call('
                + ','.join(values)
                + ') VALUES('
                + ','.join('?' for _ in values)
                + ')',
                tuple(values.values()),
            )
            call_id = cursor.lastrowid
        else:
            call_id = prior['call_id']
            if (
                prior['task_id'] != 'S10'
                or prior['request_cache_path'] != job['input_cache_path']
                or prior['request_byte_count'] != len(chunk)
            ):
                raise BatchProtocolError('Prepared request collides with another call')
        if item['llm_call_id'] not in (None, call_id):
            raise BatchProtocolError('Batch item was bound to a different call')
        db.execute(
            'UPDATE llm_batch_item SET llm_call_id=? WHERE batch_job_id=? AND custom_id=?',
            (call_id, job['batch_job_id'], item['custom_id']),
        )
        db.execute(
            "UPDATE extraction_unit_status SET llm_call_id=?,call_status='pending' "
            "WHERE extraction_run_id=? AND request_key=? AND call_status='planned' AND reused_from_dev=0",
            (call_id, job['extraction_run_id'], item['request_key']),
        )
    db.commit()


def submit_job(db, identity, run_id, config, client):
    """Persist intent before each POST; recover receipts but never repeat POST."""
    job = _job(db, identity)
    if job['remote_batch_id']:
        return job
    upload_path = _path(_asset(job, 'upload_response.json'))
    create_path = _path(_asset(job, 'batch_create_response.json'))
    try:
        verify_input(job)
        if not job['remote_input_file_id']:
            if upload_path.exists():
                upload = _http_ok(read_receipt(upload_path), 'retained POST /files')
            elif job['remote_status'] == 'planned':
                _update_job(db, identity, remote_status='upload_intent')
                response = client.upload(_path(job['input_cache_path']))
                _save_response(job, 'upload_response.json', response, client)
                upload = _http_ok(response, 'POST /files')
            else:
                raise BatchGateError(
                    'Upload outcome is ambiguous; automatic upload retry is forbidden'
                )
            file_id = remote_id(upload.get('id'))
            _update_job(
                db, identity, remote_input_file_id=file_id, remote_status='uploaded', error=None
            )
            job = _job(db, identity)
        register_pending(db, job, run_id, config)
        if create_path.exists():
            created = _http_ok(read_receipt(create_path), 'retained POST /batches')
        elif job['remote_status'] == 'uploaded':
            _update_job(db, identity, remote_status='create_intent', submitted_at=now())
            response = client.create(job['remote_input_file_id'], config['completion_window'])
            _save_response(job, 'batch_create_response.json', response, client)
            created = _http_ok(response, 'POST /batches')
        else:
            raise BatchGateError(
                'POST /batches outcome is ambiguous; automatic resubmission is forbidden'
            )
        batch_id = remote_id(created.get('id'))
        status = created.get('status')
        if status not in ACTIVE | TERMINAL:
            raise BatchProtocolError('Batch creation returned an unknown state')
        _update_job(db, identity, remote_batch_id=batch_id, remote_status=status, error=None)
        return _job(db, identity)
    except Exception as error:
        _update_job(db, identity, error=str(error))
        raise


def batch_cost(incoming, outgoing, config):
    if incoming is None or outgoing is None:
        return None
    return (
        Decimal(incoming) * Decimal(config['pricing']['input_cny_per_million'])
        + Decimal(outgoing) * Decimal(config['pricing']['output_cny_per_million'])
    ) / Decimal(1000000)


def parse_batch_facts(body):
    """The official Batch envelope may omit message.role, unlike realtime.

    Only this transport omission defaults to assistant; an explicitly wrong
    role, truncated choice or invalid JSON is still refused. Raw bytes remain
    untouched. The frozen extraction schema and candidate validator are shared.
    """
    from copy import deepcopy

    if (
        isinstance(body, dict)
        and isinstance(body.get('choices'), list)
        and len(body['choices']) == 1
    ):
        choice = body['choices'][0]
        if (
            isinstance(choice, dict)
            and isinstance(choice.get('message'), dict)
            and 'role' not in choice['message']
        ):
            body = deepcopy(body)
            body['choices'][0]['message']['role'] = 'assistant'
    return validate_response(body)


def decode_item(value, config):
    """Return terminal accounting, raw facts, and the no-thinking diagnostic."""
    response = value.get('response')
    response = response if isinstance(response, dict) else {}
    status_code = response.get('status_code')
    status_code = status_code if type(status_code) is int and 100 <= status_code <= 599 else None
    body = response.get('body')
    usage = usage_details(body)
    incoming, outgoing = usage['input_tokens'], usage['output_tokens']
    if isinstance(body, dict) and isinstance(body.get('usage'), dict):
        total = body['usage'].get('total_tokens')
        if total is not None and (
            type(total) is not int
            or incoming is None
            or outgoing is None
            or total != incoming + outgoing
        ):
            incoming = outgoing = None
    if (incoming is not None and incoming >= config['max_context_tokens']) or (
        outgoing is not None and outgoing > config['parameters']['max_completion_tokens'] + 10
    ):
        incoming = outgoing = None
    cost = batch_cost(incoming, outgoing, config)
    fields = {
        'input_tokens': incoming,
        'output_tokens': outgoing,
        'cost_cny': None if cost is None else float(cost),
        'http_status': status_code,
        'status': 'http_error',
        'error': None,
    }
    thinking = False
    if isinstance(body, dict):
        thinking = (
            bool(usage['reasoning_tokens'])
            or any(
                isinstance(choice, dict)
                and isinstance(choice.get('message'), dict)
                and bool(choice['message'].get('reasoning_content'))
                for choice in body.get('choices', [])
            )
            if isinstance(body.get('choices', []), list)
            else bool(usage['reasoning_tokens'])
        )
    if status_code != 200 or value.get('error'):
        fields['error'] = strict_json_dumps(
            value.get('error') or body or {'message': 'Missing HTTP response'}
        )
        return fields, [], thinking
    if thinking:
        fields.update(
            status='schema_error', error='Thinking output returned despite enable_thinking=false'
        )
        return fields, [], True
    try:
        facts = parse_batch_facts(body)
    except (ValueError, TypeError, KeyError) as error:
        fields.update(status='schema_error', error=str(error))
        return fields, [], thinking
    fields['status'] = 'success'
    return fields, facts, False


def read_results(job):
    """Keep byte slices, including their newlines, independently of JSON order."""
    results = {}
    for kind in ('output', 'error'):
        relative = job[kind + '_cache_path']
        if not relative:
            continue
        offset = 0
        with _path(relative).open('rb') as handle:
            for line_no, line in enumerate(handle, 1):
                value = _strict_json(line)
                if not isinstance(value, dict) or not isinstance(value.get('custom_id'), str):
                    raise BatchProtocolError('Batch result lacks a custom_id')
                custom_id = value['custom_id']
                if custom_id in results:
                    raise BatchProtocolError('Batch output contains a duplicate custom_id')
                results[custom_id] = {
                    'value': value,
                    'kind': kind,
                    'line_no': line_no,
                    'offset': offset,
                    'length': len(line),
                    'sha256': hashlib.sha256(line).hexdigest(),
                    'relative': relative,
                }
                offset += len(line)
    return results


def save_unit_facts(
    db, job, request_key, call_id, call_status, raw_facts, config, *, context_loader=None
):
    context_loader = context_loader or context_for_unit
    units = db.execute(
        'SELECT * FROM extraction_unit_status WHERE extraction_run_id=? AND request_key=? ORDER BY unit_id',
        (job['extraction_run_id'], request_key),
    ).fetchall()
    if not units:
        raise BatchProtocolError('Batch response has no substantive unit mapping')
    for row in units:
        unit = dict(row)
        if unit['llm_call_id'] not in (None, call_id):
            raise BatchProtocolError('Shared prompt occurrence changed its call binding')
        if unit['call_status'] not in ('planned', 'pending'):
            if unit['call_status'] != call_status:
                raise BatchProtocolError('Terminal occurrence status changed')
            continue
        request = context_loader(db, unit['unit_id'], config)
        if request['request_sha256'] != request_key:
            raise BatchProtocolError('Shared response has a different normalized prompt')
        facts = validate_candidates(raw_facts, request) if call_status == 'success' else []
        db.execute(
            'UPDATE extraction_unit_status SET llm_call_id=?,call_status=?,valid_fact_count=?,rejected_fact_count=? '
            'WHERE extraction_run_id=? AND unit_id=?',
            (
                call_id,
                call_status,
                sum(f['validation_status'] == 'valid' for f in facts),
                sum(f['validation_status'] != 'valid' for f in facts),
                job['extraction_run_id'],
                unit['unit_id'],
            ),
        )
        for order, fact in enumerate(facts, 1):
            values = {
                'fact_id': hashlib.sha256(
                    strict_json_dumps([job['extraction_run_id'], unit['unit_id'], order]).encode()
                ).hexdigest(),
                'extraction_run_id': job['extraction_run_id'],
                'llm_call_id': call_id,
                'unit_id': unit['unit_id'],
                'fact_order': order,
                'fact_json': strict_json_dumps(fact),
                'original_fact_json': strict_json_dumps(fact['original_fact']),
                'validation_status': fact['validation_status'],
                'validation_reasons_json': strict_json_dumps(fact['reasons']),
            }
            existing = db.execute(
                'SELECT * FROM extracted_fact WHERE fact_id=?', (values['fact_id'],)
            ).fetchone()
            if existing is None:
                db.execute(
                    'INSERT INTO extracted_fact('
                    + ','.join(values)
                    + ') VALUES('
                    + ','.join('?' for _ in values)
                    + ')',
                    tuple(values.values()),
                )
            elif dict(existing) != values:
                raise BatchProtocolError(
                    'Existing occurrence facts differ from deterministic revalidation'
                )


def ingest_job(db, identity, config, *, secret=None, context_loader=None):
    job = _job(db, identity)
    results = read_results(job)
    items = [
        dict(r)
        for r in db.execute(
            'SELECT * FROM llm_batch_item WHERE batch_job_id=? ORDER BY input_line_no', (identity,)
        )
    ]
    if set(results) - {item['custom_id'] for item in items}:
        raise BatchProtocolError('Batch output contains unrequested custom_ids')
    outcomes = []
    finished = job['finished_at'] or now()
    for item in items:
        result = results.get(item['custom_id'])
        if result:
            record, raw_facts, thinking = decode_item(result['value'], config)
            record.update(
                response_cache_path=result['relative'],
                response_sha256=result['sha256'],
                response_byte_count=result['length'],
            )
        else:
            record = {
                'input_tokens': None,
                'output_tokens': None,
                'cost_cny': None,
                'http_status': None,
                'status': 'interrupted',
                'error': 'No output/error record in terminal Batch',
                'response_cache_path': None,
                'response_sha256': None,
                'response_byte_count': None,
            }
        record['finished_at'] = finished
        outcomes.append(
            {'custom_id': item['custom_id'], 'llm_call_id': item['llm_call_id'], 'record': record}
        )
    outcome_path = _asset(job, 'outcomes.jsonl')
    if _path(outcome_path).exists():
        retained = [_strict_json(line) for line in _path(outcome_path).read_bytes().splitlines()]
        if len(retained) != len(outcomes):
            raise BatchProtocolError('Existing Batch outcomes changed length')
        for old, new in zip(retained, outcomes):
            new['record']['finished_at'] = old['record']['finished_at']
            if old != new:
                raise BatchProtocolError('Existing Batch outcomes differ from raw results')
        outcomes = retained
    payload = b''.join((strict_json_dumps(value) + '\n').encode('utf8') for value in outcomes)
    outcome_sha, _ = immutable_write(_path(outcome_path), payload, secret=secret)
    for index, (item, outcome) in enumerate(zip(items, outcomes), 1):
        result = results.get(item['custom_id'])
        record = {**outcome['record'], 'outcome_sha256': outcome_sha}
        old = db.execute(
            'SELECT * FROM llm_call WHERE call_id=?', (item['llm_call_id'],)
        ).fetchone()
        if old is None:
            raise BatchProtocolError('Terminal Batch item has no committed pending call')
        if old['status'] == 'pending':
            db.execute(
                'UPDATE llm_call SET '
                + ','.join(name + '=?' for name in record)
                + ' WHERE call_id=?',
                (*record.values(), item['llm_call_id']),
            )
        elif any(old[name] != value for name, value in record.items()):
            raise BatchProtocolError('Finalized Batch call differs from immutable outcome')
        db.execute(
            'UPDATE llm_batch_item SET output_file_kind=?,output_line_no=?,output_byte_offset=?,output_byte_length=? '
            'WHERE batch_job_id=? AND custom_id=?',
            (
                result['kind'] if result else 'missing',
                result['line_no'] if result else None,
                result['offset'] if result else None,
                result['length'] if result else None,
                identity,
                item['custom_id'],
            ),
        )
        raw_facts = decode_item(result['value'], config)[1] if result else []
        save_unit_facts(
            db,
            job,
            item['request_key'],
            item['llm_call_id'],
            record['status'],
            raw_facts,
            config,
            context_loader=context_loader,
        )
        if index % 100 == 0:
            db.commit()
    completed = sum(value['record']['status'] == 'success' for value in outcomes)
    _update_job(
        db,
        identity,
        completed_requests=completed,
        failed_requests=len(items) - completed,
        finished_at=outcomes[0]['record']['finished_at'],
    )
    return job_statistics(db, identity, config)


def collect_job(db, identity, config, client, *, context_loader=None):
    job = _job(db, identity)
    if job['finished_at']:
        return job_statistics(db, identity, config)
    status_path = _path(_asset(job, 'batch_final_status.json'))
    if status_path.exists():
        payload = status_path.read_bytes()
        terminal = _strict_json(payload)
    else:
        response = client.retrieve(job['remote_batch_id'])
        terminal = _http_ok(response, 'GET /batches')
        if terminal.get('id') != job['remote_batch_id']:
            raise BatchProtocolError('Batch status returned a different remote id')
        status = terminal.get('status')
        if status in ACTIVE:
            _update_job(db, identity, remote_status=status)
            return None
        if status not in TERMINAL:
            raise BatchProtocolError('Batch status is unrecognized')
        payload = response.body
        immutable_write(status_path, payload, secret=client.secret)
    if terminal.get('id') != job['remote_batch_id'] or terminal.get('status') not in TERMINAL:
        raise BatchProtocolError('Retained final status is invalid')
    _update_job(
        db,
        identity,
        remote_status=terminal['status'],
        status_cache_path=_asset(job, 'batch_final_status.json'),
        status_sha256=hashlib.sha256(payload).hexdigest(),
        remote_output_file_id=terminal.get('output_file_id'),
        remote_error_file_id=terminal.get('error_file_id'),
    )
    for kind in ('output', 'error'):
        file_id = terminal.get(kind + '_file_id')
        if not file_id:
            continue
        relative = _asset(job, kind + '.jsonl')
        path = _path(relative)
        if path.exists():
            payload = path.read_bytes()
            scan_bytes(payload, client.secret)
        else:
            response = client.download(remote_id(file_id))
            if response.status != 200:
                _save_response(job, kind + '_download_error.json', response, client)
                _http_ok(response, 'GET /files/content')
            payload = response.body
            immutable_write(path, payload, secret=client.secret)
        _update_job(
            db,
            identity,
            **{
                kind + '_cache_path': relative,
                kind + '_sha256': hashlib.sha256(payload).hexdigest(),
                kind + '_byte_count': len(payload),
            },
        )
    return ingest_job(db, identity, config, secret=client.secret, context_loader=context_loader)


def job_statistics(db, identity, config):
    job = _job(db, identity)
    rows = db.execute(
        'SELECT c.* FROM llm_batch_item i JOIN llm_call c ON c.call_id=i.llm_call_id '
        'WHERE i.batch_job_id=?',
        (identity,),
    ).fetchall()
    known = [
        batch_cost(r['input_tokens'], r['output_tokens'], config)
        for r in rows
        if r['cost_cny'] is not None
    ]
    return {
        'batch_job_id': identity,
        'remote_status': job['remote_status'],
        'requests': job['request_count'],
        'terminal_calls': sum(r['status'] != 'pending' for r in rows),
        'success': sum(r['status'] == 'success' for r in rows),
        'known_cost_cny': str(sum(known, Decimal(0))),
        'unknown_cost': sum(r['cost_cny'] is None for r in rows),
        'http_not_200': sum(r['http_status'] != 200 for r in rows),
        'thinking_violations': sum(
            r['error'] == 'Thinking output returned despite enable_thinking=false' for r in rows
        ),
        'input_tokens': sum(r['input_tokens'] or 0 for r in rows),
        'output_tokens': sum(r['output_tokens'] or 0 for r in rows),
    }


def check_job_gate(stats, config, *, scout=False):
    count = stats['requests']
    if stats['remote_status'] != 'completed' or stats['terminal_calls'] != count:
        raise BatchGateError('Batch did not complete all planned requests')
    if Decimal(count - stats['success']) / count > Decimal(
        str(config['max_shard_non_success_rate'])
    ):
        raise BatchGateError('Batch non-success rate exceeds the frozen 5% threshold')
    if stats['thinking_violations']:
        raise BatchGateError('enable_thinking=false was not effective')
    if Decimal(stats['unknown_cost']) / count > Decimal(str(config['max_unknown_cost_rate'])):
        raise BatchGateError('Batch unknown-cost rate exceeds the frozen 1% threshold')
    if scout:
        if (
            count != config['expected']['scout_requests']
            or stats['unknown_cost']
            or stats['http_not_200']
        ):
            raise BatchGateError(
                'K0 Scout requires exactly 200 HTTP 200 calls with valid usage and costs'
            )
        projected = (
            Decimal(stats['known_cost_cny']) / count * config['expected']['remaining_requests']
        )
        if projected + Decimal(stats['known_cost_cny']) > Decimal(
            str(config['budget_limit_cny_total'])
        ):
            raise BatchGateError('K0 Scout projected full Batch cost exceeds the hard budget')
        return str(projected)


def budget_required(db, config, candidate=None):
    """Known actual costs plus unresolved and in-flight conservative reserves."""
    actual = Decimal(0)
    for row in db.execute(
        "SELECT input_tokens,output_tokens,cost_cny FROM llm_call WHERE task_id='S10' AND status<>'pending'"
    ):
        if row['cost_cny'] is not None:
            actual += batch_cost(row['input_tokens'], row['output_tokens'], config)
    reserved = Decimal(0)
    for job in db.execute(
        'SELECT * FROM llm_batch_job WHERE extraction_run_id=?', (config['extraction_run_id'],)
    ):
        if job['remote_batch_id'] and not job['finished_at']:
            done = sum(
                (batch_cost(r['input_tokens'], r['output_tokens'], config) or Decimal(0))
                for r in db.execute(
                    'SELECT c.* FROM llm_batch_item i JOIN llm_call c ON c.call_id=i.llm_call_id '
                    "WHERE i.batch_job_id=? AND c.status<>'pending' AND c.cost_cny IS NOT NULL",
                    (job['batch_job_id'],),
                )
            )
            reserved += max(Decimal(0), Decimal(job['reserve_cost_cny']) - done)
        elif job['finished_at']:
            for row in db.execute(
                'SELECT i.input_tokens_upper FROM llm_batch_item i JOIN llm_call c ON c.call_id=i.llm_call_id '
                'WHERE i.batch_job_id=? AND c.cost_cny IS NULL',
                (job['batch_job_id'],),
            ):
                reserved += batch_cost(row[0], config['output_token_reserve'], config)
        elif job['remote_status'] not in ('planned', 'uploaded'):
            reserved += Decimal(job['reserve_cost_cny'])
    if candidate:
        reserved += Decimal(candidate['reserve_cost_cny'])
    return actual + reserved


def actual_cost(db, config):
    return sum(
        (
            batch_cost(row['input_tokens'], row['output_tokens'], config)
            for row in db.execute(
                "SELECT input_tokens,output_tokens FROM llm_call WHERE task_id='S10' AND cost_cny IS NOT NULL"
            )
        ),
        Decimal(0),
    )


def _complete_full(db, config, context_loader):
    reuse_dev(db, config, context_loader=context_loader)
    unfinished = db.execute(
        "SELECT count(*) FROM extraction_unit_status WHERE extraction_run_id=? "
        "AND call_status IN ('planned','pending')",
        (config['extraction_run_id'],),
    ).fetchone()[0]
    if unfinished:
        raise BatchGateError('Full extraction still has uncovered substantive units')
    row = db.execute(
        'SELECT status FROM extraction_run WHERE extraction_run_id=?',
        (config['extraction_run_id'],),
    ).fetchone()
    if row['status'] != 'completed':
        db.execute(
            "UPDATE extraction_run SET status='completed',finished_at=? WHERE extraction_run_id=?",
            (now(), config['extraction_run_id']),
        )
        db.commit()


def verify_prepared_plan(db, config, config_sha):
    """Reject a partial prepare before credential construction or any upload."""
    path = _path(config['output_root'] + '/plan.json')
    if not path.is_file():
        raise BatchGateError('Completed offline preparation summary is required')
    plan = _strict_json(path.read_bytes())
    expected = config['expected']
    if (
        plan.get('config_sha256') != config_sha
        or plan.get('extraction_run_id') != config['extraction_run_id']
        or any(plan.get(name) != value for name, value in expected.items())
    ):
        raise BatchGateError('Frozen full-extraction preparation denominator/config changed')
    jobs = [
        dict(row)
        for row in db.execute(
            'SELECT * FROM llm_batch_job WHERE extraction_run_id=?', (config['extraction_run_id'],)
        )
    ]
    summaries = {row['batch_job_id']: row for row in plan['shards']}
    if set(summaries) != {row['batch_job_id'] for row in jobs} or any(
        any(job[name] != value for name, value in summaries[job['batch_job_id']].items())
        for job in jobs
    ):
        raise BatchGateError('Prepared shard manifest differs from database jobs')
    new_count = db.execute(
        'SELECT count(*) FROM llm_batch_item i JOIN llm_batch_job j USING(batch_job_id) '
        'WHERE j.extraction_run_id=?',
        (config['extraction_run_id'],),
    ).fetchone()[0]
    units = db.execute(
        'SELECT count(*),count(DISTINCT request_key),'
        'count(DISTINCT CASE WHEN reused_from_dev=1 THEN request_key END) '
        'FROM extraction_unit_status WHERE extraction_run_id=?',
        (config['extraction_run_id'],),
    ).fetchone()
    if (
        new_count != expected['new_requests']
        or sum(job['request_count'] for job in jobs) != new_count
        or tuple(units)
        != (plan['substantive_units'], expected['unique_requests'], expected['dev_reused_requests'])
    ):
        raise BatchGateError('Prepared full-extraction occurrence/request coverage is incomplete')
    return plan


def reuse_dev(db, config, *, context_loader=None):
    calls = dev_reuse_calls(db, config)
    job = {'extraction_run_id': config['extraction_run_id']}
    for request_key, call in calls.items():
        pending = db.execute(
            "SELECT 1 FROM extraction_unit_status WHERE extraction_run_id=? AND request_key=? "
            "AND call_status='planned'",
            (config['extraction_run_id'], request_key),
        ).fetchone()
        if not pending:
            continue
        facts = []
        if call['status'] == 'success':
            raw = _path(call['response_cache_path']).read_bytes()
            if (
                len(raw) != call['response_byte_count']
                or hashlib.sha256(raw).hexdigest() != call['response_sha256']
            ):
                raise BatchProtocolError('Frozen S09 response asset changed')
            response = _response_from_json(_strict_json(raw))
            facts = validate_response(parse_provider_response(response.body))
        save_unit_facts(
            db,
            job,
            request_key,
            call['call_id'],
            call['status'],
            facts,
            config,
            context_loader=context_loader,
        )
        db.commit()


def run_full(
    db,
    run_id,
    counts,
    config,
    config_sha,
    *,
    scout_only=False,
    progress=print,
    client=None,
    sleep=time.sleep,
    context_loader=None,
):
    """Resume remotely known jobs first; stop scheduling and drain on gate failure."""
    verify_prepared_plan(db, config, config_sha)
    jobs = [
        _job(db, r[0])
        for r in db.execute(
            'SELECT batch_job_id FROM llm_batch_job WHERE extraction_run_id=? '
            'ORDER BY CASE phase WHEN \'scout\' THEN 0 ELSE 1 END,batch_job_id',
            (config['extraction_run_id'],),
        )
    ]
    if not jobs or any(job['config_sha256'] != config_sha for job in jobs):
        raise BatchGateError('Prepared full-extraction plan is absent or changed')
    scouts = [job for job in jobs if job['phase'] == 'scout']
    if len(scouts) != 1:
        raise BatchGateError('Exactly one frozen K0 Scout shard is required')
    if not scout_only:
        check_job_gate(job_statistics(db, scouts[0]['batch_job_id'], config), config, scout=True)
    selected = scouts if scout_only else [job for job in jobs if job['phase'] == 'full']
    if all(job['finished_at'] for job in selected):
        for job in selected:
            check_job_gate(
                job_statistics(db, job['batch_job_id'], config), config, scout=scout_only
            )
        if budget_required(db, config) > Decimal(str(config['budget_limit_cny_total'])):
            raise BatchGateError('Completed Batch costs exceed the hard budget')
        if not scout_only:
            _complete_full(db, config, context_loader)
        counts.update(new_uploads=0, new_batches=0, new_calls=0, new_cost_cny='0', idempotent=True)
        return
    client = client or BatchClient(config['base_url'], timeout=config.get('timeout_seconds', 180))
    db.execute(
        "UPDATE extraction_run SET status='running' WHERE extraction_run_id=? AND status='planned'",
        (config['extraction_run_id'],),
    )
    db.commit()
    before_calls = db.execute("SELECT count(*) FROM llm_call WHERE task_id='S10'").fetchone()[0]
    before_cost = actual_cost(db, config)
    counts.update(new_uploads=0, new_batches=0)
    failure = None
    uncollectable = set()
    for job in selected:
        if job['finished_at']:
            try:
                check_job_gate(
                    job_statistics(db, job['batch_job_id'], config), config, scout=scout_only
                )
            except BatchGateError as error:
                failure = failure or error
    while True:
        current = [_job(db, job['batch_job_id']) for job in selected]
        active = [
            job
            for job in current
            if job['remote_batch_id']
            and not job['finished_at']
            and job['batch_job_id'] not in uncollectable
        ]
        for job in active:
            try:
                stats = collect_job(
                    db, job['batch_job_id'], config, client, context_loader=context_loader
                )
            except BatchTransportError as error:
                progress(f"{job['batch_job_id']}: {error}; waiting before read-only status check")
                continue
            except Exception as error:
                failure = failure or error
                _update_job(db, job['batch_job_id'], error=str(error))
                uncollectable.add(job['batch_job_id'])
                continue
            if stats is not None:
                progress(strict_json_dumps(stats))
                try:
                    check_job_gate(stats, config, scout=scout_only)
                except BatchGateError as error:
                    failure = failure or error
                    _update_job(db, job['batch_job_id'], error=str(error))
        current = [_job(db, job['batch_job_id']) for job in selected]
        active = [
            job
            for job in current
            if job['remote_batch_id']
            and not job['finished_at']
            and job['batch_job_id'] not in uncollectable
        ]
        if budget_required(db, config) > Decimal(str(config['budget_limit_cny_total'])):
            failure = failure or BatchGateError(
                'Actual plus reserved Batch costs exceed the hard budget'
            )
        if not failure:
            for job in current:
                if job['remote_batch_id'] or job['finished_at']:
                    continue
                if (
                    job['remote_status'] in ('upload_intent', 'create_intent')
                    and not _path(
                        _asset(
                            job,
                            'upload_response.json'
                            if job['remote_status'] == 'upload_intent'
                            else 'batch_create_response.json',
                        )
                    ).exists()
                ):
                    raise BatchGateError(
                        job['error']
                        or 'Prior POST outcome is ambiguous; automatic retransmission is forbidden'
                    )
                if len(active) >= config['max_active_batches']:
                    break
                if budget_required(db, config, job) > Decimal(
                    str(config['budget_limit_cny_total'])
                ):
                    if active:
                        break
                    failure = BatchGateError('Next shard cannot fit the remaining hard budget')
                    break
                had_upload = bool(job['remote_input_file_id'])
                try:
                    submitted = submit_job(db, job['batch_job_id'], run_id, config, client)
                except Exception as error:
                    counts['error'] = str(error)
                    raise
                counts['new_uploads'] += int(not had_upload)
                counts['new_batches'] += 1
                active.append(submitted)
                progress(f"{job['batch_job_id']}: submitted {job['request_count']} requests")
        if not active:
            if failure:
                raise failure
            if all(_job(db, job['batch_job_id'])['finished_at'] for job in selected):
                break
        sleep(config['poll_interval_seconds'])
    if not scout_only:
        _complete_full(db, config, context_loader)
    counts.update(
        new_calls=db.execute("SELECT count(*) FROM llm_call WHERE task_id='S10'").fetchone()[0]
        - before_calls,
        new_cost_cny=str(actual_cost(db, config) - before_cost),
        batches_completed=len(selected),
        idempotent=False,
    )
