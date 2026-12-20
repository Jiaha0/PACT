"""Run embedding jobs with budget checks and response validation."""

from __future__ import annotations

import base64
import gzip
import hashlib
import math
import os
import re
import shutil
import time
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from pact.providers.batch import (
    BatchClient,
    BatchProtocolError,
    BatchResponse,
    immutable_write,
    remote_id,
    scan_bytes,
)
from pact.providers.client import _strict_json
from pact.retrieval.embeddings import (
    effective_segment_sql,
    has_amendment_config,
    usage_upper_bound,
    validate_amendment,
)
from pact.serialization import strict_json_dumps
from pact.storage import data_root, now

ACTIVE = frozenset(('validating', 'in_progress', 'finalizing', 'cancelling'))


TERMINAL = frozenset(('completed', 'failed', 'expired', 'cancelled'))


REQUIRED_CATEGORIES = frozenset(('text_chunks', 'fact_texts', 'entity_texts', 'queries'))


class EmbeddingGateError(RuntimeError):
    """Retain the failure and stop; no automatic retry or realtime fallback."""


class _CountedClient:
    """Count attempted HTTP operations, including failed ones, in the job run."""

    def __init__(self, client, counts):
        self.client, self.counts, self.secret = client, counts, client.secret

    def _call(self, operation, *args, **kwargs):
        self.counts['network_calls'] = self.counts.get('network_calls', 0) + 1
        key = 'http_' + operation + '_attempts'
        self.counts[key] = self.counts.get(key, 0) + 1
        return getattr(self.client, operation)(*args, **kwargs)

    def upload(self, *args, **kwargs):
        return self._call('upload', *args, **kwargs)

    def create(self, *args, **kwargs):
        return self._call('create', *args, **kwargs)

    def retrieve(self, *args, **kwargs):
        return self._call('retrieve', *args, **kwargs)

    def download(self, *args, **kwargs):
        return self._call('download', *args, **kwargs)


def _scan(raw, secret=None):
    scan_bytes(raw, secret)
    if secret:
        decoded = re.sub(
            r'\\u([0-9a-fA-F]{4})',
            lambda match: chr(int(match[1], 16)),
            raw.decode('utf8', errors='replace'),
        ).replace('\\/', '/')
        scan_bytes(decoded.encode('utf8', errors='surrogatepass'), secret)


def _version(config):
    return config.get('embedding_version', 'embed_v1')


def _path(relative):
    root = data_root().resolve()
    result = (root / relative).resolve()
    if (
        not result.is_relative_to(root)
        or result == root
        or any(
            part.casefold().rstrip(' .') in ('.env', 'labels', 'market_windows')
            for part in result.parts
        )
    ):
        raise BatchProtocolError('Embedding cache path escapes its permitted root')
    return result


def _config(config):
    required = {
        'embedding_model': 'text-embedding-v4',
        'embedding_dimensions': 1024,
        'embedding_endpoint': '/v1/embeddings',
        'embedding_encoding_format': 'float',
    }
    if any(config.get(key) != value for key, value in required.items()):
        raise EmbeddingGateError('Frozen embedding model, dimensions or endpoint changed')
    if (
        Decimal(config['embedding_batch_price_cny_per_million']) != Decimal('0.25')
        or Decimal(config['hard_budget_cny']) > Decimal('300.00')
        or Decimal(config['hard_budget_cny']) <= 0
        or config.get('batch_completion_window', '24h') != '24h'
        or not 1 <= config['batch_max_lines_per_shard'] <= 45000
        or not 1 <= config['batch_max_input_bytes_per_shard'] <= 104857600
    ):
        raise EmbeddingGateError('Frozen embedding price, limits or completion window changed')
    if config.get('cache_root', 'cache/llm/embed_v1') != 'cache/llm/embed_v1':
        raise EmbeddingGateError('Embedding cache must use the new embed_v1 namespace')
    usage_upper_bound(1, config)


def request_bytes(config, text, segment_sha256):
    """Exact UTF-8 JSONL request (including LF); its SHA is the request identity."""
    _config(config)
    raw = text.encode('utf8')
    if (
        not raw
        or len(raw) > 8191
        or not re.fullmatch('[0-9a-f]{64}', segment_sha256)
        or hashlib.sha256(raw).hexdigest() != segment_sha256
    ):
        raise BatchProtocolError(
            'Embedding text differs from its frozen segment hash or byte limit'
        )
    body = {
        'model': config['embedding_model'],
        'input': text,
        'dimensions': config['embedding_dimensions'],
        'encoding_format': config['embedding_encoding_format'],
    }
    return (
        strict_json_dumps(
            {
                'custom_id': 'seg_' + segment_sha256,
                'method': 'POST',
                'url': '/v1/embeddings',
                'body': body,
            }
        )
        + '\n'
    ).encode('utf8')


def embedding_cost(tokens, config):
    if tokens is None:
        return None
    return (
        Decimal(tokens)
        * Decimal(config['embedding_batch_price_cny_per_million'])
        / Decimal(1000000)
    )


def _run(db, config):
    row = db.execute('SELECT * FROM embedding_run WHERE version=?', (_version(config),)).fetchone()
    if row is None:
        raise EmbeddingGateError('Prepare the embedding ledger before running Batch work')
    result = dict(row)
    expected_sha = (
        config.get('parent_config_sha256')
        if has_amendment_config(config)
        else config.get('config_sha256')
    )
    if (
        result['model'] != config['embedding_model']
        or result['dimensions'] != config['embedding_dimensions']
        or Decimal(result['price_cny_per_million'])
        != Decimal(config['embedding_batch_price_cny_per_million'])
        or (expected_sha is not None and result['config_sha256'] != expected_sha)
    ):
        raise EmbeddingGateError('Embedding run differs from its frozen configuration')
    validate_amendment(db, config)
    return result


def _job(db, identity):
    row = db.execute(
        'SELECT * FROM embedding_batch_job WHERE batch_job_id=?', (identity,)
    ).fetchone()
    if row is None:
        raise EmbeddingGateError('Unknown embedding Batch shard')
    return dict(row)


def _update_job(db, identity, **fields):
    db.execute(
        'UPDATE embedding_batch_job SET '
        + ','.join(key + '=?' for key in fields)
        + ' WHERE batch_job_id=?',
        (*fields.values(), identity),
    )
    db.commit()


def _categories(value):
    values = _strict_json(value.encode('utf8'))
    if not isinstance(values, list) or not values or any(not isinstance(x, str) for x in values):
        raise EmbeddingGateError('Invalid frozen segment categories')
    return {'queries' if category.startswith('quer') else category for category in values}


def verify_scout_selection(db, config, scout_shas):
    selected = tuple(scout_shas)
    if len(selected) != config['scout_segment_count'] or len(set(selected)) != len(selected):
        raise EmbeddingGateError('Scout count or uniqueness differs from the frozen plan')
    covered, byte_count, longest = set(), 0, 0
    for sha in selected:
        row = db.execute(
            'SELECT categories_json,utf8_bytes FROM embedding_segment '
            'WHERE version=? AND segment_sha256=?',
            (_version(config), sha),
        ).fetchone()
        if row is None:
            raise EmbeddingGateError('Scout includes an unprepared segment')
        covered.update(_categories(row['categories_json']))
        byte_count += row['utf8_bytes']
        longest = max(longest, row['utf8_bytes'])
    maximum = db.execute(
        'SELECT max(utf8_bytes) FROM embedding_segment WHERE version=?', (_version(config),)
    ).fetchone()[0]
    if not REQUIRED_CATEGORIES <= covered or longest != maximum:
        raise EmbeddingGateError('Scout must cover all four classes and the longest UTF-8 boundary')
    if embedding_cost(byte_count, config) >= Decimal('0.10'):
        raise EmbeddingGateError('Scout conservative price must be strictly below 0.10 CNY')
    return byte_count


def verify_input(db, job, config, *, secret=None):
    payload = _path(job['input_cache_path']).read_bytes()
    _scan(payload, secret)
    if (
        len(payload) != job['input_byte_count']
        or hashlib.sha256(payload).hexdigest() != job['input_sha256']
    ):
        raise EmbeddingGateError('Prepared embedding JSONL bytes changed')
    covered, count = 0, 0
    for row in db.execute(
        'SELECT i.*,s.text,s.utf8_bytes FROM embedding_batch_item i JOIN embedding_segment s '
        'ON s.version=i.version AND s.segment_sha256=i.segment_sha256 '
        'WHERE i.batch_job_id=? ORDER BY i.input_line_no',
        (job['batch_job_id'],),
    ):
        piece = payload[
            row['input_byte_offset'] : row['input_byte_offset'] + row['input_byte_length']
        ]
        expected = request_bytes(config, row['text'], row['segment_sha256'])
        count += 1
        if (
            piece != expected
            or hashlib.sha256(piece).hexdigest() != row['request_sha256']
            or row['input_line_no'] != count
            or row['input_byte_offset'] != covered
        ):
            raise EmbeddingGateError('Embedding Batch item differs from its prepared bytes')
        covered += len(piece)
    if covered != len(payload) or count != job['request_count']:
        raise EmbeddingGateError('Embedding Batch input has missing or extra lines')
    return payload


def _asset(job, filename):
    return (Path(job['input_cache_path']).parent / filename).as_posix()


def _receipt(path, response=None, *, secret=None):
    if response is not None:
        _scan(response.body, secret)
        envelope = {
            'status': response.status,
            'body_base64': base64.b64encode(response.body).decode('ascii'),
            'sha256': hashlib.sha256(response.body).hexdigest(),
            'bytes': len(response.body),
        }
        immutable_write(path, (strict_json_dumps(envelope) + '\n').encode('utf8'), secret=secret)
        return response
    value = _strict_json(Path(path).read_bytes())
    body = base64.b64decode(value['body_base64'], validate=True)
    if hashlib.sha256(body).hexdigest() != value['sha256'] or len(body) != value['bytes']:
        raise EmbeddingGateError('Retained embedding HTTP receipt changed')
    _scan(body, secret)
    return BatchResponse(value['status'], body, {})


def _http(response, operation):
    if response.status != 200:
        raise EmbeddingGateError(
            f'{operation} HTTP {response.status}: ' + response.body.decode('utf8', errors='replace')
        )
    return response.json()


def _failure(db, job, error, *, secret=None):
    message = str(error)
    try:
        scan_bytes(message.encode('utf8'), secret)
    except Exception:
        message = 'Credential-like content rejected before persistence: ' + type(error).__name__
    latest = _job(db, job['batch_job_id'])
    if latest['finished_at'] is None:
        _update_job(db, job['batch_job_id'], error=message)


def submit_job(db, identity, config, client):
    """Commit upload/create intent, fsync its receipt, then bind the remote ID."""
    job = _job(db, identity)
    if job['error']:
        raise EmbeddingGateError(job['error'])
    if job['remote_batch_id']:
        return job
    try:
        verify_input(db, job, config, secret=client.secret)
        if not job['remote_input_file_id']:
            receipt = _path(_asset(job, 'upload_response.json'))
            if receipt.exists():
                response = _receipt(receipt, secret=client.secret)
            elif job['remote_status'] == 'planned':
                _update_job(db, identity, remote_status='upload_intent')
                response = client.upload(_path(job['input_cache_path']))
                _receipt(receipt, response, secret=client.secret)
            else:
                raise EmbeddingGateError(
                    'Upload outcome is ambiguous; automatic retry is forbidden'
                )
            uploaded = _http(response, 'POST /files')
            _update_job(
                db,
                identity,
                remote_input_file_id=remote_id(uploaded.get('id')),
                remote_status='uploaded',
            )
            job = _job(db, identity)
        db.execute(
            "UPDATE embedding_segment SET status='pending' WHERE version=? AND status='planned' "
            'AND segment_sha256 IN (SELECT segment_sha256 FROM embedding_batch_item WHERE batch_job_id=?)',
            (job['version'], identity),
        )
        db.commit()
        receipt = _path(_asset(job, 'create_response.json'))
        if receipt.exists():
            response = _receipt(receipt, secret=client.secret)
        elif job['remote_status'] == 'uploaded':
            _update_job(db, identity, remote_status='create_intent', submitted_at=now())
            response = client.create(
                job['remote_input_file_id'],
                config.get('batch_completion_window', '24h'),
                endpoint='/v1/embeddings',
            )
            _receipt(receipt, response, secret=client.secret)
        else:
            raise EmbeddingGateError(
                'Batch creation outcome is ambiguous; automatic retry is forbidden'
            )
        created = _http(response, 'POST /batches')
        if created.get('status') not in ACTIVE | TERMINAL:
            raise EmbeddingGateError('Batch creation returned an unknown state')
        _update_job(
            db,
            identity,
            remote_batch_id=remote_id(created.get('id')),
            remote_status=created['status'],
        )
        return _job(db, identity)
    except Exception as error:
        _failure(db, job, error, secret=client.secret)
        raise


def gzip_manifest(relative):
    """Hash exact compressed bytes and stream-decompressed bytes (including CRC)."""
    path = _path(relative)
    gz_hash, gz_size, raw_hash, raw_size = hashlib.sha256(), 0, hashlib.sha256(), 0
    with path.open('rb') as handle:
        while chunk := handle.read(1024 * 1024):
            gz_hash.update(chunk)
            gz_size += len(chunk)
    with gzip.open(path, 'rb') as handle:
        while chunk := handle.read(1024 * 1024):
            raw_hash.update(chunk)
            raw_size += len(chunk)
    return {
        'cache_relpath': relative,
        'raw_sha256': raw_hash.hexdigest(),
        'gz_sha256': gz_hash.hexdigest(),
        'raw_byte_count': raw_size,
        'gz_byte_count': gz_size,
    }


def cache_jsonl_gzip(relative, raw, *, secret=None):
    """Compress original bytes, never parsed/reserialized JSON, atomically once."""
    _scan(raw, secret)
    destination = _path(relative)
    expected_hash = hashlib.sha256(raw).hexdigest()
    if destination.exists():
        result = gzip_manifest(relative)
        if result['raw_sha256'] != expected_hash or result['raw_byte_count'] != len(raw):
            raise EmbeddingGateError('Immutable embedding gzip differs from original response')
        return result
    parent = _path('tmp')
    parent.mkdir(parents=True, exist_ok=True)
    temporary = parent / ('embedding_gzip_' + uuid4().hex)
    temporary.mkdir()
    try:
        scratch = temporary / 'output.jsonl.gz'
        with scratch.open('xb') as handle:
            with gzip.GzipFile(
                fileobj=handle, mode='wb', filename='', mtime=0, compresslevel=6
            ) as archive:
                view = memoryview(raw)
                for offset in range(0, len(raw), 1024 * 1024):
                    archive.write(view[offset : offset + 1024 * 1024])
            handle.flush()
            os.fsync(handle.fileno())
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(scratch, destination)
        except FileExistsError:
            pass
        result = gzip_manifest(relative)
        if result['raw_sha256'] != expected_hash or result['raw_byte_count'] != len(raw):
            raise EmbeddingGateError('Compressed embedding response failed exact-byte verification')
        return result
    finally:
        if temporary.is_symlink() or temporary.resolve().parent != parent.resolve():
            raise EmbeddingGateError('Unsafe embedding temporary directory')
        shutil.rmtree(temporary)


def decode_item(value, config):
    """Strict embedding protocol; malformed usage stays unknown, never zero."""
    record = {
        'status': 'schema_error',
        'http_status': None,
        'prompt_tokens': None,
        'total_tokens': None,
        'cost_cny': None,
        'vector_norm': None,
        'error': None,
    }
    if not isinstance(value, dict):
        record['error'] = 'Embedding response line is not an object'
        return record
    response = value.get('response')
    response = response if isinstance(response, dict) else {}
    status = response.get('status_code')
    if type(status) is int and 100 <= status <= 599:
        record['http_status'] = status
    body = response.get('body')
    usage = body.get('usage') if isinstance(body, dict) else None
    if isinstance(usage, dict):
        incoming, total = usage.get('prompt_tokens'), usage.get('total_tokens')
        if type(incoming) is int and type(total) is int and incoming > 0 and incoming == total:
            record.update(
                prompt_tokens=incoming,
                total_tokens=total,
                cost_cny=str(embedding_cost(incoming, config)),
            )
    if status != 200 or value.get('error') is not None:
        record.update(
            status='http_error',
            error='Embedding response HTTP/error envelope failed: '
            + strict_json_dumps(value.get('error')),
        )
        return record
    try:
        if record['prompt_tokens'] is None:
            raise ValueError('Missing, inconsistent or invalid embedding usage')
        if record['prompt_tokens'] > 8192:
            raise ValueError('Embedding token count exceeds 8192')
        if (
            not isinstance(body, dict)
            or body.get('model') != config['embedding_model']
            or body.get('error') is not None
        ):
            raise ValueError('Embedding response model or error differs')

        def truncated(part):
            return any(
                part.get(key)
                for key in ('truncated', 'input_truncated', 'is_truncated', 'truncation')
            ) or any(
                part.get(key) in ('length', 'max_tokens', 'max_length', 'token_limit', 'truncated')
                for key in ('finish_reason', 'stop_reason')
            )

        if truncated(body):
            raise ValueError('Embedding response reports truncation')
        if body.get('object') not in (None, 'list'):
            raise ValueError('Embedding response is not a list')
        data = body.get('data')
        if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
            raise ValueError('Embedding response must contain exactly one vector')
        entry = data[0]
        if truncated(entry):
            raise ValueError('Embedding vector reports truncation')
        if (
            type(entry.get('index')) is not int
            or entry['index'] != 0
            or entry.get('object') not in (None, 'embedding')
        ):
            raise ValueError('Embedding vector index/object differs')
        vector = entry.get('embedding')
        if not isinstance(vector, list) or len(vector) != config['embedding_dimensions']:
            raise ValueError('Embedding dimensions differ')
        if any(type(number) not in (float, int) or not math.isfinite(number) for number in vector):
            raise ValueError('Embedding vector contains nonfinite or nonnumeric entries')
        norm = math.hypot(*vector)
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError('Embedding vector norm is not finite and positive')
        record.update(status='success', vector_norm=norm)
    except (ValueError, TypeError, OverflowError) as error:
        record['error'] = str(error)
    return record


def _cache_download(db, job, kind, client):
    remote = job['remote_' + kind + '_file_id']
    if remote is None:
        return None
    relative = _asset(job, kind + '.jsonl.gz')
    if _path(relative).exists():
        result = gzip_manifest(relative)
    else:
        response = client.download(remote)
        if response.status != 200:
            _receipt(
                _path(_asset(job, kind + '_download_error.json')), response, secret=client.secret
            )
            _http(response, 'GET /files/content')
        result = cache_jsonl_gzip(relative, response.body, secret=client.secret)
    values = {
        kind + '_cache_path': relative,
        kind + '_raw_sha256': result['raw_sha256'],
        kind + '_gz_sha256': result['gz_sha256'],
        kind + '_raw_bytes': result['raw_byte_count'],
        kind + '_gz_bytes': result['gz_byte_count'],
    }
    if job[kind + '_cache_path'] is None:
        _update_job(db, job['batch_job_id'], **values)
    elif any(job[key] != value for key, value in values.items()):
        raise EmbeddingGateError('Retained embedding gzip manifest changed')
    return result


def _terminal_assets(db, job, config, manifests):
    expected = {
        row['custom_id']: dict(row)
        for row in db.execute(
            'SELECT i.*,s.status AS segment_status,s.utf8_bytes FROM embedding_batch_item i JOIN embedding_segment s '
            'ON s.version=i.version AND s.segment_sha256=i.segment_sha256 WHERE i.batch_job_id=?',
            (job['batch_job_id'],),
        )
    }
    seen, successes, failures = set(), 0, 0
    try:
        for kind, manifest in manifests.items():
            offset = 0
            with gzip.open(_path(manifest['cache_relpath']), 'rb') as handle:
                for line_no, raw in enumerate(handle, 1):
                    try:
                        value = _strict_json(raw)
                    except Exception as error:
                        raise EmbeddingGateError(
                            'Malformed original embedding JSONL line ' + str(line_no)
                        ) from error
                    custom_id = value.get('custom_id') if isinstance(value, dict) else None
                    if custom_id not in expected or custom_id in seen:
                        raise EmbeddingGateError(
                            'Unknown or duplicate embedding response custom_id'
                        )
                    seen.add(custom_id)
                    item = expected[custom_id]
                    result = decode_item(value, config)
                    if result['status'] == 'success' and result[
                        'prompt_tokens'
                    ] > usage_upper_bound(item['utf8_bytes'], config):
                        result.update(
                            status='schema_error',
                            vector_norm=None,
                            error=(
                                'Embedding usage exceeds its amended token bound'
                                if has_amendment_config(config)
                                else 'Embedding usage exceeds its conservative UTF-8 byte bound'
                            ),
                        )
                    location = {
                        'output_file_kind': kind,
                        'output_line_no': line_no,
                        'output_byte_offset': offset,
                        'output_byte_length': len(raw),
                        'output_line_sha256': hashlib.sha256(raw).hexdigest(),
                    }
                    outcome = {
                        **result,
                        **manifest,
                        **{
                            key: location[key]
                            for key in (
                                'output_byte_offset',
                                'output_byte_length',
                                'output_line_sha256',
                            )
                        },
                    }
                    if item['segment_status'] not in ('planned', 'pending'):
                        retained = db.execute(
                            'SELECT * FROM embedding_segment WHERE version=? AND segment_sha256=?',
                            (job['version'], item['segment_sha256']),
                        ).fetchone()
                        if any(retained[key] != value for key, value in outcome.items()):
                            raise EmbeddingGateError(
                                'Retained embedding outcome differs from raw cache'
                            )
                    else:
                        db.execute(
                            'UPDATE embedding_segment SET '
                            + ','.join(key + '=?' for key in outcome)
                            + ' WHERE version=? AND segment_sha256=?',
                            (*outcome.values(), job['version'], item['segment_sha256']),
                        )
                        db.execute(
                            'UPDATE embedding_batch_item SET '
                            + ','.join(key + '=?' for key in location)
                            + ' WHERE batch_job_id=? AND custom_id=?',
                            (*location.values(), job['batch_job_id'], custom_id),
                        )
                    successes += result['status'] == 'success'
                    failures += result['status'] != 'success'
                    offset += len(raw)
        for custom_id in sorted(set(expected) - seen):
            item = expected[custom_id]
            if item['segment_status'] in ('planned', 'pending'):
                db.execute(
                    "UPDATE embedding_segment SET status='missing',error='No output or error response for submitted segment' "
                    'WHERE version=? AND segment_sha256=?',
                    (job['version'], item['segment_sha256']),
                )
                db.execute(
                    "UPDATE embedding_batch_item SET output_file_kind='missing' WHERE batch_job_id=? AND custom_id=?",
                    (job['batch_job_id'], custom_id),
                )
            failures += 1
        db.commit()
    except Exception as error:
        db.execute(
            "UPDATE embedding_segment SET status='schema_error',error=? WHERE version=? "
            "AND status IN ('planned','pending') AND segment_sha256 IN "
            '(SELECT segment_sha256 FROM embedding_batch_item WHERE batch_job_id=?)',
            ('Invalid terminal Batch response: ' + str(error), job['version'], job['batch_job_id']),
        )
        db.commit()
        totals = db.execute(
            "SELECT sum(s.status='success'),sum(s.status<>'success') FROM embedding_segment s "
            'JOIN embedding_batch_item i USING(version,segment_sha256) WHERE i.batch_job_id=?',
            (job['batch_job_id'],),
        ).fetchone()
        _update_job(
            db,
            job['batch_job_id'],
            completed_requests=totals[0],
            failed_requests=totals[1],
            finished_at=now(),
            error=str(error),
        )
        raise
    error = (
        None
        if failures == 0 and job['remote_status'] == 'completed'
        else 'Embedding Batch has failed or missing items'
    )
    _update_job(
        db,
        job['batch_job_id'],
        completed_requests=successes,
        failed_requests=failures,
        finished_at=now(),
        error=error,
    )
    if error:
        raise EmbeddingGateError(error)
    return {'success': successes, 'failed': failures}


def collect_job(db, identity, config, client):
    job = _job(db, identity)
    if job['error']:
        raise EmbeddingGateError(job['error'])
    if job['finished_at']:
        return {'success': job['completed_requests'], 'failed': job['failed_requests']}
    if not job['remote_batch_id']:
        raise EmbeddingGateError('Cannot poll a Batch without its retained remote ID')
    try:
        if job['status_cache_path']:
            response = _receipt(_path(job['status_cache_path']), secret=client.secret)
            state = _http(response, 'retained GET /batches')
        else:
            response = client.retrieve(job['remote_batch_id'])
            digest = hashlib.sha256(response.body).hexdigest()
            relative = _asset(job, 'status_' + digest + '.json')
            _receipt(_path(relative), response, secret=client.secret)
            state = _http(response, 'GET /batches')
            if (
                state.get('id') != job['remote_batch_id']
                or state.get('status') not in ACTIVE | TERMINAL
            ):
                raise EmbeddingGateError('Batch polling returned a different ID or unknown state')
            if state['status'] in ACTIVE:
                if job['remote_status'] != state['status']:
                    _update_job(db, identity, remote_status=state['status'])
                return None
            output_id, error_id = state.get('output_file_id'), state.get('error_file_id')
            _update_job(
                db,
                identity,
                remote_status=state['status'],
                status_cache_path=relative,
                status_sha256=digest,
                remote_output_file_id=remote_id(output_id) if output_id else None,
                remote_error_file_id=remote_id(error_id) if error_id else None,
            )
            job = _job(db, identity)
        manifests = {}
        for kind in ('output', 'error'):
            manifest = _cache_download(db, job, kind, client)
            if manifest is not None:
                manifests[kind] = manifest
                job = _job(db, identity)
        return _terminal_assets(db, job, config, manifests)
    except Exception as error:
        _failure(db, job, error, secret=client.secret)
        raise


def ledger_statistics(db, config):
    validate_amendment(db, config)
    version = _version(config)
    source = '(' + effective_segment_sql(config) + ')'
    row = db.execute(
        "SELECT count(*),sum(effective_status='success'),sum(effective_status='pending'),"
        "sum(effective_status NOT IN ('planned','pending') AND cost_cny IS NULL),"
        "sum(effective_status NOT IN ('planned','pending','success')),coalesce(sum(prompt_tokens),0),"
        "sum(status='success'),sum(status='schema_error'),sum(effective_status<>status) "
        'FROM ' + source + ' WHERE version=?',
        (version,),
    ).fetchone()
    cost = sum(
        (
            Decimal(item[0])
            for item in db.execute(
                'SELECT cost_cny FROM embedding_segment WHERE version=? AND cost_cny IS NOT NULL',
                (version,),
            )
        ),
        Decimal(0),
    )
    jobs = db.execute(
        'SELECT coalesce(sum(remote_input_file_id IS NOT NULL),0),'
        'coalesce(sum(remote_batch_id IS NOT NULL),0),'
        'coalesce(sum(CASE WHEN remote_batch_id IS NOT NULL THEN request_count ELSE 0 END),0),'
        'coalesce(sum(CASE WHEN submitted_at IS NOT NULL THEN request_count ELSE 0 END),0),'
        "coalesce(sum(CASE WHEN remote_status='create_intent' AND remote_batch_id IS NULL "
        'THEN request_count ELSE 0 END),0) '
        'FROM embedding_batch_job WHERE version=?',
        (version,),
    ).fetchone()
    return {
        'segments': row[0],
        'success': row[1] or 0,
        'pending': row[2] or 0,
        'unknown_cost': (row[3] or 0) + (row[2] or 0),
        'terminal_unknown_cost': row[3] or 0,
        'pending_unknown_cost': row[2] or 0,
        'failed': row[4] or 0,
        'prompt_tokens': row[5],
        'cost_cny': str(cost),
        'cost_is_final': not ((row[3] or 0) + (row[2] or 0)),
        'raw_success': row[6] or 0,
        'raw_schema_error': row[7] or 0,
        'revalidated_success': row[8] or 0,
        'uploads': jobs[0],
        'batches': jobs[1],
        'calls': jobs[2],
        'confirmed_calls': jobs[2],
        'attempted_calls': jobs[3],
        'unknown_submission_segments': jobs[4],
    }


def _recoverable_creation(job):
    """A persisted successful POST receipt permits ID recovery, never another POST."""
    path = _path(_asset(job, 'create_response.json'))
    if not path.exists():
        return False
    try:
        value = _http(_receipt(path), 'retained POST /batches')
        remote_id(value.get('id'))
        return value.get('status') in ACTIVE | TERMINAL and value.get('error') is None
    except Exception:
        return False


def check_budget(db, config):
    """Reserve every unfinished prepared segment, not merely submitted jobs."""
    stats = ledger_statistics(db, config)
    if stats['failed'] or stats['terminal_unknown_cost']:
        raise EmbeddingGateError(
            'Failed or unknown-cost embedding outcomes forbid further paid work'
        )
    if stats['unknown_submission_segments']:
        uncertain = db.execute(
            "SELECT * FROM embedding_batch_job WHERE version=? AND remote_status='create_intent' "
            'AND remote_batch_id IS NULL',
            (_version(config),),
        )
        if any(not _recoverable_creation(dict(job)) for job in uncertain):
            raise EmbeddingGateError(
                'Unknown Batch submission and charges forbid new paid work; no automatic retry'
            )
    upper = 'min(8192,utf8_bytes+16)' if has_amendment_config(config) else 'utf8_bytes'
    remaining = db.execute(
        'SELECT coalesce(sum(' + upper + '),0) FROM (' + effective_segment_sql(config) + ') '
        "WHERE version=? AND effective_status IN ('planned','pending')",
        (_version(config),),
    ).fetchone()[0]
    reserved = Decimal(stats['cost_cny']) + embedding_cost(remaining, config)
    if reserved > Decimal(config['hard_budget_cny']):
        raise EmbeddingGateError(
            'Actual plus conservative reserved embedding cost exceeds the hard budget'
        )
    return reserved


def completed_job_passes(db, job, config):
    """Skip the retained paid shard only when its append-only overlay closes it."""
    if not job['finished_at'] or job['remote_status'] != 'completed':
        return False
    if not has_amendment_config(config):
        return (
            not job['error']
            and not job['failed_requests']
            and job['completed_requests'] == job['request_count']
        )
    validate_amendment(db, config)
    totals = db.execute(
        "SELECT count(*),coalesce(sum(s.effective_status='success'),0),"
        "coalesce(sum(s.effective_status='success' AND s.status<>'success'),0) "
        'FROM (' + effective_segment_sql(config) + ') s JOIN embedding_batch_item i '
        'USING(version,segment_sha256) WHERE i.batch_job_id=?',
        (job['batch_job_id'],),
    ).fetchone()
    count, successes, revalidated = tuple(totals)
    if revalidated:
        valid_error = (
            job['batch_job_id'] == 'embed_v1_full_0000'
            and job['error'] == 'Embedding Batch has failed or missing items'
        )
    else:
        valid_error = job['error'] is None
    return (
        valid_error
        and count == successes == job['request_count']
        and job['completed_requests'] + revalidated == job['request_count']
        and revalidated == job['failed_requests']
    )


def check_scout_gate(db, config):
    run = _run(db, config)
    jobs = list(
        db.execute(
            "SELECT * FROM embedding_batch_job WHERE version=? AND phase='scout'", (run['version'],)
        )
    )
    if (
        len(jobs) != 1
        or jobs[0]['error'] is not None
        or jobs[0]['finished_at'] is None
        or jobs[0]['remote_status'] != 'completed'
        or jobs[0]['failed_requests'] != 0
        or jobs[0]['completed_requests'] != config['scout_segment_count']
    ):
        raise EmbeddingGateError('Scout Batch must complete without any HTTP or protocol error')
    shas = [
        row[0]
        for row in db.execute(
            'SELECT i.segment_sha256 FROM embedding_batch_item i '
            "JOIN embedding_batch_job j USING(batch_job_id) WHERE j.version=? AND j.phase='scout'",
            (run['version'],),
        )
    ]
    byte_count = verify_scout_selection(db, config, shas)
    rows = list(
        db.execute(
            'SELECT s.status,s.prompt_tokens,s.total_tokens,s.cost_cny FROM embedding_segment s '
            'JOIN embedding_batch_item i USING(version,segment_sha256) JOIN embedding_batch_job j USING(batch_job_id) '
            "WHERE s.version=? AND j.phase='scout'",
            (run['version'],),
        )
    )
    if any(
        row['status'] != 'success'
        or row['prompt_tokens'] is None
        or row['prompt_tokens'] > 8192
        or row['prompt_tokens'] != row['total_tokens']
        or row['cost_cny'] is None
        for row in rows
    ):
        raise EmbeddingGateError(
            'Scout requires every item to have valid 1024-d vectors and known usage'
        )
    tokens = sum(row['prompt_tokens'] for row in rows)
    cost = sum((Decimal(row['cost_cny']) for row in rows), Decimal(0))
    projection = (
        Decimal(tokens)
        / Decimal(byte_count)
        * Decimal(run['expected_utf8_bytes'])
        * Decimal(config['embedding_batch_price_cny_per_million'])
        / Decimal(1000000)
    )
    if cost >= Decimal('0.10') or projection > Decimal(config['hard_budget_cny']):
        raise EmbeddingGateError('Scout actual cost or extrapolated full cost failed its hard gate')
    result = {
        'scout_passed': 1,
        'scout_tokens': tokens,
        'scout_utf8_bytes': byte_count,
        'scout_cost_cny': str(cost),
        'projected_cost_cny': str(projection),
    }
    if run['scout_passed']:
        if any(run[key] != value for key, value in result.items()):
            raise EmbeddingGateError('Retained Scout gate differs from immutable outcomes')
    else:
        db.execute(
            "UPDATE embedding_run SET status='scout_passed',"
            + ','.join(key + '=?' for key in result)
            + ' WHERE version=?',
            (*result.values(), run['version']),
        )
        db.commit()
    return result


def run_embeddings(
    db, run_id, counts, config, *, scout=False, progress=print, client=None, sleep=time.sleep
):
    """Run prepared shards sequentially; stop immediately on any HTTP/protocol failure.

    Completed reruns use ledger/cache state before constructing BatchClient, so
    they perform zero credential reads, uploads, creates, downloads or charges.
    Injected client/sleep are exclusively synthetic-test seams.
    """
    _config(config)
    run = _run(db, config)
    before = ledger_statistics(db, config)
    counts.setdefault('network_calls', 0)
    counted_client = None
    try:
        count, byte_count = db.execute(
            'SELECT count(*),sum(utf8_bytes) FROM embedding_segment WHERE version=?',
            (run['version'],),
        ).fetchone()
        bound = db.execute(
            'SELECT count(*) FROM embedding_batch_item WHERE version=?', (run['version'],)
        ).fetchone()[0]
        if (
            count != run['expected_segments']
            or byte_count != run['expected_utf8_bytes']
            or bound != count
        ):
            raise EmbeddingGateError(
                'Prepared embedding segment denominator or item closure changed'
            )
        check_budget(db, config)
        if not scout:
            counts['scout_gate'] = check_scout_gate(db, config)
        phase = 'scout' if scout else 'full'
        selected = [
            dict(row)
            for row in db.execute(
                'SELECT * FROM embedding_batch_job WHERE version=? AND phase=? ORDER BY shard_no',
                (run['version'], phase),
            )
        ]
        if not selected and (scout or count != config['scout_segment_count']):
            raise EmbeddingGateError('No prepared embedding Batch shards for this phase')
        for job in selected:
            if job['finished_at']:
                if not completed_job_passes(db, job, config):
                    raise EmbeddingGateError(
                        job['error'] or 'Retained embedding shard did not pass its gate'
                    )
                counts['skipped_completed_shards'] = counts.get('skipped_completed_shards', 0) + 1
                continue
            if job['error']:
                raise EmbeddingGateError(job['error'])
            if client is None:
                client = BatchClient(timeout=config.get('timeout_seconds', 180))
            if counted_client is None:
                counted_client = _CountedClient(client, counts)
            check_budget(db, config)
            if run['status'] == 'prepared':
                db.execute(
                    "UPDATE embedding_run SET status='running' WHERE version=? AND status='prepared'",
                    (run['version'],),
                )
                db.commit()
                run['status'] = 'running'
            submit_job(db, job['batch_job_id'], config, counted_client)
            while True:
                result = collect_job(db, job['batch_job_id'], config, counted_client)
                if result is not None:
                    if progress:
                        progress(job['batch_job_id'] + ': ' + strict_json_dumps(result))
                    break
                if progress:
                    progress(job['batch_job_id'] + ': waiting for existing remote Batch')
                sleep(config.get('poll_interval_seconds', 65))
            check_budget(db, config)
        if scout:
            counts['scout_gate'] = check_scout_gate(db, config)
        elif _run(db, config)['status'] != 'completed':
            after = ledger_statistics(db, config)
            if (
                after['success'] != run['expected_segments']
                or after['failed']
                or after['unknown_cost']
            ):
                raise EmbeddingGateError('Full embedding run is incomplete')
            db.execute(
                "UPDATE embedding_run SET status='completed',finished_at=? WHERE version=?",
                (now(), run['version']),
            )
            db.commit()
    finally:
        after = ledger_statistics(db, config)
        for field in ('uploads', 'batches', 'calls', 'attempted_calls', 'prompt_tokens'):
            counts['new_' + field] = after[field] - before[field]
        difference = Decimal(after['cost_cny']) - Decimal(before['cost_cny'])
        counts['new_cost_cny'] = str(difference) if difference else '0'
        counts['known_new_cost_cny'] = counts['new_cost_cny']
        counts['unknown_submission_segments'] = after['unknown_submission_segments']
        counts['unknown_cost_segments'] = after['unknown_cost']
        counts['cost_cny'] = counts['new_cost_cny'] if after['cost_is_final'] else None
        counts['new_cost_is_final'] = after['cost_is_final']
        counts['model_calls'] = counts['new_calls']
        counts['embedding_ledger_totals'] = after
        counts['idempotent'] = (
            counts['new_calls'] == 0
            and counts['new_attempted_calls'] == 0
            and counts['new_cost_cny'] == '0'
            and after['cost_is_final']
        )
