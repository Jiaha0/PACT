"""Plan full-corpus extraction batches using the configured evidence scope."""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from decimal import Decimal
from functools import lru_cache
from pathlib import PureWindowsPath
from uuid import uuid4

from pact.corpus.jobs import load_parsed
from pact.extraction.annotation import load_issuer_metadata, strict_json
from pact.extraction.costs import measure_messages, request_sha256
from pact.extraction.sampling import is_substantive
from pact.extraction.schema import CORE_TOPICS, load_extract_config, render_prompt
from pact.serialization import strict_json_dumps
from pact.storage import config_dir, data_root, now

VERSION = 'extract_v4_p2_full_v1'


EXTRACTION_ID = 'S10_extract_v4_p2_r2_full_v1:qwen3.8-flash'


CACHE_PREFIX = 'cache/llm/batch/S10_extract_v4_p2_r2_full_v1'


OUTPUT_PREFIX = 'derived/extract_full/v4_p2_r2_full_v1'


def load_full_config():
    path = config_dir() / (VERSION + '.toml')
    raw = path.read_bytes()
    config = tomllib.loads(raw.decode('utf8'))
    fixed = {
        'version': VERSION,
        'extract_version': 'extract_v4_p2_r2',
        'extract_config_sha256': load_extract_config(config['extract_version'])[1],
        'extraction_run_id': EXTRACTION_ID,
        'parse_build_key': 'S04_parse_v4',
        'model': 'qwen3.8-flash',
        'parameters': {'temperature': 0, 'max_completion_tokens': 8192, 'enable_thinking': False},
        'base_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
        'credential_environment_variable': 'DASHSCOPE_API_KEY',
        'completion_window': '24h',
        'max_requests_per_shard': 15000,
        'max_shard_bytes': 200000000,
        'max_request_bytes': 1000000,
        'max_context_tokens': 256000,
        'max_active_batches': 4,
        'poll_interval_seconds': 30,
        'budget_limit_cny_total': 1000,
        'max_shard_non_success_rate': 0.05,
        'max_unknown_cost_rate': 0.01,
        'max_retries': 0,
        'cache_prefix': CACHE_PREFIX,
        'output_root': OUTPUT_PREFIX,
        'dev_extraction_run_id': 'S09_extract_v4_p2_dev_v2:qwen3.8-flash',
        'output_token_reserve': 8202,
        'expected': {
            'pit_versions': 10511,
            'core_units': 371692,
            'unique_requests': 317790,
            'dev_reused_requests': 814,
            'new_requests': 316976,
            'scout_requests': 200,
            'remaining_requests': 316776,
        },
    }
    if any(config.get(key) != value for key, value in fixed.items()):
        raise ValueError('S10 approved configuration differs')
    if (
        config['pricing']['input_cny_per_million'] != '0.4'
        or config['pricing']['output_cny_per_million'] != '1.35'
        or config['pricing']['viewed_date'] != '2026-12-08'
        or config['extract_config_sha256'] != load_extract_config(config['extract_version'])[1]
    ):
        raise ValueError('S10 frozen prompt or verified Batch price differs')
    return config, hashlib.sha256(raw).hexdigest()


def safe_data_path(relative):
    parts = PureWindowsPath(relative)
    if (
        parts.is_absolute()
        or parts.drive
        or ':' in str(relative)
        or '..' in parts.parts
        or any(part.casefold() == '.env' for part in parts.parts)
    ):
        raise ValueError('Batch asset must remain within its data root')
    root = data_root().resolve()
    candidate = root / relative
    for parent in [candidate, *candidate.parents]:
        if parent == root:
            break
        if parent.is_symlink() or parent.is_junction():
            raise ValueError('Batch asset cannot traverse a link or junction')
    path = candidate.resolve()
    if path == root or not path.is_relative_to(root) or '.env' in path.parts:
        raise ValueError('Batch asset must remain within its data root')
    return path


@lru_cache(maxsize=8)
def _report_context(db, announcement_id):
    row = db.execute(
        'SELECT * FROM parsed_document WHERE announcement_id=?', (announcement_id,)
    ).fetchone()
    if row is None:
        raise ValueError('PIT unit lacks parsed source')
    parsed = load_parsed(row)
    return parsed['full_text'], load_issuer_metadata(db, announcement_id, parsed=parsed)


def request_for_unit(db, unit, config, extract=None):
    full_text, issuer = _report_context(db, unit['announcement_id'])
    if (
        full_text[unit['char_start'] : unit['char_end']] != unit['text']
        or hashlib.sha256(unit['text'].encode('utf8')).hexdigest() != unit['text_sha256']
    ):
        raise ValueError('Full extraction source slice/hash differs')
    if extract is None:
        extract, digest = load_extract_config(config['extract_version'])
        if digest != config['extract_config_sha256']:
            raise ValueError('Frozen extraction prompt changed')
    messages = render_prompt(unit, extract, issuer)
    return {
        'unit': unit,
        'full_text': full_text,
        'issuer': issuer,
        'messages': messages,
        'request_sha256': request_sha256(messages),
        'measurements': measure_messages(unit['text'], messages, extract),
        'extract_version': config['extract_version'],
        'substantive': is_substantive(unit['text']),
    }


def context_for_unit(db, unit_id, config):
    row = db.execute('SELECT * FROM text_unit WHERE unit_id=?', (unit_id,)).fetchone()
    if row is None:
        raise ValueError('Unknown full extraction unit')
    return request_for_unit(db, dict(row), config)


def iter_full_units(db, config, progress=print):
    """Yield all core units, keeping only a few verified parsed reports in RAM."""
    extract, digest = load_extract_config(config['extract_version'])
    if digest != config['extract_config_sha256']:
        raise ValueError('Frozen extraction prompt changed')
    previous, reports = None, 0
    for row in db.execute('SELECT * FROM text_unit ORDER BY announcement_id,unit_id'):
        if not set(json.loads(row['topics_json'])) & set(CORE_TOPICS):
            continue
        if row['announcement_id'] != previous:
            previous = row['announcement_id']
            reports += 1
            if progress is not None and reports % 500 == 0:
                progress(strict_json_dumps({'phase': 'full_plan_source', 'core_reports': reports}))
        yield request_for_unit(db, dict(row), config, extract)


def dev_reuse_calls(db, config):
    """Read the 814 original S09 calls without editing their history or caches."""
    old = db.execute(
        'SELECT * FROM extraction_run WHERE extraction_run_id=?', (config['dev_extraction_run_id'],)
    ).fetchone()
    if (
        old is None
        or old['status'] != 'completed'
        or old['model'] != config['model']
        or old['config_version'] != config['extract_version']
        or old['config_sha256'] != config['extract_config_sha256']
        or old['sample_id'] != 'extract_v4'
        or old['stage'] != 'dev'
    ):
        raise ValueError('Frozen S09 dev extraction is missing or changed')
    result = {}
    for source in db.execute(
        "SELECT * FROM llm_call WHERE task_id='S09' AND prompt_version=? ORDER BY call_id",
        (config['extract_version'],),
    ):
        row = dict(source)
        payload = safe_data_path(row['request_cache_path']).read_bytes()
        if (
            hashlib.sha256(payload).hexdigest() != row['request_sha256']
            or len(payload) != row['request_byte_count']
        ):
            raise ValueError('Frozen S09 request cache differs')
        envelope = strict_json(payload.decode('utf8'))
        messages = envelope['request']['messages']
        if (
            row['model'] != config['model']
            or row['stage'] != 'dev'
            or row['status'] not in ('success', 'schema_error')
            or json.loads(row['parameters_json']) != config['parameters']
            or envelope['model'] != config['model']
            or envelope['parameters'] != config['parameters']
            or envelope['prompt_version'] != config['extract_version']
            or [entry['role'] for entry in messages] != ['system', 'user']
        ):
            raise ValueError('Frozen S09 dev request parameters differ')
        key = request_sha256({entry['role']: entry['content'] for entry in messages})
        if key in result:
            raise ValueError('Frozen S09 dev calls contain duplicate normalized prompts')
        result[key] = row
    if len(result) != config['expected']['dev_reused_requests']:
        raise ValueError('Frozen S09 dev call denominator differs')
    return result


def batch_line(request, config):
    key = request['request_sha256']
    body = {
        'model': config['model'],
        **config['parameters'],
        'messages': [
            {'role': role, 'content': request['messages'][role]} for role in ('system', 'user')
        ],
    }
    line = (
        strict_json_dumps(
            {
                'custom_id': 'req_' + key,
                'method': 'POST',
                'url': '/v1/chat/completions',
                'body': body,
            }
        )
        + '\n'
    ).encode('utf8')
    upper = request['measurements']['input_tokens_upper']
    if (
        len(line) >= config['max_request_bytes']
        or upper >= config['max_context_tokens']
        or upper + config['parameters']['max_completion_tokens'] > config['max_context_tokens']
    ):
        raise ValueError('Batch request exceeds approved byte/context limit')
    return line


def _file_hash(path):
    digest, size = hashlib.sha256(), 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def immutable_bytes(relative, payload):
    path = safe_data_path(relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError('Immutable Batch artifact differs: ' + relative)
        return
    with path.open('xb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _insert_or_compare(db, table, values, keys, *, stable=None):
    query = ' AND '.join(key + '=?' for key in keys)
    old = db.execute(
        f'SELECT * FROM {table} WHERE {query}', tuple(values[key] for key in keys)
    ).fetchone()
    if old is not None:
        if any(old[key] != values[key] for key in (stable or values)):
            raise ValueError('Prepared Batch row differs: ' + table)
        return
    db.execute(
        f'INSERT INTO {table}('
        + ','.join(values)
        + ') VALUES('
        + ','.join('?' for _ in values)
        + ')',
        tuple(values.values()),
    )


class ShardWriter:
    """One fresh temporary stream; immutable install and resumable row binding."""

    def __init__(self, db, run_id, config, config_sha, shard_id, phase):
        self.db, self.run_id, self.config, self.config_sha = db, run_id, config, config_sha
        self.shard_id, self.phase = shard_id, phase
        self.relative = f"{config['cache_prefix']}/{shard_id}/input.jsonl"
        self.path = safe_data_path(self.relative)
        self.temporary = safe_data_path('tmp') / ('S10_plan_' + uuid4().hex + '.jsonl')
        self.temporary.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.temporary.open('xb')
        self.items, self.size, self.tokens, self.digest = [], 0, 0, hashlib.sha256()

    def fits(self, line):
        return (
            len(self.items) < self.config['max_requests_per_shard']
            and self.size + len(line) <= self.config['max_shard_bytes']
        )

    def add(self, request, line):
        if not self.fits(line):
            raise ValueError('Batch shard exceeds approved limits')
        key = request['request_sha256']
        upper = request['measurements']['input_tokens_upper']
        self.items.append(
            {
                'batch_job_id': self.shard_id,
                'custom_id': 'req_' + key,
                'request_key': key,
                'request_sha256': hashlib.sha256(line).hexdigest(),
                'input_line_no': len(self.items) + 1,
                'input_byte_offset': self.size,
                'input_byte_length': len(line),
                'input_tokens_upper': upper,
            }
        )
        self.stream.write(line)
        self.digest.update(line)
        self.size += len(line)
        self.tokens += upper

    def finish(self):
        if not self.items:
            raise ValueError('Empty Batch shard')
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()
        expected = self.digest.hexdigest(), self.size
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            if _file_hash(self.path) != expected:
                raise ValueError('Immutable Batch input differs: ' + self.relative)
            self.temporary.unlink()
        else:
            self.temporary.rename(self.path)
        pricing = self.config['pricing']
        reserve = (
            Decimal(self.tokens) * Decimal(pricing['input_cny_per_million'])
            + Decimal(len(self.items) * self.config['output_token_reserve'])
            * Decimal(pricing['output_cny_per_million'])
        ) / Decimal(1000000)
        values = {
            'batch_job_id': self.shard_id,
            'extraction_run_id': self.config['extraction_run_id'],
            'run_id': self.run_id,
            'phase': self.phase,
            'model': self.config['model'],
            'parameters_json': strict_json_dumps(self.config['parameters']),
            'prompt_version': self.config['extract_version'],
            'pricing_json': strict_json_dumps(pricing),
            'config_sha256': self.config_sha,
            'request_count': len(self.items),
            'input_cache_path': self.relative,
            'input_sha256': expected[0],
            'input_byte_count': self.size,
            'input_tokens_upper': self.tokens,
            'reserve_cost_cny': str(reserve),
            'started_at': now(),
        }
        _insert_or_compare(
            self.db,
            'llm_batch_job',
            values,
            ['batch_job_id'],
            stable=[key for key in values if key not in ('run_id', 'started_at')],
        )
        for item in self.items:
            _insert_or_compare(self.db, 'llm_batch_item', item, ['batch_job_id', 'custom_id'])
        self.db.commit()
        return {
            key: values[key]
            for key in (
                'batch_job_id',
                'phase',
                'request_count',
                'input_cache_path',
                'input_sha256',
                'input_byte_count',
                'input_tokens_upper',
                'reserve_cost_cny',
            )
        }

    def close(self):
        if not self.stream.closed:
            self.stream.close()


def prepare_full(db, run_id, counts, config, config_sha, progress=print):
    """Deterministically plan every unique request without reading credentials."""
    expected = config['expected']
    pit_count = db.execute('SELECT count(*) FROM document_pit_version').fetchone()[0]
    if pit_count != expected['pit_versions']:
        raise ValueError('Frozen full PIT denominator differs')
    reused = dev_reuse_calls(db, config)
    gold = {
        r[0]
        for r in db.execute("SELECT unit_id FROM gold_sample_unit WHERE sample_id='extract_v4'")
    }
    scout_keys = set()
    for unit_id in sorted(gold):
        request = context_for_unit(db, unit_id, config)
        if not request['substantive'] or not set(json.loads(request['unit']['topics_json'])) & set(
            CORE_TOPICS
        ):
            raise ValueError('K0 scout includes a non-substantive/core unit')
        scout_keys.add(request['request_sha256'])
    if (
        len(gold) != expected['scout_requests']
        or len(scout_keys) != len(gold)
        or scout_keys & reused.keys()
    ):
        raise ValueError('K0 scout denominator/dedup/dev isolation differs')
    extraction = {
        'extraction_run_id': config['extraction_run_id'],
        'run_id': run_id,
        'sample_id': None,
        'config_version': config['extract_version'],
        'config_sha256': config['extract_config_sha256'],
        'parse_build_key': config['parse_build_key'],
        'stage': 'full',
        'model': config['model'],
        'status': 'planned',
        'parameters_json': strict_json_dumps(
            {
                'full_config_sha256': config_sha,
                'parameters': config['parameters'],
                'denominator': expected['unique_requests'],
            }
        ),
        'started_at': now(),
        'finished_at': None,
    }
    _insert_or_compare(
        db,
        'extraction_run',
        extraction,
        ['extraction_run_id'],
        stable=[
            key
            for key in extraction
            if key not in ('run_id', 'started_at', 'finished_at', 'status')
        ],
    )
    db.commit()
    seen, seen_dev, seen_gold, core_reports, substantive_reports = set(), set(), set(), set(), set()
    core_count = substantive_count = maximum_tokens = maximum_bytes = 0
    new_count, shards, writers = 0, [], []
    scout = ShardWriter(db, run_id, config, config_sha, 'scout_k0_200', 'scout')
    full = None
    writers.append(scout)
    try:
        for request in iter_full_units(db, config, progress):
            unit = request['unit']
            core_count += 1
            core_reports.add(unit['announcement_id'])
            if not request['substantive']:
                continue
            substantive_count += 1
            substantive_reports.add(unit['announcement_id'])
            key = request['request_sha256']
            old_call = reused.get(key)
            unit_values = {
                'extraction_run_id': config['extraction_run_id'],
                'unit_id': unit['unit_id'],
                'announcement_id': unit['announcement_id'],
                'request_key': key,
                'llm_call_id': old_call['call_id'] if old_call else None,
                'reused_from_dev': int(old_call is not None),
                'call_status': 'planned',
                'valid_fact_count': 0,
                'rejected_fact_count': 0,
            }
            _insert_or_compare(
                db,
                'extraction_unit_status',
                unit_values,
                ['extraction_run_id', 'unit_id'],
                stable=[
                    'extraction_run_id',
                    'unit_id',
                    'announcement_id',
                    'request_key',
                    'reused_from_dev',
                ]
                + (['llm_call_id'] if old_call else []),
            )
            if unit['unit_id'] in gold:
                seen_gold.add(unit['unit_id'])
            if key in seen:
                continue
            seen.add(key)
            line = batch_line(request, config)
            maximum_tokens = max(maximum_tokens, request['measurements']['input_tokens_upper'])
            maximum_bytes = max(maximum_bytes, len(line))
            if old_call:
                seen_dev.add(key)
                continue
            new_count += 1
            if key in scout_keys:
                scout.add(request, line)
                continue
            if full is not None and not full.fits(line):
                shards.append(full.finish())
                if progress is not None:
                    progress(strict_json_dumps({'phase': 'full_plan_shard', **shards[-1]}))
                full = None
            if full is None:
                full = ShardWriter(
                    db, run_id, config, config_sha, f'shard_{len(shards) + 1:03d}', 'full'
                )
                writers.append(full)
            full.add(request, line)
        if full is not None:
            shards.append(full.finish())
        scout_summary = scout.finish()
    except BaseException:
        db.rollback()
        raise
    finally:
        for writer in writers:
            writer.close()
    if (
        core_count != expected['core_units']
        or len(seen) != expected['unique_requests']
        or len(seen_dev) != expected['dev_reused_requests']
        or new_count != expected['new_requests']
        or scout_summary['request_count'] != expected['scout_requests']
        or seen_gold != gold
        or sum(row['request_count'] for row in shards) != expected['remaining_requests']
    ):
        raise ValueError('Frozen full extraction request/unit denominator differs')
    zero_units = [
        r[0]
        for r in db.execute('''SELECT v.announcement_id FROM document_pit_version v
        WHERE NOT EXISTS(SELECT 1 FROM text_unit u WHERE u.announcement_id=v.announcement_id)
        ORDER BY v.announcement_id''')
    ]
    plan = {
        'version': config['version'],
        'extraction_run_id': config['extraction_run_id'],
        'config_sha256': config_sha,
        'extract_config_sha256': config['extract_config_sha256'],
        'pit_versions': pit_count,
        'core_units': core_count,
        'core_reports': len(core_reports),
        'substantive_units': substantive_count,
        'substantive_reports': len(substantive_reports),
        'unique_requests': len(seen),
        'dev_reused_requests': len(seen_dev),
        'new_requests': new_count,
        'scout_requests': len(scout_keys),
        'remaining_requests': new_count - len(scout_keys),
        'zero_unit_announcements': zero_units,
        'max_input_tokens_upper': maximum_tokens,
        'max_input_line_bytes': maximum_bytes,
        'shards': [scout_summary, *shards],
        'normalized_request_keys_sha256': hashlib.sha256(
            ('\n'.join(sorted(seen)) + '\n').encode('ascii')
        ).hexdigest(),
        'external_calls': 0,
        'new_cost_cny': '0.00',
        'human_gold_gate_waived': True,
    }
    immutable_bytes(
        config['output_root'] + '/plan.json', (strict_json_dumps(plan) + '\n').encode('utf8')
    )
    counts.update(plan)
    counts.update(input_units=core_count, output_units=substantive_count, output_calls=0)
    return plan
