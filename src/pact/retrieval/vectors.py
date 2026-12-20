"""Verify embedding segments and serve the local dense vector index."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np

from pact.assets import _safe_path
from pact.retrieval.embeddings import effective_segment_sql, validate_amendment
from pact.retrieval.safety import check_input_path, embedding_runtime_guard
from pact.serialization import strict_json_dumps
from pact.storage import _file_record, data_root

INDEX_VERSION = 'embed_v1_dense_index_v1'


AGGREGATION = 'L2(sum(provider_raw_vector_i * UTF8_bytes_i) / sum(UTF8_bytes_i)); float64 accumulation, float32 output'


FILES = ('segment_sha256.npy', 'original_sha256.npy', 'vectors_f32.npy', 'original_vectors_f32.npy')


NORM_TOLERANCE = 1e-5


BLOCK_ROWS = 4096


def _sha(value):
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value):
        raise ValueError('Dense index requires lowercase SHA256 identifiers')
    return value


def _positive(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError('Dense plan requires a positive integer: ' + label)
    return value


def _load_plans(config):
    root = data_root()
    plan_path = _safe_path(root, config['embedding_plan_relpath'])
    reserve_path = _safe_path(root, config['reserve_plan_relpath'])
    check_input_path([plan_path, reserve_path])
    plan_record, reserve_record = _file_record(plan_path), _file_record(reserve_path)
    if plan_record['sha256'] != config['embedding_plan_sha256']:
        raise ValueError('Frozen S11 embedding plan changed')
    with plan_path.open('r', encoding='utf8') as stream:
        plan = json.load(stream)
    with reserve_path.open('r', encoding='utf8') as stream:
        reserve = json.load(stream)
    if (
        reserve.get('version') != config['embedding_version'] + '_reserve'
        or reserve.get('source_plan_sha256') != plan_record['sha256']
    ):
        raise ValueError('Reserve supplement does not bind the frozen S11 plan')
    # The historical note is omitted from the release. Still verify its exact UTF-8 digest.
    authorization = reserve.get('authorization')
    if (
        not isinstance(authorization, str)
        or hashlib.sha256(authorization.encode()).hexdigest()
        != '04cdb3abc3f63a2f5e4ca1671b040c3ec48319386d444dede4c1c4c71564e37c'
    ):
        raise ValueError('Reserve supplement authorization differs from frozen configuration')
    if (
        plan['model'] != config['embedding_model']
        or plan['dimensions'] != config['embedding_dimensions']
        or plan['unique_original_texts'] != config['original_plan_originals']
        or plan['unique_api_input_segments'] != config['original_plan_segments']
    ):
        raise ValueError('Frozen plan model, dimensions or denominators differ')
    records = plan['originals'] + reserve['originals']
    del plan
    original_map, segment_map = {}, {}
    for original in records:
        identity = _sha(original['sha256'])
        if identity in original_map:
            raise ValueError('Original digest occurs twice across the frozen plans')
        original_map[identity] = original
        byte_count = _positive(original['utf8_bytes'], 'original utf8_bytes')
        characters = _positive(original['characters'], 'original characters')
        segments = original['segments']
        if not isinstance(segments, list) or not segments:
            raise ValueError('Original text has no embedding segments')
        end, total_bytes = 0, 0
        for segment in segments:
            digest = _sha(segment['sha256'])
            size = _positive(segment['utf8_bytes'], 'segment utf8_bytes')
            count = _positive(segment['characters'], 'segment characters')
            if segment['char_start'] != end or segment['char_end'] - end != count:
                raise ValueError('Original segment character ranges are not contiguous')
            if size > config['embedding_segment_max_bytes']:
                raise ValueError('Frozen segment exceeds the approved byte boundary')
            end, total_bytes = segment['char_end'], total_bytes + size
            previous = segment_map.setdefault(digest, (size, count))
            if previous != (size, count):
                raise ValueError('Equal segment hashes have inconsistent source lengths')
        if end != characters or total_bytes != byte_count:
            raise ValueError('Original segment lengths do not reconstruct its source')
        if len(segments) == 1 and segments[0]['sha256'] != identity:
            raise ValueError('A single-segment original must preserve its source SHA256')
    originals = [original_map[key] for key in sorted(original_map)]
    multis = sum(len(row['segments']) > 1 for row in originals)
    if (
        len(originals) != config['expected_originals']
        or len(segment_map) != config['expected_segments']
        or multis != config['expected_multisegment_originals']
        or sum(size for size, _ in segment_map.values()) != config['expected_utf8_bytes']
    ):
        raise ValueError('Combined main/reserve embedding plan denominators differ')
    if len(reserve['originals']) != config['expected_reserve_segments']:
        raise ValueError('Reserve supplement denominator differs')
    if (
        sum(row['utf8_bytes'] for row in reserve['originals'])
        != config['expected_reserve_utf8_bytes']
    ):
        raise ValueError('Reserve supplement byte denominator differs')
    for original in reserve['originals']:
        text = original.get('text')
        if (
            not isinstance(text, str)
            or hashlib.sha256(text.encode('utf8')).hexdigest() != original['sha256']
            or len(original['segments']) != 1
            or original['source_category'] != 'queries_reserve_21'
        ):
            raise ValueError('Reserve query text does not reconstruct its frozen single segment')
    return (
        originals,
        segment_map,
        {'plan': plan_record, 'reserve_plan': reserve_record, 'multisegment_originals': multis},
    )


LEDGER_COLUMNS = (
    'segment_sha256',
    'text',
    'utf8_bytes',
    'characters',
    'request_sha256',
    'status',
    'model',
    'dimensions',
    'http_status',
    'cache_relpath',
    'raw_sha256',
    'gz_sha256',
    'raw_byte_count',
    'gz_byte_count',
    'output_byte_offset',
    'output_byte_length',
    'output_line_sha256',
    'vector_norm',
)


def _ledger_binding(db, config, segments):
    version = config['embedding_version']
    row = db.execute('SELECT * FROM embedding_run WHERE version=?', (version,)).fetchone()
    if row is None:
        raise ValueError('Embedding preparation ledger is missing')
    run = dict(row)
    amended = config.get('version') == 'retrieval_v2' or 'parent_config_sha256' in config
    parent_sha = config['parent_config_sha256'] if amended else config['config_sha256']
    if run['config_sha256'] != parent_sha:
        raise ValueError(
            'Embedding run configuration SHA256 differs from the frozen index configuration'
        )
    amendment = validate_amendment(db, config, required=True) if amended else None
    if any(
        run[key] != config[config_key]
        for key, config_key in (
            ('model', 'embedding_model'),
            ('dimensions', 'embedding_dimensions'),
            ('expected_segments', 'expected_segments'),
            ('expected_originals', 'expected_originals'),
            ('expected_utf8_bytes', 'expected_utf8_bytes'),
        )
    ):
        raise ValueError('Embedding run differs from the frozen index configuration')
    digest, count, files = hashlib.sha256(), 0, {}
    columns = {row[1] for row in db.execute('PRAGMA table_info(embedding_segment)')}
    has_usage = {'prompt_tokens', 'total_tokens'} <= columns
    if amended and not has_usage:
        raise ValueError('Amended dense input requires original usage fields')
    usage_columns = ',prompt_tokens,total_tokens' if has_usage else ''
    sql = (
        'SELECT '
        + ','.join(LEDGER_COLUMNS)
        + usage_columns
        + ',effective_status,effective_vector_norm FROM ('
        + effective_segment_sql(config)
        + ') WHERE version=? ORDER BY segment_sha256'
    )
    for row in db.execute(sql, (version,)):
        item = dict(row)
        effective_status = item.pop('effective_status')
        effective_norm = item.pop('effective_vector_norm')
        identity = item['segment_sha256']
        source = segments.get(identity)
        text = item.pop('text')
        if (
            source is None
            or effective_status != 'success'
            or item['http_status'] != 200
            or item['model'] != config['embedding_model']
            or item['dimensions'] != config['embedding_dimensions']
        ):
            raise ValueError('Every planned segment must have one successful bound embedding')
        if (
            not isinstance(text, str)
            or hashlib.sha256(text.encode('utf8')).hexdigest() != identity
            or (len(text.encode('utf8')), len(text)) != source
            or (item['utf8_bytes'], item['characters']) != source
        ):
            raise ValueError('Embedding ledger source text differs from the frozen plan')
        if has_usage:
            incoming, total = item.pop('prompt_tokens'), item.pop('total_tokens')
            if (
                type(incoming) is not int
                or type(total) is not int
                or not 1 <= incoming <= 8192
                or incoming != total
            ):
                raise ValueError(
                    'Embedding usage violates the global 8192-token bound or accounting'
                )
            if amended and incoming > min(
                8192, item['utf8_bytes'] + config['usage_token_overhead']
            ):
                raise ValueError('Embedding usage exceeds the amended UTF-8 token bound')
            if amended:
                item.update(prompt_tokens=incoming, total_tokens=total)
        _sha(item['request_sha256'])
        for key in ('raw_sha256', 'gz_sha256', 'output_line_sha256'):
            _sha(item[key])
        for key in ('raw_byte_count', 'gz_byte_count', 'output_byte_length'):
            _positive(item[key], key)
        offset = item['output_byte_offset']
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError('Embedding output offset must be a nonnegative integer')
        norm = effective_norm
        if not isinstance(norm, (int, float)) or not math.isfinite(norm) or norm <= 0:
            raise ValueError('Embedding ledger contains an invalid provider norm')
        relative = item['cache_relpath']
        if not isinstance(relative, str) or not relative.endswith('.jsonl.gz'):
            raise ValueError('Embedding cache must be a deterministic JSONL gzip')
        path = _safe_path(data_root(), relative)
        if not path.is_relative_to(_safe_path(data_root(), config['cache_root'])):
            raise ValueError('Embedding response cache is outside the approved prefix')
        record = {
            key: item[key] for key in ('raw_sha256', 'gz_sha256', 'raw_byte_count', 'gz_byte_count')
        }
        if files.setdefault(relative, record) != record:
            raise ValueError('Segments disagree about their shared cache file hashes')
        if amended:
            item.update(effective_status=effective_status, effective_vector_norm=effective_norm)
        digest.update((strict_json_dumps(item) + '\n').encode('utf8'))
        count += 1
    if count != len(segments):
        raise ValueError('Successful embedding ledger does not cover the exact segment denominator')
    for relative, expected in files.items():
        if _file_record(_safe_path(data_root(), relative)) != {
            'sha256': expected['gz_sha256'],
            'size_bytes': expected['gz_byte_count'],
        }:
            raise ValueError('Compressed embedding cache hash or byte count changed')
    if amended:
        digest.update((strict_json_dumps(amendment) + '\n').encode('utf8'))
    result = {
        'ledger_sha256': digest.hexdigest(),
        'config_sha256': config['config_sha256'],
        'files': files,
        'segment_count': count,
    }
    if amended:
        result.update(parent_config_sha256=parent_sha, amendment=amendment)
    return result


def _unit(vector):
    value = np.asarray(vector, dtype=np.float64)
    if value.ndim != 1 or not np.isfinite(value).all():
        raise ValueError('Provider vector contains invalid dimensions or nonfinite values')
    norm = float(np.linalg.norm(value))
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError('Provider or merged vector has no finite nonzero norm')
    unit = (value / norm).astype(np.float32)
    error = abs(float(np.linalg.norm(unit.astype(np.float64))) - 1.0)
    if not math.isfinite(error) or error >= NORM_TOLERANCE:
        raise ValueError('Float32 unit vector violates the frozen norm tolerance')
    return unit, norm


def _position(hashes, identity):
    encoded = _sha(identity).encode('ascii')
    index = int(np.searchsorted(hashes, encoded))
    if index == len(hashes) or hashes[index] != encoded:
        raise KeyError('Dense index is missing a required SHA256: ' + identity)
    return index


def _vector_from_response(line, dimensions):
    try:
        value = json.loads(line)
        response = value['response']
        body = response['body']
        rows = body['data']
        if (
            response['status_code'] != 200
            or value.get('error') is not None
            or not isinstance(rows, list)
            or len(rows) != 1
            or rows[0].get('index') != 0
        ):
            raise ValueError('Unsuccessful or multiple-vector cached embedding response')
        vector = rows[0]['embedding']
        if (
            not isinstance(vector, list)
            or len(vector) != dimensions
            or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in vector)
        ):
            raise ValueError('Cached embedding vector shape or scalar type differs')
        identity = value['custom_id']
        if not isinstance(identity, str) or not identity.startswith('seg_'):
            raise ValueError('Cached response has no exact segment custom_id')
        return _sha(identity[4:]), np.asarray(vector, dtype=np.float64)
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError('Malformed cached embedding Batch response') from error


def _close_arrays(arrays):
    for array in arrays:
        if isinstance(array, np.memmap) and getattr(array, '_mmap', None) is not None:
            array.flush()
            array._mmap.close()


def _validate_vectors(array, dimensions):
    if array.dtype != np.dtype('float32') or array.ndim != 2 or array.shape[1] != dimensions:
        raise ValueError('Dense index has an unexpected vector dtype or shape')
    maximum = 0.0
    for start in range(0, len(array), BLOCK_ROWS):
        block = np.asarray(array[start : start + BLOCK_ROWS], dtype=np.float64)
        if not np.isfinite(block).all():
            raise ValueError('Dense index contains NaN or Inf')
        error = np.abs(np.linalg.norm(block, axis=1) - 1.0)
        maximum = max(maximum, float(error.max(initial=0)))
    if maximum >= NORM_TOLERANCE:
        raise ValueError('Dense index unit norm error is not below 1e-5')
    return maximum


def _assemble(db, stage, originals, segments, ledger, config, *, progress):
    dimensions = config['embedding_dimensions']
    arrays = []
    try:
        segment_ids = np.lib.format.open_memmap(
            stage / FILES[0], mode='w+', dtype='S64', shape=(len(segments),)
        )
        arrays.append(segment_ids)
        segment_ids[:] = [key.encode('ascii') for key in sorted(segments)]
        original_ids = np.lib.format.open_memmap(
            stage / FILES[1], mode='w+', dtype='S64', shape=(len(originals),)
        )
        arrays.append(original_ids)
        original_ids[:] = [row['sha256'].encode('ascii') for row in originals]
        vectors = np.lib.format.open_memmap(
            stage / FILES[2], mode='w+', dtype=np.float32, shape=(len(segments), dimensions)
        )
        arrays.append(vectors)
        original_vectors = np.lib.format.open_memmap(
            stage / FILES[3], mode='w+', dtype=np.float32, shape=(len(originals), dimensions)
        )
        arrays.append(original_vectors)
        segment_seen, original_seen = (
            np.zeros(len(segments), dtype=bool),
            np.zeros(len(originals), dtype=bool),
        )
        multi_ids, inverse, weights = [], {}, []
        for index, original in enumerate(originals):
            if len(original['segments']) > 1:
                slot = len(multi_ids)
                multi_ids.append(index)
                weights.append(original['utf8_bytes'])
                for segment in original['segments']:
                    inverse.setdefault(segment['sha256'], []).append((slot, segment['utf8_bytes']))
        accumulators = np.zeros((len(multi_ids), dimensions), dtype=np.float64)
        count, multi_sources = 0, {}
        for relative, expected in sorted(ledger['files'].items()):
            path = _safe_path(data_root(), relative)
            actual = _file_record(path)
            if actual != {'sha256': expected['gz_sha256'], 'size_bytes': expected['gz_byte_count']}:
                raise ValueError('Compressed embedding cache hash or byte count changed')
            with path.open('rb') as handle:
                header = handle.read(10)
            if len(header) != 10 or header[:4] != b'\x1f\x8b\x08\x00' or header[4:8] != bytes(4):
                raise ValueError(
                    'Embedding gzip header is not deterministic mtime=0 without filename'
                )
            rows = {
                row['segment_sha256']: dict(row)
                for row in db.execute(
                    'SELECT segment_sha256,output_byte_offset,output_byte_length,output_line_sha256,'
                    'effective_vector_norm AS vector_norm FROM ('
                    + effective_segment_sql(config)
                    + ') WHERE version=? AND cache_relpath=?',
                    (config['embedding_version'], relative),
                )
            }
            raw_digest, offset, seen_file = hashlib.sha256(), 0, set()
            with gzip.open(path, 'rb') as stream:
                for line in stream:
                    raw_digest.update(line)
                    identity, raw_vector = _vector_from_response(line, dimensions)
                    record = rows.get(identity)
                    if record is None or identity in seen_file:
                        raise ValueError('Cached Batch line is unknown or duplicated in its ledger')
                    if (
                        record['output_byte_offset'] != offset
                        or record['output_byte_length'] != len(line)
                        or record['output_line_sha256'] != hashlib.sha256(line).hexdigest()
                    ):
                        raise ValueError('Embedding raw line offset, byte count or SHA256 differs')
                    index = _position(segment_ids, identity)
                    if segment_seen[index]:
                        raise ValueError('Segment response occurs more than once across caches')
                    unit, raw_norm = _unit(raw_vector)
                    if not math.isclose(
                        raw_norm, record['vector_norm'], rel_tol=1e-7, abs_tol=1e-10
                    ):
                        raise ValueError('Provider vector norm differs from its accepted ledger')
                    vectors[index] = unit
                    segment_seen[index] = True
                    original_index = int(np.searchsorted(original_ids, identity.encode('ascii')))
                    if original_index < len(original_ids) and original_ids[
                        original_index
                    ] == identity.encode('ascii'):
                        if len(originals[original_index]['segments']) != 1:
                            raise ValueError(
                                'A segmented original unexpectedly equals one proper segment'
                            )
                        original_vectors[original_index] = unit
                        original_seen[original_index] = True
                    for slot, byte_count in inverse.get(identity, ()):
                        accumulators[slot] += raw_vector * byte_count
                    if identity in inverse:
                        multi_sources[identity] = dict(record, cache_relpath=relative)
                    seen_file.add(identity)
                    offset += len(line)
                    count += 1
            if (
                seen_file != rows.keys()
                or offset != expected['raw_byte_count']
                or raw_digest.hexdigest() != expected['raw_sha256']
            ):
                raise ValueError('Decompressed embedding cache inventory/hash/length differs')
            if progress:
                progress(f'S12 dense index: {count}/{len(segments)} segment vectors assembled')
        if not segment_seen.all():
            raise ValueError('Dense index is missing segment vectors')
        for slot, index in enumerate(multi_ids):
            original_vectors[index], _ = _unit(accumulators[slot] / weights[slot])
            original_seen[index] = True
        if not original_seen.all():
            raise ValueError('Dense index is missing original vectors')
        return (
            {
                'segment_max_unit_norm_error': _validate_vectors(vectors, dimensions),
                'original_max_unit_norm_error': _validate_vectors(original_vectors, dimensions),
                'multisegment_originals_verified': len(multi_ids),
                'multisegment_originals_denominator': len(multi_ids),
                'segment_vectors': count,
                'original_vectors': len(originals),
            },
            multi_sources,
        )
    finally:
        _close_arrays(arrays)


def build_dense_index(db, run_id, counts, config, *, progress=print):
    """Stream approved gzip once each; no API calls, retries or database writes."""
    with embedding_runtime_guard():
        originals, segments, source = _load_plans(config)
        ledger = _ledger_binding(db, config, segments)
        binding = {
            'version': INDEX_VERSION,
            'embedding_version': config['embedding_version'],
            'model': config['embedding_model'],
            'dimensions': config['embedding_dimensions'],
            'config_sha256': ledger['config_sha256'],
            'ledger_sha256': ledger['ledger_sha256'],
            'source': source,
            'segment_count': len(segments),
            'original_count': len(originals),
            'aggregation': AGGREGATION,
        }
        if 'amendment' in ledger:
            binding.update(
                parent_config_sha256=ledger['parent_config_sha256'], amendment=ledger['amendment']
            )
        destination = _safe_path(data_root(), config['dense_output_root'])
        if destination.exists():
            with DenseIndex(destination) as index:
                if (
                    index.metadata['binding'] != binding
                    or index.metadata['cache_files'] != ledger['files']
                    or index.metadata['multisegment_originals'] != _multi_originals(originals)
                ):
                    raise ValueError('Existing immutable dense index binds different inputs')
                verification = _verify_multisegment(index)
                result = dict(
                    index.metadata['validation'],
                    **verification,
                    existing=True,
                    metadata_sha256=_file_record(destination / 'metadata.json')['sha256'],
                )
        else:
            temporary = _safe_path(data_root(), 'tmp')
            temporary.mkdir(parents=True, exist_ok=True)
            stage = temporary / ('S12_dense_' + uuid4().hex)
            stage.mkdir()
            try:
                validation, multi_sources = _assemble(
                    db, stage, originals, segments, ledger, config, progress=progress
                )
                files = {name: _file_record(stage / name) for name in FILES}
                metadata = {
                    'binding': binding,
                    'validation': validation,
                    'files': files,
                    'multisegment_originals': _multi_originals(originals),
                    'multisegment_sources': multi_sources,
                    'cache_files': ledger['files'],
                }
                payload = (strict_json_dumps(metadata) + '\n').encode('utf8')
                with (stage / 'metadata.json').open('xb') as stream:
                    stream.write(payload)
                destination.parent.mkdir(parents=True, exist_ok=True)
                stage.rename(destination)
                result = dict(
                    validation, existing=False, metadata_sha256=hashlib.sha256(payload).hexdigest()
                )
            finally:
                if stage.exists():
                    if (
                        stage.is_symlink()
                        or stage.is_junction()
                        or stage.resolve().parent != temporary.resolve()
                    ):
                        raise ValueError('Refusing unsafe dense-index temporary cleanup')
                    shutil.rmtree(stage)
        counts.update(result, network_calls=0, paid_calls=0, new_cost_cny='0.00')
        return result


class DenseIndex:
    """Read-only exact cosine scores for a caller-supplied PIT candidate list.

    There is deliberately no global top-k API: candidates must be selected as
    of the query cutoff before scoring. Missing identifiers fail locally.
    """

    def __init__(self, rootpath):
        self.root = Path(rootpath)
        check_input_path(self.root)
        self._arrays = []
        try:
            with _safe_path(self.root, 'metadata.json').open('r', encoding='utf8') as stream:
                self.metadata = json.load(stream)
            if self.metadata['binding']['version'] != INDEX_VERSION:
                raise ValueError('Dense index metadata version is unsupported')
            if self.metadata['binding']['aggregation'] != AGGREGATION:
                raise ValueError('Dense original aggregation formula differs')
            if set(self.metadata['files']) != set(FILES):
                raise ValueError('Dense index file inventory differs')
            if {path.name for path in self.root.iterdir()} != {*FILES, 'metadata.json'}:
                raise ValueError('Dense index contains missing or unregistered artifacts')
            for name in FILES:
                path = _safe_path(self.root, name)
                if _file_record(path) != self.metadata['files'][name]:
                    raise ValueError('Immutable dense index file changed: ' + name)
                self._arrays.append(np.load(path, mmap_mode='r', allow_pickle=False))
            (
                self.segment_sha256s,
                self.original_sha256s,
                self.segment_vectors,
                self.original_vectors,
            ) = self._arrays
            binding = self.metadata['binding']
            for hashes, size in (
                (self.segment_sha256s, binding['segment_count']),
                (self.original_sha256s, binding['original_count']),
            ):
                if hashes.dtype != np.dtype('S64') or hashes.ndim != 1 or len(hashes) != size:
                    raise ValueError('Dense index SHA256 mapping shape or dtype differs')
                for start in range(0, max(0, size - 1), BLOCK_ROWS):
                    end = min(size - 1, start + BLOCK_ROWS)
                    if np.any(hashes[start:end] >= hashes[start + 1 : end + 1]):
                        raise ValueError('Dense index SHA256 mappings are not sorted and unique')
            self.norm_errors = []
            for vectors, size in (
                (self.segment_vectors, binding['segment_count']),
                (self.original_vectors, binding['original_count']),
            ):
                if len(vectors) != size:
                    raise ValueError('Dense index vector count differs from SHA256 mappings')
                self.norm_errors.append(_validate_vectors(vectors, binding['dimensions']))
        except BaseException:
            self.close()
            raise

    def cache_positions(self):
        """Optional in-memory lookup for repeated audits of the same read-only arrays."""
        self._positions = {
            bytes(key).decode('ascii'): i for i, key in enumerate(self.original_sha256s)
        }
        if len(self._positions) != len(self.original_sha256s):
            raise ValueError('Duplicate original SHA256')

    def score_many(self, query_sha256, original_sha256s):
        query_index = _position(self.original_sha256s, query_sha256)
        query = np.asarray(self.original_vectors[query_index], dtype=np.float64)
        identities = list(original_sha256s)
        lookup = getattr(self, '_positions', None)
        if lookup is None:
            positions = [_position(self.original_sha256s, value) for value in identities]
        else:
            positions = [
                lookup[v]
                if isinstance(v, str) and v in lookup
                else _position(self.original_sha256s, v)
                for v in identities
            ]
        result = np.empty(len(positions), dtype=np.float64)
        for start in range(0, len(positions), BLOCK_ROWS):
            block = np.asarray(
                self.original_vectors[positions[start : start + BLOCK_ROWS]], dtype=np.float64
            )
            result[start : start + len(block)] = block @ query
        if not np.isfinite(result).all():
            raise ValueError('Dense cosine scores contain nonfinite values')
        return result

    def close(self):
        _close_arrays(self._arrays)
        self._arrays = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _multi_originals(originals):
    return [
        {
            'sha256': row['sha256'],
            'utf8_bytes': row['utf8_bytes'],
            'segments': [
                {'sha256': part['sha256'], 'utf8_bytes': part['utf8_bytes']}
                for part in row['segments']
            ],
        }
        for row in originals
        if len(row['segments']) > 1
    ]


def _verify_multisegment(index):
    """Independently recompute every multi-segment original from raw cache lines.

    Only the few needed vectors are parsed and held in memory. Each involved
    gzip is decompressed once in streaming order, and all its raw bytes are
    hashed even when the line is unrelated to a multi-segment original.
    """
    metadata = index.metadata
    originals, sources = metadata['multisegment_originals'], metadata['multisegment_sources']
    denominator = metadata['binding']['source']['multisegment_originals']
    if len(originals) != denominator or len({row['sha256'] for row in originals}) != denominator:
        raise ValueError('Multi-segment original audit denominator differs')
    required = {part['sha256'] for row in originals for part in row['segments']}
    if required != sources.keys():
        raise ValueError('Multi-segment source closure differs')
    grouped = {}
    for identity, source in sources.items():
        _sha(identity)
        grouped.setdefault(source['cache_relpath'], {})[identity] = source
    raw_vectors = {}
    dimensions = metadata['binding']['dimensions']
    for relative, wanted in sorted(grouped.items()):
        expected = metadata['cache_files'][relative]
        path = _safe_path(data_root(), relative)
        if _file_record(path) != {
            'sha256': expected['gz_sha256'],
            'size_bytes': expected['gz_byte_count'],
        }:
            raise ValueError('Multi-segment gzip source hash or length changed')
        offsets = {row['output_byte_offset']: identity for identity, row in wanted.items()}
        if len(offsets) != len(wanted):
            raise ValueError('Multi-segment source offsets are not unique')
        digest, offset, found = hashlib.sha256(), 0, set()
        with gzip.open(path, 'rb') as stream:
            for line in stream:
                digest.update(line)
                identity = offsets.get(offset)
                if identity is not None:
                    source = wanted[identity]
                    if (
                        len(line) != source['output_byte_length']
                        or hashlib.sha256(line).hexdigest() != source['output_line_sha256']
                    ):
                        raise ValueError('Multi-segment raw line binding changed')
                    actual_identity, vector = _vector_from_response(line, dimensions)
                    if actual_identity != identity:
                        raise ValueError('Multi-segment raw custom_id differs')
                    unit, norm = _unit(vector)
                    if not math.isclose(norm, source['vector_norm'], rel_tol=1e-7, abs_tol=1e-10):
                        raise ValueError('Multi-segment provider norm differs')
                    segment_position = _position(index.segment_sha256s, identity)
                    if not np.array_equal(unit, index.segment_vectors[segment_position]):
                        raise ValueError(
                            'Segment search vector differs from raw provider normalization'
                        )
                    raw_vectors[identity] = vector
                    found.add(identity)
                offset += len(line)
        if (
            found != wanted.keys()
            or offset != expected['raw_byte_count']
            or digest.hexdigest() != expected['raw_sha256']
        ):
            raise ValueError('Multi-segment raw cache closure/hash/length differs')
    maximum_error = 0.0
    for original in originals:
        if len(original['segments']) <= 1:
            raise ValueError('Multi-segment audit contains a single-segment original')
        total = sum(
            _positive(part['utf8_bytes'], 'audit segment bytes') for part in original['segments']
        )
        if total != original['utf8_bytes']:
            raise ValueError('Multi-segment audit byte weights differ from its original')
        weighted = np.zeros(dimensions, dtype=np.float64)
        for part in original['segments']:
            weighted += raw_vectors[part['sha256']] * part['utf8_bytes']
        expected, _ = _unit(weighted / total)
        position = _position(index.original_sha256s, original['sha256'])
        error = float(
            np.max(np.abs(index.original_vectors[position].astype(np.float64) - expected))
        )
        maximum_error = max(maximum_error, error)
        if error >= 1e-6:
            raise ValueError(
                'Original vector differs from independently recomputed raw byte-weighted mean'
            )
    return {
        'multisegment_originals_recomputed': len(originals),
        'multisegment_originals_denominator': denominator,
        'multisegment_max_recompute_error': maximum_error,
    }
