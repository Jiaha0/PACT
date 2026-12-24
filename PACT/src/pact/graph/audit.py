"""Restrict graph inputs to admissible sources and verify eligible-pool records."""

from __future__ import annotations

import hashlib
import os
import posixpath
from pathlib import Path, PurePosixPath

import pyarrow.parquet as pq

from pact.storage import data_root


def check_input_path(value, *, backup=False):
    """Deny credentials and every answer-side artifact except eligible pools.

    Backup's narrowly approved exception is opaque copying/hashing only; it
    does not apply to graph, retrieval, audit or eligible-pool operations.
    """
    if isinstance(value, int) or value is None:
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            check_input_path(item, backup=backup)
        return
    try:
        raw = os.fsdecode(os.fspath(value))
    except TypeError:
        return
    if raw.startswith('file:'):
        from urllib.parse import unquote, urlparse

        raw = unquote(urlparse(raw).path)
    raw_parts = tuple(part.casefold() for part in raw.replace('\\', '/').split('/'))
    if any(part.split(':', 1)[0].rstrip(' .') == '.env' for part in raw_parts):
        raise PermissionError('S11 credential file access is forbidden')
    candidates = [posixpath.normpath(raw.replace('\\', '/'))]
    try:
        candidates.append(str(Path(raw).resolve(strict=False)).replace('\\', '/'))
    except (OSError, ValueError):
        pass
    for candidate in candidates:
        parts = tuple(part.casefold() for part in candidate.split('/'))
        if any(part.split(':', 1)[0].rstrip(' .') == '.env' for part in parts):
            raise PermissionError('S11 credential file access is forbidden')
        if not backup:
            for index in range(len(parts) - 1):
                if parts[index : index + 2] == ('derived', 'answers'):
                    tail = parts[index + 2 :]
                    if len(tail) < 3 or tail[1] != 'eligible_pools':
                        raise PermissionError('S11 permits only the eligible-pool answer interface')


def _file_hash(path):
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def load_eligible_pool(db, question_id, root=None):
    """Read exactly security_id/code from the isolated pre-existing pool API."""
    row = db.execute(
        '''SELECT pool_relpath,pool_sha256 FROM answer_question_manifest
          WHERE build_key='S06_answers_v2' AND question_id=? AND window_code='A60' ''',
        (question_id,),
    ).fetchone()
    if row is None:
        return {
            'status': 'missing_manifest',
            'records': [],
            'pool_relpath': None,
            'pool_sha256': None,
        }
    relative, digest = row
    if relative is None:
        return {'status': 'missing_pool', 'records': [], 'pool_relpath': None, 'pool_sha256': None}
    parts = PurePosixPath(relative.replace('\\', '/')).parts
    if (
        len(parts) != 7
        or parts[:4] != ('derived', 'answers', 'answers_v2', 'eligible_pools')
        or any(part in ('..', '.') or ':' in part for part in parts)
        or not parts[-1].endswith('.parquet')
        or parts[4] not in ('main', 'reserve')
        or parts[5] != 'A60'
        or parts[-1] != question_id + '.parquet'
    ):
        raise PermissionError('Only the exact immutable A60 eligible pool is an audit input')
    root = (root or data_root()).resolve()
    pool_root = (root / 'derived' / 'answers' / 'answers_v2' / 'eligible_pools').resolve()
    path = root.joinpath(*parts).resolve()
    if not path.is_relative_to(pool_root):
        raise PermissionError('Eligible-pool path escaped its allowed subtree')
    check_input_path(path)
    if not path.is_file():
        return {
            'status': 'missing_file',
            'records': [],
            'pool_relpath': relative,
            'pool_sha256': digest,
        }
    if _file_hash(path)[0] != digest:
        raise ValueError('Eligible-pool hash differs from immutable manifest')
    table = pq.read_table(path, columns=['security_id', 'code'])
    records = table.to_pylist()
    if len({row['security_id'] for row in records}) != len(records):
        raise ValueError('Eligible pool contains duplicate stable security IDs')
    for record in records:
        if any(
            not isinstance(record[key], str) or len(record[key]) != 6 or not record[key].isdigit()
            for key in ('security_id', 'code')
        ):
            raise ValueError('Eligible pool identity fields must be six-character strings')
    return {
        'status': 'available',
        'records': records,
        'pool_relpath': relative,
        'pool_sha256': digest,
    }
