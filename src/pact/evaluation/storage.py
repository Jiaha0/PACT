"""Define eligible-pool columns and locate evaluation artifacts."""

from __future__ import annotations

from pathlib import PurePosixPath

import pyarrow as pa

from pact.storage import data_root

POOL_FIELDS = ('question_id', 'question_set', 'window_code', 'security_id', 'code')


POOL_SCHEMA = pa.schema([(name, pa.string()) for name in POOL_FIELDS])


def artifact_path(relative):
    part = PurePosixPath(relative)
    if part.is_absolute() or '\\' in relative or ':' in relative or '..' in part.parts:
        raise ValueError('Unsafe answer artifact path')
    if (
        len(part.parts) < 5
        or part.parts[:2] != ('derived', 'answers')
        or part.parts[3] not in ('eligible_pools', 'labels', 'market_windows')
    ):
        raise ValueError('Answer artifacts must stay inside their separate output directory')
    root = data_root().resolve()
    path = root
    for segment in part.parts:
        path = path / segment
        if path.is_symlink() or path.is_junction():
            raise ValueError('Answer artifact path contains a link')
    if not path.resolve().is_relative_to(root):
        raise ValueError('Answer artifact escaped data root')
    return path
