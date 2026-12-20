"""Canonicalize query text and validate the embedding inventory."""

from __future__ import annotations

import re


def has_amendment_config(config):
    return config.get('version') == 'retrieval_v2' or 'parent_config_sha256' in config


def _amendment_binding(config):
    if not has_amendment_config(config):
        return None
    version = config.get('embedding_version', 'embed_v1')
    parent, current = config.get('parent_config_sha256'), config.get('config_sha256')
    overhead, reason = config.get('usage_token_overhead'), config.get('usage_revision_reason')
    if (
        version != 'embed_v1'
        or type(overhead) is not int
        or overhead != 16
        or any(
            not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value)
            for value in (parent, current)
        )
        or parent == current
        or not isinstance(reason, str)
        or not reason.strip()
        or config.get('embedding_max_tokens', 8192) != 8192
    ):
        raise ValueError('The authorized retrieval_v2 amendment binding differs')
    return {
        'version': version,
        'parent_config_sha256': parent,
        'config_sha256': current,
        'usage_token_overhead': overhead,
        'reason': reason,
    }


def validate_amendment(db, config, required=True):
    """V1 never reads 017 tables; V2 requires the exact parent/current hash chain.

    ``required=False`` permits only a missing amendment row during its initial
    registration. Existing parent/run bindings and any existing amendment are
    still checked. Actual configuration-file hashes are checked by the loader.
    """
    binding = _amendment_binding(config)
    if binding is None:
        return None
    original = db.execute(
        'SELECT config_sha256 FROM embedding_run WHERE version=?', (binding['version'],)
    ).fetchone()
    if original is None or original[0] != binding['parent_config_sha256']:
        raise ValueError('Embedding amendment parent does not match the original run')
    table = db.execute(
        "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='embedding_run_amendment'"
    ).fetchone()
    if table is None:
        raise ValueError('Retrieval_v2 requires the additive 017 migration')
    row = db.execute(
        'SELECT * FROM embedding_run_amendment WHERE version=?', (binding['version'],)
    ).fetchone()
    if row is None:
        if required:
            raise ValueError('Run offline revalidate-embeddings before using retrieval_v2')
        return None
    result = dict(row)
    if any(result[key] != value for key, value in binding.items()):
        raise ValueError('Retained embedding amendment differs from the active configuration')
    return result


def effective_segment_sql(config):
    """Return a composable SELECT retaining every raw column and adding overlays."""
    binding = _amendment_binding(config)
    if binding is None:
        return (
            'SELECT s.*,s.status AS effective_status,s.vector_norm AS effective_vector_norm '
            'FROM embedding_segment s'
        )
    return (
        'SELECT s.*,COALESCE(r.revalidated_status,s.status) AS effective_status,'
        'COALESCE(r.vector_norm,s.vector_norm) AS effective_vector_norm FROM embedding_segment s '
        'LEFT JOIN embedding_run_amendment a ON a.version=s.version '
        f"AND a.config_sha256='{binding['config_sha256']}' "
        f"AND a.parent_config_sha256='{binding['parent_config_sha256']}' "
        f"AND a.usage_token_overhead={binding['usage_token_overhead']} "
        'LEFT JOIN embedding_segment_revalidation r ON r.version=s.version '
        'AND r.segment_sha256=s.segment_sha256 AND a.version IS NOT NULL'
    )


def usage_upper_bound(utf8_bytes, config):
    """V1 bytes-only semantics stay available; v2 adds the authorized EOS margin."""
    if type(utf8_bytes) is not int or utf8_bytes < 1:
        raise ValueError('Embedding UTF-8 byte count must be a positive integer')
    binding = _amendment_binding(config)
    return (
        utf8_bytes if binding is None else min(8192, utf8_bytes + binding['usage_token_overhead'])
    )
