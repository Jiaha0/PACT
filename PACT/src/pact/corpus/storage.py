"""Encode parse records and resolve the report parsing configuration."""

from __future__ import annotations

import hashlib
import tomllib

from pact.corpus.layout import SECTION_V4_DEFAULTS, TOPIC_DEFAULTS
from pact.serialization import strict_json_dumps
from pact.storage import config_dir


def load_parse_config(version='parse_v4'):
    if version not in ('parse_v1', 'parse_v2', 'parse_v3', 'parse_v4'):
        raise ValueError('Unexpected parsing configuration version')
    path = config_dir() / f'{version}.toml'
    if not path.is_file() and version == 'parse_v4':
        value = {
            'version': 'parse_v4',
            'parser': {'min_non_whitespace_chars': 1000, 'text_sort': False},
            'admission': {'front_matter_pages': 5, 'min_non_whitespace_chars': 1000},
            'units': {'max_unit_chars': 2500},
            'sections': dict(SECTION_V4_DEFAULTS),
            'topics': dict(TOPIC_DEFAULTS),
        }
        return value, hashlib.sha256(strict_json_dumps(value).encode('utf-8')).hexdigest()
    raw = path.read_bytes()
    value = tomllib.loads(raw.decode('utf-8'))
    if value['version'] != version:
        raise ValueError('Unexpected parsing configuration version')
    if value['units']['max_unit_chars'] < 1 or value['parser']['min_non_whitespace_chars'] < 1:
        raise ValueError('Parsing limits must be positive')
    return value, hashlib.sha256(raw).hexdigest()
