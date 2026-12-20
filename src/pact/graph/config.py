"""Check graph parameters and event-family masking settings."""

from __future__ import annotations

import hashlib
import tomllib

from pact.storage import config_dir

VERSION = 'kg_v2'


BUILD_ID = 'S11_kg_v2'


def load_kg_config(version=VERSION):
    if version not in ('kg_v1', 'kg_v2'):
        raise ValueError('Unknown KG configuration version')
    path = config_dir() / (version + '.toml')
    raw = path.read_bytes()
    config = tomllib.loads(raw.decode('utf-8'))
    if (
        config['version'] != version
        or config['build_id'] != 'S11_' + version
        or config['output_root'] != 'derived/kg/' + version
    ):
        raise ValueError('Unexpected KG configuration version')
    if not 0 <= config['chunk_overlap_chars'] < config['chunk_max_chars']:
        raise ValueError('Invalid chunk overlap')
    if not 0 < config['ppr_damping'] < 1 or config['ppr_max_iter'] < 1 or config['ppr_tol'] <= 0:
        raise ValueError('Invalid PPR parameters')
    if version == 'kg_v2' and (
        config['focus_mask_minimum_overlap_chars'] != 40
        or config['focus_mask_normalization'] != 'NFKC_remove_all_Unicode_whitespace'
        or config['focus_mask_time_gate'] != 'unit_disclosed_at>=family_earliest_at'
    ):
        raise ValueError('KG v2 requires the frozen compact causal mask')
    return config, hashlib.sha256(raw).hexdigest()
