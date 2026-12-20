"""Read-only receipt lineage for the archived experiment.

V3 contains 210 pilot responses, including 150 carried over from V2_R2.
The three V4 predecessors contributed additional paid prefixes to R5.
Only R5 can advance the live request ledger.
"""

from decimal import Decimal

from pact.experiments.design import SEEDS, V4_R5, VARIANTS
from pact.experiments.inputs import PARAMETERS
from pact.experiments.responses import PredictionGateError
from pact.serialization import canonical_json
from pact.storage import DEV_IDS, load_prediction_config

V2_R2 = "predict_v2_r2"
V3 = "predict_v3"
V4_R2 = "predict_v4_r2"
V4_R3 = "predict_v4_r3"
V4_R4 = "predict_v4_r4"
FULL_HISTORY = (V4_R2, V4_R3, V4_R4)
FULL_VERSIONS = (*FULL_HISTORY, V4_R5)
CACHE_PREFIX = {
    V2_R2: "cache/llm/realtime/S15_predict_v2_r2",
    V3: "cache/llm/realtime/S16_predict_v3",
    **{version: f"cache/llm/realtime/S17_{version}" for version in FULL_VERSIONS},
}
PILOT = 'pilot_0001'
ABLATION = 'ablation_c5_0002'
REUSABLE = frozenset(VARIANTS[k] for k in (*'ABCDEF', 'C6'))
R2_REUSE_COUNTS = (20, 348, 900, 453)


R4_OVERFLOW_HASH = '2b97132866ed180a7a37bac76600439907695ee2ff3830bce340b796cadfb209'


R2_REJECTED_HASH = '2335edf0de382bf12a5462619124a2028b1e95ef6e5771fc43a55bbddcb4285c'
R3_NETWORK = (0, 0, 0, 447, 900)


R4_NETWORK = (0,) * 5 + (900,) * 7 + (561,)


R3_COST = Decimal('27.9572008')


R4_COST = Decimal('140.4623960')


R4_INVALID = 5


REUSED_COST = Decimal('4.4092048')


R2_COST = Decimal('35.8896864')
SOURCE_FIELDS = (
    'question_id',
    'condition',
    'view_name',
    'retrieval_mode',
    'repeat_idx',
    'seed',
    'text_cutoff',
    'context_sha256',
    'prompt_sha256',
    'body_json',
)


def reuse_key(row):
    return (
        row['question_id'] in DEV_IDS
        and row['repeat_idx'] == 0
        and row['seed'] == SEEDS[0]
        and (row['condition'], row['view_name'], row['retrieval_mode']) in REUSABLE
    )


def request_identity(row):
    return tuple(row[k] for k in SOURCE_FIELDS[:5])


def replay_settings(version):
    """Only the fields used to verify archived receipts, never a dispatch configuration."""
    if version not in (V3, V4_R2, V4_R3, V4_R4):
        raise ValueError('Unknown receipt version')
    current = load_prediction_config()
    keys = (
        *PARAMETERS,
        'system_prompt',
        'price_input_band_max_tokens',
        'input_cny_per_million',
        'output_cny_per_million',
    )
    if version == V3:
        keys += (
            'transport',
            'base_url',
            'endpoint',
            'stream',
            'stream_options',
            'timeout_seconds',
            'max_retries',
            'retrieval_modes',
        )
    else:
        keys += ('reserve_input_tokens',)
    if version in (V4_R3, V4_R4):
        keys += (
            'min_request_interval_seconds',
            'per_key_min_request_interval_seconds',
            'key_slot_count',
            'max_retries',
        )
    prior = dict(version=version, **{key: current[key] for key in keys})
    if version == V3:
        prior.update(
            cache_prefix=CACHE_PREFIX[V3],
            scope='pilot_30',
            evaluation_set='dev_30',
            primary_c_view='C6',
            views=dict(current['views'], C='C6'),
            ablation_views=[
                dict(
                    name='C5',
                    condition='C',
                    view_name='C5',
                    retrieval_mode='hybrid',
                    shard=ABLATION,
                )
            ],
            repeats=1,
            repeat_seeds=[202601],
            concurrency=2,
            min_request_interval_seconds=2.0,
            budget_limit_cny_total='35.0',
            budget_limit_cny_new='12.0',
            scout_extrapolated_limit_cny='15.0',
            scout_extrapolated_new_limit_cny='6.0',
        )
    elif version in (V4_R3, V4_R4):
        limit = 20 if version == V4_R3 else 32
        prior.update(concurrency=limit, per_key_concurrency=limit // 2)
    return prior


def receipt_path(row):
    prefix = CACHE_PREFIX[row['experiment_version']]
    return f"{prefix}/{row['shard']}/{row['request_hash']}.http"


def binding(row):
    """Include the actual origin, even when a response was copied more than once."""
    keys = {k: row[k] for k in ('request_hash', 'body_json', 'started_at', 'run_id')}
    if 'source' not in row:
        return keys
    provenance = row['source']['provenance']
    version = row['experiment_version']
    origin = provenance['experiment_version']
    if version in FULL_VERSIONS:
        if origin not in (V3, *FULL_VERSIONS[: FULL_VERSIONS.index(version)]):
            raise PredictionGateError('Unexpected S17 receipt provenance')
    elif version != V3 or origin != V2_R2:
        raise PredictionGateError('Unexpected pilot receipt provenance')
    keys['reused_from_' + origin.removeprefix('predict_')] = provenance
    return keys


def rebound(row, finished_at):
    """Only the local ledger binding changes. Preserve all provider headers and SSE bytes."""
    source = row['source']
    meta = dict(source['meta'], **binding(row), finished_at=finished_at)
    if row['experiment_version'] in FULL_VERSIONS:
        meta.pop('reused_from_v2_r2', None)
    return canonical_json(meta).encode('utf8') + b'\n' + source['body']
