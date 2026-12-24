"""Define the final single-turn conditions, seeds and execution order."""

from __future__ import annotations

from pact.storage import DEV_IDS, PREDICTION_VERSION

V4_R5 = PREDICTION_VERSION
VARIANTS = {
    'A': ('A', 'none', 'none'),
    'B': ('B', 'B_core', 'hybrid'),
    'C': ('C', 'C5', 'hybrid'),
    'D': ('D', 'D', 'background'),
    'E': ('E', 'E', 'background'),
    'F': ('F', 'F', 'hybrid'),
    'C6': ('C', 'C6', 'hybrid'),
    'C1': ('C', 'C1', 'hybrid'),
    'C2': ('C', 'C2', 'hybrid'),
    'B_bm25_only': ('B', 'B_core', 'bm25_only'),
    'B_dense_only': ('B', 'B_core', 'dense_only'),
    'C5_bm25_only': ('C', 'C5', 'bm25_only'),
    'C5_dense_only': ('C', 'C5', 'dense_only'),
    'C5_1hop': ('C', 'C5', 'hybrid_1hop'),
    'C5_edge_permutation': ('C', 'C5', 'edge_permutation'),
}


SHARDS = (
    'scout_0000',
    'main_dev_0001',
    *(f'main_rest_{n:04}' for n in range(2, 16)),
    'ablation_dev_0016',
    *(f'ablation_rest_{n:04}' for n in range(17, 24)),
)


SEEDS = (202601, 202602, 202603)


SCOUT_ID = 'Q0151'


def shard_map(ids):
    ids = set(ids)
    rest = sorted(ids - DEV_IDS)
    if len(rest) != 689 or not DEV_IDS <= ids:
        raise ValueError('Invalid evaluation set sizes')
    mapping = {qid: (SHARDS[1], SHARDS[16]) for qid in DEV_IDS}
    mapping[SCOUT_ID] = (SHARDS[0], SHARDS[0])
    for i, qid in enumerate(rest):
        mapping[qid] = (SHARDS[2 + i // 50], SHARDS[17 + i // 100])
    return mapping
