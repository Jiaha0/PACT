"""Compute extraction and inter-annotator statistics from anonymous counts."""

import json
from pathlib import Path

import numpy as np


def agreement(matrix):
    """Unweighted nominal agreement, Cohen's kappa and Gwet's AC1."""
    x = np.asarray(matrix, dtype=float)
    if (
        x.ndim != 2
        or x.shape[0] != x.shape[1]
        or len(x) < 2
        or not np.isfinite(x).all()
        or np.any(x < 0)
        or np.any(x != np.floor(x))
        or x.sum() == 0
    ):
        raise ValueError("Expected a square matrix of nonnegative counts")
    p, q = x.sum(axis=0) / x.sum(), x.sum(axis=1) / x.sum()
    pooled = (p + q) / 2
    observed = x.trace() / x.sum()
    chance = p @ q
    gwet = pooled @ (1 - pooled) / (len(pooled) - 1)
    return dict(
        sample=int(x.sum()),
        matches=int(x.trace()),
        rate_or_f1_pct=100 * observed,
        kappa=(observed - chance) / (1 - chance) if chance < 1 else None,
        ac1=(observed - gwet) / (1 - gwet),
    )


def table_a2(path=Path(__file__).with_name("agreement.json")):
    data = json.loads(path.read_bytes())
    relations = (
        "operates_in_industry",
        "operates_in_region",
        "produces",
        "uses_material",
        "supplies_to",
        "purchases_from",
        "holds_equity_in",
    )
    counts = np.array([data["extraction"][name] for name in relations])
    totals = [(key, row) for key, row in zip(relations, counts, strict=True)]
    totals.extend(
        (
            ("attributes", counts[:4].sum(axis=0)),
            ("trade", counts[4:6].sum(axis=0)),
            ("all", counts.sum(axis=0)),
            ("admitted", data["extraction"]["admitted"]),
        )
    )
    for name, (pred, gold, tp) in totals:
        if not 0 <= tp <= min(pred, gold) or min(pred, gold) <= 0:
            raise ValueError("Invalid extraction counts")
        yield dict(
            panel="A",
            relation=name,
            predicted=pred,
            reference=gold,
            matches=tp,
            precision_pct=100 * tp / pred,
            recall_pct=100 * tp / gold,
            f1_pct=200 * tp / (pred + gold),
        )
    matrices = data["confusion"]
    yield dict(panel="B", measure="empty_nonempty", **agreement(matrices["empty_nonempty"]))
    for rule in ("strict_evidence_overlap", "normalized_entities"):
        first, second, matches = data["triples"][rule]
        yield dict(
            panel="B",
            measure=rule,
            sample=first + second,
            matches=matches,
            rate_or_f1_pct=200 * matches / (first + second),
        )
    for key in (
        "time_boundary_valid",
        "material_new_info",
        "ashare_channel_plausible",
        "event_family_distinct",
        "verdict",
        "non_reject_vs_reject",
    ):
        yield dict(panel="B", measure=key, **agreement(matrices[key]))
