"""Numerical inputs to the paper's depth, event-category and tool diagnostics."""

import numpy as np

from .forest import forest_rows
from .ranks import rank_curves
from .study import DUP, OTHER, SCORE, SEEDS, interval, p_value
from .tables import TOOLS


def card_comparisons(study):
    """Report the full-list ratio and the residual with the same event weights."""
    for reader, arm, name in (
        ("Qwen", "B_c", "B_card"),
        ("Qwen", "B_l", "B_card_long"),
        ("DeepSeek", "B_c", "B_card"),
    ):
        share = study.card_share(reader, arm=arm)
        residual = study.sample(study.gap("C", arm, 30, reader)[:, SCORE])
        yield dict(
            reader=reader,
            basis="three_seed_mean" if reader == "Qwen" else "same_seed_202601",
            card=name,
            k=30,
            n=len(study.ids),
            card_minus_text=study.gap(arm, "B", 30, reader)[:, SCORE].mean(),
            graph_minus_card=residual[0],
            total=study.gap("C", "B", 30, reader)[:, SCORE].mean(),
            descriptive_fraction=share[0],
            share_ci=interval(share),
            residual_ci=interval(residual),
            residual_p=p_value(residual),
        )


def quota_gaps(study):
    """Figure A3c reports KG-Agent minus each passage agent at rank ten."""
    for arm in ("B_agent", "B_agent_sym"):
        gap = study.gap("C_agent", arm, 10)
        score, valid, dup, other = gap.mean(axis=0)
        yield dict(
            method=TOOLS[arm],
            n=len(study.ids),
            gap=score,
            valid=valid,
            dup=-dup,
            other=-other,
            p=p_value(study.sample(gap[:, SCORE])),
        )


def violations(study):
    """Figure A5c pools all requested slots, including malformed or missing predictions."""
    k = 10
    for arm in ("A", "B", "F", "C", *TOOLS):
        runs = 1 if arm in TOOLS else len(SEEDS)
        slots = study.arm(arm, k)[:, [DUP, OTHER]] * (k * runs)
        counts = np.rint(slots)
        if not np.allclose(slots, counts, rtol=0, atol=1e-12):
            raise ValueError(f"Non-integral violation counts in {arm}")
        repeats, other = map(int, counts.sum(axis=0))
        n = len(slots) * k * runs
        yield dict(
            method=arm,
            denominator=n,
            repeats=repeats,
            other=other,
            repeat_rate=repeats / n,
            other_rate=other / n,
            rate=(repeats + other) / n,
        )


def compute_plots(study):
    depth, bands = rank_curves(study)
    return dict(
        forest=list(forest_rows(study)),
        depth=depth,
        bands=bands,
        capacity_fraction_30=list(card_comparisons(study)),
        quota_gap=list(quota_gaps(study)),
        violations=list(violations(study)),
    )
