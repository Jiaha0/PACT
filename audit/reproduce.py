"""Offline checks of the 60-minute results in PACT. Requires only NumPy."""

import csv
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DAYS = 345
DRAWS = 5000
SEED = 20261213
SERIES = ("single10", "single30", "agent10", "agent30")
GROUPS = ("Corporate", "Policy", "Credit", "Industry")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def holm(p_values):
    """Holm-adjusted two-sided p-values in the original order."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Invalid p-values")
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


@lru_cache(maxsize=3)
def day_indices(block):
    """Use the same sampled dates for every arm, cutoff, reader and subgroup."""
    if not isinstance(block, int) or not 1 <= block < DAYS:
        raise ValueError("Invalid block length")
    # Draw starts with the original int64 generator before compacting the indices.
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, DAYS - block + 1, size=(DRAWS, math.ceil(DAYS / block)))
    indices = (starts[:, :, None] + np.arange(block)).reshape(DRAWS, -1)[:, :DAYS]
    result = indices.astype(np.int16)
    result.setflags(write=False)
    return result


def resampled_means(sums, counts, block=10):
    """Recompute event-weighted means in paired non-circular day blocks.

    Rows represent consecutive trading days including zero-event days.
    Columns are paired contrasts, all with the same daily denominators.
    Return the observed means and a matrix of paired bootstrap means.
    """
    x = np.asarray(sums, dtype=float)
    n = np.asarray(counts, dtype=float)
    if x.ndim != 2 or len(x) != DAYS or n.shape != (DAYS,):
        raise ValueError("Expected one row per day and one column per contrast")
    if not np.isfinite(x).all() or not np.isfinite(n).all():
        raise ValueError("Non-finite input")
    if np.any(n < 0) or np.any(n != np.floor(n)) or not n.sum() or np.any(x[n == 0] != 0):
        raise ValueError("Invalid event counts or empty-day contributions")
    point = x.sum(axis=0) / n.sum()
    indices = day_indices(block)
    denominator = n[indices].sum(axis=1)
    if np.any(denominator == 0):
        raise ValueError("Empty draw. This draw must not be silently replaced.")
    draws = np.column_stack([column[indices].sum(axis=1) / denominator for column in x.T])
    return point, draws


def bootstrap(sums, counts, block=10):
    """Return estimates, percentile bounds and centered two-sided p-values."""
    point, draws = resampled_means(sums, counts, block)
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    p = (1 + (np.abs(draws - point) >= np.abs(point)).sum(axis=0)) / (DRAWS + 1)
    return point, low, high, p


def check(daily, groups):
    if [int(r["day"]) for r in daily] != list(range(1, DAYS + 1)):
        raise ValueError("Trading-day indices must include each day in order")
    counts = np.array([float(r["n"]) for r in daily])
    if counts.sum() != 660:
        raise ValueError("Expected 660 events")
    values = np.array([[float(r[s]) for s in SERIES] for r in daily])
    changes = values[:, [1, 3]] - values[:, [0, 2]]
    combined = np.column_stack([values, changes])
    point, low, high, p = bootstrap(combined, counts)
    print("60 trading minutes | graph minus text | 660 events")
    print("Comparison           Estimate      95% interval          p")
    for i, name in enumerate(
        (
            "Single @10",
            "Single @30",
            "Agent @10",
            "Agent @30",
            "Single @30 - @10",
            "Agent @30 - @10",
        )
    ):
        print(f"{name:20s} {point[i]:+.6f}  [{low[i]:+.6f}, {high[i]:+.6f}]  {p[i]:.6f}")
    if len(groups) != 8:
        raise ValueError("Expected four categories at each of two cutoffs")
    shares = []
    for j, k in enumerate((10, 30)):
        by_group = {r["group"]: r for r in groups if int(r["k"]) == k}
        rows = [by_group[g] for g in GROUPS]
        ns = np.array([int(r["n"]) for r in rows])
        if ns.tolist() != [178, 278, 166, 38]:
            raise ValueError("Wrong category denominators")
        parts = np.array([[float(r[key]) for key in ("valid", "duplicate", "other")] for r in rows])
        gaps = parts.sum(axis=1) / ns
        np.testing.assert_allclose(parts.sum() / ns.sum(), point[j], rtol=0, atol=1e-10)
        # The category tests use a separate family at each cutoff.
        # Their raw p-values are supplied, not estimated from the overall series.
        adjusted = holm([float(r["p_raw"]) for r in rows])
        print(f"\nSingle-turn by category @{k} | Holm adjustment of supplied p-values")
        for g, n, gap, p_adj in zip(GROUPS, ns, gaps, adjusted):
            print(f"{g:12s} n={n:3d}  gap={gap:+.6f}  p_Holm={p_adj:.6f}")
        if k == 10:
            shares.append(parts[0, 0] / parts[0].sum())
            corporate = gaps[0], adjusted[0]
        else:
            shares.append(parts[:, 1:].sum() / parts.sum())
    print(f"\nCorporate @10, valid share: {shares[0]:.1%}")
    print(f"Overall @30, penalty share: {shares[1]:.1%}")
    # Comparison against the manuscript occurs only after all estimates are calculated.
    np.testing.assert_allclose(
        point, [0.0088, 0.0555, 0.0160, -0.0164, 0.0467, -0.0325], atol=0.00005, rtol=0
    )
    np.testing.assert_allclose(corporate, [0.0363, 0.0016], atol=0.00005, rtol=0)
    np.testing.assert_allclose(shares, [0.778, 0.962], atol=0.0005, rtol=0)
    np.testing.assert_allclose(
        [low[0], high[0], low[4], high[4], low[5], high[5]],
        [-0.0053, 0.0223, 0.0361, 0.0560, -0.0487, -0.0170],
        atol=0.00005,
        rtol=0,
    )
    np.testing.assert_allclose(p[[0, 2, 3]], [0.207, 0.024, 0.042], atol=0.0005, rtol=0)
    if np.any(p[[1, 4, 5]] >= 0.001):
        raise AssertionError("A reported p < .001 was not reproduced")
    print("Key estimates agree at the precision reported in the paper.")


if __name__ == "__main__":
    check(read_csv(HERE / "daily.csv"), read_csv(HERE / "categories.csv"))
