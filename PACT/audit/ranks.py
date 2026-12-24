"""Rebuild Figure 2 from sums over disjoint event groups and trading days."""

import numpy as np

from .reproduce import DAYS, bootstrap, read_csv
from .study import DEPTHS, FILTERED, HERE, SEEDS

LABELS = {"B": "Text", "B_c": "Card", "B_l": "Long"}
RANKS = np.arange(1, 31)


def _component_sums(directory, study):
    totals = {
        (reader, group, arm): np.full((len(RANKS), 3), np.nan)
        for reader, arms in FILTERED.items()
        for arm in arms
        for group in ("Corporate", "Other")
    }
    sizes = {"Corporate": study.corporate.sum(), "Other": (~study.corporate).sum()}
    for row in read_csv(directory / "rank_components.csv"):
        reader, group = row["reader"], row["group"]
        key = reader, group, row["baseline"]
        rank = int(row["rank"])
        if key not in totals or not 1 <= rank <= len(RANKS):
            raise ValueError("Unexpected rank or group")
        values = np.array([float(row[field]) for field in ("valid", "dup", "other")])
        count = sizes[group] * (len(SEEDS) if reader == "Qwen" else 1)
        if (
            not np.isnan(totals[key][rank - 1, 0])
            or not np.isfinite(values).all()
            or abs(values[0]) > 2 * count
            or np.any(np.abs(values[1:]) > count)
            or np.any(values[1:] != np.rint(values[1:]))
        ):
            raise ValueError("Invalid or repeated rank totals")
        totals[key][rank - 1] = values
    if any(not np.isfinite(x).all() for x in totals.values()):
        raise ValueError("Incomplete rank totals")
    return totals


def _daily_scores(directory, study):
    counts = np.bincount(study.days, minlength=DAYS)
    scores = {arm: np.full((DAYS, len(RANKS)), np.nan) for arm in FILTERED["Qwen"]}
    for row in read_csv(directory / "rank_days.csv"):
        arm, day = row["baseline"], int(row["day"]) - 1
        if arm not in scores or not 0 <= day < DAYS or not counts[day]:
            raise ValueError("Invalid trading day or contrast")
        values = np.array([float(row[f"rank_{i}"]) for i in RANKS])
        if (
            not np.isnan(scores[arm][day, 0])
            or not np.isfinite(values).all()
            or np.any(np.abs(values) > 2 * counts[day] * len(SEEDS))
        ):
            raise ValueError("Invalid or repeated daily score sums")
        scores[arm][day] = values
    for values in scores.values():
        values[counts == 0] = 0
        if not np.isfinite(values).all():
            raise ValueError("Incomplete trading-day totals")
    return counts, scores


def rank_curves(study, directory=HERE):
    """Divide prefix totals by ranks, runs and events. Resample days for Qwen bands."""
    totals = _component_sums(directory, study)
    counts, scores = _daily_scores(directory, study)
    depth, bands = [], []
    for reader, arms in FILTERED.items():
        runs = len(SEEDS) if reader == "Qwen" else 1
        for arm in arms:
            corp = totals[reader, "Corporate", arm]
            overall = corp + totals[reader, "Other", arm]
            for group, raw, mask in (
                ("Overall", overall, study.all),
                ("Corporate", corp, study.corporate),
            ):
                # Convert changes in violation counts to signed contributions to the gap.
                n = int(mask.sum())
                terms = np.cumsum(raw, axis=0) * np.array([1, -1, -1]) / (RANKS[:, None] * n * runs)
                gaps = terms.sum(axis=1)
                for k in DEPTHS:
                    expected = study.gap("C", arm, k, reader)[mask].mean(axis=0)
                    actual = np.r_[gaps[k - 1], terms[k - 1]]
                    np.testing.assert_allclose(
                        actual, expected * [1, 1, -1, -1], atol=1e-12, rtol=0
                    )
                for k, (valid, dup, other) in enumerate(terms, 1):
                    depth.append(
                        dict(
                            reader=reader,
                            group=group,
                            contrast=LABELS[arm],
                            k=k,
                            n=n,
                            gap=gaps[k - 1],
                            valid=valid,
                            dup=dup,
                            other=other,
                        )
                    )
            if reader == "Qwen":
                daily = np.cumsum(scores[arm], axis=1) / (RANKS * runs)
                for k in DEPTHS:
                    expected = np.bincount(
                        study.days, weights=study.gap("C", arm, k)[:, 0], minlength=DAYS
                    )
                    np.testing.assert_allclose(daily[:, k - 1], expected, rtol=0, atol=1e-12)
                means, low, high, _ = bootstrap(daily, counts)
                np.testing.assert_allclose(
                    means,
                    overall.cumsum(axis=0) @ [1, -1, -1] / (RANKS * len(study.ids) * runs),
                    rtol=0,
                    atol=1e-12,
                )
                for i, k in enumerate(RANKS):
                    bands.append(
                        dict(
                            contrast=LABELS[arm],
                            k=int(k),
                            estimate=means[i],
                            low=low[i],
                            high=high[i],
                        )
                    )
    return depth, bands
