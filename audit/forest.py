"""Recalculate the Qwen point estimates and intervals in Figures A1 and A2."""

import json

import numpy as np

from .check_pairs import DATA, rows
from .reproduce import DAYS
from .study import DEPTHS, interval, p_value


def forest_rows(study):
    calendar = json.loads((DATA / "benchmark_public/data/calendar.json").read_bytes())["days"]
    days = [day for day in calendar if 20250507 <= day <= 20260930]
    if len(days) != DAYS or sorted(set(days)) != days:
        raise ValueError("Unexpected trading calendar")
    positions = {qid: i for i, qid in enumerate(study.ids)}
    counts = {"A60": 660, "A5d": 587}
    vectors = {
        (window, k, c): np.full(len(positions), np.nan)
        for window in counts
        for k in DEPTHS
        for c in ("C-B", "C-F")
    }
    for r in rows(DATA / "main_experiment_A_to_F/main_719_per_question_contrasts.csv"):
        key = r["window"], int(r["k"]), r["contrast"]
        if r["evaluation_set"] != "rest_689" or r["pool"] != "native_window" or key not in vectors:
            continue
        i = positions[r["question_id"]]
        value = float(r["value"])
        if (
            days[study.days[i]] != int(r["reaction_day"])
            or not np.isnan(vectors[key][i])
            or not np.isfinite(value)
        ):
            raise ValueError("Repeated, misdated or invalid contrast")
        vectors[key][i] = value
    labels = {
        "Corporate": "company_operations_transactions",
        "Policy": "policy_macro",
        "Industry": "industry_supply_chain",
        "Credit": "credit_governance",
    }
    # The four category totals include held-out events with no observable return.
    # They are sample metadata, independent of the horizon-specific masks.
    held_out = {"Corporate": 182, "Policy": 295, "Industry": 41, "Credit": 171}
    totals = {"all": sum(held_out.values()), **{labels[k]: n for k, n in held_out.items()}}
    masks = {"all": study.all, **{label: study.groups == group for group, label in labels.items()}}
    for window, expected in counts.items():
        support = np.isfinite(vectors[window, 10, "C-B"])
        if support.sum() != expected:
            raise ValueError(f"Unexpected support for {window}")
        for k in DEPTHS:
            for contrast in ("C-B", "C-F"):
                values = vectors[window, k, contrast]
                if not np.array_equal(support, np.isfinite(values)):
                    raise ValueError("Cutoffs and contrasts must have identical event support")
                for group, mask in masks.items():
                    use = mask & support
                    trial = study.sample(values, use)
                    low, high = interval(trial)
                    yield dict(
                        window=window,
                        k=k,
                        stratum="overall" if group == "all" else "category",
                        group=group,
                        contrast=contrast,
                        n_supported=use.sum(),
                        n_total=totals[group],
                        estimate=trial[0],
                        ci_low=low,
                        ci_high=high,
                        p_unadjusted=p_value(trial),
                    )
