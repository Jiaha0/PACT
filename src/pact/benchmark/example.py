"""Small, entirely synthetic calculation; contains no real news or market data."""

from __future__ import annotations

import numpy as np

from .calendar import Calendar
from .returns import PARAMETERS, add_prior_residual_ranks, calculate_question, make_price_store
from .scoring import score_selection
from .windows import (
    bind_weight_days,
    build_windows,
    compile_calendar_evidence,
    parse_publication_interval,
)


def make_synthetic_inputs(seed: int = 17):
    """Return (store, calendar, calendar_evidence, windows, publication_lower).

    This artificial exchange trades every weekday and has no holidays. The
    calendar evidence explicitly describes this assumption. The 12 securities
    and 340 trading days exist solely to exercise the numerical interface.
    """
    rng = np.random.default_rng(seed)
    dates = np.busday_offset("2024-01-02", np.arange(340)).astype(str)
    days = np.array([int(day.replace("-", "")) for day in dates])
    cal = Calendar(days.tolist())
    evidence = compile_calendar_evidence(
        cal,
        {
            "verified_years": sorted({int(day[:4]) for day in dates}),
            "holiday_periods": [],
            "sources": {"synthetic": "Artificial weekday-only calendar, no exchange holidays"},
        },
    )
    market_steps = rng.normal(0, 0.0003, (len(days), 240, 1))
    noise = rng.normal(0, 0.0005, (len(days), 240, 12))
    beta = np.linspace(0.7, 1.3, 12)
    log_steps = market_steps * beta + noise
    close = 100 * np.exp(np.cumsum(log_steps.reshape(-1, 12), axis=0)).reshape(len(days), 240, 12)
    store = make_price_store(
        days=days,
        codes=[f"SYN{i:03d}" for i in range(12)],
        close=close,
        volume=np.ones_like(close),
        factor=np.ones((len(days), 12)),
        cap=np.broadcast_to(np.arange(1, 13) * 10000.0, (len(days), 12)),
        listing=np.full(12, 20200101),
        delisting=np.full(12, 99999999),
        close_verified=np.ones((len(days), 12), dtype=bool),
    )
    lower, upper, _ = parse_publication_interval(f"{dates[300]}T10:17:20")
    specs = build_windows(cal, lower, upper, evidence, endpoint_auction_to_close=True)
    bind_weight_days(specs, cal, lower)
    return store, cal, evidence, specs, lower.isoformat()


def run_synthetic_example(seed: int = 17) -> dict:
    """Compute all nine windows and a fixed illustrative selection score.

    Predictions are the first ten synthetic IDs, all 'up', fixed before labels
    are calculated. The reported score is an interface demonstration, not a
    baseline experiment or benchmark result.
    """
    store, cal, evidence, specs, cutoff = make_synthetic_inputs(seed)
    summaries = {}
    predictions = [{"security_id": sid, "direction": "up"} for sid in store["codes"][:10]]
    for window, spec in specs.items():
        if spec["status"] != "ok":
            summaries[window] = {"status": spec["status"]}
            continue
        frame, market, history, details = calculate_question(
            store, cal, evidence, spec, cutoff, PARAMETERS
        )
        add_prior_residual_ranks(
            frame,
            spec,
            cutoff,
            history,
            store=store,
            cal=cal,
            evidence=evidence,
            parameters=PARAMETERS,
        )
        score = score_selection(
            predictions, frame.to_dict("records"), qid="synthetic-001", window=window
        )
        summaries[window] = {
            "status": "calculated",
            "a": spec["a"],
            "b": spec["b"],
            "n_securities": len(frame),
            "n_eligible": int(frame["eligible"].sum()),
            "n_finite_Z": int(np.isfinite(frame["Z"]).sum()),
            "market_return": market["value"],
            "n_history_resolved": details["n_history_resolved"],
            "mean_Z": float(frame["Z"].mean()),
            "illustrative_score": score["score"],
            "score_status": score["status"],
        }
    return {
        "synthetic": True,
        "seed": seed,
        "description": "Artificial securities, prices, and weekday-only calendar; not research results.",
        "windows": summaries,
    }
