"""Compute market-model residuals with lazy prices and bounded daily caches.

The numerical kernels are shared with the benchmark. This path uses local
market times and row dictionaries so evaluation does not require pandas.
"""

from __future__ import annotations

from collections import Counter, OrderedDict

import numpy as np

from pact.benchmark import returns as _returns
from pact.benchmark import windows as benchmark_windows
from pact.benchmark.returns import (
    code_on_date,
    fit_normal_returns,
    window_returns,
)
from pact.benchmark.windows import MINUTES_PER_DAY

PARAMETERS = _returns.PARAMETERS.copy()
RETURN_STATUSES = _returns.RETURN_STATUSES.copy()


def make_price_store(
    *,
    days,
    codes,
    close,
    volume,
    factor,
    cap,
    listing,
    delisting,
    close_verified,
    invalid=None,
    old_codes=None,
    change_dates=None,
    factor_transition_invalidations=(),
    weight_invalidation_reasons=None,
):
    """Validate inputs without materializing day-indexed minute arrays."""
    return _returns._make_price_store(
        preserve_arrays=True,
        days=days,
        codes=codes,
        close=close,
        volume=volume,
        factor=factor,
        cap=cap,
        listing=listing,
        delisting=delisting,
        close_verified=close_verified,
        invalid=invalid,
        old_codes=old_codes,
        change_dates=change_dates,
        factor_transition_invalidations=factor_transition_invalidations,
        weight_invalidation_reasons=weight_invalidation_reasons,
    )


def reference_universe(store, weight_day):
    """Audit every historically listed member using that day's weight only."""
    cache = store.setdefault("reference_cache", OrderedDict())
    if weight_day in cache:
        cache.move_to_end(weight_day)
        return cache[weight_day]
    record = _returns._reference_record(store, weight_day)
    cache[weight_day] = record
    if len(cache) > store.get("reference_cache_limit", 64):
        cache.popitem(last=False)
    return record


def market_return(store, spec, returns, coverage_min=0.99):
    """Compute a fixed-portfolio return with bounded reference-record caching."""
    return _returns._market_return(store, spec, returns, coverage_min, reference_universe)


def calculate_question(store, cal, evidence, spec, cutoff, parameters=None):
    """Return row dictionaries, market diagnostics, history and planning counts.

    A price store is immutable during a calculation. ``close``/``volume`` may
    implement day/bar indexing backed by a bounded cache or memory-mapped daily
    files. No full minute cube is converted or held here. Units are fractional
    returns and circulating capital in 10,000 CNY; all clocks are Beijing time.
    """
    if spec.get("status") != "ok":
        raise ValueError("calculate_question requires a successfully planned window")
    parameters = {**PARAMETERS, **(parameters or {})}
    if "coverage_min" in parameters:
        parameters["market_coverage"] = parameters["coverage_min"]
    historical_windows = benchmark_windows.historical_windows
    historical = historical_windows(
        cal,
        spec,
        cutoff,
        evidence,
        est_start=parameters["est_start"],
        est_end=parameters["est_end"],
    )
    n_stocks = len(store["codes"])
    ys, xs, kinds, starts, ends, history_market, holidays, rest_events, history_days = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for past in historical:
        if past.get("status") != "ok":
            continue
        if store.get("market_universe_policy") == "ex_ante_verified":
            past["market_weight_day"] = cal.offset(past["D"], spec["reference_day_offset"])
        cache = store.setdefault("history_cache", OrderedDict())
        key = (
            past["a_day"],
            past["a_bar"],
            past["b_day"],
            past["b_bar"],
            parameters["market_coverage"],
            store.get("endpoint_price_policy", "strict_exact"),
            past.get("window_id", past.get("window")) == "B60",
            store.get("market_universe_policy", "full_expected"),
            past.get("market_weight_day"),
        )
        if key in cache:
            rr, mm = cache[key]
            cache.move_to_end(key)
        else:
            rr, _ = window_returns(store, past)
            mm = market_return(store, past, rr, parameters["market_coverage"])
            cache[key] = rr, mm
            if len(cache) > store.get("history_cache_limit", 8000):
                cache.popitem(last=False)
        ys.append(rr)
        xs.append(mm["value"] if mm["value"] is not None else np.nan)
        kinds.append(past["calendar_type"])
        starts.append(store["idx"][past["a_day"]] * MINUTES_PER_DAY + past["a_bar"])
        ends.append(store["idx"][past["b_day"]] * MINUTES_PER_DAY + past["b_bar"])
        history_market.append({"D": past["D"], "a": past["a"], "b": past["b"], **mm})
        holidays.extend(past.get("holiday_ids", []))
        rest_events.append(past.get("holiday_ids", []) + past.get("weekend_ids", []))
        history_days.append(store["idx"][past["D"]])
    y = np.array(ys) if ys else np.empty((0, n_stocks))
    fits = fit_normal_returns(
        y,
        xs,
        kinds,
        spec.get("calendar_type"),
        starts,
        ends,
        long_window=spec.get("window") in {"A5d", "tail"}
        or spec.get("window_id") in {"A5d", "tail"},
        min_pool=parameters["min_pool"],
        min_type=parameters["min_type"],
        min_disjoint=parameters["min_disjoint"],
    )
    returns, statuses, raw = window_returns(store, spec, details=True)
    market = market_return(store, spec, returns, parameters["market_coverage"])
    m = market["value"] if market["value"] is not None else np.nan
    ar = returns - (fits["alpha_type"] + fits["beta"] * m)
    z = ar / np.maximum(fits["sigma_type"], parameters["scale_floor"])
    z[fits["scale_status"] != "ok"] = np.nan
    cutoff_dt = benchmark_windows.local_time(cutoff)
    cutoff_day = int(cutoff_dt.strftime("%Y%m%d"))
    universe = (store["listing"] <= cutoff_day) & (store["delisting"] > cutoff_day)
    eligible = universe & (fits["scale_status"] == "ok")
    reference_member = np.ones(n_stocks, dtype=bool)
    if store.get("market_universe_policy") == "ex_ante_verified":
        wd = spec["market_weight_day"]
        reference_weights = np.asarray(store["cap"][store["idx"][wd]])
        reference_member = (
            (store["listing"] <= wd)
            & (store["delisting"] > wd)
            & np.isfinite(reference_weights)
            & (reference_weights > 0)
        )
        eligible &= reference_member
    if benchmark_windows.local_time(spec["a"]) <= cutoff_dt:
        eligible &= raw["price_start_valid"]
        eligible &= np.isfinite(raw["adj_start"]) & (raw["adj_start"] > 0)
    pool_exclusion = np.full(n_stocks, "", dtype=object)
    for i in np.flatnonzero(universe & ~eligible):
        reasons = []
        if not reference_member[i]:
            reasons.append("outside_pre_event_reference")
        if fits["scale_status"][i] != "ok":
            reasons.append("historical_" + str(fits["scale_status"][i]))
        if benchmark_windows.local_time(spec["a"]) <= cutoff_dt:
            if not raw["price_start_valid"][i]:
                reasons.append("pre_event_start_price_unavailable")
            if not np.isfinite(raw["adj_start"][i]) or raw["adj_start"][i] <= 0:
                reasons.append("pre_event_adjustment_unavailable")
        pool_exclusion[i] = "|".join(reasons)
    final_status = np.full(n_stocks, "ok", dtype=object)
    final_status[~np.isfinite(z)] = "scale_unavailable"
    final_status[fits["model_status"] != "ok"] = fits["model_status"][fits["model_status"] != "ok"]
    if market["value"] is None:
        final_status[:] = "market_unavailable"
    final_status[statuses != 0] = np.array(RETURN_STATUSES, dtype=object)[statuses[statuses != 0]]
    rows = dict(
        security_id=np.array(store["codes"]),
        R=returns,
        M=np.full(n_stocks, m),
        MAR=returns - m,
        AR=ar,
        Z=z,
        **fits,
        eligible=eligible,
        reference_member=reference_member,
        pool_exclusion_reason=pool_exclusion,
        return_status=np.array(RETURN_STATUSES, dtype=object)[statuses],
        status=final_status,
        **raw,
    )
    valid_type = (
        np.isfinite(y)
        & np.isfinite(np.asarray(xs)[:, None])
        & (np.asarray(kinds)[:, None] == spec.get("calendar_type"))
    )
    event_counts = np.zeros(n_stocks, dtype=int)
    for event in set(event for events in rest_events for event in events):
        event_counts += valid_type[np.array([event in events for events in rest_events])].any(
            axis=0
        )
    rows["n_type_rest_events"] = event_counts
    if spec.get("window") == "A5d" or spec.get("window_id") == "A5d":
        for phase in range(5):
            mask = np.asarray(history_days) % 5 == phase
            phase_fit = fit_normal_returns(
                y[mask],
                np.asarray(xs)[mask],
                np.asarray(kinds)[mask],
                spec.get("calendar_type"),
                np.asarray(starts)[mask],
                np.asarray(ends)[mask],
                min_pool=2,
                min_type=2,
            )
            for field in ("alpha_type", "beta", "sigma_type", "n_pool", "n_type", "model_status"):
                rows[f"phase{phase}_{field}"] = phase_fit[field]
    frame = []
    for i in np.flatnonzero(universe):
        record = {
            key: value[i].item() if isinstance(value[i], np.generic) else value[i]
            for key, value in rows.items()
        }
        record["code"] = code_on_date(
            record["security_id"],
            cutoff_day,
            store.get("old_codes", {}),
            store.get("change_dates", {}),
        )
        frame.append(record)
    return (
        frame,
        market,
        history_market,
        dict(
            n_history_templates=len(historical),
            n_history_resolved=len(ys),
            historical_template_statuses=dict(Counter(past.get("status") for past in historical)),
            holiday_ids=sorted(set(holidays)),
        ),
    )


def add_prior_residual_ranks(
    rows, spec, publication_lower, history, *, store, cal, evidence, parameters=None
):
    """Add descriptive historical residual ranks to row dictionaries in place.

    Ties receive the frozen +1 upper-tail correction. These ranks are not
    calibrated probabilities and never alter legal-pool membership.
    """
    parameters = {**PARAMETERS, **(parameters or {})}
    if "coverage_min" in parameters:
        parameters["market_coverage"] = parameters["coverage_min"]
    index = {code: i for i, code in enumerate(store["codes"])}
    if any(row["security_id"] not in index for row in rows):
        raise ValueError("Security missing from the price store")
    stock_indices = np.array([index[row["security_id"]] for row in rows], dtype=int)
    n = np.zeros(len(rows), dtype=np.int32)
    extreme = np.zeros_like(n)
    alpha, beta, target = (
        np.array([row[c] for row in rows], dtype=float) for c in ("alpha_type", "beta", "AR")
    )
    observed = np.isfinite(target) & np.array(
        [row["scale_status"] == "ok" for row in rows], dtype=bool
    )
    seen = set()
    for past_market in history:
        a, b = past_market["a"], past_market["b"]
        if (
            (a, b) in seen
            or benchmark_windows.local_time(b) >= benchmark_windows.local_time(publication_lower)
            or benchmark_windows.local_time(b) > benchmark_windows.local_time(spec["a"])
        ):
            raise ValueError("Duplicate, future or overlapping historical price window")
        seen.add((a, b))
        past = benchmark_windows.translate_window(cal, spec, past_market["D"], evidence)
        if (
            past["status"] != "ok"
            or (past["a"], past["b"]) != (a, b)
            or past["template_id"] != spec["template_id"]
        ):
            raise ValueError("Historical price window differs from the target clock template")
        if past["calendar_type"] != spec["calendar_type"] or past_market["value"] is None:
            continue
        weight_day = past_market["weight_day"]
        cache_key = (
            past["a_day"],
            past["a_bar"],
            past["b_day"],
            past["b_bar"],
            parameters["market_coverage"],
            store.get("endpoint_price_policy", "strict_exact"),
            past["window_id"] == "B60",
            store.get("market_universe_policy", "full_expected"),
            weight_day,
        )
        cached = store.get("history_cache", {}).get(cache_key)
        if cached is None:
            returns, _ = window_returns(store, past)
        else:
            returns, cached_market = cached
            if cached_market["value"] != past_market["value"]:
                raise ValueError("Historical market value differs from the fitted model")
        residual = returns[stock_indices] - alpha - beta * past_market["value"]
        finite = np.isfinite(residual)
        n += finite
        extreme += finite & (np.abs(residual) >= np.abs(target))
    fitted = np.array([row["model_status"] == "ok" for row in rows], dtype=bool)
    expected = np.array([row["n_type"] for row in rows])
    if np.any(n[fitted] != expected[fitted]):
        raise ValueError("Historical residual count differs from fitted model support")
    ranks = np.where(observed, (1 + extreme) / (1 + n), np.nan)
    for i, row in enumerate(rows):
        row["n_prior_residuals"] = int(n[i])
        row["prior_abs_AR_tail"] = float(ranks[i])
    return rows
