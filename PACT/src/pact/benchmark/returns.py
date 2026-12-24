"""Adjusted endpoint returns, fixed reference portfolios, and historical OLS.

Returns are fractions (0.01 means 1%). Minute arrays have shape
(trading days, 240 bar closes, securities); factors and circulating market
capitalizations have shape (trading days, securities). Capitalizations use
10,000 CNY units. Factors multiply prices. All arrays share one stable security
identity and date order. Computation does not read files or contact services.
"""

from __future__ import annotations

import json
from collections import Counter, OrderedDict
from datetime import datetime

import numpy as np

from pact.serialization import sha256_text

from . import windows
from .windows import MINUTES_PER_DAY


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
    """Construct the explicit in-memory input to the return calculation.

    Arrays may be NumPy arrays or memory maps. No data are downloaded, filled,
    or certified here. ``close_verified`` must come from the caller's checks
    of official closes. Missing numeric inputs remain missing. Listing dates
    are inclusive; delisting dates are exclusive. Dates are YYYYMMDD integers.

    The store caches historical returns and reference membership. Treat its
    input arrays as immutable after calculation starts; build a new store if
    any prices, factors, weights, or their validity evidence change.
    """
    return _make_price_store(
        preserve_arrays=False,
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


def _make_price_store(
    *,
    preserve_arrays,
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
    """Validate the same inputs for eager NumPy arrays and lazily indexed daily bars."""
    dates = np.asarray(days)
    securities = list(codes)
    if dates.ndim != 1 or not np.issubdtype(dates.dtype, np.integer):
        raise ValueError("days must be a one-dimensional integer array")
    if not len(dates) or np.any(dates[1:] <= dates[:-1]):
        raise ValueError("days must be nonempty, unique, and increasing")
    for day in dates:
        datetime.strptime(str(int(day)), "%Y%m%d")
    if (
        not securities
        or len(securities) != len(set(securities))
        or any(not isinstance(code, str) or not code or code.strip() != code for code in securities)
    ):
        raise ValueError("codes must be unique, nonempty, unpadded strings")
    n_days, n_stocks = len(dates), len(securities)
    arrays = {
        "close": close,
        "volume": volume,
        "factor": factor,
        "cap": cap,
        "listing": listing,
        "delisting": delisting,
        "close_verified": close_verified,
    }
    shapes = {
        "close": (n_days, MINUTES_PER_DAY, n_stocks),
        "volume": (n_days, MINUTES_PER_DAY, n_stocks),
        "factor": (n_days, n_stocks),
        "cap": (n_days, n_stocks),
        "close_verified": (n_days, n_stocks),
        "listing": (n_stocks,),
        "delisting": (n_stocks,),
    }
    if invalid is not None:
        arrays["invalid"] = invalid
        shapes["invalid"] = shapes["close"]
    for name, value in arrays.items():
        array = (
            value
            if preserve_arrays and hasattr(value, "shape") and hasattr(value, "dtype")
            else np.asarray(value)
        )
        if array.shape != shapes[name]:
            raise ValueError(f"{name} must have shape {shapes[name]}")
        if name in {"close_verified", "invalid"}:
            if array.dtype != np.bool_:
                raise ValueError(f"{name} must be boolean")
        elif not np.issubdtype(array.dtype, np.number):
            raise ValueError(f"{name} must be numeric")
        arrays[name] = array
    if np.any(arrays["listing"] >= arrays["delisting"]):
        raise ValueError("listing must precede delisting")
    return {
        "days": dates,
        "idx": {int(day): i for i, day in enumerate(dates)},
        "codes": securities,
        **arrays,
        "old_codes": dict(old_codes or {}),
        "change_dates": dict(change_dates or {}),
        "factor_transition_invalidations": list(factor_transition_invalidations),
        "weight_invalidation_reasons": dict(weight_invalidation_reasons or {}),
        "endpoint_price_policy": "recent_5m",
        "require_verified_close": True,
        "market_universe_policy": "ex_ante_verified",
    }


PARAMETERS = dict(
    est_start=250,
    est_end=30,
    min_pool=120,
    min_type=30,
    min_disjoint=20,
    scale_floor=0.0001,
    market_coverage=0.99,
)
RETURN_STATUSES = [
    "ok",
    "missing_start_price",
    "missing_end_price",
    "stale_start_price",
    "stale_end_price",
    "missing_adjustment",
    "outside_listing_period",
    "unverified_official_close",
]


def endpoint_prices(store, day, bar, *, policy=None, details=True):
    """Resolve an endpoint without crossing missing records, lunch, or a day boundary.

    A one-minute close identifies the last trade in that minute, not its tick
    timestamp. Current plus four preceding bar ends bound trade age by five
    natural minutes. Official close evidence also requires trading that day.
    """
    policy = policy or store.get("endpoint_price_policy", "strict_exact")
    if policy not in {"strict_exact", "recent_5m"}:
        raise ValueError(f"Unsupported endpoint price policy: {policy}")
    n = len(store["codes"])
    d = store.get("price_idx", store["idx"]).get(day)
    if d is None:
        blank = {
            "price": np.full(n, np.nan),
            "volume": np.full(n, np.nan),
            "valid": np.zeros(n, bool),
            "source_missing": np.ones(n, bool),
            "unverified_close": np.zeros(n, bool),
        }
        if details:
            blank.update(
                bar=np.full(n, -1),
                bar_age_minutes=np.full(n, np.nan),
                trade_age_upper_minutes=np.full(n, np.nan),
                stale=np.zeros(n, bool),
                source=np.full(n, "unavailable", dtype=object),
                close_verified=np.zeros(n, bool),
                status=np.full(n, "source_missing", dtype=object),
            )
        return blank
    prices = np.asarray(store["close"][d, bar]).copy()
    volumes = np.asarray(store["volume"][d, bar]).copy()
    selected = np.full(n, -1, dtype=np.int16)
    blocked = np.zeros(n, dtype=bool)
    close_verified = np.zeros(n, dtype=bool)
    unverified_close = np.zeros(n, dtype=bool)
    invalid = store.get("invalid")
    exact_source_ok = np.isfinite(prices) & (prices > 0) & np.isfinite(volumes) & (volumes >= 0)
    if invalid is not None:
        exact_source_ok &= ~np.asarray(invalid[d, bar])
    official = bar == MINUTES_PER_DAY - 1 and store.get("require_verified_close", False)
    if official:
        verified = store.get("close_verified")
        close_verified = np.asarray(verified[d]) if verified is not None else close_verified
        good = exact_source_ok & close_verified
        unverified_close = ~close_verified
        if policy == "strict_exact":
            good &= volumes > 0
        selected[good] = bar
    else:
        pending = np.ones(n, dtype=bool)
        session_start = 0 if bar < 120 else 120
        # Formal close is never replaced with an earlier last-trade price.
        lookback = 0 if policy == "strict_exact" or bar == MINUTES_PER_DAY - 1 else 4
        for candidate in range(bar, max(session_start, bar - lookback) - 1, -1):
            p = np.asarray(store["close"][d, candidate])
            v = np.asarray(store["volume"][d, candidate])
            observed = np.isfinite(p) & (p > 0) & np.isfinite(v) & (v >= 0)
            if invalid is not None:
                observed &= ~np.asarray(invalid[d, candidate])
            # An absent/corrupt newer record is not evidence of no trading.
            blocked |= pending & ~observed
            pending &= observed
            good = pending & (v > 0)
            prices[good], volumes[good] = p[good], v[good]
            selected[good] = candidate
            pending &= ~good
            if not pending.any():
                break
    valid = selected >= 0
    result = {
        "price": prices,
        "volume": volumes,
        "valid": valid,
        "source_missing": ~exact_source_ok | blocked,
        "unverified_close": unverified_close,
    }
    if not details:
        return result
    source = np.full(n, "unavailable", dtype=object)
    source[valid] = "verified_official_close" if official else "minute_trade"
    age = np.where(valid, bar - selected, np.nan)
    trade_age_upper = np.where(source == "verified_official_close", np.nan, age + 1)
    status = np.full(n, "no_recent_trade", dtype=object)
    status[valid] = "ok"
    status[valid & (selected != bar)] = "stale_accepted"
    status[unverified_close] = "unverified_official_close"
    status[~exact_source_ok | blocked] = "source_missing"
    return {
        **result,
        "bar": selected,
        "bar_age_minutes": age,
        "trade_age_upper_minutes": trade_age_upper,
        "stale": valid & (selected != bar),
        "source": source,
        "source_missing": ~exact_source_ok | blocked,
        "close_verified": close_verified,
        "unverified_close": unverified_close,
        "status": status,
    }


def window_returns(store, spec, details=False):
    """Use one deterministic resolver for shared short-window and tail endpoints."""
    n = len(store["codes"])
    if spec.get("status") != "ok":
        result = (np.full(n, np.nan), np.full(n, 1, dtype=np.int8))
        return (*result, {}) if details else result
    ad, bd = store["idx"][spec["a_day"]], store["idx"][spec["b_day"]]
    start_policy = "strict_exact" if spec.get("window_id", spec.get("window")) == "B60" else None
    start = endpoint_prices(
        store, spec["a_day"], spec["a_bar"], policy=start_policy, details=details
    )
    end = endpoint_prices(store, spec["b_day"], spec["b_bar"], details=details)
    p0, p1 = start["price"], end["price"]
    v0, v1 = start["volume"], end["volume"]
    f0, f1 = np.asarray(store["factor"][ad]), np.asarray(store["factor"][bd])
    status = np.zeros(n, dtype=np.int8)
    transition_invalid = np.zeros(n, dtype=bool)
    for row in store.get("factor_transition_invalidations", []):
        if spec["a_day"] <= row["before_date"] and spec["b_day"] >= row["after_date"]:
            transition_invalid[row["column"]] = True
    # Reverse assignments implement documented first-error priority.
    status[~(np.isfinite(f0) & np.isfinite(f1) & (f0 > 0) & (f1 > 0))] = 5
    status[transition_invalid] = 5
    status[~end["valid"]] = 4
    status[~start["valid"]] = 3
    status[start["unverified_close"] | end["unverified_close"]] = 7
    status[end["source_missing"]] = 2
    status[start["source_missing"]] = 1
    listed = (store["listing"] <= spec["a_day"]) & (store["delisting"] > spec["b_day"])
    status[(status == 0) & ~listed] = 6
    with np.errstate(divide="ignore", invalid="ignore"):
        returns = p1 * f1 / (p0 * f0) - 1
    returns[status != 0] = np.nan
    result = (returns, status)
    if not details:
        return result
    raw = dict(
        price_start=p0,
        price_end=p1,
        adj_start=f0,
        adj_end=f1,
        vol_start=v0,
        vol_end=v1,
        adjustment_transition_unresolved=transition_invalid,
    )
    for suffix, resolved in (("start", start), ("end", end)):
        raw.update(
            {
                f"price_{suffix}_valid": resolved["valid"],
                f"price_{suffix}_bar": resolved["bar"],
                f"price_{suffix}_bar_age_minutes": resolved["bar_age_minutes"],
                f"price_{suffix}_trade_age_upper_minutes": resolved["trade_age_upper_minutes"],
                f"price_{suffix}_stale": resolved["stale"],
                f"price_{suffix}_source": resolved["source"],
                f"price_{suffix}_close_verified": resolved["close_verified"],
                f"price_{suffix}_status": resolved["status"],
            }
        )
    return (*result, raw) if details else result


def market_return(store, spec, returns, coverage_min=0.99):
    """Compute a fixed-portfolio return and retain all daily reference records."""
    return _market_return(store, spec, returns, coverage_min, reference_universe)


def _market_return(store, spec, returns, coverage_min, reference_lookup):
    """Hold a pre-event reference portfolio fixed; never choose members by returns."""
    unavailable = dict(
        value=None,
        equal_weight=None,
        coverage=None,
        n_expected=0,
        n_valid=0,
        weight_day=None,
        status="window_unavailable",
    )
    if spec.get("status") != "ok":
        return unavailable
    policy = store.get("market_universe_policy", "full_expected")
    if policy not in {"full_expected", "ex_ante_verified"}:
        raise ValueError(f"Unsupported market universe policy: {policy}")
    if policy == "ex_ante_verified":
        wd = spec.get("market_weight_day")
        wi = store["idx"].get(wd, -1)
    else:
        wi = store["idx"][spec["a_day"]] - 1
    if wi < 0:
        return {**unavailable, "status": "weight_day_unavailable"}
    wd = int(store["days"][wi])
    expected = (store["listing"] <= wd) & (store["delisting"] > wd)
    weights = np.asarray(store["cap"][wi])
    valid_weights = np.isfinite(weights) & (weights > 0)
    base = dict(
        value=None,
        equal_weight=None,
        coverage=None,
        n_expected=int(expected.sum()),
        n_valid=int((expected & np.isfinite(returns)).sum()),
        weight_day=wd,
    )
    missing = expected & ~valid_weights
    if policy == "ex_ante_verified":
        reference = reference_lookup(store, wd)
        expected &= valid_weights
        base.update(
            n_expected=int(expected.sum()),
            n_valid=int((expected & np.isfinite(returns)).sum()),
            n_listed=reference["n_listed"],
            n_excluded_weights=reference["n_excluded"],
            universe_policy=policy,
            reference_file=f"reference_universes/{wd}.json",
            reference_content_sha256=reference["content_sha256"],
            coverage_denominator="frozen_included_reference_cap_not_full_market",
        )
        if not expected.any():
            return {**base, "status": "empty_reference_universe", "n_missing_weights": 0}
        missing = np.zeros_like(expected)
    if missing.any() or not expected.any():
        return {
            **base,
            "status": "missing_expected_weight",
            "n_missing_weights": int(missing.sum()),
            "missing_weight_ids": [store["codes"][i] for i in np.flatnonzero(missing)[:20]],
        }
    valid = expected & np.isfinite(returns)
    coverage = float(weights[valid].sum() / weights[expected].sum())
    base.update(
        coverage=coverage,
        n_missing_weights=0,
        equal_weight=float(np.mean(returns[valid])) if valid.any() else None,
    )
    if coverage < coverage_min:
        return {**base, "status": "price_coverage_low"}
    return {
        **base,
        "value": float(np.dot(weights[valid], returns[valid]) / weights[valid].sum()),
        "status": "ok",
    }


def reference_universe(store, weight_day):
    """Audit every historically listed member using that day's weight only."""
    cache = store.setdefault("reference_cache", {})
    if weight_day in cache:
        return cache[weight_day]
    record = _reference_record(store, weight_day)
    cache[weight_day] = record
    return record


def _reference_record(store, weight_day):
    """Create the audited portfolio independently of the caller's cache policy."""
    weights = np.asarray(store["cap"][store["idx"][weight_day]])
    listed = (store["listing"] <= weight_day) & (store["delisting"] > weight_day)
    included = listed & np.isfinite(weights) & (weights > 0)
    reasons = store.get("weight_invalidation_reasons", {})
    excluded = []
    for i in np.flatnonzero(listed & ~included):
        code = store["codes"][i]
        source = reasons.get((code, weight_day))
        excluded.append(
            {
                "security_id": code,
                "reason": "unresolved_weight_evidence"
                if source
                else "missing_weight"
                if not np.isfinite(weights[i])
                else "nonpositive_weight",
                "evidence": source,
            }
        )
    record = {
        "weight_day": int(weight_day),
        "universe_policy": "ex_ante_verified",
        "selection_basis": "historical_identity_and_verified_positive_circulating_cap_only",
        "future_return_filter": False,
        "n_listed": int(listed.sum()),
        "n_included": int(included.sum()),
        "n_excluded": len(excluded),
        "included_cap_sum_10k_cny": float(weights[included].sum()),
        "included": [
            {"security_id": store["codes"][i], "circ_mv_10k_cny": float(weights[i])}
            for i in np.flatnonzero(included)
        ],
        "excluded": excluded,
    }
    record["content_sha256"] = sha256_text(json.dumps(record, ensure_ascii=False, sort_keys=True))
    return record


def disjoint_counts(valid, starts, ends):
    """Per-security greedy interval packing; shared endpoints are allowed."""
    last_end = np.full(valid.shape[1], -1, dtype=np.int64)
    counts = np.zeros(valid.shape[1], dtype=np.int16)
    for i in np.argsort(ends, kind="stable"):
        take = valid[i] & (starts[i] >= last_end)
        counts += take
        last_end[take] = ends[i]
    return counts


def fit_normal_returns(
    y,
    x,
    kinds,
    target_kind,
    starts,
    ends,
    *,
    long_window=False,
    min_pool=120,
    min_type=30,
    min_disjoint=20,
):
    """Vectorized equivalent of OLS with observed-type dummies and a shared slope."""
    y = np.asarray(y, dtype=float)
    n_stocks = y.shape[1]
    x = np.asarray(x, dtype=float)
    kinds = np.asarray(kinds, dtype=int)
    valid = np.isfinite(y) & np.isfinite(x[:, None]) & (kinds[:, None] >= 0)
    n_pool = valid.sum(axis=0)
    if not (n_pool >= min_pool).any():
        same = valid & (kinds[:, None] == target_kind)
        return dict(
            alpha_type=np.full(n_stocks, np.nan),
            beta=np.full(n_stocks, np.nan),
            sigma_type=np.full(n_stocks, np.nan),
            n_pool=n_pool,
            n_type=same.sum(axis=0),
            n_type_disjoint=disjoint_counts(same, np.asarray(starts), np.asarray(ends)),
            model_status=np.full(n_stocks, "history_insufficient", dtype=object),
            scale_status=np.full(n_stocks, "model_unavailable", dtype=object),
        )
    sums = []
    sxx, sxy = np.zeros(n_stocks), np.zeros(n_stocks)
    n_groups = np.zeros(n_stocks, dtype=int)
    for kind in range(4):
        mask = valid & (kinds[:, None] == kind)
        count = mask.sum(axis=0)
        xx = np.where(mask, x[:, None], 0)
        yy = np.where(mask, y, 0)
        denominator = np.maximum(count, 1)
        xmean, ymean = xx.sum(axis=0) / denominator, yy.sum(axis=0) / denominator
        dx = np.where(mask, x[:, None] - xmean, 0)
        dy = np.where(mask, y - ymean, 0)
        sxx += (dx * dx).sum(axis=0)
        sxy += (dx * dy).sum(axis=0)
        n_groups += count > 0
        sums.append((count, xmean, ymean))
    # Exactly constant market within every group makes the design rank deficient.
    # The SVD-scaled tolerance is conservative around floating-point zero.
    rank_ok = (sxx > np.finfo(float).eps ** 2 * np.maximum(n_pool, 1) ** 2) & (n_pool > n_groups)
    beta = np.divide(sxy, sxx, out=np.full(n_stocks, np.nan), where=rank_ok)
    target_kind = int(target_kind) if target_kind is not None else -1
    if target_kind in range(4):
        count, xmean, ymean = sums[target_kind]
    else:
        count, xmean, ymean = np.zeros(n_stocks, dtype=int), np.zeros(n_stocks), np.zeros(n_stocks)
    alpha = ymean - beta * xmean
    model = np.full(n_stocks, "ok", dtype=object)
    model[count == 0] = "target_type_unseen"
    model[~rank_ok] = "design_rank_deficient"
    model[n_pool < min_pool] = "history_insufficient"
    alpha[model != "ok"] = np.nan
    beta[model != "ok"] = np.nan
    same = valid & (kinds[:, None] == target_kind)
    residual = np.where(same, y - alpha - x[:, None] * beta, 0)
    residual_mean = residual.sum(axis=0) / np.maximum(count, 1)
    ss = np.where(same, residual - residual_mean, 0)
    sigma = np.sqrt(
        np.divide((ss * ss).sum(axis=0), count - 1, out=np.full(n_stocks, np.nan), where=count > 1)
    )
    fitted = alpha + x[:, None] * beta
    magnitude = np.maximum(
        np.max(np.where(same, np.abs(y), 0), axis=0, initial=0),
        np.max(np.where(same, np.abs(fitted), 0), axis=0, initial=0),
    )
    zero_tolerance = 32 * np.finfo(float).eps * np.maximum(magnitude, np.finfo(float).tiny)
    nonoverlap = disjoint_counts(same, np.asarray(starts), np.asarray(ends))
    scale = np.full(n_stocks, "ok", dtype=object)
    scale[~np.isfinite(sigma) | (sigma <= zero_tolerance)] = "zero_scale"
    if long_window:
        scale[nonoverlap < min_disjoint] = "disjoint_support_low"
    scale[count < min_type] = "type_support_low"
    scale[model != "ok"] = "model_unavailable"
    return dict(
        alpha_type=alpha,
        beta=beta,
        sigma_type=sigma,
        n_pool=n_pool,
        n_type=count,
        n_type_disjoint=nonoverlap,
        model_status=model,
        scale_status=scale,
    )


def code_on_date(code, day, old_codes, change_dates):
    if code not in old_codes:
        return code
    effective = change_dates[code]
    return old_codes[code] if day < effective else code


def calculate_question(store, cal, evidence, spec, cutoff, parameters):
    import pandas as pd

    from .windows import historical_windows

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
            if len(cache) > 8000:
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
    cutoff_dt = datetime.fromisoformat(cutoff)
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
    if datetime.fromisoformat(spec["a"]) <= cutoff_dt:
        eligible &= raw["price_start_valid"]
        eligible &= np.isfinite(raw["adj_start"]) & (raw["adj_start"] > 0)
    pool_exclusion = np.full(n_stocks, "", dtype=object)
    for i in np.flatnonzero(universe & ~eligible):
        reasons = []
        if not reference_member[i]:
            reasons.append("outside_pre_event_reference")
        if fits["scale_status"][i] != "ok":
            reasons.append("historical_" + str(fits["scale_status"][i]))
        if datetime.fromisoformat(spec["a"]) <= cutoff_dt:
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
    frame = pd.DataFrame(rows).loc[universe].copy()
    frame.insert(
        1,
        "code",
        [
            code_on_date(c, cutoff_day, store["old_codes"], store.get("change_dates", {}))
            for c in frame["security_id"]
        ],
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
    frame["n_type_rest_events"] = event_counts[universe]
    # These phases are diagnostics only: they do not change legal-pool membership.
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
                frame[f"phase{phase}_{field}"] = phase_fit[field][universe]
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
    frame, spec, publication_lower, history, *, store, cal, evidence, parameters
):
    """Rank target |AR| against the fitted model's earlier same-template/type |residuals|.

    This is an empirical upper-tail rank, including ties with a +1 correction.
    In-sample residuals and possibly overlapping historical windows do not yield a calibrated p-value.
    """
    import pandas as pd

    stock_indices = pd.Index(store["codes"]).get_indexer(frame["security_id"])
    if np.any(stock_indices < 0):
        raise ValueError("Security missing from the price store")
    n = np.zeros(len(frame), dtype=np.int32)
    extreme = np.zeros_like(n)
    alpha, beta, target = (frame[c].to_numpy(dtype=float) for c in ("alpha_type", "beta", "AR"))
    observed = np.isfinite(target) & frame["scale_status"].eq("ok").to_numpy()
    seen = set()
    for past_market in history:
        a, b = past_market["a"], past_market["b"]
        if (
            (a, b) in seen
            or windows.local_time(b) >= windows.local_time(publication_lower)
            or windows.local_time(b) > windows.local_time(spec["a"])
        ):
            raise ValueError("Duplicate, future or overlapping historical price window")
        seen.add((a, b))
        past = windows.translate_window(cal, spec, past_market["D"], evidence)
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
            store["endpoint_price_policy"],
            past["window_id"] == "B60",
            store["market_universe_policy"],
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
    fitted = frame["model_status"].eq("ok").to_numpy()
    if np.any(n[fitted] != frame.loc[fitted, "n_type"].to_numpy()):
        raise ValueError("Historical residual count differs from fitted model support")
    frame["n_prior_residuals"] = n
    frame["prior_abs_AR_tail"] = np.where(observed, (1 + extreme) / (1 + n), np.nan)
