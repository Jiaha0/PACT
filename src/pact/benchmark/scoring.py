"""Fixed-support scoring with explicit bounds for missing future outcomes.

The main score is the mean of direction * clip(Z, -c, c) / c over k positions.
Invalid selections retain their positions. A future missing label never removes
a previously eligible stock or question from the scoring denominator.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

import numpy as np

from pact.serialization import sha256_text


def _number(value, name: str, *, nullable: bool = False) -> float | None:
    if nullable and (
        value is None
        or (isinstance(value, str) and value.strip().lower() in {"", "nan", "null", "none"})
    ):
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, not boolean")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if nullable and math.isnan(result):
        return None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _boolean(value, name: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    # CSV round-tripping must not turn the string "False" into True.
    if isinstance(value, str) and value.strip().lower() in {"true", "false", "1", "0"}:
        return value.strip().lower() in {"true", "1"}
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)
    raise ValueError(f"{name} must explicitly be true or false")


def _date_key(value) -> str:
    text = str(value)
    if len(text) == 8 and text.isdigit():
        text = f"{text[:4]}-{text[4:6]}-{text[6:]}"
    return date.fromisoformat(text).isoformat()


def _index_labels(rows: Sequence[dict]) -> dict[str, dict]:
    result = {}
    for row in rows:
        if not isinstance(row, Mapping) or not {"security_id", "eligible", "Z"} <= row.keys():
            raise ValueError("Each label requires security_id, eligible and Z")
        sid = row["security_id"]
        if not isinstance(sid, str) or not sid or sid.strip() != sid:
            raise ValueError("security_id must be a nonempty, unpadded string")
        if sid in result:
            raise ValueError(f"Duplicate label security_id: {sid}")
        item = dict(row)
        item["eligible"] = _boolean(row["eligible"], f"{sid}.eligible")
        for field in ("R", "M", "MAR", "AR", "Z"):
            if field in item:
                item[field] = _number(item[field], f"{sid}.{field}", nullable=True)
        result[sid] = item
    if not result:
        raise ValueError("Empty label table")
    return result


def read_labels(path: str | Path) -> list[dict]:
    """Read CSV[.gz] or Parquet without inferring IDs or eligibility from Z."""
    path = Path(path)
    if path.name.lower().endswith((".csv", ".csv.gz")):
        opener = gzip.open if path.suffix.lower() == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            fields = reader.fieldnames or []
            if len(fields) != len(set(fields)):
                raise ValueError(f"Duplicate CSV columns in {path}")
            rows = list(reader)
            if any(None in row or any(value is None for value in row.values()) for row in rows):
                raise ValueError(f"Malformed CSV row in {path}")
    elif path.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as pq

            table = pq.read_table(path)
            if len(table.column_names) != len(set(table.column_names)):
                raise ValueError(f"Duplicate Parquet columns in {path}")
            rows = table.to_pylist()
        except ImportError:
            import pandas as pd

            frame = pd.read_parquet(path)
            if frame.columns.duplicated().any():
                raise ValueError(f"Duplicate Parquet columns in {path}")
            rows = frame.to_dict("records")
    else:
        raise ValueError("Labels must be CSV, CSV.gz or Parquet")
    return list(_index_labels(rows).values())


def _label_fingerprint(labels: Mapping[str, dict]) -> str:
    # Different files or missingness masks cannot silently be paired as one truth.
    values = [(sid, row["eligible"], row["Z"]) for sid, row in sorted(labels.items())]
    return sha256_text(json.dumps(values, allow_nan=False))


def _direction(value) -> int | None:
    if isinstance(value, str):
        return {"up": 1, "down": -1, "上涨": 1, "下跌": -1}.get(value)
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    ):
        return int(value) if value in (-1, 1) else None
    return None


def score_selection(
    predictions,
    label_rows: Sequence[dict],
    *,
    qid: str,
    window: str,
    k: int = 10,
    clip: float = 3.0,
    allow_abstain: bool = False,
    masked_ids=None,
) -> dict:
    """Score the first k positions; future null Z never removes a legal stock.

    unknown_coefficients multiply a shared unknown clip(Z)/clip in [-1, 1].
    Retaining them permits exact cancellation in paired missing-outcome bounds.
    """
    if k not in (10, 30):
        raise ValueError("The protocol supports k=10 or k=30")
    clip = _number(clip, "clip")
    if clip <= 0:
        raise ValueError("clip must be positive")
    labels = _index_labels(label_rows)
    eligible = {sid for sid, row in labels.items() if row["eligible"]}
    base = {
        "qid": qid,
        "window": window,
        "k": k,
        "clip": clip,
        "allow_abstain": allow_abstain,
        "n_eligible": len(eligible),
        "label_fingerprint": _label_fingerprint(labels),
    }
    masked = set() if masked_ids is None else set(masked_ids)
    if masked_ids is not None:
        base["mask_fingerprint"] = sha256_text(json.dumps(sorted(masked)))
        base["n_eligible_masked"] = len(eligible & masked)
    if len(eligible) < k:
        return {
            **base,
            "status": "not_supported",
            "reason": "eligible_pool_smaller_than_k",
            "score": None,
            "lower": None,
            "upper": None,
            "positions": [],
        }
    malformed = predictions is not None and not isinstance(predictions, (list, tuple))
    items = predictions if isinstance(predictions, (list, tuple)) else []
    seen, positions, unknown = set(), [], {}
    raw = {field: {"known_sum_over_k": 0.0, "n_known": 0} for field in ("Z", "AR", "MAR")}
    for pos in range(k):
        item = items[pos] if pos < len(items) else None
        sid = item.get("security_id") if isinstance(item, Mapping) else None
        direction = _direction(item.get("direction")) if isinstance(item, Mapping) else None
        duplicate = isinstance(sid, str) and sid in seen
        if isinstance(sid, str):
            seen.add(sid)
        contribution, status = -1.0, "invalid_prediction"
        if malformed:
            status = "invalid_output"
        elif item is None:
            status = "abstained" if allow_abstain else "missing_prediction"
            contribution = 0.0 if allow_abstain else -1.0
        elif not isinstance(sid, str) or sid not in eligible:
            status = "invalid_security_id"
        elif duplicate:
            status = "duplicate_security_id"
        elif direction is None:
            status = "invalid_direction"
        elif sid in masked:
            contribution, status = 0.0, "independent_event_masked"
            unknown[sid] = direction / k
        else:
            row = labels[sid]
            z = row["Z"]
            if z is None:
                contribution, status = 0.0, "future_label_missing"
                unknown[sid] = direction / k
            else:
                contribution, status = direction * max(-clip, min(clip, z)) / clip, "ok"
            for field in raw:
                if row.get(field) is not None:
                    raw[field]["known_sum_over_k"] += direction * row[field] / k
                    raw[field]["n_known"] += 1
        positions.append(
            {
                "position": pos + 1,
                "security_id": sid,
                "direction": direction,
                "status": status,
                "contribution": contribution,
            }
        )
    counts = Counter(item["status"] for item in positions)
    score = math.fsum(item["contribution"] for item in positions) / k
    radius = math.fsum(abs(value) for value in unknown.values())
    n_invalid = sum(
        count
        for status, count in counts.items()
        if status not in {"ok", "future_label_missing", "independent_event_masked", "abstained"}
    )
    if masked_ids is not None:
        base["masked_rate"] = counts["independent_event_masked"] / k
    for value in raw.values():
        value["coverage"] = value["n_known"] / k
        value["complete"] = value["n_known"] == k
    return {
        **base,
        "status": "scored",
        "score": score,
        "lower": score - radius,
        "upper": score + radius,
        "coverage": counts["ok"] / k,
        "invalid_rate": n_invalid / k,
        "n_unknown": len(unknown),
        "n_invalid": n_invalid,
        "n_abstained": counts["abstained"],
        "unknown_coefficients": unknown,
        "positions": positions,
        "raw_metrics": raw,
        "status_counts": dict(counts),
    }


def pair_selection_scores(left: dict, right: dict) -> dict:
    """left - right, with common unknown stock returns shared, not independent."""
    if left.get("status") != "scored" or right.get("status") != "scored":
        raise ValueError("Only supported, scored questions can be paired")
    for field in (
        "qid",
        "window",
        "k",
        "clip",
        "allow_abstain",
        "label_fingerprint",
        "mask_fingerprint",
        "mask_sha256",
    ):
        if left.get(field) != right.get(field):
            raise ValueError(f"Paired scores differ in {field}")
    unknown = {}
    for sid in left["unknown_coefficients"].keys() | right["unknown_coefficients"].keys():
        coefficient = left["unknown_coefficients"].get(sid, 0.0) - right[
            "unknown_coefficients"
        ].get(sid, 0.0)
        if coefficient:
            unknown[sid] = coefficient
    value = left["score"] - right["score"]
    radius = math.fsum(abs(coefficient) for coefficient in unknown.values())
    return {
        "qid": left["qid"],
        "window": left["window"],
        "k": left["k"],
        "value": value,
        "lower": value - radius,
        "upper": value + radius,
        "unknown_coefficients": unknown,
    }


def date_block_bootstrap(
    rows: Sequence[dict],
    trading_dates: Sequence,
    *,
    value_field: str = "value",
    block_length: int = 10,
    n_bootstrap: int = 5000,
    seed: int = 0,
    alpha: float = 0.05,
    include_draws: bool = False,
) -> dict:
    """Non-circular moving-date blocks; each draw recomputes the news mean.

    rows contain one run-averaged paired value per supported qid and its D.
    trading_dates must include the complete frozen period, including no-news days.
    A single empty resample invalidates inference; it is never silently redrawn.
    """
    if not isinstance(block_length, int) or isinstance(block_length, bool) or block_length < 1:
        raise ValueError("block_length must be a positive integer")
    if not isinstance(n_bootstrap, int) or isinstance(n_bootstrap, bool) or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be a positive integer")
    alpha = _number(alpha, "alpha")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    dates = [_date_key(day) for day in trading_dates]
    if dates != sorted(set(dates)):
        raise ValueError("Trading calendar must be unique and increasing")
    base = {
        "block_length": block_length,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "n_trading_days": len(dates),
        "n_questions": len(rows),
        "alpha": alpha,
        "interval_kind": "percentile_unadjusted",
        "p_value_kind": "centered_block_approximation",
    }
    if not rows:
        return {**base, "status": "failed", "reason": "empty_support"}
    if len(dates) <= block_length:
        return {**base, "status": "failed", "reason": "insufficient_dates_for_multiple_blocks"}
    date_index = {day: i for i, day in enumerate(dates)}
    sums, counts, seen = np.zeros(len(dates)), np.zeros(len(dates), dtype=np.int64), set()
    for row in rows:
        qid = row.get("qid")
        if not isinstance(qid, str) or not qid or qid in seen:
            raise ValueError("Bootstrap input needs one row per unique nonempty qid")
        seen.add(qid)
        day = _date_key(row.get("D"))
        if day not in date_index:
            raise ValueError(f"Question date is outside the frozen calendar: {day}")
        i = date_index[day]
        sums[i] += _number(row.get(value_field), value_field)
        counts[i] += 1
    point = float(sums.sum() / counts.sum())
    base.update({"point": point, "n_dates_with_questions": int(np.count_nonzero(counts))})
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(len(dates) / block_length)
    draws = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        starts = rng.integers(0, len(dates) - block_length + 1, size=n_blocks)
        indices = (starts[:, None] + np.arange(block_length)).ravel()[: len(dates)]
        denominator = int(counts[indices].sum())
        if denominator == 0:
            return {
                **base,
                "status": "failed",
                "reason": "empty_resample",
                "failed_resample": b,
                "completed_resamples": b,
            }
        draws[b] = sums[indices].sum() / denominator
    lower, upper = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    result = {
        **base,
        "status": "ok",
        "lower": float(lower),
        "upper": float(upper),
        "one_sided_lower": float(np.quantile(draws, alpha)),
        "p_value": float(
            (1 + np.count_nonzero(np.abs(draws - point) >= abs(point))) / (n_bootstrap + 1)
        ),
    }
    if include_draws:
        result["draws"] = draws.tolist()
    return result
