"""Independently recompute market inputs and compare event-window outcomes."""

from __future__ import annotations

import bisect
import json
import math
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np

FIELDS = ("R", "M", "MAR", "AR", "sigma_type", "Z")


EXACT_FIELDS = (
    "security_id",
    "code",
    "eligible",
    "status",
    "return_status",
    "model_status",
    "scale_status",
    "n_pool",
    "n_type",
    "n_type_disjoint",
    "price_start_bar",
    "price_end_bar",
    "price_start_status",
    "price_end_status",
)


CST = timezone(timedelta(hours=8))


NAN = float("nan")


def day_int(value):
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, str):
        return int(value[:10].replace("-", ""))
    return value.year * 10000 + value.month * 100 + value.day


def as_date(day):
    return date(int(day) // 10000, int(day) // 100 % 100, int(day) % 100)


def local(value):
    value = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    return value.astimezone(CST).replace(tzinfo=None) if value.tzinfo else value


def stamp(day, bar):
    minutes = 9 * 60 + 31 + bar if bar < 120 else 13 * 60 + 1 + bar - 120
    return datetime.combine(as_date(day), time(minutes // 60, minutes % 60))


def isotime(value):
    return value.isoformat(timespec="milliseconds" if value.microsecond else "seconds")


class IndependentCalendar:
    def __init__(self, days, evidence):
        self.days = [int(x) for x in days]
        if not self.days or self.days != sorted(set(self.days)):
            raise ValueError("calendar_must_be_nonempty_sorted_unique")
        self.position = {d: i for i, d in enumerate(self.days)}
        self.evidence = evidence
        self.holidays = defaultdict(set)
        for period in evidence["holiday_periods"]:
            if period["source_id"] not in evidence["sources"]:
                raise ValueError("holiday_source_missing")
            first, last = date.fromisoformat(period["start"]), date.fromisoformat(period["end"])
            if first > last:
                raise ValueError("holiday_period_reversed")
            for step in range((last - first).days + 1):
                self.holidays[day_int(first + timedelta(days=step))].add(period["id"])
        self.issues = {}
        first, last = as_date(self.days[0]), as_date(self.days[-1])
        for step in range((last - first).days + 1):
            d = first + timedelta(days=step)
            number = day_int(d)
            if d.year not in evidence["verified_years"]:
                self.issues[number] = "calendar_unverified"
            elif (d.weekday() < 5 and number not in self.holidays) != (number in self.position):
                self.issues[number] = "calendar_conflict"

    @classmethod
    def from_files(cls, benchmark):
        base = Path(benchmark) / "data"
        return cls(
            json.loads((base / "calendar.json").read_text(encoding="utf-8"))["days"],
            json.loads((base / "calendar_sources.json").read_text(encoding="utf-8")),
        )

    def offset(self, day, step):
        position = self.position.get(day)
        if position is None or not 0 <= position + step < len(self.days):
            raise ValueError("calendar_out_of_range")
        return self.days[position + step]

    def anchor(self, lower):
        today = day_int(lower)
        if today in self.position:
            prior = [b for b in range(240) if stamp(today, b) < lower]
            if prior:
                return today, prior[-1]
        p = bisect.bisect_left(self.days, today) - 1
        if p < 0:
            raise ValueError("calendar_out_of_range")
        return self.days[p], 239

    def phase(self, lower, upper):
        d = day_int(lower)
        at = lambda h, m=0: datetime.combine(lower.date(), time(h, m))
        if d not in self.position:
            return "closed_day"
        if (lower < at(9, 30) and upper >= at(9, 15)) or (lower <= at(15) and upper >= at(14, 57)):
            return "auction_or_boundary_unresolved"
        if lower <= at(11, 30) <= upper:
            return "session_boundary_unresolved"
        if lower < at(9, 15):
            return "before_open"
        if at(11, 30) < lower < at(13):
            return "lunch"
        if lower > at(15):
            return "after_close"
        if at(9, 30) <= lower <= at(9, 31):
            return "first_morning_bar"
        if at(13) <= lower <= at(13, 1):
            return "first_afternoon_bar"
        return "continuous"

    def classify(self, first, last):
        if first not in self.position or last not in self.position or first > last:
            return "calendar_out_of_range", None
        affected = {v for k, v in self.issues.items() if first <= k <= last}
        if affected:
            return (
                "calendar_conflict" if "calendar_conflict" in affected else "calendar_unverified"
            ), None
        holiday = weekend = False
        start, end = as_date(first), as_date(last)
        for step in range((end - start).days + 1):
            d = start + timedelta(days=step)
            number = day_int(d)
            if number not in self.position:
                holiday |= number in self.holidays
                weekend |= d.weekday() >= 5
        return "ok", (0 if first == last else 3 if holiday else 2 if weekend else 1)

    def points(self, name, reaction, a, b):
        status, kind = self.classify(a[0], b[0])
        if stamp(*a) >= stamp(*b):
            status = "nonpositive_window"
        if status == "ok" and name == "A60":
            for session in self.evidence.get("special_sessions", []):
                if (
                    stamp(*a) < local(session["bounds_end"])
                    and stamp(*b) > local(session["bounds_start"])
                    and not session.get("exact_timing", False)
                ):
                    status = "special_session_time_unresolved"
        return {
            "window_id": name,
            "D": reaction,
            "a_day": a[0],
            "a_bar": a[1],
            "b_day": b[0],
            "b_bar": b[1],
            "a": isotime(stamp(*a)),
            "b": isotime(stamp(*b)),
            "a_day_offset": self.position[a[0]] - self.position[reaction],
            "b_day_offset": self.position[b[0]] - self.position[reaction],
            "calendar_type": kind,
            "status": status,
        }

    def plan(self, question, window):
        if window not in ("A60", "A5d"):
            raise ValueError("independent_window_not_supported")
        interval = question["publication_interval"]
        lower, original_upper = local(interval["t_L"]), local(interval["t_U"])
        text_cutoff = interval.get("text_cutoff", interval["t_U"])
        if local(text_cutoff) != original_upper:
            raise ValueError("publication_cutoff_mismatch")
        width = (original_upper - lower).total_seconds()
        if width == 0:
            upper, precision = original_upper, "second"
        elif lower.second == lower.microsecond == 0 and 59.999 <= width < 60:
            upper = lower + timedelta(seconds=59, milliseconds=999)
            precision = "minute"
        else:
            raise ValueError("unsupported_publication_interval")
        reaction = None
        phase = self.phase(lower, upper)
        try:
            today = day_int(lower)
            p = bisect.bisect_left(self.days, today)
            if today in self.position and lower.time() >= time(15):
                p += 1
            if p >= len(self.days):
                raise ValueError("calendar_out_of_range")
            reaction = self.days[p]
            if phase in ("auction_or_boundary_unresolved", "session_boundary_unresolved"):
                raise ValueError("auction_time_unresolved")
            a = self.anchor(lower)
            nominal = None
            if window == "A5d":
                b = self.offset(reaction, 4), 239
            else:
                remaining = timedelta(minutes=60)
                b = None
                for d in self.days[bisect.bisect_left(self.days, day_int(upper)) :]:
                    for start, finish in ((time(9, 30), time(11, 30)), (time(13), time(15))):
                        cursor = max(upper, datetime.combine(as_date(d), start))
                        end = datetime.combine(as_date(d), finish)
                        if cursor >= end:
                            continue
                        if remaining <= end - cursor:
                            endpoint = cursor + remaining
                            bar = next(i for i in range(240) if stamp(d, i) >= endpoint)
                            nominal = (d, bar)
                            b = d, (239 if bar in (237, 238) else bar)
                            break
                        remaining -= end - cursor
                    if b is not None:
                        break
                if b is None:
                    raise ValueError("calendar_out_of_range")
            plan = self.points(window, reaction, a, b)
            if plan["status"] == "ok":
                wd = self.offset(a[0], -1)
                plan.update(
                    market_weight_day=wd,
                    reference_day_offset=self.position[wd] - self.position[reaction],
                )
            plan.update(
                nominal_b=isotime(stamp(*(nominal or b))),
                closing_extension_minutes=b[1] - (nominal or b)[1],
            )
        except ValueError as exc:
            plan = {
                "window_id": window,
                "D": reaction,
                "status": str(exc),
                "calendar_type": None,
                "a": None,
                "b": None,
                "a_day": None,
                "a_bar": None,
                "b_day": None,
                "b_bar": None,
                "nominal_b": None,
                "closing_extension_minutes": 0,
            }
        return {
            **plan,
            "timestamp_phase": phase,
            "text_cutoff": text_cutoff,
            "effective_time_precision": precision,
            "question_id": question["question_id"],
            "question_set": question["set"],
        }

    def history(self, plan, lower):
        result = []
        for lag in range(250, 29, -1):
            try:
                d = self.offset(plan["D"], -lag)
                a = self.offset(d, plan["a_day_offset"]), plan["a_bar"]
                b = self.offset(d, plan["b_day_offset"]), plan["b_bar"]
                row = self.points(plan["window_id"], d, a, b)
                row["market_weight_day"] = self.offset(d, plan["reference_day_offset"])
                if stamp(*b) >= local(lower):
                    row["status"] = "history_not_before_cutoff"
            except (KeyError, ValueError):
                row = {"status": "calendar_out_of_range", "D": None}
            result.append({**row, "historical_offset": -lag})
        return result


def fit_one_stock(y, x, kinds, target_kind, starts, ends, *, long_window=False):
    """Scalar grouped-centering OLS; no matrix/fit code is shared with production."""
    valid = [
        (float(yy), float(xx), int(g), int(a), int(b))
        for yy, xx, g, a, b in zip(y, x, kinds, starts, ends)
        if math.isfinite(yy) and math.isfinite(xx) and int(g) >= 0
    ]
    target = [row for row in valid if row[2] == target_kind]
    nonoverlap, last = 0, -1
    for row in sorted(target, key=lambda r: r[4]):
        if row[3] >= last:
            nonoverlap += 1
            last = row[4]
    base = {
        "n_pool": len(valid),
        "n_type": len(target),
        "n_type_disjoint": nonoverlap,
        "alpha_type": NAN,
        "beta": NAN,
        "sigma_type": NAN,
    }
    groups = [[r for r in valid if r[2] == g] for g in range(4)]
    means = {}
    xx_terms, xy_terms = [], []
    for g, rows in enumerate(groups):
        if not rows:
            continue
        mx = math.fsum(r[1] for r in rows) / len(rows)
        my = math.fsum(r[0] for r in rows) / len(rows)
        means[g] = mx, my
        xx_terms.extend((r[1] - mx) ** 2 for r in rows)
        xy_terms.extend((r[1] - mx) * (r[0] - my) for r in rows)
    sxx, sxy = math.fsum(xx_terms), math.fsum(xy_terms)
    if len(valid) < 120:
        model = "history_insufficient"
    elif sxx <= np.finfo(float).eps ** 2 * max(len(valid), 1) ** 2 or len(valid) <= len(means):
        model = "design_rank_deficient"
    elif not target:
        model = "target_type_unseen"
    else:
        model = "ok"
    if model != "ok":
        return {**base, "model_status": model, "scale_status": "model_unavailable"}
    beta = sxy / sxx
    mx, my = means[target_kind]
    alpha = my - beta * mx
    residual = [r[0] - alpha - beta * r[1] for r in target]
    average = math.fsum(residual) / len(residual)
    sigma = (
        math.sqrt(math.fsum((r - average) ** 2 for r in residual) / (len(residual) - 1))
        if len(residual) > 1
        else NAN
    )
    magnitude = max([abs(r[0]) for r in target] + [abs(alpha + beta * r[1]) for r in target])
    tolerance = 32 * np.finfo(float).eps * max(magnitude, np.finfo(float).tiny)
    scale = "ok"
    if not math.isfinite(sigma) or sigma <= tolerance:
        scale = "zero_scale"
    if long_window and nonoverlap < 20:
        scale = "disjoint_support_low"
    if len(target) < 30:
        scale = "type_support_low"
    return {
        **base,
        "alpha_type": alpha,
        "beta": beta,
        "sigma_type": sigma,
        "model_status": model,
        "scale_status": scale,
    }


def factor_boundaries(days, daily, full_suspension):
    """Compare adjacent actual trading records for each security, across suspensions.

    No daily factor is filled. A missing factor at an actual trading observation
    prevents checking its two neighbouring boundaries, rather than skipping that
    observation and inventing a new adjacency.
    """
    close, factor, previous_close = daily["close"], daily["adj_factor"], daily["pre_close"]
    trading = (
        np.isfinite(daily["volume_lots"])
        & (daily["volume_lots"] > 0)
        & np.isfinite(close)
        & (close > 0)
        & ~full_suspension
    )
    result = []
    for stock in range(close.shape[1]):
        observed = np.flatnonzero(trading[:, stock])
        before, after = observed[:-1], observed[1:]
        with np.errstate(divide="ignore", invalid="ignore"):
            error = np.abs(
                close[after, stock]
                * factor[after, stock]
                / (close[before, stock] * factor[before, stock])
                - close[after, stock] / previous_close[after, stock]
            )
        valid = (
            np.isfinite(error)
            & (error > 1e-3)
            & (factor[before, stock] > 0)
            & (factor[after, stock] > 0)
            & (previous_close[after, stock] > 0)
        )
        result.extend((stock, days[a], days[b]) for a, b in zip(before[valid], after[valid]))
    return result


def compare_rows(production, independent):
    """Metadata-only differences: never return either original price/return value."""
    result = []
    for name in EXACT_FIELDS:
        left, right = production.get(name), independent.get(name)
        present = name in production and name in independent
        result.append(
            {
                "field": name,
                "fields_present": present,
                "absolute_error": None,
                "tolerance": 0.0,
                "passed": bool(present and left == right),
            }
        )
    for name in FIELDS:
        left, right = production.get(name), independent.get(name)
        lf = left is not None and math.isfinite(float(left))
        rf = right is not None and math.isfinite(float(right))
        tolerance = 1e-6 if name in ("sigma_type", "Z") else 1e-8
        difference = abs(float(left) - float(right)) if lf and rf else None
        present = name in production and name in independent
        result.append(
            {
                "field": name,
                "fields_present": present,
                "finite_presence_match": lf == rf,
                "absolute_error": difference,
                "tolerance": tolerance,
                "passed": present and lf == rf and (difference is None or difference <= tolerance),
            }
        )
    return result
