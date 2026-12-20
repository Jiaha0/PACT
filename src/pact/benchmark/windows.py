"""Price-independent window planning in Beijing local time.

Minute indices refer to the 240 nominal one-minute bar closes. The caller
supplies exchange trading dates and sourced holiday evidence; missing weekdays
are never silently treated as exchange holidays.
"""

from __future__ import annotations

import bisect
import re
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone

from .calendar import Calendar

CST = timezone(timedelta(hours=8))

WINDOW_IDS = ("A60", "A30", "A120", "close_D", "close_D1", "B60", "A5d", "tail", "anchor_prev_A60")
CALENDAR_TYPES = {
    0: "no_overnight",
    1: "ordinary_overnight",
    2: "ordinary_weekend",
    3: "special_closure",
}
MINUTE_ENDS = tuple(
    (datetime(2000, 1, 1, hour, minute) + timedelta(minutes=offset)).strftime("%H:%M")
    for hour, minute in ((9, 31), (13, 1))
    for offset in range(120)
)
MINUTES_PER_DAY = len(MINUTE_ENDS)


def day_number(value: date | datetime) -> int:
    return value.year * 10000 + value.month * 100 + value.day


def day_date(day: int) -> date:
    return datetime.strptime(str(day), "%Y%m%d").date()


def local_time(value: str | datetime) -> datetime:
    result = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    return result.astimezone(CST).replace(tzinfo=None) if result.tzinfo else result


def iso(value: datetime) -> str:
    return value.isoformat(timespec="milliseconds" if value.microsecond else "seconds")


def parse_publication_interval(
    raw: str, precision: str | None = None
) -> tuple[datetime, datetime, str]:
    """Return the complete stated-precision interval; date-only is unsupported."""
    raw = str(raw or "").strip()
    if not re.search(r"[T ]\d\d:\d\d", raw):
        raise ValueError("date_only_or_missing_publication_time")
    inferred = "second" if re.search(r"[T ]\d\d:\d\d:\d\d", raw) else "minute"
    if precision not in (None, "", "minute", "second"):
        raise ValueError("unsupported_publication_precision")
    if precision == "second" and inferred == "minute":
        raise ValueError("declared_precision_exceeds_source")
    lower = local_time(raw)
    precision = precision or inferred
    if precision == "minute":
        lower = lower.replace(second=0, microsecond=0)
        return lower, lower + timedelta(seconds=59, milliseconds=999), precision
    if lower.microsecond:
        raise ValueError("subsecond_source_precision_requires_explicit_contract")
    return lower, lower, precision


def compile_calendar_evidence(cal: Calendar, source: dict) -> dict:
    """Compare observed dates to sourced exchange holidays, without filling gaps."""
    if not cal.days or cal.days != sorted(set(cal.days)):
        raise ValueError("calendar_must_be_nonempty_sorted_unique")
    years = set(source["verified_years"])
    holiday_by_day: dict[int, set[str]] = defaultdict(set)
    for period in source["holiday_periods"]:
        if period["source_id"] not in source["sources"]:
            raise ValueError(f"holiday_source_missing:{period['id']}")
        start, end = date.fromisoformat(period["start"]), date.fromisoformat(period["end"])
        if start > end:
            raise ValueError(f"holiday_period_reversed:{period['id']}")
        for offset in range((end - start).days + 1):
            holiday_by_day[day_number(start + timedelta(days=offset))].add(period["id"])
    issues = {}
    current, last = day_date(cal.days[0]), day_date(cal.days[-1])
    while current <= last:
        number = day_number(current)
        expected = current.weekday() < 5 and number not in holiday_by_day
        if current.year not in years:
            issues[number] = "calendar_unverified"
        elif expected != (number in cal.idx):
            issues[number] = "calendar_conflict"
        current += timedelta(days=1)
    special_sessions = source.get("special_sessions", [])
    for session in special_sessions:
        start, end = local_time(session["bounds_start"]), local_time(session["bounds_end"])
        if start >= end or not session.get("id") or session.get("kind") != "exchange_halt":
            raise ValueError("invalid_special_session_evidence")
    return {
        "source": source,
        "verified_years": years,
        "holiday_by_day": dict(holiday_by_day),
        "issues": issues,
        "special_sessions": special_sessions,
        "issue_days": sorted(issues),
        "provenance_status": "common_calendar_checked_venue_advisories_remain",
    }


def calendar_interval_type(cal: Calendar, a_day: int, b_day: int, evidence: dict) -> dict:
    """Classify the entire interval. An absent weekday is never called a holiday."""
    out = {
        "calendar_type": None,
        "calendar_type_name": None,
        "status": "ok",
        "reasons": [],
        "holiday_ids": [],
        "weekend_ids": [],
        "closed_calendar_days": 0,
        "calendar_provenance_status": evidence["provenance_status"],
    }
    if a_day not in cal.idx or b_day not in cal.idx or a_day > b_day:
        return {
            **out,
            "status": "calendar_out_of_range",
            "reasons": ["calendar_endpoint_unavailable"],
        }
    issue_days = evidence["issue_days"]
    affected = issue_days[
        bisect.bisect_left(issue_days, a_day) : bisect.bisect_right(issue_days, b_day)
    ]
    if affected:
        reasons = sorted({evidence["issues"][d] for d in affected})
        return {
            **out,
            "status": "calendar_conflict"
            if "calendar_conflict" in reasons
            else "calendar_unverified",
            "reasons": reasons,
            "calendar_issue_days": affected,
        }
    holiday_ids, weekends = set(), set()
    current, end = day_date(a_day), day_date(b_day)
    while current <= end:
        number = day_number(current)
        if number not in cal.idx:
            out["closed_calendar_days"] += 1
            holiday_ids.update(evidence["holiday_by_day"].get(number, ()))
            if current.weekday() >= 5:
                saturday = current - timedelta(days=current.weekday() - 5)
                weekends.add(saturday.isoformat())
        current += timedelta(days=1)
    kind = 0 if a_day == b_day else 3 if holiday_ids else 2 if weekends else 1
    return {
        **out,
        "calendar_type": kind,
        "calendar_type_name": CALENDAR_TYPES[kind],
        "holiday_ids": sorted(holiday_ids),
        "weekend_ids": sorted(weekends),
    }


def bar_time(day: int, bar: int) -> datetime:
    if not 0 <= bar < MINUTES_PER_DAY:
        raise ValueError("bar_index_out_of_range")
    return datetime.combine(day_date(day), time.fromisoformat(MINUTE_ENDS[bar]))


def shift_bar(cal: Calendar, point: tuple[int, int], steps: int) -> tuple[int, int]:
    index = cal.idx[point[0]] * MINUTES_PER_DAY + point[1] + steps
    if index < 0 or index >= len(cal.days) * MINUTES_PER_DAY:
        raise ValueError("calendar_out_of_range")
    return cal.days[index // MINUTES_PER_DAY], index % MINUTES_PER_DAY


def first_reaction_day(cal: Calendar, lower: datetime) -> int:
    day = day_number(lower)
    if day in cal.idx and lower.time() < time(15):
        return day
    candidate = cal.next_on_or_after(day)
    if candidate == day:
        candidate = cal.offset(day, 1)
    if candidate is None:
        raise ValueError("calendar_out_of_range")
    return candidate


def last_bar_before(cal: Calendar, lower: datetime) -> tuple[int, int]:
    day = day_number(lower)
    if day in cal.idx:
        index = bisect.bisect_left([bar_time(day, b) for b in range(MINUTES_PER_DAY)], lower) - 1
        if index >= 0:
            return day, index
    position = bisect.bisect_left(cal.days, day) - 1
    if position < 0:
        raise ValueError("calendar_out_of_range")
    return cal.days[position], MINUTES_PER_DAY - 1


def ceil_bar(cal: Calendar, value: datetime) -> tuple[int, int]:
    day = cal.next_on_or_after(day_number(value))
    while day is not None:
        for bar in range(MINUTES_PER_DAY):
            if bar_time(day, bar) >= value:
                return day, bar
        day = cal.offset(day, 1)
    raise ValueError("calendar_out_of_range")


def add_trading_minutes(cal: Calendar, value: datetime, minutes: int) -> datetime:
    """Advance through nominal sessions, including the 14:57-15:00 auction."""
    if minutes < 0:
        raise ValueError("negative_trading_duration")
    remaining = timedelta(minutes=minutes)
    day = cal.next_on_or_after(day_number(value))
    while day is not None:
        for start_time, end_time in ((time(9, 30), time(11, 30)), (time(13), time(15))):
            start = datetime.combine(day_date(day), start_time)
            end = datetime.combine(day_date(day), end_time)
            cursor = max(start, value)
            if cursor > end or cursor == end and remaining:
                continue
            available = end - cursor
            if remaining <= available:
                return cursor + remaining
            remaining -= available
        day = cal.offset(day, 1)
    raise ValueError("calendar_out_of_range")


def first_complete_bar_after(cal: Calendar, ready: datetime) -> tuple[int, int]:
    day = cal.next_on_or_after(day_number(ready))
    while day is not None:
        for bar in range(MINUTES_PER_DAY):
            if bar_time(day, bar) - timedelta(minutes=1) >= ready:
                return day, bar
        day = cal.offset(day, 1)
    raise ValueError("calendar_out_of_range")


def timestamp_phase(cal: Calendar, lower: datetime, upper: datetime) -> str:
    if day_number(lower) not in cal.idx:
        return "closed_day"
    day = lower.date()
    if lower < datetime.combine(day, time(9, 30)) and upper >= datetime.combine(day, time(9, 15)):
        return "auction_or_boundary_unresolved"
    if lower <= datetime.combine(day, time(15)) and upper >= datetime.combine(day, time(14, 57)):
        return "auction_or_boundary_unresolved"
    if lower <= datetime.combine(day, time(11, 30)) <= upper:
        return "session_boundary_unresolved"
    if lower.time() < time(9, 15):
        return "before_open"
    if time(11, 30) < lower.time() < time(13):
        return "lunch"
    if lower.time() > time(15):
        return "after_close"
    if time(9, 30) <= lower.time() <= time(9, 31):
        return "first_morning_bar"
    if time(13) <= lower.time() <= time(13, 1):
        return "first_afternoon_bar"
    return "continuous"


def failed_window(window_id: str, D: int | None, reason: str) -> dict:
    return {
        "window_id": window_id,
        "D": D,
        "a": None,
        "b": None,
        "bar_minutes": 1,
        "a_day": None,
        "a_bar": None,
        "b_day": None,
        "b_bar": None,
        "a_day_offset": None,
        "b_day_offset": None,
        "template_id": None,
        "status": reason,
        "reasons": [reason],
        "calendar_type": None,
        "calendar_type_name": None,
    }


def window_from_points(
    cal: Calendar, window_id: str, D: int, a: tuple[int, int], b: tuple[int, int], evidence: dict
) -> dict:
    a_time, b_time = bar_time(*a), bar_time(*b)
    if b_time <= a_time:
        return failed_window(window_id, D, "nonpositive_window")
    a_offset, b_offset = cal.idx[a[0]] - cal.idx[D], cal.idx[b[0]] - cal.idx[D]
    day_span = b_offset - a_offset
    includes_auction = (
        a_time.time() < time(15)
        and (day_span > 0 or b_time.time() > time(14, 57))
        or day_span > 1
        or day_span > 0
        and b_time.time() > time(14, 57)
    )
    out = {
        "window_id": window_id,
        "D": D,
        "a": iso(a_time),
        "b": iso(b_time),
        "a_day": a[0],
        "a_bar": a[1],
        "b_day": b[0],
        "b_bar": b[1],
        "a_day_offset": a_offset,
        "b_day_offset": b_offset,
        "template_id": f"1m:d{a_offset}:b{a[1]}-d{b_offset}:b{b[1]}",
        "bar_minutes": 1,
        "natural_minutes": (b_time - a_time).total_seconds() / 60,
        "trading_minutes": (cal.idx[b[0]] - cal.idx[a[0]]) * MINUTES_PER_DAY + b[1] - a[1],
        "includes_closing_auction": includes_auction,
        "bar_endpoint_semantics": "nominal_1min_close_vendor_certification_separate",
    }
    result = {**out, **calendar_interval_type(cal, a[0], b[0], evidence)}
    affected = [
        session
        for session in evidence.get("special_sessions", [])
        if a_time < local_time(session["bounds_end"])
        and b_time > local_time(session["bounds_start"])
    ]
    result["special_session_ids"] = [session["id"] for session in affected]
    minute_counted = window_id in {"A60", "A30", "A120", "B60", "anchor_prev_A60"}
    if (
        result["status"] == "ok"
        and minute_counted
        and any(not session.get("exact_timing", False) for session in affected)
    ):
        result["status"] = "special_session_time_unresolved"
        result["reasons"].append("minute_horizon_crosses_uncertain_exchange_halt")
    return result


def build_windows(
    cal: Calendar,
    t_L: str | datetime,
    t_U: str | datetime,
    evidence: dict,
    *,
    endpoint_auction_to_close: bool = False,
) -> dict[str, dict]:
    """Plan all nine windows without consulting any security price or return."""
    try:
        lower, upper = local_time(t_L), local_time(t_U)
        if lower > upper or upper - lower > timedelta(seconds=59, milliseconds=999):
            raise ValueError("timestamp_invalid")
        D = first_reaction_day(cal, lower)
    except (ValueError, TypeError) as exc:
        reason = (
            "calendar_out_of_range" if str(exc) == "calendar_out_of_range" else "timestamp_invalid"
        )
        return {name: failed_window(name, None, reason) for name in WINDOW_IDS}
    phase = timestamp_phase(cal, lower, upper)
    windows = {}
    anchor = None
    if phase in ("auction_or_boundary_unresolved", "session_boundary_unresolved"):
        windows = {
            name: failed_window(name, D, "auction_time_unresolved")
            for name in WINDOW_IDS
            if name != "B60"
        }
    else:
        try:
            anchor = last_bar_before(cal, lower)
        except ValueError:
            windows = {
                name: failed_window(name, D, "calendar_out_of_range")
                for name in WINDOW_IDS
                if name != "B60"
            }
    if anchor is not None:
        for name, duration in (("A60", 60), ("A30", 30), ("A120", 120)):
            try:
                unaligned = add_trading_minutes(cal, upper, duration)
                end = ceil_bar(cal, unaligned)
                nominal_end = end
                if endpoint_auction_to_close and end[1] in (237, 238):
                    end = (end[0], 239)
                windows[name] = window_from_points(cal, name, D, anchor, end, evidence)
                windows[name]["nominal_b"] = iso(bar_time(*nominal_end))
                windows[name]["closing_extension_minutes"] = end[1] - nominal_end[1]
                windows[name]["end_alignment_seconds"] = (
                    bar_time(*end) - unaligned
                ).total_seconds()
                windows[name]["nominal_horizon_minutes"] = duration
            except ValueError:
                windows[name] = failed_window(name, D, "calendar_out_of_range")
        for name, offset in (("close_D", 0), ("close_D1", 1), ("A5d", 4)):
            end_day = cal.offset(D, offset)
            windows[name] = (
                window_from_points(cal, name, D, anchor, (end_day, MINUTES_PER_DAY - 1), evidence)
                if end_day is not None
                else failed_window(name, D, "calendar_out_of_range")
            )
        if windows["A60"].get("b") and windows["A5d"].get("b"):
            end60 = (windows["A60"]["b_day"], windows["A60"]["b_bar"])
            end5 = (windows["A5d"]["b_day"], windows["A5d"]["b_bar"])
            windows["tail"] = window_from_points(cal, "tail", D, end60, end5, evidence)
            if windows["A60"].get("status") == "special_session_time_unresolved":
                windows["tail"]["status"] = "special_session_time_unresolved"
                windows["tail"]["reasons"].append("tail_start_depends_on_unresolved_short_endpoint")
        else:
            windows["tail"] = failed_window("tail", D, "calendar_out_of_range")
        try:
            earlier = shift_bar(cal, anchor, -1)
            end60 = (windows["A60"]["b_day"], windows["A60"]["b_bar"])
            windows["anchor_prev_A60"] = (
                window_from_points(cal, "anchor_prev_A60", D, earlier, end60, evidence)
                if end60[0] is not None
                else failed_window("anchor_prev_A60", D, "calendar_out_of_range")
            )
        except ValueError:
            windows["anchor_prev_A60"] = failed_window(
                "anchor_prev_A60", D, "calendar_out_of_range"
            )
    try:
        delayed_anchor = first_complete_bar_after(cal, upper + timedelta(minutes=5))
        delayed_end = shift_bar(cal, delayed_anchor, 60)
        nominal_end = delayed_end
        if endpoint_auction_to_close and delayed_end[1] in (237, 238):
            delayed_end = (delayed_end[0], 239)
        windows["B60"] = window_from_points(cal, "B60", D, delayed_anchor, delayed_end, evidence)
        windows["B60"]["nominal_b"] = iso(bar_time(*nominal_end))
        windows["B60"]["closing_extension_minutes"] = delayed_end[1] - nominal_end[1]
        windows["B60"]["decision_ready"] = iso(upper + timedelta(minutes=5))
    except ValueError:
        windows["B60"] = failed_window("B60", D, "calendar_out_of_range")
    for name in WINDOW_IDS:
        windows.setdefault(name, failed_window(name, D, "calendar_out_of_range"))
        windows[name]["timestamp_phase"] = phase
        windows[name]["first_bar_exception"] = phase in ("first_morning_bar", "first_afternoon_bar")
        windows[name]["endpoint_auction_to_close"] = endpoint_auction_to_close
        windows[name].setdefault("nominal_b", windows[name].get("b"))
        windows[name].setdefault("closing_extension_minutes", 0)
        if name == "anchor_prev_A60" and windows[name].get("b"):
            windows[name]["nominal_b"] = windows["A60"].get("nominal_b")
            windows[name]["closing_extension_minutes"] = windows["A60"].get(
                "closing_extension_minutes", 0
            )
        windows[name]["text_cutoff"] = iso(upper)
        windows[name]["price_input_cutoff"] = (
            iso(upper) if name == "B60" else windows.get("A60", {}).get("a")
        )
        if anchor is not None:
            windows[name]["anchor_prepublication_seconds"] = (
                lower - bar_time(*anchor)
            ).total_seconds()
    return {name: windows[name] for name in WINDOW_IDS}


def translate_window(cal: Calendar, window: dict, D: int, evidence: dict) -> dict:
    """Translate a frozen endpoint template to historical first-reaction day D."""
    if D not in cal.idx or window.get("a_day_offset") is None or window.get("b_day_offset") is None:
        return failed_window(window["window_id"], D, "calendar_out_of_range")
    a_day, b_day = cal.offset(D, window["a_day_offset"]), cal.offset(D, window["b_day_offset"])
    if a_day is None or b_day is None:
        return failed_window(window["window_id"], D, "calendar_out_of_range")
    result = window_from_points(
        cal, window["window_id"], D, (a_day, window["a_bar"]), (b_day, window["b_bar"]), evidence
    )
    extension = window.get("closing_extension_minutes", 0)
    result.update(
        endpoint_auction_to_close=window.get("endpoint_auction_to_close", False),
        closing_extension_minutes=extension,
        nominal_b=iso(bar_time(b_day, window["b_bar"] - extension)),
    )
    return result


def historical_windows(
    cal: Calendar,
    window: dict,
    cutoff: str | datetime,
    evidence: dict,
    est_start: int = 250,
    est_end: int = 30,
) -> list[dict]:
    if est_start < est_end or est_end < 0:
        raise ValueError("invalid_estimation_offsets")
    cutoff = local_time(cutoff)
    output = []
    for lag in range(est_start, est_end - 1, -1):
        D = cal.offset(window["D"], -lag) if window.get("D") in cal.idx else None
        result = (
            translate_window(cal, window, D, evidence)
            if D is not None
            else failed_window(window["window_id"], None, "calendar_out_of_range")
        )
        if result.get("b") and local_time(result["b"]) >= cutoff:
            result["status"] = "history_not_before_cutoff"
            result["reasons"].append("history_not_before_cutoff")
        output.append({**result, "historical_offset": -lag})
    return output


def bind_weight_days(specs, cal, lower):
    """Every usable window: weight day is before the earlier of prepublication anchor and start."""
    anchor = last_bar_before(cal, lower)
    for spec in specs.values():
        if spec.get("status") != "ok":
            continue
        wd = cal.offset(min(anchor, (spec["a_day"], spec["a_bar"]))[0], -1)
        spec.update(market_weight_day=wd, reference_day_offset=cal.idx[wd] - cal.idx[spec["D"]])
    return specs
