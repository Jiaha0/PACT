"""Check A60 event scores against the two archived paired-contrast exports, offline."""

import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data_and_results"
SINGLE = ("B-A", "C-A", "F-A", "C-B", "C-F", "F-B", "B-D", "C-E", "(C-E)-(B-D)")
AGENT = ("C_agent-B_agent", "C_agent-F_agent", "F_agent-B_agent")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def verify(path, labels, scores, dates):
    missing = {(q, k, name) for q in dates for k in (10, 30) for name in labels}
    expected = len(missing)
    largest = 0.0
    for row in rows(path):
        if (
            row["evaluation_set"] != "rest_689"
            or row["window"] != "A60"
            or row.get("pool", "native_window") != "native_window"
            or row["k"] not in ("10", "30")
        ):
            continue
        q, k, name = row["question_id"], int(row["k"]), row["contrast"]
        key = q, k, name
        if key not in missing or int(row["reaction_day"]) != dates[q]:
            raise ValueError(f"Unexpected pair, duplicate or date mismatch: {key}")
        missing.remove(key)
        if name == "(C-E)-(B-D)":
            value = (scores[q, "C", k] - scores[q, "E", k]) - (
                scores[q, "B", k] - scores[q, "D", k]
            )
        else:
            a, b = name.split("-")
            value = scores[q, a, k] - scores[q, b, k]
        difference = abs(value - float(row["value"]))
        if not math.isfinite(difference) or difference > 1e-12:
            raise ValueError(f"Contrast mismatch: {key}")
        largest = max(largest, difference)
    if missing:
        raise ValueError(f"{len(missing)} contrasts missing in {path.name}")
    print(f"{path.name}  {expected:,} pairs agree, maximum absolute error {largest:.3g}")


def main():
    calendar = json.loads((DATA / "benchmark_public/data/calendar.json").read_bytes())["days"]
    days = [d for d in calendar if 20250507 <= d <= 20260930]
    if len(days) != 345 or days != sorted(set(days)):
        raise ValueError("Unexpected A60 calendar")
    scores, dates = {}, {}
    for row in rows(HERE / "event_means.csv"):
        q, day = row["event"], int(row["day"])
        key = q, row["arm"], int(row["k"])
        if (
            not 1 <= day <= len(days)
            or dates.setdefault(q, days[day - 1]) != days[day - 1]
            or key in scores
        ):
            raise ValueError(f"Inconsistent event or duplicate: {key}")
        scores[key] = float(row["score"])
    if len(dates) != 660 or len(scores) != 660 * 9 * 2:
        raise ValueError("Unexpected A60 event counts")
    verify(
        DATA / "main_experiment_A_to_F/main_719_per_question_contrasts.csv", SINGLE, scores, dates
    )
    verify(DATA / "agentic_experiment/agent_719_per_question_contrasts.csv", AGENT, scores, dates)


if __name__ == "__main__":
    main()
