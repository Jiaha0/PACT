"""Offline regression tests against the archived scores and pre-refactor estimates."""

import csv
import json
from collections import Counter
from itertools import product
from math import fsum, isfinite
from pathlib import Path

import numpy as np
import pytest

from audit.reproduce import bootstrap, holm
from pact.benchmark.scoring import date_block_bootstrap

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "audit"
DATA = ROOT / "data_and_results"
SINGLE = DATA / "main_experiment_A_to_F/main_719_per_question_contrasts.csv"
AGENT = DATA / "agentic_experiment/agent_719_per_question_contrasts.csv"
ARMS = (*"ABCDEF", "B_agent", "C_agent", "F_agent")
GROUPS = {"Corporate": 178, "Policy": 278, "Credit": 166, "Industry": 38}
CUTOFFS = (10, 30)
ATOL = 1e-12


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


@pytest.fixture(scope="module")
def days():
    dates = json.loads((DATA / "benchmark_public/data/calendar.json").read_bytes())["days"]
    result = [day for day in dates if 20250507 <= day <= 20260930]
    assert len(result) == 345 and result == sorted(set(result))
    return result


@pytest.fixture(scope="module")
def events(days):
    """Index the 11,880 rows independently of the analysis loader."""
    records, metadata = {}, {}
    for row in read_rows(AUDIT / "event_means.csv"):
        q, arm, k = row["event"], row["arm"], int(row["k"])
        day, group, runs = int(row["day"]), row["group"], int(row["runs"])
        assert 1 <= day <= len(days) and group in GROUPS
        assert metadata.setdefault(q, (day, group)) == (day, group)
        assert runs == (1 if arm.endswith("_agent") else 3)
        score, valid, dup, other = (float(row[f]) for f in ("score", "valid", "dup", "other"))
        assert (q, k, arm) not in records
        assert abs(score - (valid - dup - other)) < ATOL
        assert min(dup, other) >= 0 and abs(valid) + dup + other <= 1 + ATOL
        for penalty in (dup, other):
            count = penalty * runs * k
            assert abs(count - round(count)) < ATOL
        records[q, k, arm] = (score, valid, dup, other)
    assert len(metadata) == 660 and set(records) == set(product(metadata, CUTOFFS, ARMS))
    return records, metadata


def test_archived_contrasts_and_support(events, days):
    """Check all exports and reconstruct the 15,840 paired A60 differences."""
    records, metadata = events
    dates, support = {}, {}
    for path, count, width in [(SINGLE, 46908, 9), (AGENT, 15636, 3)]:
        splits = {"dev_30": {}, "rest_689": {}, "all_719": {}}
        for row in read_rows(path):
            q, window, k = row["question_id"], row["window"], int(row["k"])
            date, name = int(row["reaction_day"]), row["contrast"]
            assert dates.setdefault(q, date) == date and date in days
            assert row.get("pool", "native_window") == "native_window"
            value = float(row["value"])
            lo, hi = float(row["identification_lower"]), float(row["identification_upper"])
            assert isfinite(value) and lo <= value <= hi and abs(lo + hi - 2 * value) < ATOL
            key = q, window, k, name
            split = splits[row["evaluation_set"]]
            assert key not in split
            split[key] = value, lo, hi

        dev, held, full = splits["dev_30"], splits["rest_689"], splits["all_719"]
        assert len(dev) + len(held) + len(full) == count
        assert dev.keys().isdisjoint(held) and full == dev | held
        for split, expected in [(dev, (30, 26)), (held, (660, 587))]:
            for window, size in zip(("A60", "A5d"), expected):
                ids = {q for q, w, _, _ in split if w == window}
                labels = {name for _, w, _, name in split if w == window}
                assert len(ids) == size and len(labels) == width
                assert all(key in split for key in product(ids, [window], CUTOFFS, labels))
                tag = ("dev" if split is dev else "held", window)
                assert support.setdefault(tag, ids) == ids
        assert support["held", "A60"] == metadata.keys()
        assert support["dev", "A60"].isdisjoint(metadata)
        assert support["held", "A5d"] <= metadata.keys()
        assert support["dev", "A5d"] <= support["dev", "A60"]

        for (q, window, k, name), (value, _, _) in held.items():
            if window != "A60":
                continue
            assert dates[q] == days[metadata[q][0] - 1]
            if name == "(C-E)-(B-D)":
                expected = fsum(
                    sign * records[q, k, arm][0] for arm, sign in zip("CEBD", (1, -1, -1, 1))
                )
            else:
                left, right = name.split("-")
                expected = records[q, k, left][0] - records[q, k, right][0]
            assert abs(value - expected) < ATOL, (q, k, name)
        if path == SINGLE:
            means = [
                fsum(held[q, "A5d", k, "C-B"][0] for q in support["held", "A5d"]) / 587
                for k in CUTOFFS
            ]
            np.testing.assert_allclose(
                means, [0.00257385294965941, 0.04725462343113157], atol=ATOL, rtol=0
            )


def test_category_decomposition(events):
    records, metadata = events
    rows = list(read_rows(AUDIT / "categories.csv"))
    summary = {(row["group"], int(row["k"])): row for row in rows}
    assert len(rows) == 8 and set(summary) == set(product(GROUPS, CUTOFFS))
    parts = {}
    for (group, k), row in summary.items():
        questions = [q for q, (_, g) in metadata.items() if g == group]
        assert len(questions) == int(row["n"]) == GROUPS[group]
        # Positive penalty contributions mean that graph retrieval incurred fewer penalties.
        delta = np.array([records[q, k, "C"] for q in questions]) - np.array(
            [records[q, k, "B"] for q in questions]
        )
        totals = delta[:, 1:].sum(axis=0) * [1, -1, -1]
        expected = [float(row[key]) for key in ("valid", "duplicate", "other")]
        np.testing.assert_allclose(totals, expected, atol=ATOL, rtol=0)
        parts[group, k] = totals
    corporate = parts["Corporate", 10]
    overall = sum(parts[g, 30] for g in GROUPS)
    assert corporate[0] / corporate.sum() == pytest.approx(0.7779103356467196, abs=ATOL)
    assert overall[1:].sum() / overall.sum() == pytest.approx(0.9622213725245707, abs=ATOL)
    p30 = holm([float(summary[g, 30]["p_raw"]) for g in GROUPS])
    np.testing.assert_allclose(p30, [4 / 5001] * 4, atol=ATOL, rtol=0)
    p10 = holm([float(summary[g, 10]["p_raw"]) for g in GROUPS])
    np.testing.assert_allclose(p10, [8 / 5001, 1, 1, 2652 / 5001], atol=ATOL, rtol=0)


def test_bootstrap_against_archived_estimates(events, days):
    """Compare both implementations with the original 5,000-draw event-weighted analysis."""
    records, metadata = events
    daily = list(read_rows(AUDIT / "daily.csv"))
    assert [int(row["day"]) for row in daily] == list(range(1, 346))
    counts = np.array([int(row["n"]) for row in daily])
    assert (counts == 0).sum() == 87
    event_counts = Counter(day for day, _ in metadata.values())
    assert counts.tolist() == [event_counts[d] for d in range(1, len(days) + 1)]
    gaps = {}
    sums = np.zeros((len(days), 4))
    for q, (day, _) in metadata.items():
        a, b, c, d = [
            records[q, k, "C" + suffix][0] - records[q, k, "B" + suffix][0]
            for suffix in ("", "_agent")
            for k in CUTOFFS
        ]
        sums[day - 1] += (a, b, c, d)
        gaps[q] = (a, b, c, d, b - a, d - c)
    columns = ("single10", "single30", "agent10", "agent30")
    stored = [[float(row[key]) for key in columns] for row in daily]
    np.testing.assert_allclose(sums, stored, atol=ATOL, rtol=0)

    # Rows are single-turn @10, @30, agentic @10, @30, then both changes in gap.
    # Columns are the estimate, interval endpoints and centered two-sided p-value.
    expected = [
        [0.008801322998300325, -0.005295269151590182, 0.022267969139059627, 1033 / 5001],
        [0.055497284643103065, 0.04407113697606252, 0.06586424093623162, 1 / 5001],
        [0.01603709189712973, 0.0016533743325607114, 0.029054608796354606, 121 / 5001],
        [-0.016438343934400173, -0.0327494030850812, -0.001107815990425979, 210 / 5001],
        [0.04669596164480274, 0.03614869812007076, 0.05595230754528084, 1 / 5001],
        [-0.03247543583152989, -0.048698464886721415, -0.016969068176488446, 1 / 5001],
    ]
    inputs = np.column_stack((sums, sums[:, 1] - sums[:, 0], sums[:, 3] - sums[:, 2]))
    np.testing.assert_allclose(
        np.column_stack(bootstrap(inputs, counts)), expected, atol=ATOL, rtol=0
    )
    for i, target in enumerate(expected):
        rows = [{"qid": q, "D": days[metadata[q][0] - 1], "value": gaps[q][i]} for q in gaps]
        result = date_block_bootstrap(rows, days, seed=20261213, block_length=10, n_bootstrap=5000)
        actual = [result[key] for key in ("point", "lower", "upper", "p_value")]
        np.testing.assert_allclose(actual, target, atol=ATOL, rtol=0)
