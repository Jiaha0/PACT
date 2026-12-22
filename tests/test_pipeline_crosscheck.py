"""End-to-end cross-checks of paired inference on the frozen 60-minute sample."""

from copy import deepcopy

import numpy as np
import pytest

from audit.audit import block_sensitivity, derive, paired_effects, read_baseline
from audit.check_pipeline import compare, expected_summary, pipeline_json


@pytest.fixture(scope="module")
def estimates():
    return expected_summary()


def test_pipeline_matches_event_scores(estimates):
    actual = pipeline_json("verify-release-stats", "--results-dir", "data_and_results")
    compare(estimates, actual)


@pytest.mark.parametrize(
    "path",
    [
        ("bootstrap", "seed"),
        ("single_turn_rest_689_A60_k10", "C-B", "point"),
        ("single_turn_rest_689_A60_k10", "C-E", "p_value"),
        ("single_turn_rest_689_A60_k10", "C-E", "holm_adjusted_p_value"),
        ("agentic_rest_689", "A60@10", "F_agent-B_agent", "ci95"),
        ("agentic_rest_689", "A60@30", "C_agent-F_agent", "n_questions"),
    ],
)
def test_pipeline_rejects_changed_result(estimates, path):
    altered = deepcopy(estimates)
    row = altered
    for part in path[:-1]:
        row = row[part]
    field = path[-1]
    if field == "ci95":
        row[field][1] += 0.000001
    elif field == "n_questions":
        del row[field]
    else:
        row[field] += 0.000001
    with pytest.raises(ValueError, match=path[-2]):
        compare(estimates, altered)


# Reference p-values from the paired exports. Preserve the integer numerator
# of each Monte Carlo p-value, including the one-count correction.
@pytest.mark.parametrize(
    "cutoff, raw, adjusted",
    [(10, [108, 57, 2957], [216, 171, 2957]), (30, [986, 24, 1], [986, 48, 3])],
)
def test_h2_family(cutoff, raw, adjusted):
    _, days, _, events = read_baseline()
    estimates = paired_effects(days, events, cutoff)
    family = ("B-D", "C-E", "(C-E)-(B-D)")
    for field, expected in (("p_value", raw), ("holm_adjusted_p_value", adjusted)):
        actual = [estimates[name][field] for name in family]
        np.testing.assert_allclose(actual, np.array(expected) / 5001, rtol=0, atol=1e-14)


def test_table_4_category_tests_from_event_means():
    # Recompute the raw tests from event means, independently of categories.csv.
    rows = derive()["categories.csv"]
    actual = {(row["group"], row["k"]): row["p_raw"] for row in rows}
    expected = {
        "Corporate": (2, 1),
        "Policy": (3666, 1),
        "Credit": (4026, 2),
        "Industry": (884, 1),
    }
    for name, numerators in expected.items():
        p = [actual[name, k] for k in (10, 30)]
        np.testing.assert_allclose(p, np.array(numerators) / 5001, rtol=0, atol=1e-14)


def test_main_and_tool_block_sensitivity():
    _, days, _, events = read_baseline()
    actual = dict(block_sensitivity(days, events))
    # C-B at both ranks, C-F@30, adjusted news gap at 30, single change, agent @10, @30 and change.
    expected = {
        5: [972, 1, 1, 6, 1, 141, 245, 2],
        10: [1033, 1, 1, 3, 1, 121, 210, 1],
        20: [1283, 1, 1, 3, 1, 118, 243, 2],
    }
    assert actual.keys() == expected.keys()
    for length, numerators in expected.items():
        np.testing.assert_allclose(actual[length], np.array(numerators) / 5001, rtol=0, atol=1e-14)
