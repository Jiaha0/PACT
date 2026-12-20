"""Fixed outputs from both return implementations before the kernels were shared."""

import numpy as np
import pytest

from pact.benchmark import returns, scoring
from pact.evaluation import outcomes, single_turn


@pytest.fixture(params=[returns, outcomes], ids=["benchmark", "evaluation"])
def api(request):
    return request.param


@pytest.fixture
def inputs():
    return dict(
        days=[20250102, 20250103],
        codes=["000001", "000002", "000003"],
        close=np.full((2, 240, 3), 8.0),
        volume=np.ones((2, 240, 3)),
        factor=np.ones((2, 3)),
        cap=np.array([[99.0, 1.0, np.nan], [30.0, 60.0, 10.0]]),
        listing=np.full(3, 20200101),
        delisting=np.full(3, 20300101),
        close_verified=np.ones((2, 3), dtype=bool),
    )


def test_endpoint_trade_age_lunch_and_official_close(api, inputs):
    inputs["volume"][0, 116:121] = 0
    inputs["close"][0, 117, 1] = np.nan
    inputs["close_verified"][0, 2] = False
    store = api.make_price_store(**inputs)
    morning = returns.endpoint_prices(store, 20250102, 119)
    assert morning["status"].tolist() == ["stale_accepted", "source_missing", "stale_accepted"]
    assert morning["bar"].tolist() == [115, -1, 115]
    assert morning["trade_age_upper_minutes"][0] == 5
    assert not returns.endpoint_prices(store, 20250102, 120)["valid"].any()
    assert returns.endpoint_prices(store, 20250102, 239)["status"][2] == "unverified_official_close"


def test_adjustments_and_first_error_priority(api, inputs):
    inputs["volume"][0, 10, :2] = 0
    inputs["close"][1, 70] = [5.0, 8.0, np.nan]
    inputs["factor"][1] = [2.0, np.nan, np.nan]
    store = api.make_price_store(**inputs)
    spec = dict(status="ok", a_day=20250102, a_bar=10, b_day=20250103, b_bar=70, window_id="A60")
    values, status, details = api.window_returns(store, spec, details=True)
    np.testing.assert_array_equal(values, [0.25, np.nan, np.nan])
    assert status.tolist() == [0, 5, 2]
    assert details["price_start_bar"].tolist() == [9, 9, 10]
    _, strict_status = api.window_returns(store, dict(spec, window_id="B60"))
    assert strict_status.tolist() == [3, 3, 2]


def test_reference_digest_coverage_threshold_and_cache_policy(api, inputs):
    store = api.make_price_store(**inputs)
    store["reference_cache_limit"] = 1
    spec = {"status": "ok", "market_weight_day": 20250102}
    # The third security cannot enter the denominator even when its return is known.
    observed = np.array([0.125, np.nan, 42.0])
    result = api.market_return(store, spec, observed)
    assert result["reference_content_sha256"] == (
        "b2e85662bcb824cb7f1a4f172857609468286d6b56f96f3f43c20452f093a8a1"
    )
    assert result["status"] == "ok"
    assert result["value"] == 0.125
    assert result["coverage"] == 0.99
    assert (result["n_expected"], result["n_valid"]) == (2, 1)
    assert (
        api.market_return(store, spec, observed, coverage_min=1)["status"] == "price_coverage_low"
    )
    api.market_return(store, dict(spec, market_weight_day=20250103), observed)
    assert list(store["reference_cache"]) == (
        [20250103] if api is outcomes else [20250102, 20250103]
    )


def test_shared_slope_missing_history_and_overlapping_windows(api):
    fit = api.fit_normal_returns(
        [[3, np.nan], [3, 1], [9, 1], [1, np.nan], [3, np.nan], [5, np.nan]],
        [-1, 0, 1, -1, 0, 1],
        [0, 0, 0, 1, 1, 1],
        0,
        [0, 1, 2, 3, 4, 5],
        [2, 3, 4, 5, 6, 7],
        long_window=True,
        min_pool=3,
        min_type=3,
        min_disjoint=3,
    )
    np.testing.assert_array_equal(fit["alpha_type"], [5, np.nan])
    np.testing.assert_array_equal(fit["beta"], [2.5, np.nan])
    np.testing.assert_array_equal(fit["sigma_type"], [np.sqrt(3.25), np.nan])
    assert fit["n_type_disjoint"].tolist() == [2, 1]
    assert fit["model_status"].tolist() == ["ok", "history_insufficient"]
    assert fit["scale_status"].tolist() == ["disjoint_support_low", "model_unavailable"]


def test_identity_change_is_effective_on_the_recorded_day(api):
    old_codes = {"000002": "000001"}
    change_dates = {"000002": 20250103}
    assert api.code_on_date("000002", 20250102, old_codes, change_dates) == "000001"
    assert api.code_on_date("000002", 20250103, old_codes, change_dates) == "000002"


def test_evaluation_validates_lazy_bars_without_materializing_them(inputs):
    class LazyBars:
        shape = (2, 240, 3)
        dtype = np.dtype(float)

        def __array__(self, *args, **kwargs):
            raise AssertionError("minute arrays must remain lazy")

    inputs["close"] = LazyBars()
    assert outcomes.make_price_store(**inputs)["close"] is inputs["close"]


def test_missing_return_bounds_combine_signed_coefficients_across_seeds():
    """Opposite forecasts refer to the same missing stock return on every run."""
    labels = [{"security_id": f"{i:06d}", "eligible": True, "Z": 0} for i in range(11)]
    labels[0]["Z"] = None
    picks = [{"security_id": row["security_id"], "direction": 1} for row in labels]
    runs = [picks[:10], [dict(picks[0], direction=-1), *picks[1:10]], picks[1:]]
    scores = [scoring.score_selection(run, labels, qid="fixture", window="A60") for run in runs]
    assert [s["upper"] for s in scores] == [0.1, 0.1, 0.0]
    result = single_turn._mean_score(scores)
    assert result["unknown_coefficients"] == {}
    assert result["lower"] == result["score"] == result["upper"] == 0
