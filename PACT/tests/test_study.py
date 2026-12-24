"""Numerical checks for paired readers, controls and review-defined subgroups."""

import csv

import numpy as np
import pytest

from audit.agreement import agreement
from audit.figures import quota_gaps, violations
from audit.forest import forest_rows
from audit.ranks import rank_curves
from audit.report import check_value, compare_plot, write_tables
from audit.reproduce import holm
from audit.study import SEEDS, Study, _components, _read_panel, interval, p_value
from audit.tables import compute_tables


@pytest.fixture(scope="module")
def study():
    return Study()


@pytest.fixture(scope="module")
def tables(study):
    return compute_tables(study)


def test_pairing_and_penalties_reject_corruption(tmp_path):
    path = tmp_path / "data.csv"
    keys = [("reader", "A", 10, seed) for seed in SEEDS]
    row = "event,reader,arm,k,seed,score,valid,dup,other\nE,reader,A,10,202601,-0.1,0,0.1,0\n"
    path.write_text(row, encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete"):
        _read_panel(path, ["E"], keys, 4, _components)
    path.write_text(row + row.splitlines()[1] + "\n", encoding="utf8")
    with pytest.raises(ValueError, match="Duplicate"):
        _read_panel(path, ["E"], keys, 4, _components)
    path.write_text(row.replace("202601", "202604"), encoding="utf8")
    with pytest.raises(ValueError, match="Unexpected"):
        _read_panel(path, ["E"], keys, 4, _components)
    for score, dup in ((0, 0.1), (-0.15, 0.15), (float("nan"), 0)):
        with pytest.raises(ValueError):
            _components(dict(k=10, score=score, valid=0, dup=dup, other=0))


def test_card_ratios_use_paired_means(study):
    for reader, arm, target in (
        ("Qwen", "B_c", (1.0198256389858085, 0.8931, 1.1744)),
        ("Qwen", "B_l", (0.9438159659945458, 0.8269, 1.0942)),
        ("DeepSeek", "B_c", (0.958631367674, 0.8354, 1.1006)),
    ):
        ratio = study.card_share(reader, arm=arm)
        assert ratio[0] == pytest.approx(target[0], abs=1e-12)
        np.testing.assert_allclose(interval(ratio), target[1:], rtol=0, atol=0.00005)
    assert study.card_share("Qwen", seed=202601)[0] == pytest.approx(1.060860002336, abs=1e-12)


def test_reader_interaction_families_and_audit_samples(tables):
    rows = tables["A5"]
    for i, expected in enumerate(
        ((0.0376, 0.0016, 0.0096), (0.0365, 0.0224, 0.1176), (-0.0011, 1.0, 1.0))
    ):
        row = rows[i]
        np.testing.assert_allclose(
            [row["interaction"], row["interaction_p4"], row["interaction_p24"]],
            expected,
            rtol=0,
            atol=0.00005,
        )
    assert rows[3]["corporate_p6"] == pytest.approx(0.057, abs=0.00005)
    assert rows[3]["corporate_delta10"] == pytest.approx(0.0303, abs=0.00005)
    np.testing.assert_allclose(
        [[r["corporate_delta10"], r["interaction_p4"]] for r in rows[12:16]],
        [[0.0205, 0.0300], [0.0201, 0.0284], [0.0254, 0.0112], [0.0224, 0.0240]],
        rtol=0,
        atol=0.00005,
    )
    assert [(r["n"], r["n_corporate"]) for r in rows[16::4]] == [(660, 178), (619, 171), (654, 178)]
    np.testing.assert_allclose(
        [r["share30_pct"] for r in rows[16:]],
        [102.0, 94.4, 106.1, 95.9, 102.1, 94.0, 105.8, 97.9, 101.0, 93.3, 105.6, 96.6],
        rtol=0,
        atol=0.05,
    )


def test_fixed_positions_and_score_components(tables):
    for row in tables["A3"]:
        for k in ("10", "30"):
            if "delta" + k in row:
                assert row["delta" + k] == pytest.approx(
                    row["valid" + k] - row["dup" + k] - row["other" + k], abs=1e-12
                )
    for row in tables["A6"]:
        if row["panel"] == "B":
            assert row["lambda025"] == pytest.approx(
                0.75 * row["lambda0"] + 0.25 * row["lambda1"], abs=1e-12
            )
    assert tables["A4"][-2]["mean30"] == pytest.approx(-0.0144, abs=0.00005)
    assert tables["A4"][-2]["matched30"] == pytest.approx(-0.0127, abs=0.00005)
    assert tables["5"][-1]["share10"] == pytest.approx(72.0, abs=0.05)
    assert tables["5"][-2]["share10"] == pytest.approx(81.3, abs=0.05)


def test_agreement_and_horizons(study, tables):
    with pytest.raises(ValueError):
        agreement([[1, 2], [0, -1]])
    assert tables["A2"][11]["matches"] == 187
    assert tables["A2"][11]["kappa"] == pytest.approx(0.865, abs=0.0005)
    assert tables["A2"][-1]["matches"] == 680
    rows = list(forest_rows(study))
    assert len(rows) == 40
    overall = [r for r in rows if r["group"] == "all" and r["contrast"] == "C-B"]
    assert [r["n_supported"] for r in overall] == [660, 660, 587, 587]
    np.testing.assert_allclose(
        [r["estimate"] for r in overall], [0.0088, 0.0555, 0.0026, 0.0473], rtol=0, atol=0.00005
    )


def test_table_export_and_rounding(tmp_path, tables):
    assert [len(t) for t in tables.values()] == [19, 12, 11, 20, 28, 9, 28, 29, 6]
    out = tmp_path / "tables"
    write_tables(out, tables, {"forest": [{"window": "A60"}]})
    with (out / "Table_3.csv").open(encoding="utf8") as stream:
        row = list(csv.DictReader(stream))[10]
    assert row["contrast"] == "C-B" and float(row["ci10_low"]) < 0 < float(row["ci10_high"])
    with pytest.raises(FileExistsError):
        write_tables(out, tables, {})
    assert check_value((-0.00004, 0.001011), "[-0.0000,+0.0010]") == 2
    assert check_value(0.00099, "<.001") == 1
    for value, text in ((0.001, "<.001"), (0.00001, "-0.0000"), (0.0045, "+.0044")):
        with pytest.raises(ValueError):
            check_value(value, text)


def test_paired_seed_contrasts(study, tables):
    for arm in ("B", "C", "B_c", "B_l", "F_c", "C_0"):
        for k in (10, 30):
            seeds = [study.arm(arm, k, seed=seed) for seed in SEEDS]
            np.testing.assert_allclose(
                np.mean(seeds, axis=0), study.arm(arm, k), rtol=0, atol=1e-12
            )
    with pytest.raises(ValueError, match="No scores"):
        study.arm("B_l", 10, "DeepSeek")
    with pytest.raises(ValueError, match="No scores"):
        study.gap("C", "B_c", 30, "DeepSeek", seed=202602)
    rows = tables["A7"]
    for row in rows:
        assert row["mean"] == pytest.approx(np.mean([row[f"seed_{s}"] for s in SEEDS]), abs=1e-12)
    np.testing.assert_allclose(
        [r["mean"] for r in rows],
        [0.0205, 0.0201, 0.0254, 0.0224, 0.0109, 0.0081],
        rtol=0,
        atol=0.00005,
    )
    np.testing.assert_allclose(
        [r["p"] for r in rows],
        [0.0382, 0.0386, 0.0050, 0.0142, 0.1242, 0.2687],
        rtol=0,
        atol=0.00005,
    )
    np.testing.assert_allclose(
        [rows[0][f"seed_{s}"] for s in SEEDS], [0.0238, 0.0202, 0.0174], rtol=0, atol=0.00005
    )


@pytest.mark.parametrize(
    ("arm", "expected"),
    [
        ("B_c", (0.0414, 0.0382, 0.0584)),
        ("B_l", (0.0102, 0.0050, 0.0080)),
    ],
)
def test_card_block_length(study, arm, expected):
    effects = study.gap("C", arm, 10)[:, 0]
    p = [p_value(study.sample(effects, study.corporate, length)) for length in (5, 10, 20)]
    np.testing.assert_allclose(p, expected, rtol=0, atol=0.00005)


def test_rank_aggregation_and_plot_pairing(study):
    depth, bands = rank_curves(study)
    assert (len(depth), len(bands)) == (300, 90)
    for row in depth:
        assert row["gap"] == pytest.approx(row["valid"] + row["dup"] + row["other"], abs=1e-12)
    at_ten = next(r for r in bands if r["contrast"] == "Text" and r["k"] == 10)
    expected = study.sample(study.gap("C", "B", 10)[:, 0])
    np.testing.assert_allclose(
        [at_ten[k] for k in ("estimate", "low", "high")],
        [expected[0], *interval(expected)],
        rtol=0,
        atol=1e-12,
    )
    keys = ("contrast", "k")
    compare_plot("bands", bands, reversed(bands), keys)
    for bad in (bands[1:], [*bands, bands[0]], [dict(bands[0], high=9), *bands[1:]]):
        with pytest.raises(ValueError):
            compare_plot("bands", bands, bad, keys)


def test_tool_quota_and_slot_denominators(study, tables):
    quotas = list(quota_gaps(study))
    for q, row in zip(quotas, tables["5"][-2:], strict=True):
        assert q["gap"] == pytest.approx(q["valid"] + q["dup"] + q["other"])
        assert 100 * (q["dup"] + q["other"]) / q["gap"] == pytest.approx(row["share10"])
    invalid = {r["method"]: r for r in violations(study)}
    assert len(invalid) == 8
    assert invalid["A"]["denominator"] == 19800 and invalid["A"]["repeats"] == 16
    assert invalid["C"]["rate"] == pytest.approx(248 / 19800)
    assert invalid["B_agent_sym"]["denominator"] == 6600
    assert invalid["B_agent_sym"]["other"] == 108


def test_adjacent_card_steps_use_a_five_comparison_family(tables):
    steps = [r for r in tables["A3"] if r["panel"] == "A" and r["events"] == "Corporate"][:5]
    assert [r["contrast"] for r in steps] == ["B_c-B", "B_l-B_c", "F_c-B_l", "C_0-F_c", "C-C_0"]
    corrected = holm([r["p10"] for r in steps])
    np.testing.assert_allclose(corrected[2:4], [0.356, 0.269], rtol=0, atol=0.0005)
