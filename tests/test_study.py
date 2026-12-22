"""Numerical checks for paired readers, controls and review-defined subgroups."""

import csv

import numpy as np
import pytest

from audit.agreement import agreement
from audit.forest import forest_rows
from audit.report import check_value, write_tables
from audit.study import Study, _components, _read_panel, interval
from audit.tables import compute_tables


@pytest.fixture(scope="module")
def study():
    return Study()


@pytest.fixture(scope="module")
def tables(study):
    return compute_tables(study)


def test_pairing_and_penalties_reject_corruption(tmp_path):
    path = tmp_path / "data.csv"
    row = "event,reader,arm,k,score,valid,dup,other\nE,reader,A,10,-0.1,0,0.1,0\n"
    path.write_text(row, encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete"):
        _read_panel(path, ["E"], {"reader": ["A"]}, _components)
    path.write_text(row + row.splitlines()[1] + "\n", encoding="utf8")
    with pytest.raises(ValueError, match="Duplicate"):
        _read_panel(path, ["E"], {"reader": ["A"]}, _components)
    for score, dup in ((0, 0.1), (-0.15, 0.15), (float("nan"), 0)):
        with pytest.raises(ValueError):
            _components(dict(k=10, score=score, valid=0, dup=dup, other=0))


def test_card_ratios_use_paired_means(study):
    for reader, target in (
        ("Qwen", (0.971894104366, 0.8110, 1.1376)),
        ("DeepSeek", (0.958631367674, 0.8354, 1.1006)),
    ):
        ratio = study.card_share(reader)
        assert ratio[0] == pytest.approx(target[0], abs=1e-12)
        np.testing.assert_allclose(interval(ratio), target[1:], rtol=0, atol=0.00005)
    assert study.card_share("Qwen matched")[0] == pytest.approx(1.060860002336, abs=1e-12)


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
    assert [(r["n"], r["n_corporate"]) for r in rows[12::3]] == [(660, 178), (619, 171), (654, 178)]
    np.testing.assert_allclose(
        [r["share30_pct"] for r in rows[12:]],
        [97.2, 106.1, 95.9, 98.4, 105.8, 97.9, 96.2, 105.6, 96.6],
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
    assert [len(t) for t in tables.values()] == [17, 11, 11, 20, 22, 9, 21, 25]
    out = tmp_path / "tables"
    write_tables(out, tables, [{"window": "A60"}])
    with (out / "Table_3.csv").open(encoding="utf8") as stream:
        row = list(csv.DictReader(stream))[9]
    assert row["contrast"] == "C-B" and float(row["ci10_low"]) < 0 < float(row["ci10_high"])
    with pytest.raises(FileExistsError):
        write_tables(out, tables, [])
    assert check_value((-0.00004, 0.001011), "[-0.0000,+0.0010]") == 2
    assert check_value(0.00099, "<.001") == 1
    for value, text in ((0.001, "<.001"), (0.00001, "-0.0000"), (0.0045, "+.0044")):
        with pytest.raises(ValueError):
            check_value(value, text)
