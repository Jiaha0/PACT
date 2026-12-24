"""Input-integrity, pairing and path tests for the packaged implementation."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from pact import cli
from pact.evaluation.archive import _validate_pairs
from pact.evaluation.prediction import _calendar
from pact.storage import load_prediction_config

ROOT = Path(__file__).resolve().parents[1]

# Digests of the numeric exports and the exact configuration and schema bytes.
INPUTS = {
    "audit/agreement.json": "8c6232602a5aa81c3ec17440a2952bb53bb4bd66153902dd6d0df103c971d433",
    "audit/rank_components.csv": "0f6c2b9ae7438eb4aa801872941a34e6117fdf1b6d6ee8572e7b88055a9dd1fe",
    "audit/rank_days.csv": "79eb31af8f594b386212a8f52c0e37d43a679a71cfa1dc2befd2ca293e7b0100",
    "audit/controls.csv": "e9fa50a83631e5dccdedacf582db78cc3963bdba798833098518c6db62605dfb",
    "audit/evidence.csv": "f7832792d4e9febf04fa6963969fe1092f77fb295273ce78a818aaaf06d6ec03",
    "audit/filtered.csv": "4d7663fdd2e9baecfe70d32eb389e963087f3e0cafe217cc22ccbd106af4848c",
    "audit/reviews.csv": "43c2258d3cfe6de78df9124686e2e30f16da4d91f8715a3a247dfe0743d69b9d",
    "audit/categories.csv": "48620b31704291edbf4d6f5c09dfecaa26f6db060bdac01885a3be2202241f79",
    "audit/daily.csv": "206dc721d1ff4e9d6d7ce1a553f0770faffcd80c40930fefc110fb59b8b82186",
    "audit/event_means.csv": "fbf984774097e72a3b389fb08d07a11e8f062a6fc5059e2623a11fc91bd5cfb2",
    "configs/agent_v1_r3.toml": "8359af68651139ba6bc60ff93f95da7a4c44bb2158814446e041743a35a41ef3",
    "configs/answers_v2.toml": "04405d1007d7a741a0f8765e7d27ab692bba5a6a47c092c42ccee61fd761d650",
    "configs/extract_v4_p2_full_v1.toml": "8dfdd485ca91008b80bc2aa0662dfb576720b65931b61312e2b79657d7d4be89",
    "configs/extract_v4_p2_r2.toml": "32e4927394c042382cfec6823abed66d88ca098353ae97a1b229c398a4c7cec1",
    "configs/kg_v2.toml": "11e7c5c7880dcbc0b924c5201417874987174dd6229426203f855df8f3b8ad44",
    "configs/predict_v4_r5.toml": "313d6943ebc9612718aa549ca4e4f50c8bb0daf7e8c51c649e99eed471a93677",
    "configs/retrieval_v5.toml": "3f5534c6a23cae39220ef47712dd0d9efe0ba63869a84aa440ba6861f12f1b09",
    "schema/schema.sql": "a2533eb568b70a3807392e0e92547b7522f213e1b815158f7b03fe96034141a9",
    "data_and_results/agentic_experiment/agent_719_per_question_contrasts.csv": "a947f995b933e8cb60d14c55c61d4a596f109eff76449d616cf3b968b8f8df78",
    "data_and_results/benchmark_public/data/calendar.json": "4791c498976de329396b8a623b6fca65727db7f29aa56f1ae78b8983cd2cb8a3",
    "data_and_results/main_experiment_A_to_F/main_719_per_question_contrasts.csv": "2f971b4d7ce05a04d25b81af2961f299dae41091c171439f1d9e6bf2b18a5ece",
}


@pytest.mark.parametrize("path", sorted(INPUTS))
def test_input_bytes(path):
    assert sha256((ROOT / path).read_bytes()).hexdigest() == INPUTS[path]


def test_reject_invalid_pairing():
    days = list(range(345))
    rows = [{"qid": str(i), "D": i % 345, "value": 0.0} for i in range(660)]
    for incorrect in ([], rows[:-1], rows[:-1] + rows[:1]):
        with pytest.raises(ValueError, match="660 unique"):
            _validate_pairs({"A": rows, "B": incorrect}, days)
    with pytest.raises(ValueError, match="dates differ"):
        _validate_pairs({"A": rows, "B": [dict(rows[0], D=3), *rows[1:]]}, days)
    with pytest.raises(ValueError, match="Non-finite"):
        _validate_pairs({"A": [dict(rows[0], value=float("nan")), *rows[1:]]}, days)


def test_explicit_directory_supplies_calendar(tmp_path, monkeypatch):
    # An empty user-supplied calendar must fail even if a valid default calendar exists.
    path = tmp_path / "benchmark_public/data/calendar.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"days":[]}', encoding="utf-8")
    with pytest.raises(ValueError, match="calendar"):
        cli.main(["verify-release-stats", "--results-dir", str(tmp_path)])
    monkeypatch.setenv("BENCHMARK_ROOT", str(tmp_path / "missing"))
    valid = ROOT / "data_and_results/benchmark_public/data/calendar.json"
    assert len(_calendar(load_prediction_config(), path=valid)) == 345


def test_status_with_standalone_database(tmp_path, monkeypatch, capsys):
    for key in ("DATA_ROOT", "BULK_ROOT", "BENCHMARK_ROOT"):
        monkeypatch.setenv(key, str(tmp_path / "absent"))
    db = str(tmp_path / "fixture.sqlite")
    assert cli.main(["init-db", "--db", db]) == 0
    capsys.readouterr()
    assert cli.main(["status", "--db", db, "--read-only"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["data_root"] is None and info["bulk_root"] is None
    assert info["tables"]["run"] == 0
