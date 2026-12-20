"""Exercise the defaults used for the paper and the offline execution boundary."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pact.experiments import dispatch
from pact.extraction import scoring
from pact.retrieval.graph import HybridRetrieval
from pact.retrieval.ranking import _public_alias
from pact.serialization import canonical_json, sha256_text, strict_json_dumps
from pact.storage import load_prediction_config, load_retrieval_config


def test_graph_uses_primary_view_and_honors_explicit_selection():
    settings = load_retrieval_config()
    assert settings["version"] == "retrieval_v5"
    engine = HybridRetrieval(None, settings, None, index=object())
    engine._query_company_graph = Mock()
    when = "2025-05-12T09:00:00+08:00"
    engine.query_c("power", text_cutoff=when)
    assert (
        engine._query_company_graph.call_args.args[2]
        == load_prediction_config()["primary_c_view"]
        == "C5"
    )
    engine.query_c("power", text_cutoff=when, view="C6")
    assert engine._query_company_graph.call_args.args[2] == "C6"
    engine.link_c = Mock(side_effect=LookupError("specific links"))
    with pytest.raises(LookupError, match="specific links"):
        engine.query_c("power", text_cutoff=when, view="C2")
    engine.link_c.assert_called_once()
    with pytest.raises(ValueError, match="Unknown frozen graph view"):
        engine.query_c("power", text_cutoff=when, view="unknown")


def test_alias_identity_and_serialization():
    row = dict(
        node_id="n1",
        alias_source="report",
        text="电力",
        text_sha256=sha256_text("电力"),
        token_count=1,
        effective_from="2025-05-12T09:00:00+08:00",
    )
    expected = '["n1","电力","report","2025-05-12T09:00:00+08:00"]'
    assert _public_alias(row)["pit_link_id"] == "pit_link:" + sha256_text(expected)
    assert canonical_json({"b": float("nan"), "a": "电力"}) == '{"a":"电力","b":NaN}'
    with pytest.raises(ValueError):
        strict_json_dumps({"bad": float("nan")})


def test_default_scoring_includes_equity():
    result = scoring.score_facts([], [], ["unit"])
    assert result == scoring.score_facts([], [], ["unit"], version="extract_v4")
    assert all("holds_equity_in" in mode for mode in result["v4_extended"]["modes"].values())
    with pytest.raises(ValueError):
        scoring.score_facts([], [], [], version="unknown")


def test_offline_run_never_sends_pending_requests(monkeypatch):
    first = dispatch.SHARDS[0]
    monkeypatch.setattr(dispatch, "_index", lambda *args: {first: []})
    monkeypatch.setattr(dispatch, "_scout_pool", lambda db: (set(), "digest"))
    monkeypatch.setattr(dispatch, "_inherited", lambda *args: SimpleNamespace(check=lambda: None))
    monkeypatch.setattr(dispatch, "_rows", lambda *args: [{"status": "prepared"}])
    monkeypatch.setattr(dispatch, "_timings", lambda rows: [])
    monkeypatch.setattr(dispatch, "_flow", lambda *args: {})
    inspect_receipts = Mock(return_value={})
    monkeypatch.setattr(dispatch, "_inspect", inspect_receipts)
    send = Mock(side_effect=AssertionError("offline dispatch"))
    monkeypatch.setattr(dispatch, "_send", send)
    transport = Mock(side_effect=AssertionError("offline transport"))
    with pytest.raises(dispatch.PredictionGateError):
        dispatch.run_full_realtime(
            None, "unit", {}, [first], {"offline": True}, transport_factory=transport
        )
    assert inspect_receipts.call_args.kwargs["recover"] is False
    transport.assert_not_called()
    send.assert_not_called()


def test_csv_and_parquet_preserve_ids_and_unknown_returns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from pact.benchmark.scoring import read_labels

    rows = [
        {"security_id": "000001", "eligible": True, "Z": 1.25},
        {"security_id": "000002", "eligible": True, "Z": None},
    ]
    csv = tmp_path / "labels.csv"
    parquet = tmp_path / "labels.parquet"
    csv.write_text("security_id,eligible,Z\n000001,true,1.25\n000002,true,\n", encoding="utf8")
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    assert read_labels(csv) == read_labels(parquet) == rows
