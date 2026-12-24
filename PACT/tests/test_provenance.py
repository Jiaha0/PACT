"""Offline tests of the single-turn ledger and the original receipt chain."""

import json
import sqlite3
from contextlib import closing
from hashlib import sha256

import pytest

from pact.experiments import archive, design, provenance, realtime
from pact.experiments.responses import PredictionGateError
from pact.storage import load_prediction_config


def test_only_frozen_r5_shards_can_advance():
    config = load_prediction_config()
    assert tuple(config["shards"]) == design.SHARDS
    assert config["version"] == design.V4_R5
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            "CREATE TABLE prediction_realtime_request "
            "(experiment_version TEXT, shard TEXT, request_hash TEXT, status TEXT)"
        )
        for shard in config["shards"]:
            row = dict(
                experiment_version=config["version"],
                shard=shard,
                request_hash=shard,
                status="prepared",
            )
            db.execute(
                "INSERT INTO prediction_realtime_request VALUES (?,?,?,?)", tuple(row.values())
            )
            realtime._transition(db, row, "prepared", status="in_flight")
            assert row["status"] == "in_flight"
            with pytest.raises(PredictionGateError, match="already committed"):
                realtime._transition(db, row, "prepared", status="in_flight")
            realtime._transition(db, row, "in_flight", status="success")
        for version in (provenance.V2_R2, provenance.V3, *provenance.FULL_HISTORY):
            with pytest.raises(PredictionGateError, match="read-only"):
                realtime._transition(
                    db, dict(row, experiment_version=version), "success", status="prepared"
                )
        with pytest.raises(PredictionGateError, match="read-only"):
            realtime._transition(db, dict(row, shard="unexpected"), "success", status="prepared")
        assert db.execute("SELECT DISTINCT status FROM prediction_realtime_request").fetchall() == [
            ("success",)
        ]


def test_pilot_to_r5_preserves_original_stream_and_headers():
    # The pilot reused V2_R2. R5 must bind the V3 receipt as its immediate source.
    source = {
        "provenance": {"experiment_version": provenance.V2_R2},
        "meta": {"headers": {"x-request-id": "fixture"}, "http_status": 200, "elapsed_ms": 5},
        "body": b'data: {"id":"fixture"}\r\n\r\ndata: [DONE]\r\n\r\n',
    }
    row = dict(
        experiment_version=provenance.V3,
        run_id=10,
        request_hash="pilot",
        started_at="start",
        body_json="{}",
        source=source,
    )
    pilot = provenance.rebound(row, "end")
    metadata, body = pilot.split(b"\n", 1)
    assert json.loads(metadata)["reused_from_v2_r2"] == source["provenance"]
    receipt = {"experiment_version": provenance.V3, "raw_cache_sha256": sha256(pilot).hexdigest()}
    current = dict(
        row,
        experiment_version=design.V4_R5,
        run_id=11,
        request_hash="current",
        source={"provenance": receipt, "meta": json.loads(metadata), "body": body},
    )
    copied = provenance.rebound(current, "final")
    header, stream = copied.split(b"\n", 1)
    assert stream == source["body"]
    assert json.loads(header) == dict(
        source["meta"],
        started_at="start",
        finished_at="final",
        run_id=11,
        request_hash="current",
        body_json="{}",
        reused_from_v3=receipt,
    )
    with pytest.raises(PredictionGateError, match="provenance"):
        realtime._decode(load_prediction_config(), current, copied + b"changed")
    with pytest.raises(PredictionGateError, match="provenance"):
        provenance.binding(dict(current, source=source))


def test_replay_preserves_r4_usage_ceiling(tmp_path, monkeypatch):
    """The historical over-limit response stays invalid after its cost is recovered."""
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    config = provenance.replay_settings(provenance.V4_R4)
    row = dict(
        experiment_version=provenance.V4_R4,
        request_hash=provenance.R4_OVERFLOW_HASH,
        run_id=12,
        started_at="start",
        body_json="{}",
        shard=design.SHARDS[5],
    )
    stream = {
        "choices": [{"delta": {"content": "malformed"}, "finish_reason": "length"}],
        "usage": {
            "prompt_tokens": 8791,
            "completion_tokens": 4270,
            "total_tokens": 13061,
            "reasoning_tokens": 3584,
        },
    }
    meta = dict(
        provenance.binding(row),
        elapsed_ms=5,
        headers={"x-request-id": "fixture"},
        finished_at="end",
        http_status=200,
        post_started_at="2026-01-01T00:00:00+00:00",
        post_started_ns=0,
        post_wire_sent_ns=500,
        post_finished_ns=5000000,
        key_slot=0,
    )
    body = b"data: " + json.dumps(stream).encode() + b"\n\ndata: [DONE]\n\n"
    raw = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode() + b"\n" + body
    old = realtime._decode(config, row, raw)
    assert old["status"] == "invalid" and old["cost_cny"] is None
    row.update(old)
    path = tmp_path / row["raw_cache_relpath"]
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    assert archive._frozen_receipt(row, config)["body"] == body
    active = load_prediction_config()
    with pytest.raises(PredictionGateError, match="usage ceiling"):
        archive._frozen_receipt(row, active)
    result = realtime._decode(active, row, raw)
    assert result["status"] == "invalid" and result["cost_cny"] == "0.0411928"
    assert result["error"] == "Strict JSON parse failed"
    with pytest.raises(PredictionGateError, match="SHA256 mismatch"):
        archive._frozen_receipt(dict(row, raw_cache_sha256="0" * 64), config)


def test_reuse_order_is_frozen_within_each_shard():
    expected, index = {}, {}
    for version, sizes in (
        (provenance.V4_R2, [20, 348, 900, 453]),
        (provenance.V4_R3, [0, 0, 0, 447, 900]),
        (provenance.V4_R4, [0] * 5 + [900] * 7 + [561]),
    ):
        for shard, size in zip(design.SHARDS, sizes):
            for i in range(size):
                key = (version, shard, i)
                expected[key] = (shard, "B")
                index[key] = ("fixture", {"provenance": {"experiment_version": version}})
    groups = archive.group_sources(index, expected)
    assert sum(map(len, groups.values())) == 1721 + 1347 + 6861
    index[provenance.V4_R3, design.SHARDS[3], 0] = ("changed", None)
    with pytest.raises(PredictionGateError, match="R3/R4"):
        archive.group_sources(index, expected)
