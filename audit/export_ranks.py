"""Reduce scored positions to rank totals for Figure 2. Requires a private scoring snapshot."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from .export_controls import REPEATED, read_csv, write_csv
from .export_events import FIXED, SCOPE
from .study import DEPTHS, FILTERED, SEEDS, Study

CARDS = """
SELECT request_hash, result_json FROM prediction_cards3_score
WHERE phase='receipt' AND scoring_mode='strict'
  AND window_code='A60' AND k=30 AND score IS NOT NULL
"""
DEEPSEEK = """
SELECT question_id, condition, seed, result_json
FROM prediction_ext_r4_request JOIN prediction_ext_r4_score USING(request_hash,phase)
WHERE experiment_version='predict_v6_ext_ds0324_r4' AND phase='receipt'
  AND condition IN ('B','B_card','C5') AND scoring_mode='fence_stripped_primary'
  AND window_code='A60' AND k=30 AND score IS NOT NULL
"""


def positions(record):
    """Return signed valid contributions and the two nonnegative penalty indicators."""
    slots = record["positions"]
    if (record["status"], record["k"], len(slots)) != ("scored", 30, 30):
        raise ValueError("Expected a complete scored list")
    result = np.zeros((30, 3))
    for i, slot in enumerate(slots):
        value, status = slot["contribution"], slot["status"]
        if slot["position"] != i + 1 or not -1 <= value <= 1:
            raise ValueError("Invalid position or contribution")
        if status in ("ok", "future_label_missing"):
            if status == "future_label_missing" and value != 0:
                raise ValueError("Invalid missing-outcome score")
            result[i, 0] = value
        elif (
            status
            in (
                "duplicate_security_id",
                "invalid_security_id",
                "invalid_direction",
                "missing_prediction",
                "invalid_output",
            )
            and value == -1
        ):
            result[i, 1 if status == "duplicate_security_id" else 2] = 1
        else:
            raise ValueError("Unexpected slot status or penalty")
    return result


def records(db, source):
    path = source / "cards3_receipt_bindings.csv"
    manifest = json.loads((source / "final_reproducibility_manifest.json").read_bytes())
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files"][path.name]["sha256"]:
        raise ValueError("Card bindings do not match the export manifest")
    bindings = {
        r["request_hash"]: (r["question_id"], r["condition"], int(r["seed"]))
        for r in read_csv(path)
    }
    if len(bindings) != 8628:
        raise ValueError("Incomplete card bindings")
    for event, arm, seed, _, payload, _ in db.execute(
        FIXED + SCOPE + " AND k=30 AND condition IN ('B','C')"
    ):
        yield event, "Qwen", arm, seed, payload
    for key, payload in db.execute(CARDS):
        event, arm, seed = bindings[key]
        if arm in ("B_card", "B_card_long"):
            yield event, "Qwen", REPEATED[arm], seed, payload
    for event, arm, seed, payload in db.execute(DEEPSEEK):
        yield event, "DeepSeek", REPEATED[arm], seed, payload


def read_positions(db, source, study):
    """Validate every event, condition and seed at both published cutoffs."""
    indices = {q: i for i, q in enumerate(study.ids)}
    values = {
        (reader, arm, seed): np.full((len(indices), 30, 3), np.nan)
        for reader, baselines in FILTERED.items()
        for arm in ("C", *baselines)
        for seed in (SEEDS if reader == "Qwen" else SEEDS[:1])
    }
    labels = {}
    for event, reader, arm, seed, payload in records(db, source):
        if event not in indices:
            continue
        record = json.loads(payload)
        target = values[reader, arm, seed][indices[event]]
        if event != record["qid"] or not np.isnan(target[0, 0]):
            raise ValueError("Unexpected or duplicate ranking")
        if labels.setdefault(event, record["label_fingerprint"]) != record["label_fingerprint"]:
            raise ValueError("Scoring labels differ across systems")
        target[:] = positions(record)
    for (reader, arm, seed), runs in values.items():
        if not np.isfinite(runs).all():
            raise ValueError("Missing ranking")
        for k in DEPTHS:
            actual = runs[:, :k].mean(axis=1)
            expected = study.arm(arm, k, reader, seed=seed)[:, 1:]
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    return values


def export(source, database, destination):
    """Keep only paired sums. No text, issuer identifiers or individual rankings are exported."""
    study = Study()
    wal = Path(str(database) + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("Use a checkpointed offline snapshot")
    uri = database.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        values = read_positions(db, source, study)
    components, daily = [], []
    for reader, baselines in FILTERED.items():
        seeds = SEEDS if reader == "Qwen" else SEEDS[:1]
        for arm in baselines:
            diff = sum(values[reader, "C", s] - values[reader, arm, s] for s in seeds)
            for name, mask in (("Corporate", study.corporate), ("Other", ~study.corporate)):
                for rank, totals in enumerate(diff[mask].sum(axis=0), 1):
                    components.append((reader, name, arm, rank, *totals))
            if reader == "Qwen":
                gap = diff[:, :, 0] - diff[:, :, 1] - diff[:, :, 2]
                for day in np.unique(study.days):
                    daily.append((arm, day + 1, *gap[study.days == day].sum(axis=0)))
    destination.mkdir(parents=True, exist_ok=False)
    write_csv(
        destination, "rank_components.csv", "reader group baseline rank valid dup other", components
    )
    headings = "baseline day " + " ".join(f"rank_{i}" for i in range(1, 31))
    write_csv(destination, "rank_days.csv", headings, daily)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Scored export directory with request bindings")
    parser.add_argument("database", type=Path, help="Checkpointed read-only scoring snapshot")
    parser.add_argument("destination", type=Path, help="New directory for the two rank summaries")
    args = parser.parse_args()
    export(args.source, args.database, args.destination)
