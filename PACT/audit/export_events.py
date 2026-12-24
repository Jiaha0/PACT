"""Internal, read-only export of A60 event means. No model calls or raw text output."""

import argparse
import csv
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path

SEEDS = (202601, 202602, 202603)
FIXED = """
 SELECT question_id, condition, seed, k, result_json, score
 FROM prediction_realtime_request JOIN prediction_realtime_score USING(request_hash)
 WHERE experiment_version='predict_v4_r5' AND (
   (condition='A' AND view_name='none' AND retrieval_mode='none') OR
   (condition='B' AND view_name='B_core' AND retrieval_mode='hybrid') OR
   (condition='C' AND view_name='C5' AND retrieval_mode='hybrid') OR
   (condition IN ('D','E') AND view_name=condition AND retrieval_mode='background') OR
   (condition='F' AND view_name='F' AND retrieval_mode='hybrid'))
"""
AGENT = """
 SELECT question_id, condition, seed, k, result_json, score
 FROM prediction_agent_r3_episode JOIN prediction_agent_r3_score USING(episode_hash)
 WHERE experiment_version='agent_v1_r3' AND condition IN ('B_agent','C_agent','F_agent')
"""
SCOPE = " AND scoring_mode='strict' AND window_code='A60' AND score IS NOT NULL"
CATEGORIES = {
    "policy_macro": "Policy",
    "industry_supply_chain": "Industry",
    "credit_governance": "Credit",
    "company_operations_transactions": "Corporate",
}


def read_runs(db, eligible):
    runs = {}
    for query in (FIXED, AGENT):
        for q, arm, seed, k, payload, score in db.execute(query + SCOPE):
            if q not in eligible:
                continue
            r = json.loads(payload)
            slots = r["positions"]
            if (r["qid"], r["k"], len(slots), r["status"]) != (q, k, k, "scored"):
                raise ValueError("Score metadata mismatch")
            valid = 0.0
            dup = other = 0
            for slot in slots:
                value = slot["contribution"]
                status = slot["status"]
                if status in ("ok", "future_label_missing"):
                    if status == "future_label_missing" and value != 0:
                        raise ValueError("Missing outcome contributes a nonzero score")
                    valid += value
                elif status in (
                    "duplicate_security_id",
                    "invalid_security_id",
                    "invalid_direction",
                    "missing_prediction",
                    "invalid_output",
                ):
                    if value != -1:
                        raise ValueError("Unexpected penalty")
                    if status == "duplicate_security_id":
                        dup += 1
                    else:
                        other += 1
                else:
                    raise ValueError("Unknown position status")
            if abs(score - (valid - dup - other) / k) > 1e-12:
                raise ValueError("Components disagree with stored score")
            key = q, arm, k, seed
            if key in runs:
                raise ValueError("Duplicate scored run")
            runs[key] = (score, valid / k, dup / k, other / k)
    return runs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("database", "scores", "questions", "calendar", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    evidence = json.loads(args.scores.read_bytes())
    held = evidence["sets"]["rest_689"]
    support = held["windows"]["A60"]["10"]["strict_contrasts"]["C-B"]["questions"]
    group = {
        r["question_id"]: CATEGORIES[r["category"]]
        for r in map(json.loads, args.questions.read_bytes().splitlines())
        if r["set"] == "main"
    }
    eligible = {r["qid"] for r in support}
    meta = evidence["bootstrap"]
    calendar = [
        d
        for d in json.loads(args.calendar.read_bytes())["days"]
        if meta["first_trading_day"] <= d <= meta["last_trading_day"]
    ]
    if (
        len(eligible) != len(support)
        or len(eligible) != 660
        or not eligible <= set(held["question_ids"])
    ):
        raise ValueError("Wrong event set")
    if len(calendar) != 345 or calendar != sorted(set(calendar)):
        raise ValueError("Wrong trading calendar")
    with closing(sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=1")
        runs = read_runs(db, eligible)
    records = []
    for row in support:
        q = row["qid"]
        day = calendar.index(row["D"]) + 1
        for arm in ("A", "B", "C", "D", "E", "F", "B_agent", "C_agent", "F_agent"):
            seeds = SEEDS[:1] if arm.endswith("_agent") else SEEDS
            for k in (10, 30):
                trials = [runs.pop((q, arm, k, seed)) for seed in seeds]
                means = [math.fsum(x) / len(seeds) for x in zip(*trials)]
                records.append((q, day, group[q], arm, k, len(seeds), *means))
    if runs:
        raise ValueError("Extra runs outside the design")
    with args.output.open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["event", "day", "group", "arm", "k", "runs", "score", "valid", "dup", "other"])
        w.writerows(records)
    print(len(records), "event x arm x cutoff observations from", len(eligible), "events")


if __name__ == "__main__":
    main()
