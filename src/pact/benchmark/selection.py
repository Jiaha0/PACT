"""Reproduce the final allocation from the documented, reviewed candidate pool."""

import hashlib
import math
from collections import Counter
from datetime import date
from fractions import Fraction

from .dataset import index_rows


def allocate_quotas(capacity, target):
    if (
        not isinstance(capacity, dict)
        or not capacity
        or any(
            not isinstance(key, str)
            or not key
            or key.strip() != key
            or type(count) is not int
            or count < 0
            for key, count in capacity.items()
        )
        or type(target) is not int
    ):
        raise ValueError(
            "Capacity and target must use nonnegative integer counts and valid category IDs"
        )
    total = sum(capacity.values())
    if target < 0 or target > total or total == 0:
        raise ValueError("Target must lie within a nonempty candidate pool")
    shares = {key: Fraction(target * count, total) for key, count in capacity.items()}
    quotas = {key: value.numerator // value.denominator for key, value in shares.items()}
    order = sorted(capacity, key=lambda key: (-(shares[key] - quotas[key]), key))
    for key in order[: target - sum(quotas.values())]:
        quotas[key] += 1
    return quotas


def select_questions(questions, annotations, rules):
    candidates = index_rows(questions, "question_id")
    index_rows(questions, "event_id")
    by_id = index_rows(annotations, "question_id")
    if set(by_id) != set(candidates):
        raise ValueError("Candidate and annotation identifiers differ")
    if len(questions) != rules["candidate_count"]:
        raise ValueError("Candidate count differs from the documented selection")
    if (
        type(rules["max_per_reaction_day"]) is not int
        or rules["max_per_reaction_day"] < 1
        or rules["one_per_event_family"] is not True
    ):
        raise ValueError("Selection requires a positive date cap and one question per event family")
    if not isinstance(rules["seed"], str) or not rules["seed"]:
        raise ValueError("A nonempty selection seed is required")
    dimensions = {"economic_importance", "a_share_relevance", "event_clarity", "evidence_quality"}
    thresholds = rules["priority_thresholds"]
    if set(thresholds) != dimensions or any(
        type(value) is not int or not 0 <= value <= 4 for value in thresholds.values()
    ):
        raise ValueError("Invalid priority thresholds")
    for q in questions:
        for key in ("category", "event_family_id", "reaction_date"):
            if not isinstance(q.get(key), str) or not q[key] or q[key].strip() != q[key]:
                raise ValueError(f"Invalid candidate {key}: {q['question_id']}")
        if date.fromisoformat(q["reaction_date"]).isoformat() != q["reaction_date"]:
            raise ValueError(f"Invalid reaction date: {q['question_id']}")
        row = by_id[q["question_id"]]
        medians = row["median_scores"]
        if set(medians) != dimensions or any(
            value is not None
            and (type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 4)
            for value in medians.values()
        ):
            raise ValueError(f"Invalid median scores: {q['question_id']}")
        expected_priority = all(
            medians[key] is not None and medians[key] >= value for key, value in thresholds.items()
        )
        if type(row["priority"]) is not bool or row["priority"] != expected_priority:
            raise ValueError(f"Priority differs from score thresholds: {q['question_id']}")
    capacity = Counter(q["category"] for q in questions)
    quotas = allocate_quotas(capacity, rules["target_main"])
    if dict(capacity) != rules["capacity_by_category"] or quotas != rules["main_quotas"]:
        raise ValueError("Candidate capacity differs from the documented selection")

    def rank(q):
        row = by_id[q["question_id"]]
        medians = row["median_scores"]
        tie = hashlib.sha256((rules["seed"] + "\n" + q["event_id"]).encode()).hexdigest()
        if tie != row["tie_break_key"]:
            raise ValueError(f"Tie-break hash mismatch: {q['question_id']}")
        values = [
            medians.get(k) for k in ("economic_importance", "evidence_quality", "event_clarity")
        ]
        return (not row["priority"], *[-v if v is not None else float("inf") for v in values], tie)

    chosen, reserved = [], []
    counts, days, families = Counter(), Counter(), set()
    for q in sorted(questions, key=rank):
        category, day, family = q["category"], q["reaction_date"], q["event_family_id"]
        if (
            counts[category] < quotas[category]
            and days[day] < rules["max_per_reaction_day"]
            and family not in families
        ):
            chosen.append(q["question_id"])
            counts[category] += 1
            days[day] += 1
            families.add(family)
        else:
            reserved.append(q["question_id"])
    if {category: counts[category] for category in quotas} != quotas:
        raise ValueError(f"Selection constraints leave a shortfall: {dict(counts)} versus {quotas}")
    return {"main": chosen, "reserve": reserved, "quotas": quotas}


def check_selection(questions, annotations, rules):
    if any(q.get("set") not in {"main", "reserve"} for q in questions):
        raise ValueError("Unknown released question set")
    selected = select_questions(questions, annotations, rules)
    for group in ("main", "reserve"):
        expected = {q["question_id"] for q in questions if q["set"] == group}
        if set(selected[group]) != expected:
            raise ValueError(f"Reproduced {group} set differs from the released questions")
    return {
        "status": "passed",
        "main": len(selected["main"]),
        "reserve": len(selected["reserve"]),
        "quotas": selected["quotas"],
    }
