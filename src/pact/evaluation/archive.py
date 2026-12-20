"""Cross-check the paper's paired effects directly from the two contrast exports."""

from __future__ import annotations

import csv
import math
from itertools import product
from pathlib import Path

from pact.benchmark.scoring import date_block_bootstrap
from pact.evaluation.prediction import _calendar, _holm
from pact.storage import CODE_ROOT, load_prediction_config

NEWS = ("C-E", "B-D", "(C-E)-(B-D)")
SINGLE = ("C-B", "F-B", "C-F", *NEWS)
AGENT = ("C_agent-B_agent", "C_agent-F_agent", "F_agent-B_agent")


def _load_series(path, names, cutoffs, *, single_turn=False):
    """Keep the archived event order, checking the pairing before resampling."""
    groups = {key: [] for key in product(cutoffs, names)}
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["evaluation_set"] != "rest_689" or row["window"] != "A60":
                continue
            if single_turn and row["pool"] != "native_window":
                continue
            key = row["k"], row["contrast"]
            if key in groups:
                groups[key].append(
                    {
                        "qid": row["question_id"],
                        "D": int(row["reaction_day"]),
                        "value": float(row["value"]),
                    }
                )
    return groups


def _validate_pairs(groups, dates):
    reference = None
    calendar = set(dates)
    for key, rows in groups.items():
        events = {row["qid"]: row["D"] for row in rows}
        if len(rows) != 660 or len(events) != 660:
            raise ValueError(f"{key} must contain exactly 660 unique events")
        if not all(events) or not calendar.issuperset(events.values()):
            raise ValueError(f"{key} contains a missing ID or a day outside the calendar")
        if reference is not None and reference != events:
            raise ValueError(f"Event IDs or trading dates differ for {key}")
        if not all(math.isfinite(row["value"]) for row in rows):
            raise ValueError(f"Non-finite paired difference for {key}")
        reference = events


def _estimate(rows, dates, config):
    boot = date_block_bootstrap(
        rows,
        dates,
        value_field="value",
        block_length=10,
        n_bootstrap=config["n_bootstrap"],
        seed=config["bootstrap_seed"],
    )
    return {
        "n_questions": boot["n_questions"],
        "point": round(boot["point"], 6),
        "ci95": [round(boot["lower"], 6), round(boot["upper"], 6)],
        "p_value": round(boot["p_value"], 6),
    }, boot["p_value"]


def verify_release_stats(results_dir: Path | None = None) -> dict:
    """Report paired statistics at the precision of the archived comparisons."""
    root = Path(results_dir).resolve() if results_dir else CODE_ROOT / "data_and_results"
    if not root.is_dir():
        raise FileNotFoundError(f"Missing evaluation directory {root}. Supply --results-dir.")
    pred = load_prediction_config()
    calendar = root / "benchmark_public" / "data" / "calendar.json"
    dates = _calendar(pred, path=calendar if results_dir is not None else None)
    single = _load_series(
        root / "main_experiment_A_to_F" / "main_719_per_question_contrasts.csv",
        SINGLE,
        ("10",),
        single_turn=True,
    )
    agents = _load_series(
        root / "agentic_experiment" / "agent_719_per_question_contrasts.csv",
        AGENT,
        ("10", "30"),
    )
    _validate_pairs({**single, **agents}, dates)

    main = {}
    raw = {}
    for (_, name), rows in sorted(single.items()):
        main[name], raw[name] = _estimate(rows, dates, pred)
    # Never use the rounded display values as inputs to Holm adjustment.
    for name, adjusted in _holm({name: raw[name] for name in NEWS}).items():
        main[name]["holm_adjusted_p_value"] = round(adjusted, 6)
    agent = {}
    for (k, name), rows in sorted(agents.items()):
        agent.setdefault(f"A60@{k}", {})[name] = _estimate(rows, dates, pred)[0]
    return {
        "calendar_trading_days": len(dates),
        "bootstrap": {
            "block_length": 10,
            "n_bootstrap": pred["n_bootstrap"],
            "seed": pred["bootstrap_seed"],
        },
        "single_turn_rest_689_A60_k10": main,
        "agentic_rest_689": agent,
    }
