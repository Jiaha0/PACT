"""Compare the independent pipeline's archived contrasts to the event-level audit."""

import json
import subprocess
import sys
from pathlib import Path

from .audit import paired_effects, read_baseline
from .reproduce import DAYS, DRAWS, SEED

ROOT = Path(__file__).resolve().parents[1]


def expected_summary():
    """Match the CLI's six-decimal JSON precision only after all inference is complete."""
    _, days, _, events = read_baseline()

    def summary(k, agent=False):
        effects = paired_effects(days, events, k, agent=agent)
        for result in effects.values():
            for name in ("point", "p_value", "holm_adjusted_p_value"):
                if name in result:
                    result[name] = round(result[name], 6)
            result["ci95"] = [round(value, 6) for value in result["ci95"]]
        return effects

    return {
        "calendar_trading_days": DAYS,
        "bootstrap": {"block_length": 10, "n_bootstrap": DRAWS, "seed": SEED},
        "single_turn_rest_689_A60_k10": summary(10),
        "agentic_rest_689": {f"A60@{k}": summary(k, agent=True) for k in (10, 30)},
    }


def compare(expected, actual, path="pipeline"):
    """Reject missing, extra or numerically different results, including the sampling design."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or expected.keys() != actual.keys():
            raise ValueError(f"{path}: unexpected or missing fields")
        for key, value in expected.items():
            compare(value, actual[key], f"{path}.{key}")
    elif expected != actual:
        raise ValueError(f"{path}: audit expected {expected}, pipeline returned {actual}")


def pipeline_json(*args):
    output = subprocess.check_output([sys.executable, "-B", "-m", "pact", *args], cwd=ROOT)
    return json.loads(output)


def main():
    configs = pipeline_json("verify-configs")
    if configs["status"] != "verified" or len(configs["configs"]) != 7:
        raise ValueError("Expected seven verified configurations")
    actual = pipeline_json("verify-release-stats", "--results-dir", "data_and_results")
    compare(expected_summary(), actual)
    print("Verified 7 configurations and 12 paired contrasts across 660 events.")
    print("Estimates, 95% intervals, raw p-values and 3 Holm adjustments match at six decimals.")


if __name__ == "__main__":
    main()
