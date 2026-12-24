"""Recompute the paper's numerical results from the archived scores, offline."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pipeline",
        action="store_true",
        help="Check seven configurations and compare 12 contrasts with the independent pipeline.",
    )
    parser.add_argument(
        "--output", type=Path, help="New directory for unrounded table and figure CSVs."
    )
    parser.add_argument("--archives", type=Path, help="Check printed numbers in the companion ZIP.")
    args = parser.parse_args()
    analysis = ["-m", "audit.report"]
    if args.archives:
        analysis.extend(["--archives", str(args.archives.resolve())])
    if args.output:
        analysis.extend(["--output", str(args.output.resolve())])
    steps = [
        ("Check archived contrasts", ["audit/check_pairs.py"]),
        ("Recompute scores, intervals and decompositions", ["audit/audit.py"]),
    ]
    if args.pipeline:
        steps.append(("Compare independent pipeline results", ["-m", "audit.check_pipeline"]))
    steps.append(("Recompute reader, card, quota and audit results", analysis))
    for label, command in steps:
        print(f"\n{label}", flush=True)
        result = subprocess.run([sys.executable, "-B", *command], cwd=ROOT)
        if result.returncode:
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
