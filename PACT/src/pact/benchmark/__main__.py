"""Local commands for checking, reading, and trying the dataset."""

import argparse
import json
from collections import Counter
from datetime import timedelta
from pathlib import Path

from .dataset import load_dataset, read_json, read_jsonl, validate_dataset, verify_manifest
from .selection import check_selection


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def plan_windows(data_dir):
    from .calendar import Calendar
    from .windows import bind_weight_days, build_windows, compile_calendar_evidence, local_time

    folder = Path(data_dir)
    questions, _, metadata = load_dataset(folder)
    cal = Calendar(read_json(folder / "calendar.json")["days"])
    evidence = compile_calendar_evidence(cal, read_json(folder / "calendar_sources.json"))
    rows, statuses = [], Counter()
    for q in questions:
        p = q["publication_interval"]
        lower, upper = local_time(p["t_L"]), local_time(p["t_U"])
        if local_time(p["text_cutoff"]) != upper:
            raise ValueError(f"Text cutoff differs from publication interval: {q['question_id']}")
        width = (upper - lower).total_seconds()
        if width == 0:
            precision = "second"
        elif lower.second == lower.microsecond == 0 and 59.999 <= width < 60:
            upper = lower + timedelta(seconds=59, milliseconds=999)
            precision = "minute"
        else:
            raise ValueError(f"Unsupported publication interval: {q['question_id']}")
        specs = build_windows(cal, lower, upper, evidence, endpoint_auction_to_close=True)
        bind_weight_days(specs, cal, lower)
        for window, spec in specs.items():
            statuses[f"{window}:{spec['status']}"] += 1
            rows.append(
                {
                    "question_id": q["question_id"],
                    "set": q["set"],
                    "effective_time_precision": precision,
                    **spec,
                }
            )
    return {
        "price_data_used": False,
        "result_observation_end": metadata["result_observation_end"],
        "counts": dict(sorted(statuses.items())),
        "windows": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read and check the news impact dataset locally.")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "validate", help="Check original texts, quotes, evidence links and final allocation"
    )
    check.add_argument("--data", type=Path, default=Path("data"))
    check.add_argument(
        "--manifest", type=Path, help="Also check the files listed in this package directory"
    )
    browse = commands.add_parser("browse", help="Build an offline HTML reader")
    browse.add_argument("--data", type=Path, default=Path("data"))
    browse.add_argument("--output", type=Path, default=Path("output/browse.html"))
    windows = commands.add_parser("windows", help="Plan nine windows without reading prices")
    windows.add_argument("--data", type=Path, default=Path("data"))
    windows.add_argument("--output", type=Path, default=Path("output/windows.json"))
    example = commands.add_parser("example", help="Calculate all nine windows on synthetic data")
    example.add_argument("--seed", type=int, default=17)
    example.add_argument("--output", type=Path, default=Path("output/synthetic_example.json"))
    args = parser.parse_args(argv)
    if args.command == "validate":
        questions, _, _ = load_dataset(args.data)
        result = {
            "dataset": validate_dataset(args.data),
            "selection": check_selection(
                questions,
                read_jsonl(args.data / "annotations/selection.jsonl"),
                read_json(args.data / "selection_rules.json"),
            ),
        }
        if args.manifest:
            result["manifest"] = verify_manifest(args.manifest)
    elif args.command == "browse":
        from .viewer import write_viewer

        result = write_viewer(args.data, args.output)
    elif args.command == "windows":
        result = plan_windows(args.data)
        write_json(args.output, result)
        result = {"output": str(args.output), "price_data_used": False, "counts": result["counts"]}
    else:
        from .example import run_synthetic_example

        result = run_synthetic_example(args.seed)
        write_json(args.output, result)
        result = {"output": str(args.output), "synthetic": True, "windows": len(result["windows"])}
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
