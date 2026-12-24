"""Project the scored research exports onto the numeric inputs used by the paper.

This optional step needs the original scored exports. The checkout already contains
its outputs. It exports numeric scores, category counts and anonymous event IDs only.
"""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
GROUPS = {
    "company_operations_transactions": "Corporate",
    "policy_macro": "Policy",
    "credit_governance": "Credit",
    "industry_supply_chain": "Industry",
}
BASE = {**{a: a for a in "ABDEF"}, "C5": "C", **{a + "_agent": a + "_agent" for a in "BCF"}}
SEEDS = (202601, 202602, 202603)
REPEATED = {
    "B": "B",
    "C5": "C",
    "B_card_long": "B_l",
    "B_card": "B_c",
    "F_card": "F_c",
    "C5_noscore": "C_0",
}
SINGLE = {
    "B_agent_sym": "B_agent_sym",
    "C1": "Path-Enumerated",
    "C2": "PageRank",
    "C5_1hop": "1-Hop Graph",
    "C6": "Passage Coupling",
    "C5_bm25_only": "BM25 Seeds",
    "C5_dense_only": "Dense Seeds",
    "C5_edge_permutation": "Edge-Permuted",
    "B_bm25_only": "BM25 Only",
    "B_dense_only": "Dense Only",
}
SECOND = {"A": "A", "B": "B", "C5": "C", "B_card": "B_c"}
COMPONENTS = ("Score", "S_valid", "P_dup", "P_other")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(dest, name, fields, rows):
    with (dest / name).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields.split())
        writer.writerows(rows)


def read_scores(path, support):
    rows = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            event = row["qid"]
            if row["window"] != "A60" or event not in support:
                continue
            key = event, row["k"]
            if key in rows or not row["supported"]:
                raise ValueError(f"Duplicate or unsupported result {key}")
            rows[key] = row
    if set(rows) != {(q, k) for q in support for k in (10, 30)}:
        raise ValueError("Incomplete control support")
    return rows


def components(runs):
    return [fmean(r[key] for r in runs) for key in COMPONENTS]


def filtered_differences(runs, baseline):
    for field in ("filtered_zero", "filtered_minus_one"):
        yield fmean(row[field] for row in runs["C5"]) - fmean(row[field] for row in runs[baseline])


def long_usage(path, support):
    records = [r for r in read_csv(path) if r["question_id"] in support]
    if (
        {r["question_id"] for r in records} != support
        or len(records) != len(support)
        or any(r["partition"] != "rest_689" for r in records)
    ):
        raise ValueError("Unexpected long-card evidence sample")
    chars = fmean(int(r["B_card_long_chars"]) for r in records)
    firms = fmean(int(r["B_card_long_firms"]) for r in records)
    return "B_l", len(records), chars, firms, ""


def agreement_counts(human, extraction):
    result = {"confusion": {}, "triples": {}}
    for row in read_csv(human):
        if row["sample"] not in ("full_200", "all_719"):
            continue
        measure = row["measure"]
        if row["confusion"]:
            result["confusion"][measure] = json.loads(row["confusion"])
        elif measure.endswith("/overall"):
            result["triples"][measure.split("/")[0]] = [
                int(row[key]) for key in ("first", "second", "matched")
            ]
    audit = json.loads(extraction.read_bytes())
    strict = "strict_evidence_overlap"
    metrics = audit["tier_2"]["official_metrics"]
    by_relation = metrics["modes"][strict]["by_relation"].copy()
    by_relation["holds_equity_in"] = metrics["v4_extended"]["modes"][strict]["holds_equity_in"]
    counts = {r: by_relation[r] for r in audit["tier_2"]["seven_relations"]}
    counts["admitted"] = audit["tier_1"]["modes"][strict]["valid_kg_edges_only"]
    result["extraction"] = {
        key: [value[k] for k in ("predicted", "gold", "tp")] for key, value in counts.items()
    }
    return result


def export(source, destination):
    manifest = json.loads((source / "final_reproducibility_manifest.json").read_bytes())

    def verified(name):
        path = source / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files"][name]["sha256"]:
            raise ValueError(f"Input digest mismatch in {name}")
        return path

    masks = json.loads(verified("news_clean_subset_sensitivity.json").read_bytes())["subsets"]
    support = set(masks["rest_689"]["supported_ids"])
    neither = set(masks["both_non_reject"]["supported_ids"])
    either = set(masks["exclude_consensus_reject"]["supported_ids"])
    if not neither <= either <= support or (len(neither), len(either), len(support)) != (
        619,
        654,
        660,
    ):
        raise ValueError("Unexpected scorable review subsets")
    calendar = HERE.parent / "data_and_results/benchmark_public/data/calendar.json"
    days = [d for d in json.loads(calendar.read_bytes())["days"] if 20250507 <= d <= 20260930]
    main = read_scores(verified("attribution_v1_question_values.jsonl.gz"), support)
    second = read_scores(verified("external_validity_v1_question_values.jsonl.gz"), support)
    cards = read_scores(verified("cards3_v1_question_values.jsonl.gz"), support)
    if tuple(json.loads(verified("cards3_v1.json").read_bytes())["seeds"]) != SEEDS:
        raise ValueError("Wrong Qwen seed order")
    base = {(r["event"], r["arm"], int(r["k"])): r for r in read_csv(HERE / "event_means.csv")}
    scores, filtered = [], []
    for (event, k), row in sorted(main.items()):
        ds = second[event, k]
        full = cards[event, k]
        if any(
            not row[field] == ds[field] == full[field]
            for field in ("D", "category", "label_fingerprint")
        ):
            raise ValueError(f"Reader alignment failed for {event}")
        runs = row["runs"]
        for name, arm in BASE.items():
            orig = base[event, arm, k]
            actual = components(runs[name])
            expected = [float(orig[f]) for f in ("score", "valid", "dup", "other")]
            if (
                days[int(orig["day"]) - 1] != row["D"]
                or GROUPS[row["category"]] != orig["group"]
                or len(runs[name]) != int(orig["runs"])
                or any(abs(x - y) > 1e-12 for x, y in zip(actual, expected, strict=True))
            ):
                raise ValueError(f"Original score mismatch in {event} {k} {name}")
        repeated = full["runs"]
        for name, results in repeated.items():
            if len(results) != len(SEEDS):
                raise ValueError(f"Missing repeated scores for {event} {name}")
            if name != "B_card_long":
                previous = runs[name]
                if results[: len(previous)] != previous:
                    raise ValueError(f"Reused scores disagree for {event} {k} {name}")
        for name, arm in REPEATED.items():
            for seed, run in zip(SEEDS, repeated[name], strict=True):
                scores.append((event, "Qwen", arm, k, seed, *components([run])))
        for name, arm in SINGLE.items():
            (run,) = runs[name]
            scores.append((event, "Qwen", arm, k, SEEDS[0], *components([run])))
        deepseek = ds["runs"]["fence_stripped_primary"]
        for name, arm in SECOND.items():
            if components(runs[name]) != components(ds["runs"]["qwen_strict"][name]):
                raise ValueError(f"Qwen reference mismatch in {event} {k} {name}")
            (run,) = deepseek[name]
            scores.append((event, "DeepSeek", arm, k, SEEDS[0], *components([run])))
        for reader, values in (("Qwen", repeated), ("DeepSeek", deepseek)):
            for name in ("B", "B_card", "B_card_long"):
                if name in values:
                    filtered.append(
                        (event, reader, REPEATED[name], k, *filtered_differences(values, name))
                    )
    counts = agreement_counts(verified("human_audits_v1.csv"), verified("k0_gold_3tier_audit.json"))
    evidence = read_csv(verified("evidence_use.csv"))
    use = [
        (
            (BASE | REPEATED | SINGLE)[r["arm"]],
            int(r["n"]),
            float(r["mean_chars"]),
            float(r["mean_firms"]),
            float(r["mean_rounds"]) if r["mean_rounds"] else "",
        )
        for r in evidence
    ]
    use.append(long_usage(verified("card_long_utilization.csv"), support))
    destination.mkdir(parents=True, exist_ok=False)
    write_csv(destination, "controls.csv", "event reader arm k seed score valid dup other", scores)
    write_csv(
        destination,
        "filtered.csv",
        "event reader baseline k fill0 fill_minus1",
        filtered,
    )
    write_csv(destination, "evidence.csv", "arm n characters firms rounds", use)
    write_csv(
        destination,
        "reviews.csv",
        "event rejections",
        [(q, int(q not in neither) + int(q not in either)) for q in sorted(support)],
    )
    with (destination / "agreement.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(counts, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory of scored study exports")
    parser.add_argument("destination", type=Path, help="A new directory for the numeric extracts")
    args = parser.parse_args()
    export(args.source, args.destination)
