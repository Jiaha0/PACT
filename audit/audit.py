"""Rebuild the verification tables from event means. No network or model access."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

if __package__:
    from .reproduce import DAYS, GROUPS, SERIES, bootstrap, check, holm, read_csv
else:
    from reproduce import DAYS, GROUPS, SERIES, bootstrap, check, holm, read_csv

HERE = Path(__file__).resolve().parent
ARMS = ("A", "B", "C", "D", "E", "F", "B_agent", "C_agent", "F_agent")


def read_baseline():
    events, records = {}, {}
    for row in read_csv(HERE / "event_means.csv"):
        q, d, g, arm, k = row["event"], int(row["day"]), row["group"], row["arm"], int(row["k"])
        if not 1 <= d <= DAYS or g not in GROUPS or arm not in ARMS or k not in (10, 30):
            raise ValueError("Invalid event row")
        if int(row["runs"]) != (1 if arm.endswith("_agent") else 3):
            raise ValueError("Seed count mismatch")
        if events.setdefault(q, (d, g)) != (d, g) or (q, arm, k) in records:
            raise ValueError("Unpaired or duplicate event")
        vals = [float(row[f]) for f in ("score", "valid", "dup", "other")]
        score, valid, dup, other = vals
        if not all(map(math.isfinite, vals)) or min(dup, other) < 0 or dup + other > 1.00000001:
            raise ValueError("Invalid score components")
        if abs(score - valid + dup + other) > 1e-12:
            raise ValueError("Invalid decomposition")
        records[q, arm, k] = vals
    if len(events) != 660 or len(records) != 660 * 9 * 2:
        raise ValueError("Incomplete data")
    days = np.array([v[0] - 1 for v in events.values()])
    groups = np.array([v[1] for v in events.values()])
    x = {(arm, k): np.array([records[q, arm, k] for q in events]) for arm in ARMS for k in (10, 30)}
    return tuple(events), days, groups, x


def aggregate(days, values):
    n = np.bincount(days, minlength=DAYS)
    sums = np.zeros((DAYS, values.shape[1]))
    np.add.at(sums, days, values)
    return sums, n


def paired_effects(days, x, k, *, agent=False):
    """Estimate paired effects from event means, preserving unrounded raw p-values."""
    suffix = "_agent" if agent else ""
    c, b, f = (x[a + suffix, k][:, 0] for a in "CBF")
    vectors = {
        f"C{suffix}-B{suffix}": c - b,
        f"C{suffix}-F{suffix}": c - f,
        f"F{suffix}-B{suffix}": f - b,
    }
    if not agent:
        text = b - x["D", k][:, 0]
        graph = c - x["E", k][:, 0]
        vectors.update({"B-D": text, "C-E": graph, "(C-E)-(B-D)": graph - text})

    values = np.column_stack(list(vectors.values()))
    point, lo, hi, p = bootstrap(*aggregate(days, values))
    estimates = {
        name: {
            "n_questions": len(days),
            "point": float(point[j]),
            "ci95": [float(lo[j]), float(hi[j])],
            "p_value": float(p[j]),
        }
        for j, name in enumerate(vectors)
    }
    if not agent:
        family = ("B-D", "C-E", "(C-E)-(B-D)")
        adjusted = holm([estimates[name]["p_value"] for name in family])
        for name, value in zip(family, adjusted, strict=True):
            estimates[name]["holm_adjusted_p_value"] = float(value)
    return estimates


def block_sensitivity(days, x):
    """Vary block length and adjust the three news contrasts separately at each length."""
    c, b, f, d, e = (x[a, 30][:, 0] for a in "CBFDE")
    single10 = x["C", 10][:, 0] - x["B", 10][:, 0]
    single30 = c - b
    agent10, agent30 = (x["C_agent", k][:, 0] - x["B_agent", k][:, 0] for k in (10, 30))
    values = np.column_stack(
        (
            single10,
            single30,
            c - f,
            b - d,
            c - e,
            (c - e) - (b - d),
            single30 - single10,
            agent10,
            agent30,
            agent30 - agent10,
        )
    )
    sums, counts = aggregate(days, values)
    for length in (5, 10, 20):
        p = bootstrap(sums, counts, block=length)[3]
        p[3:6] = holm(p[3:6])
        yield length, p[[0, 1, 2, 5, 6, 7, 8, 9]]


def derive():
    _, days, groups, x = read_baseline()
    score = lambda arm, k: x[arm, k][:, 0]

    def parts(k):
        return (x["C", k][:, 1:] - x["B", k][:, 1:]) * np.array([1, -1, -1])

    single = [score("C", k) - score("B", k) for k in (10, 30)]
    agent = [score("C_agent", k) - score("B_agent", k) for k in (10, 30)]
    sums, n = aggregate(days, np.column_stack(single + agent))
    daily = [
        dict(zip(("day", "n", *SERIES), (i + 1, int(n[i]), *row))) for i, row in enumerate(sums)
    ]
    print("Table 3 and Table 5: arm means (score, valid, duplicate, other)")
    for arm in ARMS:
        print(
            f"{arm:9s}",
            "  ".join(
                f"@{k}: " + ", ".join(f"{v:.4f}" for v in x[arm, k].mean(0)) for k in (10, 30)
            ),
        )
    print("\nTable 3: contrasts with Holm adjustment for the three news tests")
    for k in (10, 30):
        for name, result in paired_effects(days, x, k).items():
            point = result["point"]
            lo, hi = result["ci95"]
            p = result.get("holm_adjusted_p_value", result["p_value"])
            print(f"@{k} {name:13s} {point:+.6f} [{lo:+.6f}, {hi:+.6f}] p={p:.6f}")
    print("\nTable 4: category intervals and unadjusted p-values")
    category = []
    for g in GROUPS:
        mask = groups == g
        y = np.column_stack(single)[mask]
        point, lo, hi, p = bootstrap(*aggregate(days[mask], y))
        for i, k in enumerate((10, 30)):
            a, b, c = parts(k)[mask].sum(0)
            category.append(
                dict(group=g, k=k, n=int(mask.sum()), valid=a, duplicate=b, other=c, p_raw=p[i])
            )
            print(f"{g:11s} @{k} {point[i]:+.6f} [{lo[i]:+.6f}, {hi[i]:+.6f}] p={p[i]:.6f}")
    print(
        "\nBlock lengths (C-B @10, C-B @30, C-F @30, news difference @30,"
        " single change, agent @10, agent @30, agent change)"
    )
    for length, p in block_sensitivity(days, x):
        print(length, np.round(p, 6))
    print("\nTable A6: segment effects and penalty reductions")
    head = parts(10)[:, 0]
    tail = (30 * parts(30)[:, 0] - 10 * head) / 20
    reduction = parts(30)[:, 1:].sum(1)
    corp = groups == "Corporate"
    segment = np.column_stack((head, tail, head - tail, reduction))
    result = bootstrap(*aggregate(days[corp], segment[corp]))
    last = bootstrap(*aggregate(days, reduction[:, None]))
    stats = np.column_stack([np.r_[a, b] for a, b in zip(result, last)])
    for label, row in zip(
        (
            "Corporate 1-10",
            "Corporate 11-30",
            "Corporate difference",
            "Corporate penalty",
            "Overall penalty",
        ),
        stats,
    ):
        print(f"{label:22s} {row[0]:+.6f} [{row[1]:+.6f}, {row[2]:+.6f}] p={row[3]:.6f}")
    np.testing.assert_allclose(
        stats[:, 0], [0.0282, -0.0003, 0.0285, 0.0457, 0.0534], atol=0.00005, rtol=0
    )
    if np.any(np.abs(stats[:3, 3] - [0.0036, 0.961, 0.0042]) > [0.00005, 0.0005, 0.00005]):
        raise ValueError("Unexpected segment tests")
    print()
    check(daily, category)
    return {"daily.csv": daily, "categories.csv": category}


def validate_or_write(tables, build):
    for name, rows in tables.items():
        path = HERE / name
        if build:
            with path.open("x", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        actual = read_csv(path)
        if len(actual) != len(rows):
            raise ValueError("Unexpected row count in " + name)
        for a, b in zip(rows, actual):
            if a.keys() != b.keys():
                raise ValueError("Unexpected columns")
            for k, v in a.items():
                if k == "group":
                    if v != b[k]:
                        raise ValueError("Group differs")
                elif not math.isclose(float(v), float(b[k]), rel_tol=0, abs_tol=1e-12):
                    raise ValueError("Mismatch in " + name + " column " + k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build", action="store_true", help="Initialize absent daily and category CSVs."
    )
    args = parser.parse_args()
    validate_or_write(derive(), args.build)
