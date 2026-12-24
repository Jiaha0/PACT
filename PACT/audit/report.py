"""Run the paper analysis, optionally exporting full precision and checking the printed CSVs."""

import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
from zipfile import ZipFile

from scripts._exhibits import ARCHIVE_HASHES, DATA

from .figures import compute_plots
from .study import SCORE, Study
from .tables import compute_tables


def check_value(value, printed):
    """Allow the last printed digit to round independently, including CI endpoints."""
    if isinstance(value, str):
        if value != printed:
            raise ValueError("Label mismatch")
        return 0
    if isinstance(value, tuple):
        if not printed.startswith("[") or not printed.endswith("]"):
            raise ValueError("Malformed interval")
        return sum(check_value(v, p) for v, p in zip(value, printed[1:-1].split(","), strict=True))
    if not math.isfinite(value):
        raise ValueError("Non-finite result")
    if not printed.strip():
        raise ValueError("Missing numeric entry")
    if printed.startswith("<"):
        if not 0 <= value < float(printed[1:]):
            raise ValueError("Threshold mismatch")
        return 1
    number = printed.replace(",", "").rstrip("%").strip()
    digits = len(number.partition(".")[2])
    if not math.isfinite(float(number)):
        raise ValueError("Non-finite printed value")
    if abs(float(number) - value) > 0.5 * 10 ** (-digits) + 1e-12:
        raise ValueError("Printed precision mismatch")
    if (number.startswith("-") and value >= 0) or (number.startswith("+") and value < 0):
        raise ValueError("Sign mismatch")
    return 1


def compare_table(name, computed, printed):
    count = 0
    for i, (row, reference) in enumerate(zip(computed, printed, strict=True), 1):
        for key, text in reference.items():
            if name == "A2" and key in ("kappa", "ac1") and text == "–":
                # Agreement on individual triples uses F1, with no finite label universe.
                continue
            if (
                text
                and key not in row
                and (name, key) not in {("5", "cap_and_defaults"), ("3", "comparison")}
            ):
                raise ValueError(f"Table {name} row {i}: unverified field {key}")
        for key, value in row.items():
            text = reference[key]
            # The study uses descriptive row labels and units for these quantities.
            if name == "A2" and key in ("relation", "measure"):
                continue
            if key == "sample":
                text = text.split()[0]
            if name == "A3" and key == "contrast":
                text = text.rsplit("(", 1)[1].removesuffix(")")
            try:
                count += check_value(value, text)
            except ValueError as exc:
                raise ValueError(
                    f"Table {name} row {i} {key}: computed {value}, printed {text!r}"
                ) from exc
    return count


def compare_plot(name, calculated, printed, keys):
    """Match unordered plot rows by their explicit labels and check every published field."""

    def key(row):
        return tuple(str(row[k]) for k in keys)

    lookup = {key(row): row for row in calculated}
    if len(lookup) != len(calculated):
        raise ValueError(f"Duplicate calculated rows in {name}")
    for row in printed:
        match = lookup.pop(key(row), None)
        if match is None:
            raise ValueError(f"Unexpected or duplicate {name} row {key(row)}")
        for field, expected in row.items():
            if field in keys:
                continue
            actual = match[field]
            if isinstance(actual, str):
                equal = actual == expected
            else:
                equal = math.isclose(actual, float(expected), rel_tol=0, abs_tol=1e-12)
            if not equal:
                raise ValueError(f"{name}: mismatch at {key(row)} {field}")
    if lookup:
        raise ValueError(f"Missing rows in {name}")


PLOT_KEYS = {
    "forest": ("window", "k", "group", "contrast"),
    "depth": ("reader", "group", "contrast", "k"),
    "bands": ("contrast", "k"),
    "quota_gap": ("method",),
    "violations": ("method",),
    "capacity_fraction_30": ("reader", "basis", "card"),
}


def compare_paper(directory, tables, plots):
    path = directory / DATA
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_HASHES[DATA]:
            raise ValueError(f"Archive checksum mismatch in {path.name}")
        source.seek(0)
        count = 0
        with ZipFile(source) as archive:
            for name, table in tables.items():
                raw = archive.read(f"tables/Table_{name}.csv").decode("utf-8-sig")
                count += compare_table(name, table, csv.DictReader(io.StringIO(raw)))
            for name, keys in PLOT_KEYS.items():
                raw = archive.read(f"figures/{name}.csv").decode("utf-8-sig")
                compare_plot(name, plots[name], csv.DictReader(io.StringIO(raw)), keys)
    print(
        f"Checked {sum(map(len, plots.values()))} plotting rows in Figures 2, A1, A2, A3c and A5c."
    )
    print(
        f"Checked {count} numeric entries across {len(tables)} tables, counting CI endpoints separately."
    )


def write_tables(directory, tables, plots):
    """Retain full floating-point values and split confidence limits for analysis."""
    directory.mkdir(parents=True, exist_ok=False)
    datasets = {f"Table_{name}": table for name, table in tables.items()}
    datasets.update(plots)
    for name, table in datasets.items():
        rows = []
        for item in table:
            row = {}
            for key, value in item.items():
                if isinstance(value, tuple):
                    row[key + "_low"], row[key + "_high"] = value
                else:
                    row[key] = value
            rows.append(row)
        with (directory / f"{name}.csv").open("x", encoding="utf8", newline="") as stream:
            fields = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def summary(study, tables, cards):
    print(
        "Reader     Baseline     C-B @10   C-B @30    Card share (95% CI)       Residual @30    p"
    )
    for row in cards:
        reader = row["reader"]
        g10 = study.gap("C", "B", 10, reader)[:, SCORE].mean()
        low, high = row["share_ci"]
        print(
            f"{reader:10} {row['card']:11} {g10:+.4f}   {row['total']:+.4f}   "
            f"{100 * row['descriptive_fraction']:5.1f}% [{100 * low:.1f}%, {100 * high:.1f}%]"
            f"        {row['graph_minus_card']:+.4f}    {row['residual_p']:.3f}"
        )
    print(f"\nCorporate contrasts at 10, {study.corporate.sum()} events")
    for row in tables["4"]:
        if row["panel"] == "B" and row["contrast"].endswith(", score"):
            for reader in ("qwen", "deepseek"):
                if reader + "_delta10" in row:
                    print(
                        f"{reader:10} {row['contrast']:24} {row[reader + '_delta10']:+.4f}  "
                        f"p={row[reader + '_p']:.4f}"
                    )
    shares = [row["share10"] for row in tables["5"] if row["panel"] == "C"]
    print(f"\nTool penalty share at 10: {shares[0]:.1f}% original, {shares[1]:.1f}% equal quotas")
    print("Recomputed tables " + ", ".join(tables))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New directory for unrounded result CSVs")
    parser.add_argument("--archives", type=Path, help="Directory containing the companion data ZIP")
    args = parser.parse_args()
    study = Study()
    tables = compute_tables(study)
    plots = compute_plots(study)
    summary(study, tables, plots["capacity_fraction_30"])
    five_days = [
        row
        for row in plots["forest"]
        if row["window"] == "A5d" and row["group"] == "all" and row["contrast"] == "C-B"
    ]
    print(
        f"Five trading days, {five_days[0]['n_supported']} events: "
        + ", ".join(f"@{r['k']} {r['estimate']:+.4f}" for r in five_days)
    )
    if args.archives:
        compare_paper(args.archives, tables, plots)
    if args.output:
        write_tables(args.output, tables, plots)


if __name__ == "__main__":
    main()
