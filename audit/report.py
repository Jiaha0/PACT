"""Run the paper analysis, optionally exporting full precision and checking the printed CSVs."""

import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts._exhibits import ARCHIVE_HASHES, DATA

from .forest import forest_rows
from .study import READERS, SCORE, Study, interval, p_value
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
    if printed.startswith("<"):
        if not 0 <= value < float(printed[1:]):
            raise ValueError("Threshold mismatch")
        return 1
    number = printed.replace(",", "").rstrip("%").strip()
    digits = len(number.partition(".")[2])
    if abs(float(number) - value) > 0.5 * 10 ** (-digits) + 1e-12:
        raise ValueError("Printed precision mismatch")
    if number.startswith("-") and value >= 0:
        raise ValueError("Sign mismatch")
    return 1


def compare_table(name, computed, printed):
    count = 0
    for i, (row, reference) in enumerate(zip(computed, printed, strict=True), 1):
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


def compare_paper(directory, tables, forest):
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
            records = csv.DictReader(
                io.StringIO(archive.read("figures/forest.csv").decode("utf-8-sig"))
            )

            def key(row):
                return row["window"], int(row["k"]), row["group"], row["contrast"]

            ref = {key(r): r for r in records}
            if len(ref) != len(forest):
                raise ValueError("Unexpected number of forest plot rows")
            for row in forest:
                match = ref[key(row)]
                for field in ("estimate", "ci_low", "ci_high", "p_unadjusted", "n_supported"):
                    if not math.isclose(row[field], float(match[field]), rel_tol=0, abs_tol=1e-12):
                        raise ValueError(f"Forest plot mismatch at {key(row)} {field}")
    print(f"Checked {len(forest)} plotting rows in Figures A1 and A2.")
    print(
        f"Checked {count} numeric entries across {len(tables)} tables, counting CI endpoints separately."
    )


def write_tables(directory, tables, forest):
    """Retain full floating-point values and split confidence limits for analysis."""
    directory.mkdir(parents=True, exist_ok=False)
    datasets = {f"Table_{name}": table for name, table in tables.items()}
    datasets["forest"] = forest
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


def summary(study, tables):
    print("Reader      C-B @10   C-B @30    Card share (95% CI)       C-B_c @30      p")
    for reader, expected in zip(
        READERS,
        (
            (0.0088, 0.0555, 0.0016, 0.729, 97.2, 81.1, 113.8),
            (-0.0056, 0.0662, 0.0027, 0.536, 95.9, 83.5, 110.1),
        ),
        strict=True,
    ):
        g10, g30 = (study.gap("C", "B", k, reader)[:, SCORE].mean() for k in (10, 30))
        card = study.sample(study.gap("C", "B_c", 30, reader)[:, SCORE])
        share = 100 * study.card_share(reader)
        low, high = interval(share)
        p = p_value(card)
        np.testing.assert_allclose([g10, g30, card[0]], expected[:3], rtol=0, atol=0.00005)
        np.testing.assert_allclose(p, expected[3], rtol=0, atol=0.0005)
        np.testing.assert_allclose([share[0], low, high], expected[4:], rtol=0, atol=0.05)
        print(
            f"{reader:10} {g10:+.4f}   {g30:+.4f}   {share[0]:5.1f}% [{low:.1f}%, {high:.1f}%]"
            f"        {card[0]:+.4f}    {p:.3f}"
        )
    print("\nCorporate, C-B_c @10, 178 events")
    for reader, expected in zip(
        (*READERS, "Qwen matched"),
        ((0.0303, 0.0114), (0.0324, 0.0038), (0.0238, 0.0516)),
        strict=True,
    ):
        gap = study.sample(study.gap("C", "B_c", 10, reader)[:, SCORE], study.corporate)
        np.testing.assert_allclose([gap[0], p_value(gap)], expected, rtol=0, atol=0.00005)
        print(f"{reader:14} {gap[0]:+.4f}  p={p_value(gap):.4f}")
    shares = [row["share10"] for row in tables["5"] if row["panel"] == "C"]
    np.testing.assert_allclose(shares, [81.3, 72.0], rtol=0, atol=0.05)
    print(f"\nTool penalty share at 10: {shares[0]:.1f}% original, {shares[1]:.1f}% equal quotas")
    print("Recomputed tables " + ", ".join(tables))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New directory for unrounded table CSVs")
    parser.add_argument(
        "--archives", type=Path, help="Check the companion data ZIP in this directory"
    )
    args = parser.parse_args()
    study = Study()
    tables = compute_tables(study)
    summary(study, tables)
    forest = list(forest_rows(study))
    five_days = [
        row
        for row in forest
        if row["window"] == "A5d" and row["group"] == "all" and row["contrast"] == "C-B"
    ]
    np.testing.assert_allclose(
        [r["estimate"] for r in five_days], [0.0026, 0.0473], rtol=0, atol=0.00005
    )
    print(
        "Five trading days, 587 events: "
        + ", ".join(f"@{r['k']} {r['estimate']:+.4f}" for r in five_days)
    )
    if args.archives:
        compare_paper(args.archives, tables, forest)
    if args.output:
        write_tables(args.output, tables, forest)


if __name__ == "__main__":
    main()
