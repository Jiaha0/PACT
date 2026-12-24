"""Paired, event-weighted inference for the card, reader and tool controls."""

import math
from collections import Counter
from pathlib import Path

import numpy as np

from .audit import ARMS, read_baseline
from .reproduce import DAYS, DRAWS, read_csv, resampled_means

HERE = Path(__file__).resolve().parent
READERS = ("Qwen", "DeepSeek")
DEPTHS = (10, 30)
ABLATIONS = (
    "Path-Enumerated",
    "PageRank",
    "1-Hop Graph",
    "Passage Coupling",
    "BM25 Seeds",
    "Dense Seeds",
    "Edge-Permuted",
    "BM25 Only",
    "Dense Only",
)
SEEDS = (202601, 202602, 202603)
REPEATED = ("B", "C", "B_c", "B_l", "F_c", "C_0")
SINGLE = ("B_agent_sym", *ABLATIONS)
FILTERED = {"Qwen": ("B", "B_c", "B_l"), "DeepSeek": ("B", "B_c")}
DEEPSEEK = ("A", "B", "B_c", "C")
SCORE, VALID, DUP, OTHER = range(4)


def _components(row):
    score, valid, dup, other = (float(row[key]) for key in ("score", "valid", "dup", "other"))
    values = (score, valid, dup, other)
    if not all(map(math.isfinite, values)) or min(dup, other) < 0:
        raise ValueError("Invalid score components")
    if abs(valid) + dup + other > 1 + 1e-12 or abs(score - valid + dup + other) > 1e-12:
        raise ValueError("Inconsistent score decomposition")
    k = int(row["k"])
    if any(abs(rate * k - round(rate * k)) > 1e-12 for rate in (dup, other)):
        raise ValueError("Single-seed penalties must count whole slots")
    return values


def _filtered(row):
    values = [float(row[key]) for key in ("fill0", "fill_minus1")]
    if not all(-2 <= value <= 2 for value in values):
        raise ValueError("Invalid filtered score difference")
    return values


def _read_panel(path, ids, keys, width, parse):
    """Align events explicitly. Require every planned cell exactly once."""
    positions = {q: i for i, q in enumerate(ids)}
    values = {key: np.full((len(ids), width), np.nan) for key in keys}
    for row in read_csv(path):
        if "seed" in row:
            key = row["reader"], row["arm"], int(row["k"]), int(row["seed"])
        else:
            key = row["reader"], row["baseline"], int(row["k"])
        q = row["event"]
        if q not in positions or key not in values:
            raise ValueError(f"Unexpected event or condition {q} {key}")
        target = values[key][positions[q]]
        if not np.isnan(target[0]):
            raise ValueError(f"Duplicate result {q} {key}")
        target[:] = parse(row)
    if any(not np.isfinite(x).all() for x in values.values()):
        raise ValueError(f"Incomplete results in {path.name}")
    return values


def _read_controls(directory, ids, base):
    design = {
        "Qwen": {**dict.fromkeys(REPEATED, SEEDS), **dict.fromkeys(SINGLE, SEEDS[:1])},
        "DeepSeek": dict.fromkeys(DEEPSEEK, SEEDS[:1]),
    }
    keys = [
        (reader, arm, k, seed)
        for reader, arms in design.items()
        for arm, seeds in arms.items()
        for k in DEPTHS
        for seed in seeds
    ]
    runs = _read_panel(directory / "controls.csv", ids, keys, 4, _components)
    values = {("Qwen", arm, k): x for (arm, k), x in base.items()}
    for reader, arms in design.items():
        for arm, seeds in arms.items():
            for k in DEPTHS:
                key = reader, arm, k
                mean = np.mean([runs[reader, arm, k, seed] for seed in seeds], axis=0)
                if key in values:
                    if not np.allclose(mean, values[key], rtol=0, atol=1e-12):
                        raise ValueError(f"Seed means disagree with archived scores for {key}")
                else:
                    values[key] = mean
    return runs, values


class Study:
    """Rows are aligned to the baseline IDs. Columns are score, valid, duplicate and other."""

    def __init__(self, directory=HERE):
        ids, self.days, self.groups, base = read_baseline()
        self.ids = ids
        self.runs, self.values = _read_controls(directory, ids, base)
        keys = [(r, arm, k) for r, arms in FILTERED.items() for arm in arms for k in DEPTHS]
        self.filtered = _read_panel(directory / "filtered.csv", ids, keys, 2, _filtered)
        rows = read_csv(directory / "reviews.csv")
        refusals = {r["event"]: int(r["rejections"]) for r in rows}
        if len(rows) != len(ids) or set(refusals) != set(ids):
            raise ValueError("Unpaired review counts")
        self.rejections = np.array([refusals[q] for q in ids])
        if Counter(self.rejections) != {0: 619, 1: 35, 2: 6}:
            raise ValueError("Unexpected review subsets")
        self.corporate = self.groups == "Corporate"
        self.all = np.ones(len(ids), dtype=bool)
        rows = read_csv(directory / "evidence.csv")
        self.evidence = {r["arm"]: r for r in rows}
        expected = set(ARMS + REPEATED + SINGLE) - {"A"}
        if len(rows) != len(expected) or set(self.evidence) != expected:
            raise ValueError("Missing or duplicate evidence condition")
        for r in rows:
            if (
                int(r["n"]) != len(ids)
                or not 0 <= float(r["characters"]) <= 12000
                or not 0 <= float(r["firms"]) <= float(r["characters"])
                or ("_agent" in r["arm"] and not 1 <= float(r["rounds"]) <= 3)
            ):
                raise ValueError("Invalid evidence summary")

    def arm(self, name, k, reader="Qwen", *, seed=None):
        """Use the per-event mean unless a specific paired run is requested."""
        try:
            if seed is None:
                return self.values[reader, name, k]
            return self.runs[reader, name, k, seed]
        except KeyError as exc:
            raise ValueError(f"No scores for {reader} {name} at {k}, seed={seed}") from exc

    def gap(self, first, second, k, reader="Qwen", *, seed=None):
        return self.arm(first, k, reader, seed=seed) - self.arm(second, k, reader, seed=seed)

    def sample(self, values, mask=None, block=10):
        """Return the mean followed by paired bootstrap replicates, in common draw order.

        Excluding an event changes its day's numerator and denominator. The trading
        calendar stays fixed, including days with no eligible events in this subset.
        """
        if mask is None:
            mask = self.all
        x, days = np.asarray(values)[mask], self.days[mask]
        if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
            raise ValueError("Expected a nonempty finite event vector")
        counts = np.bincount(days, minlength=DAYS)
        sums = np.bincount(days, weights=x, minlength=DAYS)
        point, draws = resampled_means(sums[:, None], counts, block)
        return np.r_[point, draws[:, 0]]

    def card_share(self, reader, mask=None, *, arm="B_c", seed=None):
        """Ratio of paired means at 30. Keep shares above one and recompute each draw."""
        card = self.sample(self.gap(arm, "B", 30, reader, seed=seed)[:, SCORE], mask)
        graph = self.sample(self.gap("C", "B", 30, reader, seed=seed)[:, SCORE], mask)
        if np.any(graph == 0):
            raise ValueError("Undefined recovered share")
        return card / graph


def interval(sample):
    return tuple(np.quantile(sample[1:], [0.025, 0.975]))


def p_value(sample):
    """Centered two-sided test with a finite-simulation correction."""
    if len(sample) != DRAWS + 1 or not np.isfinite(sample).all():
        raise ValueError("Incomplete bootstrap sample")
    return (1 + np.count_nonzero(np.abs(sample[1:] - sample[0]) >= abs(sample[0]))) / (DRAWS + 1)
