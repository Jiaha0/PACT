"""Group interactions, review subsets and score sensitivity for Tables A5 and A6."""

import numpy as np

from .reproduce import holm
from .study import DEPTHS, DUP, FILTERED, OTHER, READERS, SCORE, SEEDS, VALID, interval, p_value

# All six unordered pairs among the four common single-turn systems.
PAIRS = (("C", "B"), ("B_c", "B"), ("C", "B_c"), ("B", "A"), ("B_c", "A"), ("C", "A"))
WEIGHTS = {
    "lambda0": 0,
    "lambda005": 0.05,
    "lambda010": 0.10,
    "lambda025": 0.25,
    "lambda050": 0.50,
    "lambda1": 1,
}


def _group_effects(study, values):
    """Pair each corporate draw with each other group and their pooled complement."""
    masks = [study.groups == g for g in ("Policy", "Industry", "Credit")] + [~study.corporate]
    corporate = study.sample(values, study.corporate)
    others = [study.sample(values, mask) for mask in masks]
    return corporate, others[-1], [corporate - other for other in others]


def _original_gap(study, reader, a, b):
    """Table A5, panel A1 uses one short-card run and three Qwen baseline runs."""

    def scores(arm):
        seed = SEEDS[0] if reader == "Qwen" and arm == "B_c" else None
        return study.arm(arm, 10, reader, seed=seed)

    return scores(a) - scores(b)


def interactions(study, reader, component):
    """Apply Holm correction to all original pairs before selecting the displayed subset."""
    corporate, pooled, effects = [], [], []
    for a, b in PAIRS:
        if reader == "Difference":
            gap = _original_gap(study, "DeepSeek", a, b) - _original_gap(study, "Qwen", a, b)
        else:
            gap = _original_gap(study, reader, a, b)
        corp, other, comparisons = _group_effects(study, gap[:, component])
        corporate.append(corp)
        pooled.append(other)
        effects.append(comparisons)
    p6 = holm([p_value(x) for x in corporate])
    raw = np.array([[p_value(x) for x in row] for row in effects])
    p24 = holm(raw.ravel()).reshape(raw.shape)
    results = {}
    for i, (a, b) in enumerate(PAIRS):
        if a != "C":
            continue
        trial = effects[i][-1]
        results[b] = dict(
            reader=reader,
            corporate_delta10=corporate[i][0],
            corporate_p=p_value(corporate[i]),
            corporate_p6=p6[i],
            other_delta10=pooled[i][0],
            interaction=trial[0],
            ci_interaction=interval(trial),
            interaction_p=raw[i, -1],
            interaction_p4=holm(raw[i])[-1],
            interaction_p24=p24[i, -1],
        )
    return results


def card_interactions(study):
    """Table A5, panel A2 uses all three Qwen seeds for both systems."""
    for arm, baseline in (("B_c", "Passage-Card"), ("B_l", "Passage-Card-Long")):
        for metric, column in (("Score", SCORE), ("S_valid", VALID)):
            gap = study.gap("C", arm, 10)[:, column]
            corp, other, effects = _group_effects(study, gap)
            raw = [p_value(v) for v in effects]
            yield dict(
                panel="A2",
                baseline=baseline,
                metric=metric,
                corporate_delta10=corp[0],
                corporate_p=p_value(corp),
                other_delta10=other[0],
                interaction=effects[-1][0],
                ci_interaction=interval(effects[-1]),
                interaction_p=raw[-1],
                interaction_p4=holm(raw)[-1],
            )


def review_subsets(study):
    for retained, mask in (
        ("All events", study.all),
        ("Neither rejects", study.rejections == 0),
        ("No joint rejection", study.rejections < 2),
    ):
        corp = mask & study.corporate
        for name, reader, arm, seed in (
            ("Qwen (B_c)", "Qwen", "B_c", None),
            ("Qwen (B_l)", "Qwen", "B_l", None),
            ("Matched Qwen", "Qwen", "B_c", SEEDS[0]),
            ("DeepSeek", "DeepSeek", "B_c", SEEDS[0]),
        ):
            card = study.sample(study.gap("C", arm, 10, reader, seed=seed)[:, SCORE], corp)
            row = dict(
                panel="B",
                retained=retained,
                reader=name,
                n=mask.sum(),
                n_corporate=corp.sum(),
                corporate_c_minus_card10=card[0],
                ci_card10=interval(card),
                share30_pct=100 * study.card_share(reader, mask, arm=arm, seed=seed)[0],
            )
            # Print the shared three-seed C-B comparison only once per subset.
            if arm == "B_c":
                gap = study.gap("C", "B", 10, reader, seed=seed)[:, SCORE]
                row.update(
                    overall_delta10=gap[mask].mean(),
                    corporate_delta10=gap[corp].mean(),
                    interaction=gap[corp].mean() - gap[mask & ~corp].mean(),
                )
            yield row


def table_a5(study):
    readers = (*READERS, "Difference")
    tests = {(r, m): interactions(study, r, m) for r in readers for m in (SCORE, VALID)}
    for name, arm, column in (
        ("Text-RAG", "B", SCORE),
        ("Passage-Card", "B_c", SCORE),
        ("Passage-Card (valid only)", "B_c", VALID),
        ("No-RAG", "A", SCORE),
    ):
        for reader in readers:
            yield dict(panel="A1", baseline=name, **tests[reader, column][arm])
    yield from card_interactions(study)
    yield from review_subsets(study)


def table_a6(study):
    head = study.gap("C", "B", 10)[:, VALID]
    tail = (30 * study.gap("C", "B", 30)[:, VALID] - 10 * head) / 20
    for name, values in (
        ("Ranks 1–10", head),
        ("Ranks 11–30", tail),
        ("First ten minus next twenty", head - tail),
    ):
        draws = {length: study.sample(values, study.corporate, length) for length in (5, 10, 20)}
        yield dict(
            panel="A",
            segment=name,
            delta_valid=draws[10][0],
            ci=interval(draws[10]),
            **{f"p{k}": p_value(sample) for k, sample in draws.items()},
        )

    intervals = {key: {"panel": "C", "lambda": weight} for key, weight in WEIGHTS.items()}
    for group, mask in (("Overall", study.all), ("Corporate", study.corporate)):
        for reader in READERS:
            names = {"B": "Text-RAG", "B_c": "Short cards", "B_l": "Long cards"}
            for arm in FILTERED[reader]:
                for k in DEPTHS:
                    gap = study.gap("C", arm, k, reader)
                    filtered = study.filtered[reader, arm, k]
                    trials = {
                        key: study.sample(
                            gap[:, VALID] - weight * (gap[:, DUP] + gap[:, OTHER]), mask
                        )
                        for key, weight in WEIGHTS.items()
                    }
                    if group == "Overall" and k == 30 and arm == "B":
                        for key, values in trials.items():
                            intervals[key][f"overall30_{reader.lower()}_ci"] = interval(values)
                    if group == "Corporate" and k == 10 and arm in ("B_c", "B_l"):
                        kind = "short" if arm == "B_c" else "long"
                        for key, values in trials.items():
                            intervals[key][f"corporate10_{reader.lower()}_{kind}_ci"] = interval(
                                values
                            )
                    trials["fill0"] = study.sample(filtered[:, 0], mask)
                    trials["fill_minus1"] = study.sample(filtered[:, 1], mask)
                    yield dict(
                        panel="B",
                        events=group,
                        reader=reader,
                        baseline=names[arm],
                        k=k,
                        **{key: values[0] for key, values in trials.items()},
                        significant_unadjusted_p_lt_005=", ".join(
                            key for key, values in trials.items() if p_value(values) < 0.05
                        ),
                    )
    yield from intervals.values()
