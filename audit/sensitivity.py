"""Group interactions, review subsets and score sensitivity for Tables A5 and A6."""

import numpy as np

from .reproduce import holm
from .study import DEPTHS, DUP, OTHER, READERS, SCORE, VALID, interval, p_value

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


def interactions(study, reader, component):
    """Compute the full Holm families before selecting rows for display.

    Each test compares Corporate with one of three categories or their union.
    A reader difference is taken within each event, before the group contrast.
    """
    others = [study.groups == g for g in ("Policy", "Industry", "Credit")] + [~study.corporate]
    corporate, pooled, effects = [], [], []
    for a, b in PAIRS:
        if reader == "Difference":
            gap = study.gap(a, b, 10, "DeepSeek") - study.gap(a, b, 10, "Qwen")
        else:
            gap = study.gap(a, b, 10, reader)
        values = gap[:, component]
        corp = study.sample(values, study.corporate)
        comparison = [study.sample(values, mask) for mask in others]
        corporate.append(corp)
        pooled.append(comparison[-1])
        effects.append([corp - other for other in comparison])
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


def review_subsets(study):
    for retained, mask in (
        ("All events", study.all),
        ("Neither rejects", study.rejections == 0),
        ("Exclude joint rejections", study.rejections < 2),
    ):
        corp = mask & study.corporate
        for reader in ("Qwen mean", "Qwen matched", "DeepSeek"):
            key = "Qwen" if reader == "Qwen mean" else reader
            gap = study.gap("C", "B", 10, key)[:, SCORE]
            card = study.sample(study.gap("C", "B_c", 10, key)[:, SCORE], corp)
            yield dict(
                panel="B",
                retained=retained,
                reader=reader,
                n=mask.sum(),
                n_corporate=corp.sum(),
                overall_delta10=gap[mask].mean(),
                corporate_delta10=gap[corp].mean(),
                interaction=gap[corp].mean() - gap[mask & ~corp].mean(),
                corporate_c_minus_card10=card[0],
                ci_card10=interval(card),
                share30_pct=100 * study.card_share(key, mask)[0],
            )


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
            yield dict(panel="A", baseline=name, **tests[reader, column][arm])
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
            for arm, name, offset in (("B", "Text-RAG", 0), ("B_c", "Passage-Card", 2)):
                for k in DEPTHS:
                    gap = study.gap("C", arm, k, reader)
                    filtered = study.filtered[reader, None, k]
                    trials = {
                        key: study.sample(
                            gap[:, VALID] - weight * (gap[:, DUP] + gap[:, OTHER]), mask
                        )
                        for key, weight in WEIGHTS.items()
                    }
                    if (group, k, arm) in (("Overall", 30, "B"), ("Corporate", 10, "B_c")):
                        for key, values in trials.items():
                            intervals[key][f"{group.lower()}{k}_{reader.lower()}_ci"] = interval(
                                values
                            )
                    trials["fill0"] = study.sample(filtered[:, offset], mask)
                    trials["fill_minus1"] = study.sample(filtered[:, offset + 1], mask)
                    yield dict(
                        panel="B",
                        events=group,
                        reader=reader,
                        baseline=name,
                        k=k,
                        **{key: values[0] for key, values in trials.items()},
                        significant_unadjusted_p_lt_005=", ".join(
                            key for key, values in trials.items() if p_value(values) < 0.05
                        ),
                    )
    yield from intervals.values()
