"""Recompute the numerical tables from paired event scores and audit counts."""

from .agreement import table_a2
from .reproduce import holm
from .sensitivity import table_a5, table_a6
from .study import ABLATIONS, DEPTHS, DUP, OTHER, READERS, SCORE, VALID, interval, p_value

SYSTEMS = {
    "A": "No-RAG",
    "B": "Text-RAG",
    "F": "Fact-RAG",
    "C": "KG-RAG",
    "D": "Text w/o News",
    "E": "KG w/o News",
    "B_c": "Passage-Card",
    "F_c": "Fact-Card",
    "C_0": "KG-NoScore",
}
TOOLS = {
    "B_agent": "Text-Agent",
    "B_agent_sym": "Text-Agent-Sym",
    "F_agent": "Fact-Agent",
    "C_agent": "KG-Agent",
}


def paired_fields(study, vectors, news=False):
    """Compare a family of event vectors at both evaluation depths."""
    rows = {label: {} for label in vectors[10]}
    for k in DEPTHS:
        for name, values in vectors[k].items():
            trial = study.sample(values)
            rows[name].update(
                {f"delta{k}": trial[0], f"ci{k}": interval(trial), f"p{k}": p_value(trial)}
            )
        if news:
            family = ("B-D", "C-E", "(C-E)-(B-D)")
            adjusted = holm([rows[name][f"p{k}"] for name in family])
            for name, p in zip(family, adjusted, strict=True):
                rows[name][f"p{k}"] = p
                rows[name]["adjustment"] = "Holm (3)"
    return rows


def table3(study):
    for arm, system in SYSTEMS.items():
        row = dict(panel="A", id=arm, system=system)
        if arm != "A":
            row["firms"] = float(study.evidence[arm]["firms"])
        for k in DEPTHS:
            mean = study.arm(arm, k).mean(axis=0)
            for key, value in zip(("score", "valid", "dup", "other"), mean, strict=True):
                row[key + str(k)] = value
        yield row
    vectors = {}
    for k in DEPTHS:
        gaps = {
            f"{a}-{b}": study.gap(a, b, k)[:, SCORE]
            for a, b in (
                ("C", "B"),
                ("C", "B_c"),
                ("C", "F"),
                ("F", "B"),
                ("C", "A"),
                ("B", "D"),
                ("C", "E"),
            )
        }
        gaps["(C-E)-(B-D)"] = gaps["C-E"] - gaps["B-D"]
        vectors[k] = gaps
    for name, fields in paired_fields(study, vectors, news=True).items():
        fields.setdefault("adjustment", "none")
        yield dict(panel="B", contrast=name, **fields)


def table4(study, tests):
    """Reuse the paired interactions and adjusted tests from Table A5."""
    categories = (
        ("Corporate", "Corporate"),
        ("Policy", "Policy and macro"),
        ("Credit", "Credit and governance"),
        ("Industry", "Industry and supply chains"),
    )
    masks = [(label, study.groups == name) for name, label in categories]
    masks.extend([("Non-Corporate (pooled)", ~study.corporate), ("Overall", study.all)])
    for label, mask in masks:
        row = dict(panel="A", contrast=label, n=mask.sum())
        for reader in READERS:
            prefix = reader.lower()
            trial = study.sample(study.gap("C", "B", 10, reader)[:, SCORE], mask)
            row[prefix + "_delta10"] = trial[0]
            row[prefix + "_ci10"] = interval(trial)
            row[prefix + "_delta30"] = study.gap("C", "B", 30, reader)[mask, SCORE].mean()
        yield row
    for label, component in (
        ("Group difference in C-B", None),
        ("Corporate C-B_c, score", SCORE),
        ("Corporate C-B_c, S_valid", VALID),
    ):
        row = dict(
            panel="B",
            contrast=label,
            n=study.corporate.sum() if component is not None else len(study.days),
            adjustment="Holm (4)" if component is None else "none",
        )
        for reader in READERS:
            prefix = reader.lower()
            if component is None:
                test = next(
                    t
                    for t in tests
                    if t["panel"] == "A" and t["reader"] == reader and t["baseline"] == "Text-RAG"
                )
                point, ci, p = test["interaction"], test["ci_interaction"], test["interaction_p4"]
            else:
                trial = study.sample(
                    study.gap("C", "B_c", 10, reader)[:, component], study.corporate
                )
                point, ci, p = trial[0], interval(trial), p_value(trial)
            row.update({prefix + "_delta10": point, prefix + "_ci10": ci, prefix + "_p": p})
        yield row
    for arm, k, mask, label in (
        ("B", 30, study.all, "Overall C-B at 30"),
        ("B_c", 10, study.corporate, "Corporate C-B_c at 10"),
    ):
        row = dict(panel="C", contrast=label, n=mask.sum())
        for reader in READERS:
            gap = study.gap("C", arm, k, reader)[mask].mean(axis=0)
            row[reader.lower() + "_lambda1"] = gap[SCORE]
            row[reader.lower() + "_lambda0"] = gap[VALID]
        yield row


def table5(study):
    for arm, name in TOOLS.items():
        usage = study.evidence[arm]
        yield dict(
            panel="A",
            method=name,
            rounds=float(usage["rounds"]),
            characters=float(usage["characters"]),
            firms=float(usage["firms"]),
            score10=study.arm(arm, 10)[:, SCORE].mean(),
            score30=study.arm(arm, 30)[:, SCORE].mean(),
            dup30=study.arm(arm, 30)[:, DUP].mean(),
        )
    pairs = (
        ("Single-turn C-B (seed 202601)", "C_202601", "B_202601"),
        ("Single-turn C-B (three seeds)", "C", "B"),
        ("KG-Agent - Text-Agent", "C_agent", "B_agent"),
        ("KG-Agent - Text-Agent-Sym", "C_agent", "B_agent_sym"),
        ("Text-Agent-Sym - Text-Agent", "B_agent_sym", "B_agent"),
    )
    by_k = {k: {name: study.gap(a, b, k)[:, SCORE] for name, a, b in pairs} for k in DEPTHS}
    for name, fields in paired_fields(study, by_k).items():
        yield dict(panel="B", comparison=name, **fields)
    for name, a, b in pairs[2:4]:
        gap = study.gap(a, b, 10).mean(axis=0)
        reduction = -(gap[DUP] + gap[OTHER])
        yield dict(
            panel="C",
            comparison=name,
            delta10=gap[SCORE],
            delta_valid10=gap[VALID],
            reduction_dup10=-gap[DUP],
            reduction_other10=-gap[OTHER],
            reduction_total10=reduction,
            share10=100 * reduction / gap[SCORE],
        )


def table_a3(study):
    groups = (("Overall", study.all), ("Corporate", study.corporate))
    sequence = (("B_c", "B"), ("F_c", "B_c"), ("C_0", "F_c"), ("C", "C_0"), ("C", "B_c"))
    for group, mask in groups:
        for a, b in sequence:
            row = dict(panel="A", events=group, reader="Qwen", contrast=f"{a}-{b}")
            for k in DEPTHS:
                gap = study.gap(a, b, k)
                row[f"p{k}"] = p_value(study.sample(gap[:, SCORE], mask))
                for key, value in zip(
                    ("delta", "valid", "dup", "other"), gap[mask].mean(axis=0), strict=True
                ):
                    row[f"{key}{k}"] = value
            yield row
    for group, mask in groups:
        for reader in READERS:
            for arm in ("C", "B", "B_c"):
                gap = study.gap(arm, "A", 10, reader)
                score, valid, dup, other = gap[mask].mean(axis=0)
                yield dict(
                    panel="B",
                    events=group,
                    reader=reader,
                    retrieval=SYSTEMS[arm],
                    delta10=score,
                    p10=p_value(study.sample(gap[:, SCORE], mask)),
                    valid10=valid,
                    p_valid10=p_value(study.sample(gap[:, VALID], mask)),
                    dup10=dup,
                    other10=other,
                )


def table_a4(study):
    for variant in ABLATIONS:
        arm = "B" if variant in ("BM25 Only", "Dense Only") else "C"
        row = dict(
            variant="PageRank (C2)" if variant == "PageRank" else variant,
            firms=float(study.evidence[variant]["firms"]),
            reference=SYSTEMS[arm],
        )
        for basis, reference in (("mean", arm), ("matched", arm + "_202601")):
            for k in DEPTHS:
                values = study.gap(reference, variant, k)[:, SCORE]
                trial = study.sample(values)
                row[f"{basis}{k}"] = trial[0]
                row[f"p_{basis}{k}"] = p_value(trial)
                if k == 10:
                    row[f"corporate_{basis}10"] = values[study.corporate].mean()
        yield row


def compute_tables(study):
    interactions = list(table_a5(study))
    return {
        "3": list(table3(study)),
        "4": list(table4(study, interactions)),
        "5": list(table5(study)),
        "A2": list(table_a2()),
        "A3": list(table_a3(study)),
        "A4": list(table_a4(study)),
        "A5": interactions,
        "A6": list(table_a6(study)),
    }
