"""Recover the seven numbered figures and their inputs from the paper archives."""

from _exhibits import DATA, LATEX, SOURCES, run

FIGURES = {
    "1": ("protocol", ("cases", "q0313", "evidence_use")),
    "2": ("depth", ("depth", "bands", "capacity_fraction_30")),
    "A1": ("categories", ("forest", "curves")),
    "A2": ("five_days", ("forest", "curves")),
    "A3": ("budget", ("tool_budget", "quota_gap")),
    "A4": ("cases", ("cases", "slots")),
    "A5": ("diagnostics", ("hits", "violations")),
}


def figure_members(number, suffix, datasets):
    stem = f"fig{number}_{suffix}"
    return [
        (LATEX, f"figures/fig{number}.tex"),
        (LATEX, f"figures/{stem}.pdf"),
        (SOURCES, f"{stem}.svg"),
        (SOURCES, f"{stem}.vsdx"),
        *((DATA, f"figures/{name}.csv") for name in datasets),
    ]


if __name__ == "__main__":
    run(
        "Figure",
        {number: figure_members(number, *members) for number, members in FIGURES.items()},
    )
