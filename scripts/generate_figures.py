"""Recover numbered figures, captions, editable files and matching data."""

from _exhibits import DATA, LATEX, SOURCES, run

# Shared CSVs retain all original rows. See docs/exhibits.md for panel filters.
FIGURES = {
    "1": ("protocol", ("cases", "case_scores")),
    "2": ("depth", ("delta_curves", "delta_depth", "decomposition")),
    "A1": ("categories", ("forest", "curves")),
    "A2": ("five_days", ("forest", "curves")),
    "A3": ("budget", ("budget660",)),
    "A4": ("cases", ("cases", "slots")),
    "A5": ("traces", ("slots", "slots_tools", "slots_seeds", "retrieved_firms")),
    "S1": ("diagnostics", ("shock", "accuracy")),
}


def figure_members(stem, datasets):
    return [
        (LATEX, f"figures/{stem}.tex"),
        (LATEX, f"Plots/{stem}.pdf"),
        (SOURCES, f"{stem}.svg"),
        (SOURCES, f"{stem}.vsdx"),
        *((DATA, f"figures/{name}.csv") for name in datasets),
    ]


if __name__ == "__main__":
    run(
        "Figure",
        {
            number: figure_members(f"fig{number}_{suffix}", datasets)
            for number, (suffix, datasets) in FIGURES.items()
        },
    )
