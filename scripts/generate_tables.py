"""Recover the numbered table sources and printed values from the paper ZIPs."""

from _exhibits import DATA, LATEX, run

TABLES = {
    "1": "benchmark",
    "2": "arms",
    "3": "main",
    "4": "strata",
    "5": "agent",
    "A1": "related_work",
    "A2": "",
    "A3": "",
    "A4": "",
    "A5": "",
    "A6": "",
}


if __name__ == "__main__":
    run(
        "Table",
        {
            number: [
                (LATEX, f"tables/table{number}{'_' + suffix if suffix else ''}.tex"),
                (DATA, f"tables/Table_{number}.csv"),
            ]
            for number, suffix in TABLES.items()
        },
    )
