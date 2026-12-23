"""Recover table sources and printed values from the paper archives."""

from _exhibits import DATA, LATEX, run

TABLES = {
    number: [(LATEX, f"tables/table{number}.tex"), (DATA, f"tables/Table_{number}.csv")]
    for number in ("1", "2", "3", "4", "5", "A1", "A2", "A3", "A4", "A5", "A6", "A7")
}


if __name__ == "__main__":
    run("Table", TABLES)
