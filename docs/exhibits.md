# Paper tables and figures

Use the paper's printed identifiers, including the appendix prefixes. The commands restore the exact TeX, artwork and CSV files from the companion archives. They do not rerun retrieval, regenerate the artwork from points or estimate new statistics. For a separate calculation from event scores, run `python -B audit/audit.py` from the project root.

## Restore the files

Python 3.12 and its standard library are sufficient. From the project root, run either or both commands. Each output path must be new.

```sh
python -B scripts/generate_tables.py --output build/tables
python -B scripts/generate_figures.py --output build/figures
```

By default the scripts look one directory above the project for `PACT_LaTeX.zip` and `PACT_Figure_Table_Data.zip`. Figures also require `PACT_Figure_Sources.zip`. Use `--archives DIR` if you store these files elsewhere. A checksum mismatch indicates that an archive differs from the exact paper bundle, including possible repacking.

```sh
python -B scripts/generate_tables.py --only 3 4 5 A6 --archives ../paper --output build/results
python -B scripts/generate_figures.py --only 2 A1 --archives ../paper --output build/depth
python -B scripts/generate_figures.py --list
```

Use `--list` on either script to inspect the mapping without any ZIP files. Each output directory includes `index.csv` with the exhibit number, original archive, relative path and SHA-256 of each file. The scripts preserve original bytes and store shared CSVs once per output directory. A shared CSV can contain events or panels outside the selected figure.

## Table map

Each table has a TeX fragment and a matching `tables/Table_<number>.csv`. The CSVs preserve reported precision. Blank fields denote quantities omitted from a row. Compile fragments in the paper's LaTeX project, which supplies the macros, citations and layout.

| Table | TeX file in `tables/` | What to check |
|---|---|---|
| 1 | table1_benchmark.tex | Corpus size and extraction quality |
| 2 | table2_arms.tex | News and evidence supplied to each arm |
| 3 | table3_main.tex | Single-turn scores, components and paired differences |
| 4 | table4_strata.tex | Event groups and rank cutoffs |
| 5 | table5_agent.tex | Agentic retrieval and changes across cutoffs |
| A1 | tableA1_related_work.tex | Study designs and BibTeX keys |
| A2 | tableA2.tex | Per-relation extraction counts |
| A3 | tableA3.tex | Usage, costs and tool efficiency |
| A4 | tableA4.tex | Five-day comparisons |
| A5 | tableA5.tex | Retrieval ablations and seed choices |
| A6 | tableA6.tex | Block lengths and score decomposition |

## Figure map

For each stem, `Plots/` contains the paper PDF and `figures/` contains the caption TeX and numerical CSVs. The editable SVG and Visio sources are at the output root. Import security identifiers as text to retain leading zeros.

| Figure | Stem | CSV names and relevant rows |
|---|---|---|
| 1 | fig1_protocol | cases, case_scores for Q0313. The diagram also describes the protocol. |
| 2 | fig2_depth | delta_curves, delta_depth, decomposition. Check the regime, group and rank cutoff. |
| A1 | figA1_categories | forest, curves with `window=A60` |
| A2 | figA2_five_days | forest, curves with `window=A5d` |
| A3 | figA3_budget | budget660 by method and round |
| A4 | figA4_cases | cases and slots for Q0732, Q0684, Q0313 and Q0571 |
| A5 | figA5_traces | slots, slots_tools, slots_seeds, retrieved_firms for Q0242, Q0732 and Q0762 |
| S1 | figS1_diagnostics | shock, accuracy for absolute standardized returns of at least two |
