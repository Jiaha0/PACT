# Paper tables and figures

The checkout recomputes results from event scores and audit counts. The companion archives provide the paper artwork, typeset tables and printed values. Both workflows start at the [project root](../README.md).

## Recompute estimates

```sh
uv run --frozen python scripts/reproduce_results.py --pipeline --output build/results
```

Use a new output directory. Each computed table has a CSV file with unrounded results, separate lower and upper interval columns and explicit panel names where applicable. The file `forest.csv` contains the two horizons in Figures A1 and A2. Each reader and cutoff uses its own event-level contrast.

| Table | Contents | Basis for verification |
|---|---|---|
| 1 | Corpus, samples and human review | Printed counts. The audit statistics also appear in A2. |
| 2 | Single-turn inputs | Design and seed allocation |
| 3 | Qwen systems and paired contrasts | [Event means](../audit/event_means.csv), [controls](../audit/controls.csv), [usage](../audit/evidence.csv) |
| 4 | Reader differences by category | Separate corporate and pooled non-corporate means, paired by day |
| 5 | Tool quotas and score components | Session means and paired Qwen results |
| A1 | 24 related studies | Citation keys and design comparisons from the typeset source |
| A2 | Extraction and agreement | [Counts and confusion matrices](../audit/agreement.json) |
| A3 | Card sequence and news-only comparisons | Scores and valid contributions, with separate duplicate and other penalties |
| A4 | Nine retrieval ablations | Full system minus each variant, with three-seed and matching-seed references |
| A5 | Interactions and [review subsets](../audit/reviews.csv) | Four group contrasts, six system pairs and their 24 combinations |
| A6 | Rank segments and alternative scoring | Component means and [filtered-list contrasts](../audit/filtered.csv) |

[Table calculations](../audit/tables.py) use the same rank lists for both cutoffs. [Sensitivity tests](../audit/sensitivity.py) keep rank positions fixed while changing the penalty weight. The filtered-list columns instead shift eligible predictions forward and fill empty positions with zero or −1. A6 records unadjusted two-sided significance separately from the numeric columns.

## Restore the paper assets

Keep `PACT_LaTeX.zip`, `PACT_Figure_Sources.zip` and `PACT_Figure_Table_Data.zip` together. The scripts look one directory above the checkout by default. Use `--archives` to choose another directory. Listing works without any archives.

```sh
python scripts/generate_tables.py --list
python scripts/generate_figures.py --list
python scripts/generate_tables.py --archives .. --output build/tables
python scripts/generate_figures.py --archives .. --output build/figures
python scripts/generate_figures.py --archives .. --only 2 A3 --output build/selected
```

Restoration checks the SHA-256 digest of every requested archive before writing. It copies the selected source files into a fresh directory and records each member and digest in `index.csv`. The scripts restore the finished drawings. Editing the CSV files alone does not redraw a PDF or a Visio document.

| Figure | Stem | Data under `figures/` in the data ZIP |
|---|---|---|
| 1 | `fig1_protocol` | `cases`, `q0313`, `evidence_use` |
| 2 | `fig2_depth` | `depth36`, `bands`, `capacity_fraction_30` |
| A1 | `figA1_categories` | `forest`, `curves` with window `A60` |
| A2 | `figA2_five_days` | `forest`, `curves` with window `A5d` |
| A3 | `figA3_budget` | `agents36`, `quota36` |
| A4 | `figA4_cases` | `cases`, `slots` |
| A5 | `figA5_diagnostics` | `hits`, `violations` |

Every stem has a PDF in the LaTeX archive and an SVG and VSDX in the source archive. Captions use `figures/fig<number>.tex`. Plot inputs use the original identifiers `B_card`, `F_card`, `C5` and `C5_noscore` for the paper's B_c, F_c, C and C_0. Import ticker columns as strings to preserve leading zeros.

## Compare the two workflows

```sh
uv run --frozen python scripts/reproduce_results.py --pipeline --archives ..
```

This also checks the printed numerical entries of the eight computed tables, including both confidence limits and p-value thresholds. It compares the 40 forest plot rows with their full-precision estimates, intervals and p-values. The remaining figure inputs include selected cases, intermediate ranks, tool trajectories and conditional hit counts. They support inspection of those panels independently of the top-ten and top-thirty score checks.
