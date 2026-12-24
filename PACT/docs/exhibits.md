# Paper tables and figures

The scripts recompute results from event scores and audit counts. The three archives contain the paper artwork, typeset tables and printed values. From the [repository root](../../PACT_Reproduction_Guide.md), run `cd PACT` before using the commands below.

## Recompute estimates

```sh
uv run --offline --frozen python scripts/reproduce_results.py --pipeline --output build/results
```

Use a new output directory. The command writes nine table CSVs and six figure CSVs. The tables keep full precision, separate confidence limits and explicit panel names where applicable. The figure files cover the rank curves and bands, card shares, category estimates at both horizons, tool comparisons and violation counts.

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
| A5 | Interactions and [review subsets](../audit/reviews.csv) | Original reader comparison (A1), paired Qwen controls (A2) and three review subsets (B) |
| A6 | Rank segments and alternative scoring | Component means and [filtered-list contrasts](../audit/filtered.csv) |
| A7 | Corporate top-ten differences by seed | Three paired runs for short excerpts, long excerpts and grouped facts, for both score and valid contribution |

[Table calculations](../audit/tables.py) use the same rank lists for both cutoffs. [Sensitivity tests](../audit/sensitivity.py) keep rank positions fixed while changing the penalty weight. The filtered-list columns instead shift eligible predictions forward and fill empty positions with zero or −1. A6 records unadjusted two-sided significance separately from the numeric columns.

### Which Qwen estimate should I compare?

On 178 corporate events, Table A5 panel A1 subtracts one short-card run from the three-run KG-RAG mean (+0.0303). Tables 4, A5 panel A2 and A7 pair all three runs (+0.0205). The first seed alone gives +0.0238. The three comparisons differ in seed allocation and use the same events.

## Restore the paper assets

Keep `PACT_LaTeX.zip`, `PACT_Figure_Sources.zip` and `PACT_Figure_Table_Data.zip` together. The scripts look in the repository root, one level above the code directory, by default. Use `--archives` to choose another directory. Listing works without any archives.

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
| 2 | `fig2_depth` | `depth`, `bands`, `capacity_fraction_30` |
| A1 | `figA1_categories` | `forest`, `curves` with window `A60` |
| A2 | `figA2_five_days` | `forest`, `curves` with window `A5d` |
| A3 | `figA3_budget` | `tool_budget`, `quota_gap` |
| A4 | `figA4_cases` | `cases`, `slots` |
| A5 | `figA5_diagnostics` | `hits`, `violations` |

Every stem has a PDF in the LaTeX archive and an SVG and VSDX in the source archive. Captions use `figures/fig<number>.tex`. Plot inputs use the original identifiers `B_card`, `B_card_long`, `F_card`, `C5` and `C5_noscore` for the analysis labels `B_c`, `B_l`, `F_c`, `C` and `C_0`. Import ticker columns as strings to preserve leading zeros.

## Compare the two workflows

```sh
uv run --offline --frozen python scripts/reproduce_results.py --pipeline --archives ..
```

The check covers 1,327 numerical entries across nine tables at printed precision, including both limits of each reported interval. It checks 443 full-precision plotting rows by their labels.

| Computed file | Paper panel | Rows |
|---|---|---:|
| `depth.csv` | Figure 2, component differences at all rank cutoffs | 300 |
| `bands.csv` | Figure 2, pointwise Qwen intervals | 90 |
| `capacity_fraction_30.csv` | Figure 2, recovered share and residuals | 3 |
| `forest.csv` | Figures A1 and A2, category and overall contrasts | 40 |
| `quota_gap.csv` | Figure A3c, top-ten score components | 2 |
| `violations.csv` | Figure A5c, repeat and other violation rates | 8 |

The other figure inputs include selected cases, absolute score curves, intermediate tool rounds and conditional hit counts. The companion archive provides these for inspection. The numerical workflow uses aggregate inputs and cannot reconstruct individual rankings or search traces.
