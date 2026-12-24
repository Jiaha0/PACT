# PACT code and data scope

The [code directory](PACT/README.md) contains the research implementation, tests and the numeric inputs needed to reproduce the reported comparisons offline. The [paper and exhibit guide](PACT_Reproduction_Guide.md) describes the companion files.

## Repository contents

| Material | What can be checked |
|---|---|
| [Python package](PACT/src/pact/) | Disclosure-time filtering, source validation, entity linking, passage and graph retrieval, issuer cards, tool quotas, decoding and score calculation |
| [Base event means](PACT/audit/event_means.csv) | 11,880 rows for 660 events, nine Qwen systems and two cutoffs |
| [Control scores](PACT/audit/controls.csv) | 42,240 seed-specific rows for six repeated Qwen conditions, a quota control, nine ablations and four DeepSeek conditions |
| [Filtered scores](PACT/audit/filtered.csv) | 6,600 pairs of score differences under zero and −1 fills |
| [Rank totals](PACT/audit/rank_components.csv) and [daily totals](PACT/audit/rank_days.csv) | Figure 2 from paired sums over event groups and trading days |
| [Review counts](PACT/audit/reviews.csv) and [agreement counts](PACT/audit/agreement.json) | Rejection subsets, extraction precision and recall, nominal agreement and triple F1 |
| [Evidence summary](PACT/audit/evidence.csv) | Mean characters, firms and tool rounds by condition |
| [Paired exports](PACT/data_and_results/) | Calendar alignment, core score differences and five-day rescoring |
| [Tests](PACT/tests/) | Frozen input digests, controlled comparisons and invalid-input behavior |

The main 60-minute analysis uses the held-out support of 660 events. Use `rest_689` and `native_window` for the single-turn comparison. The paired exports include overlapping subsets and horizons. Combining every row would count individual events repeatedly.

## Companion materials

The repository root contains the [paper](PACT%EF%BC%9A%20Where%20Do%20Graph%20Retrieval%20Gains%20Come%20From%EF%BC%9F%20A%20Controlled%20Point-in-Time%20Study%20of%20News%20Impact%20on%20Chinese%20A-Shares.pdf), the [LaTeX project](PACT_LaTeX.zip), [editable figures](PACT_Figure_Sources.zip) and [plot inputs and printed tables](PACT_Figure_Table_Data.zip). Tables 1, 2 and A1 document sample counts, experimental settings and related studies. The independent numerical workflow covers Tables 3–5 and A2–A7, the rank differences in Figure 2, the forest plots in Figures A1 and A2, and panels A3c and A5c. It starts from scores, aggregate counts and evidence-use summaries. It cannot independently validate every extraction or human decision from the source text.

## Access boundaries

The repository is intended for restricted access. The event identifiers can be linked to trading dates, and the study settings include original Chinese prompts, source examples and references to the underlying corpus. The companion case data also contain individual company identifiers and selected outcomes.

The full source corpus, licensed market histories, extraction database, vector indexes, raw predictions, model transcripts, individual reviewer notes, access tokens and billing records are outside the repository. Reconstructing the graph and repeating the model calls require those external resources and appropriate access. Live inference may incur charges. The [offline workflow](PACT/docs/implementation.md) makes no model calls.

Any public distribution should be reviewed separately for source permissions, identifying details, benchmark leakage and the applicable venue's anonymity requirements. The current repository and its Git history are outside the scope of an anonymous public release.
