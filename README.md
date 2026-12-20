# PACT

**When Do Knowledge Graphs Beat Text Retrieval? A Controlled Point-in-Time Study of News Impact on Chinese A-Shares**

PACT compares passage, flat-fact and graph retrieval for a fixed language model. Given a news event, the model ranks 30 stocks and predicts the sign of each stock’s abnormal return. The evaluation scores the first ten positions and the full list from the same response.

[Implementation guide](docs/implementation.md) · [Paper tables and figures](docs/exhibits.md) · [Regression tests](tests/)

## Reproduce the main results

Run the following command from the root of this checkout with uv and Python 3.12. The checkout contains the analysis scripts and scored data. A standalone wheel includes the Python package, settings and schema. The first run installs the dependencies pinned in [uv.lock](uv.lock). All evaluation steps run locally without a database, API key or model call.

```sh
uv run --frozen python scripts/reproduce_results.py --pipeline
```

For the statistics alone, an existing Python 3.12 environment with NumPy is sufficient.

```sh
python -m pip install -r audit/requirements.txt
python scripts/reproduce_results.py
```

The [runner](scripts/reproduce_results.py) reconstructs 15,840 paired differences from the event scores and checks their dates against the archived exports. It then recomputes the main 60-minute comparisons, intervals and score components in Tables 3–5 and A6. With `--pipeline`, the runner checks all seven configuration files and compares 12 contrasts against a second implementation using the paired exports. It fails if the sample sizes, bootstrap settings, estimates, intervals or p-values differ at the reported six-decimal precision.

## Expected results

Each entry is the graph score minus the passage score, averaged over the same 660 news events. The last column measures the change in that gap when ranks 11–30 enter the evaluation. We round each estimate independently.

| Retrieval mode | First 10 | All 30 | Change in gap |
|---|---:|---:|---:|
| Single-turn | +0.0088 | +0.0555 | +0.0467 |
| Agentic | +0.0160 | −0.0164 | −0.0325 |

The primary comparison is the single-turn gap at rank 10 (95% CI [−0.0053, +0.0223], two-sided p = .207). Two decompositions use different samples and cutoffs. Valid predictions account for **77.8%** of the top-ten gap on 178 corporate events. Lower penalties account for **96.2%** of the full-list gap across all 660 events.

## Where to start

| Question | Entry point |
|---|---|
| How do the retrieval methods differ? | [Passages and linearized facts](src/pact/retrieval/text.py), [entity linking and graph queries](src/pact/retrieval/graph.py), [graph propagation](src/pact/retrieval/facts.py) |
| Which evidence can a model see? | [Document versions](src/pact/corpus/versions.py), [event-family mask](src/pact/graph/masking.py), [evidence budget](src/pact/retrieval/context.py) |
| How are responses generated? | [Single-turn design](src/pact/experiments/design.py), [agent protocol](src/pact/agents/protocol.py), [configurations](configs/) |
| How are scores and differences computed? | [Ranking scores](src/pact/benchmark/scoring.py), [event means and decomposition](audit/audit.py), [paired inference](audit/reproduce.py) |
| How can I check a paper exhibit? | [Numbering, inputs and export commands](docs/exhibits.md) |

## Data and scope

Of 719 news events, 30 were used for development and 689 for evaluation. Of the latter, 660 qualify at 60 minutes and 587 at five trading days. The primary analysis averages three single-turn seeds within each event (202601–202603). Agentic retrieval uses seed 202601.

- [Event means](audit/event_means.csv) contain 660 events × nine conditions × two cutoffs. A row records the score and its components, with `score = valid - dup - other`.
- [Contrast exports](data_and_results/) contain overlapping sets and two horizons. For the main comparison, use `rest_689` and `A60`, with `native_window` for single-turn runs.
- [Daily totals](audit/daily.csv) retain all 345 trading days, including days without events. Each bootstrap draw divides the sampled score differences by the sampled event count. The main analysis uses 5,000 draws of ten-day blocks and seed 20261213.

The offline analysis begins with scored predictions. The original disclosures, full news corpus, price histories, model responses and experiment database are outside this repository. They are needed to rebuild the graph, validate raw market outcomes or repeat inference. Source quotations, Chinese prompts and language-specific matching rules retain their original wording.

## Run the tests

```sh
uv run --frozen python -m pytest -q
```

The tests cover configuration integrity, time cutoffs, retrieval order, prompt construction, invalid predictions, paired inference and exhibit mapping. See the [implementation guide](docs/implementation.md) for individual commands and input requirements.
