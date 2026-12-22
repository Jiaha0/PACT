# PACT

**PACT: Where Do Graph Retrieval Gains Come From? A Controlled Point-in-Time Study of News Impact on Chinese A-Shares**

Given a news story, a reader ranks 30 stocks and predicts the direction of their abnormal returns. PACT evaluates the first ten positions and all thirty on the same list. Passage-Card groups excerpts by issuer. It also changes retrieval depth and issuer coverage, so its recovered share measures the combined change.

[Implementation](docs/implementation.md) · [Paper tables and figures](docs/exhibits.md) · [Tests](tests/)

## Reproduce the results

From the root of this checkout, use Python 3.12 and [uv](https://docs.astral.sh/uv/). The first command installs the locked dependencies. Both analysis and tests run locally without a database, API credentials or model calls.

```sh
uv sync --frozen
uv run --offline --frozen python scripts/reproduce_results.py --pipeline
uv run --offline --frozen python -m pytest -q
```

For the numerical analysis alone, Python 3.12 and NumPy suffice. The optional output directory must be new.

```sh
python -m pip install -r audit/requirements.txt
python scripts/reproduce_results.py --output build/results
```

The [runner](scripts/reproduce_results.py) checks 15,840 paired differences against the event scores. It computes the numerical results in Tables 3–5 and A2–A6 and the 40 estimates and intervals in Figures A1–A2. The `--pipeline` option also checks seven study configurations and compares 12 contrasts with an independent implementation. With the companion data archive, add `--archives /path/to/archives` to check printed precision.

## Main comparisons

The estimates below use 660 held-out events over 60 trading minutes. The two score columns compare KG-RAG with Text-RAG. The recovered share is the ratio of two mean differences, (Passage-Card − Text-RAG) / (KG-RAG − Text-RAG), at 30.

| Reader | KG − Text at 10 | KG − Text at 30 | Recovered share at 30 (95% CI) | KG − Passage-Card at 30 |
|---|---:|---:|---:|---:|
| Qwen | +0.0088 | +0.0555 | 97.2% [81.1%, 113.8%] | +0.0016 |
| DeepSeek | −0.0056 | +0.0662 | 95.9% [83.5%, 110.1%] | +0.0027 |

Both confidence intervals for the primary graph–text contrast at ten include zero. On the 178 corporate events, the top-ten KG − Passage-Card gaps are +0.0303 for Qwen and +0.0324 for DeepSeek. The Qwen contrast is +0.0238 at the matched seed. Shares may exceed 100%.

## Data and design

The time cutoff selects 719 stories. The study uses 30 for development and holds out 689. Of these, 660 qualify for the 60-minute window and 587 for five trading days. The five-day analysis rescores the original rankings.

- **Readers.** Qwen uses `qwen-plus-2025-04-28` and seeds 202601–202603 for conditions A–F. Card controls, ablations and tool systems use seed 202601. DeepSeek-V3 (March 24, 2025) uses that seed for A, B, Passage-Card and C.
- **Inputs.** [Base results](audit/event_means.csv) and [controls](audit/controls.csv) store the score, valid contribution, duplicate rate and other violation rate per event and cutoff. The [review counts](audit/reviews.csv) support paired subset analyses. [Agreement counts](audit/agreement.json) and [usage means](audit/evidence.csv) supply descriptive statistics.
- **Inference.** The [analysis](audit/study.py) gives every event equal weight. It draws 5,000 noncircular moving-block bootstrap samples from 345 trading days, including empty days, using ten-day blocks and seed 20261213. Each draw uses the same days across readers, groups, systems and cutoffs.
- **Methods.** See [passages and facts](src/pact/retrieval/text.py), [graph retrieval](src/pact/retrieval/graph.py), [issuer cards](src/pact/retrieval/cards.py), [tool quotas](src/pact/agents/tools.py), [reader parsing](src/pact/experiments/inputs.py) and [fixed-position scoring](src/pact/benchmark/scoring.py).

The checkout starts at scored predictions for offline reproduction. Rebuilding the corpus, estimating market outcomes and repeating model inference require external materials. Original disclosures, full news, market histories, raw model responses, individual reviewer notes, private databases and manuscript archives are excluded. Chinese prompts and matching rules retain their original wording.
