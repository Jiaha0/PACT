# PACT

**PACT: Where Do Graph Retrieval Gains Come From? A Controlled Point-in-Time Study of News Impact on Chinese A-Shares**

Given a news story, a reader ranks 30 stocks and predicts the direction of their abnormal returns. PACT evaluates the first ten positions and all thirty on the same list. Passage-Card groups excerpts by issuer. It also changes retrieval depth and issuer coverage, so its recovered share measures the combined change.

[Paper](../PACT%EF%BC%9A%20Where%20Do%20Graph%20Retrieval%20Gains%20Come%20From%EF%BC%9F%20A%20Controlled%20Point-in-Time%20Study%20of%20News%20Impact%20on%20Chinese%20A-Shares.pdf) · [Reproduction guide](../PACT_Reproduction_Guide.md) · [Implementation](docs/implementation.md) · [Paper tables and figures](docs/exhibits.md) · [Tests](tests/)

## Reproduce the results

From the repository root, enter the `PACT/` code directory. Run the remaining commands in that directory with Python 3.12 and [uv](https://docs.astral.sh/uv/). Both analysis and tests run locally without a database, API credentials or model calls.

```sh
cd PACT
uv sync --frozen
uv run --offline --frozen python scripts/reproduce_results.py --pipeline --archives ..
uv run --offline --frozen python -m pytest -q
```

For the numerical analysis alone, Python 3.12 and NumPy suffice. The optional output directory must be new.

```sh
python -m pip install -r audit/requirements.txt
python scripts/reproduce_results.py --output build/results
```

The [runner](scripts/reproduce_results.py) checks 15,840 paired differences and computes the numerical entries in Tables 3–5 and A2–A7. It also reconstructs the rank curves in Figure 2, the forest plots in Figures A1 and A2, and panels A3c and A5c. The `--pipeline` option checks seven study configurations and compares 12 contrasts with an independent implementation. The `--archives ..` option compares these results with the data ZIP at the repository root. Omit it for a code-only copy.

## Main comparisons

Among 660 events, the primary top-ten difference between KG-RAG and Text-RAG is +0.0088 for Qwen and −0.0056 for DeepSeek. Both 95% confidence intervals include zero. Over all thirty positions the differences grow to +0.0555 and +0.0662, respectively.

At rank 30, the recovered share divides the mean card–text score difference by the mean graph–text difference. A share above 100% means the card system scores higher than the graph system on this sample. This descriptive ratio combines changes in retrieval depth, evidence organization and coverage.

| Reader | Passage excerpts | Share at 30 (95% CI) | KG − cards at 30 | KG − cards at 10, corporate events |
|---|---|---:|---:|---:|
| Qwen | Short | 102.0% [89.3%, 117.4%] | −0.0011 | +0.0205 |
| Qwen | Long | 94.4% [82.7%, 109.4%] | +0.0031 | +0.0254 |
| DeepSeek | Short | 95.9% [83.5%, 110.1%] | +0.0027 | +0.0324 |

The last column uses the 178 corporate events. For Qwen, KG-RAG exceeds Fact-Card by +0.0109 on this subset (p = .1242). These comparisons leave the contribution of graph search itself uncertain. [Table A7](docs/exhibits.md) reports the Qwen contrasts at individual seeds.

## Data and design

The time cutoff selects 719 stories. The study uses 30 for development and holds out 689. Of these, 660 qualify for the 60-minute window and 587 for five trading days. The five-day analysis rescores the original rankings.

- **Readers.** Qwen uses `qwen-plus-2025-04-28` and seeds 202601–202603 for conditions A–F and all four card controls. The nine ablations and four tool systems use seed 202601. DeepSeek-V3 (March 24, 2025) uses that seed for A, B, Passage-Card and C.
- **Inputs.** [Base results](audit/event_means.csv) and [controls](audit/controls.csv) store the score, valid contribution, duplicate rate and other violation rate per event and cutoff. The [rank totals](audit/rank_components.csv) and [daily differences](audit/rank_days.csv) support Figure 2 without storing the underlying rankings. The [review counts](audit/reviews.csv) support paired subset analyses. [Agreement counts](audit/agreement.json) and [usage means](audit/evidence.csv) supply descriptive statistics.
- **Inference.** The [analysis](audit/study.py) gives every event equal weight. It draws 5,000 noncircular moving-block bootstrap samples from 345 trading days, including empty days, using ten-day blocks and seed 20261213. Each draw uses the same days across readers, groups, systems and cutoffs.
- **Methods.** See [passages and facts](src/pact/retrieval/text.py), [graph retrieval](src/pact/retrieval/graph.py), [issuer cards](src/pact/retrieval/cards.py), [tool quotas](src/pact/agents/tools.py), [reader parsing](src/pact/experiments/inputs.py) and [fixed-position scoring](src/pact/benchmark/scoring.py).

The checkout starts at scored predictions for offline reproduction. Rebuilding the corpus, estimating market outcomes and repeating model inference require external materials. Original disclosures, full news, market histories, raw model responses, individual reviewer notes and private databases are excluded. Chinese prompts and matching rules retain their original wording.
