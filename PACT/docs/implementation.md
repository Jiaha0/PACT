# PACT implementation guide

From the repository root, run `cd PACT`. Run the commands below in this [code directory](../README.md). The Python modules live in [src/](../src/). Python 3.12 and the dependency versions in [uv.lock](../uv.lock) define the tested environment.

## Setup and commands

```sh
uv sync --frozen
uv run --frozen pact --help
uv run --frozen pact verify-configs
uv run --frozen pact verify-release-stats
uv run --frozen python scripts/reproduce_results.py --pipeline
uv run --frozen python -m pytest -q
```

After the initial installation, the same commands can use `uv run --offline --frozen`. Use `pact` or `python -m pact` for the command line. Import the corresponding modules under `pact` from Python.

| Path | Responsibility |
|---|---|
| [pact/corpus](../src/pact/corpus/) | Source indexes, document versions, historical security identifiers, PDF parsing and section boundaries |
| [pact/extraction](../src/pact/extraction/) | Prompt schema, evidence alignment, relation validation and gold annotation |
| [pact/graph](../src/pact/graph/) | Graph construction, event-family filtering, indexing and time-specific views |
| [pact/retrieval](../src/pact/retrieval/) | Rank fusion, entity linking, graph propagation and evidence formatting |
| [pact/experiments](../src/pact/experiments/) | Fixed-condition prompts, ablations, request planning, dispatch and replay |
| [pact/agents](../src/pact/agents/) | Tool interfaces, session protocol and agent execution |
| [pact/providers](../src/pact/providers/) | Provider transport, cost accounting and response caching |
| [pact/benchmark](../src/pact/benchmark/) | Trading windows, abnormal returns, eligibility, slot scores and date-block resampling |
| [pact/evaluation](../src/pact/evaluation/) | Market inputs, event outcomes, paired inference and agent comparisons |
| [pact/storage.py](../src/pact/storage.py) | Storage locations, SQLite setup and configuration loading |

## Follow one request

1. [The experiment plan](../src/pact/experiments/plan.py) expands the conditions and seeds. A receives only news. B retrieves passages, F retrieves linearized facts and C retrieves graph evidence. D and E receive background evidence selected without the focal news.
2. [TextAndFactRetrieval](../src/pact/retrieval/text.py) exposes `query_b` and `query_f`. Both use the same ranker with different index tables. [HybridRetrieval](../src/pact/retrieval/graph.py) adds graph queries. By default, `query_c` reads the primary view (C5) from the prediction settings. Pass `view="C2"` for the unweighted PageRank ablation. The [context renderer](../src/pact/retrieval/context.py) enforces the character budget.
3. [Issuer cards](../src/pact/retrieval/cards.py) retrieve up to 300 hits per index. A firm's top three source scores get weights 1, 0.45 and 0.20. Each list has at most 50 issuers. Both passage controls retain literal spans of at most 200 characters. The short version uses one sentence or part of one. The long version joins consecutive sentences, preserving the intervening punctuation and spacing. It skips spans already used in earlier accepted cards. A card skipped for lack of space reserves no spans. The evidence budget is 12,000 characters. Fact-Card retains quoted evidence. KG-NoScore removes the displayed score from the packed graph cards and checks the original order and supporting edges.
4. [The agent protocol](../src/pact/agents/protocol.py) constructs messages for the text, fact and graph tools. [Agent tools](../src/pact/agents/tools.py) also implement Text-Agent-Sym. It keeps the text search and record schema while matching the graph defaults of 12, 10 and 12 records and the maximum of 20 per call. The base experiment plan keeps its three original conditions.
5. [Reader parsing](../src/pact/experiments/inputs.py) uses strict JSON for Qwen. DeepSeek accepts a single enclosing Markdown JSON fence. Both parsers preserve invalid entries in their original positions.
6. [The scoring module](../src/pact/benchmark/scoring.py) keeps each prediction in its original position. A valid position contributes its predicted sign times the standardized abnormal return clipped to [−3, 3] and divided by three. A valid position without an observed outcome contributes zero. An invalid position contributes −1.

## Independent numerical checks

- [check_pairs.py](../audit/check_pairs.py) checks dates, sample membership and each of the 11,880 single-turn and 3,960 agentic contrasts in the 60-minute comparison. The tolerance is 1e−12.
- [audit.py](../audit/audit.py) starts from event means and computes category tests and the rank-segment decomposition. [reproduce.py](../audit/reproduce.py) starts from daily sums and uses the supplied category p-values for Holm correction.
- [verify-release-stats](../src/pact/evaluation/archive.py) reads the two contrast exports directly. It independently estimates six single-turn comparisons at rank 10 and three agentic comparisons at each cutoff. It checks for missing groups, duplicate events and inconsistent dates before resampling.
- [check_pipeline.py](../audit/check_pipeline.py) compares the two sources of estimates, confidence limits, raw p-values and three Holm corrections. The pipeline prints six decimals. A disagreement at that precision or a missing contrast stops the run.
- [test_archived_results.py](../tests/test_archived_results.py) compares both implementations against the original full-precision bootstrap estimates. [test_methods.py](../tests/test_methods.py) checks retrieval behavior and the contents of 27 single-turn and three agentic requests using synthetic fixtures.

## Card, reader and quota comparisons

[Study](../audit/study.py) aligns 42,240 control rows by event, reader, system, cutoff and seed. Each of 660 events contributes 32 scores at each of two cutoffs. Qwen contributes 18 from three runs each of B, C, short cards (`B_c`), long cards (`B_l`), Fact-Card (`F_c`) and KG-NoScore (`C_0`). Ten more come from Text-Agent-Sym and the nine ablations at seed 202601. DeepSeek contributes four at that seed. The script checks the three-seed B and C means against the base panel. [Filtered scores](../audit/filtered.csv) contain 6,600 paired differences for five reader–baseline combinations and two cutoffs.

The default Qwen comparisons average paired runs within each event. Table A5 panel A1 uses only the first short-card run in the original cross-reader design. Panel A2 uses three runs on each side. Table A7 reports individual seeds and intervals over trading days conditional on these seeds. See the [table guide](exhibits.md) for the corresponding estimates.

[The table calculations](../audit/tables.py) form a difference inside each event. The bootstrap resamples trading days, aggregating all events on a selected day and dividing by the sampled event count. A corporate interaction subtracts the corresponding mean on other news within each draw. [The recovery ratio](../audit/study.py) divides each mean card–text difference by the corresponding mean graph–text difference separately for each draw. Intervals are percentile intervals. Centered two-sided p-values can differ from decisions based on the interval alone.

[Human agreement](../audit/agreement.py) uses nominal confusion matrices. Rows index the first reviewer and columns the second. Strict triple agreement uses twice the matched count divided by the sum of the two annotation counts. [Subset analysis](../audit/sensitivity.py) retains 619 events with no rejections and 654 with fewer than two. All comparisons keep both readers on the same retained events.

[The controls exporter](../audit/export_controls.py) is optional. With access to the original scored exports, it verifies source digests and the baseline event components before projecting the control panel, filtered score differences, rejection counts, evidence means and anonymous agreement matrices. The repository already includes these five files.

[Rank aggregation](../audit/ranks.py) uses 300 component totals for corporate and other events and 774 daily rows for three Qwen contrasts on 258 nonempty trading days. It restores the full 345-day calendar before resampling, including days with zero events. At each cutoff it divides cumulative sums by the number of ranks, seeds and contributing events. The checks at ten and thirty use the independent event scores. The [rank exporter](../audit/export_ranks.py) requires a checkpointed scoring snapshot and its matching request bindings. It verifies 9,900 scored lists at both cutoffs and retains only sums of paired differences.

The paid request runner covers the base study. The additional reader and control results are reproduced from scores.

## Files and external inputs

Keep [configs/](../configs/) and [schema/](../schema/) in the code directory. Configuration bindings depend on exact file bytes. Preserve LF line endings. The wheel includes these resources and the annotation interface. For a wheel installed elsewhere, supply the data location explicitly.

```sh
pact verify-release-stats --results-dir /path/to/data_and_results
```

The results directory must include the paired CSVs and `benchmark_public/data/calendar.json`. For the full workflow set `DATA_ROOT`, `BULK_ROOT` and `BENCHMARK_ROOT` to the database and derived files, original documents, and full question package respectively. Set `CONFIG_DIR` only to supply an explicit configuration directory. Leave these variables unset for the checks above.

The [event exporter](../audit/export_events.py) requires the scoring database, experiment summary, questions and calendar. Live inference needs provider credentials and can incur charges. The [provenance checks](../src/pact/experiments/provenance.py) verify the settings for 210 responses reused from the pilot and the provenance of subsequent paid requests. The hashes, prompt strings, sample identifiers and source references in the frozen inputs identify the study records. Some source references point into the external benchmark package.

## Synthetic example and exhibits

Run a nine-window example with synthetic prices and no external inputs using the optional pandas dependency.

```sh
uv run --frozen --extra reference python -m pact.benchmark example --output build/synthetic.json
```

The other benchmark commands require the full dataset. Keep HTML generated by `browse` local because it embeds source material. The [exhibit guide](exhibits.md) lists the companion archives used to restore the paper's tables, graphics and data.
