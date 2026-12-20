# PACT implementation guide

Run commands from the [project root](../README.md). The Python modules live in [src/](../src/). Python 3.12 and the dependency versions in [uv.lock](../uv.lock) define the tested environment.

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
3. [The agent protocol](../src/pact/agents/protocol.py) constructs the messages for the three tool-using conditions. [Agent tools](../src/pact/agents/tools.py) implement search, company lookup and expansion.
4. [The scoring module](../src/pact/benchmark/scoring.py) keeps each prediction in its original position. A valid position contributes its predicted sign times the standardized abnormal return clipped to [−3, 3] and divided by three. A valid position without an observed outcome contributes zero. An invalid position contributes −1.

## Independent numerical checks

- [check_pairs.py](../audit/check_pairs.py) checks dates, sample membership and each of the 11,880 single-turn and 3,960 agentic contrasts in the 60-minute comparison. The tolerance is 1e−12.
- [audit.py](../audit/audit.py) starts from event means and computes category tests and the rank-segment decomposition. [reproduce.py](../audit/reproduce.py) starts from daily sums and uses the supplied category p-values for Holm correction.
- [verify-release-stats](../src/pact/evaluation/archive.py) reads the two contrast exports directly. It preserves the original JSON output for six single-turn comparisons at rank 10 and three agentic comparisons at each cutoff. It checks for missing groups, duplicate events and inconsistent dates before resampling.
- [check_pipeline.py](../audit/check_pipeline.py) compares the two sources of estimates, confidence limits, raw p-values and three Holm corrections. The pipeline prints six decimals. A disagreement at that precision or a missing contrast stops the run.
- [test_archived_results.py](../tests/test_archived_results.py) compares both implementations against the original full-precision bootstrap estimates. [test_methods.py](../tests/test_methods.py) checks retrieval behavior and the contents of 27 single-turn and three agentic requests using synthetic fixtures.

## Files and external inputs

Keep [configs/](../configs/) and [schema/](../schema/) in the project root. Configuration bindings depend on exact file bytes. Preserve LF line endings. The wheel includes these resources and the annotation interface. For a wheel installed elsewhere, supply the data location explicitly.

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
