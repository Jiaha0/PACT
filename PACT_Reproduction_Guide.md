# PACT reproduction guide

**PACT: Where Do Graph Retrieval Gains Come From? A Controlled Point-in-Time Study of News Impact on Chinese A-Shares**

[Read the paper](PACT%EF%BC%9A%20Where%20Do%20Graph%20Retrieval%20Gains%20Come%20From%EF%BC%9F%20A%20Controlled%20Point-in-Time%20Study%20of%20News%20Impact%20on%20Chinese%20A-Shares.pdf) · [Code and results](PACT/README.md) · [Code and data scope](PACT_Code_Release_Scope.md)

## Recompute the results

Open the repository root, which contains this guide, the paper and three ZIP files. Use Python 3.12 and uv. The first command enters the code directory. The next installs the dependencies pinned in `PACT/uv.lock`. The analysis and tests run offline.

```sh
cd PACT
uv sync --frozen
uv run --offline --frozen python scripts/reproduce_results.py --pipeline --archives .. --output build/results
uv run --offline --frozen python -m pytest -q
```

The script writes 15 full-precision CSVs to a new directory. For another run, change the output directory or omit `--output build/results`. The numeric inputs are in `PACT/`. If you copy only the code directory, omit `--archives ..` to skip the checks against the printed tables and plot data.

The workflow checks 15,840 archived score differences, seven configurations and 12 contrasts against a separate implementation. With the data ZIP, it also checks 1,327 numerical entries across Tables 3–5 and A2–A7 at printed precision, counting confidence limits separately. The six figure CSVs cover 443 plotting rows in Figures 2, A1, A2, A3c and A5c.

| Check | Expected result |
|---|---|
| Main sample | 719 events, 30 for development, 689 held out, 660 scorable at 60 minutes |
| KG-RAG minus Text-RAG at 10 | Qwen +0.0088, DeepSeek −0.0056 |
| KG-RAG minus Text-RAG at 30 | Qwen +0.0555, DeepSeek +0.0662 |
| Share recovered by Passage-Card at 30 | Qwen 102.0% for short cards and 94.4% for long cards, DeepSeek 95.9% for short cards |
| Corporate KG-RAG minus Passage-Card at 10 | Qwen +0.0205 for short cards and +0.0254 for long cards, DeepSeek +0.0324 for short cards, 178 events |
| Qwen agent penalty share at 10 | 81.3% with original quotas and 72.0% with equal quotas |
| Five-day KG-RAG minus Text-RAG | +0.0026 at 10 and +0.0473 at 30, 587 events |

The share divides the change from passages to passage cards by the change from passages to KG-RAG. Each change is a mean over the same events. The share can exceed 100%. The separate 96.2% figure describes the share of Qwen's full-list graph–text score difference due to lower penalties.

For Qwen, compare both systems at each of seeds 202601, 202602 and 202603 before averaging. Table A7 shows these three runs separately. The short-card comparison in Table A5 panel A1 uses a different reference, as explained in the [exhibit guide](PACT/docs/exhibits.md).

## Rebuild the paper

Use [PACT_LaTeX.zip](PACT_LaTeX.zip) as a self-contained project. Extract it into an empty directory or import it into Overleaf. Select `main.tex` at the archive root and use pdfLaTeX with BibTeX. Keep the folder structure intact.

From the extracted directory, the local verification used TeX Live 2026. The repeated passes stabilize cross-references and review line numbers.

```sh
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
```

The reference PDF has 18 pages. The conclusion ends on page 8. Limitations and ethical considerations start on page 9, and the appendices begin on page 11. The distributed PDF comes from Overleaf. A clean local build with TeX Live 2026 has SHA-256 `cb3b3724ff331eabf502f28a656ec325a6248f483a53c7eee734af858c6af57d`. Both PDFs have identical text and rendered pages. The integrity table below identifies the distributed files.

## Inspect or edit exhibits

[PACT_Figure_Sources.zip](PACT_Figure_Sources.zip) contains seven SVG drawings and seven corresponding Visio files. [PACT_Figure_Table_Data.zip](PACT_Figure_Table_Data.zip) contains 13 plotting datasets under `figures/` and 12 printed tables under `tables/`. Import ticker codes as text. The long-card condition appears as `B_l` in the tables and `B_card_long` in the plotting inputs. The table CSVs preserve the displayed precision and use separate indicators for the significance markers in Table A6.

For individual exhibits, run these commands from the `PACT/` code directory. Each destination must be new.

```sh
python scripts/generate_figures.py --archives .. --only 2 A3 --output build/figures
python scripts/generate_tables.py --archives .. --only 3 4 5 --output build/tables
```

Omit `--only` for the full set. The [exhibit map](PACT/docs/exhibits.md) matches each paper number to its inputs. To change a drawing, edit the SVG or VSDX, export a PDF with the corresponding stem and replace that PDF in the extracted LaTeX project. The caption lives in a separate TeX file. The SVG and PDF preserve the paper artwork. The standalone Visio file for Figure 2 preserves the native shapes and groups of the corresponding page in the source drawing. Visio may render dashes and fonts slightly differently from the SVG. The restoration commands leave the source archives unchanged.

## File integrity

| File | SHA-256 |
|---|---|
| `PACT： Where Do Graph Retrieval Gains Come From？ A Controlled Point-in-Time Study of News Impact on Chinese A-Shares.pdf` | `98117adc3e22c3bf2bb7d57678f1e8795bfc06f79f322b2820b7424a3b74ccf5` |
| `PACT_LaTeX.zip` | `d15815f61d665c1a978f02d780cc5088574862dac2375d519bea8b05d8f7828d` |
| `PACT_Figure_Sources.zip` | `6bc0b7250cb7320f43ce880f0fc047533ee34ecd3fb53a599f588f9cc4d9b9aa` |
| `PACT_Figure_Table_Data.zip` | `46d8b72faf3a143167db383cb35208390334e16a82df3fd1f8e0944633adeb3a` |
