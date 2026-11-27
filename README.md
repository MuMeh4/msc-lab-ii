# Financial Narrative Triplet Pipeline

An NLP research pipeline that extracts financial narratives from news and
speeches as **(Agent, Verb, Patient)** triplets, measures their occurrence over
time, and tests whether those narratives — and overall news sentiment — lead,
lag, or co-move with financial markets.

This repository accompanies the MSc Laboratory II project
*"Narratívák kinyerése gazdasági szövegekből természetes nyelvfeldolgozási
módszerekkel"* (Extracting narratives from economic texts with natural language
processing methods).

---

## What it does

```
Reuters news ──LLM──> triplets ──embeddings + clustering──> ranked groups
      │                                                        │
      └──────────────> semantic occurrence evaluation <────────┘
                                   │
                                   ▼
                    evaluated_triplets.json + plots
                                   │
              ┌────────────────────┼─────────────────────┐
              ▼                    ▼                     ▼
       market CCF / ADF      news sentiment          aggregate
       VAR / Granger / IRF   (VADER) vs. market      signal comparison
```

1. **Triplet extraction** — an LLM reads sampled financial articles and returns
   the most relevant `(Agent, Verb, Patient)` triplets per text.
2. **Semantic grouping** — triplets are embedded with Sentence-BERT and
   clustered (agglomerative, k-means, or graph-based); each group is represented
   by its medoid and ranked by size.
3. **Occurrence evaluation** — the top groups are scanned against thousands of
   articles using embedding cosine similarity, with an optional entity check to
   reject semantically similar but factually different matches.
4. **Market analysis** — daily occurrence rates and sentiment are tested with
   ADF stationarity tests, cross-correlation functions (CCF), VAR models,
   Granger causality, and impulse response functions.
5. **Reporting** — JSON/CSV results and publication-ready timeline, CCF, heatmap,
   and IRF plots.

---

## Repository structure

| Path | Description |
| --- | --- |
| `src/main.py` | CLI entry point, pipeline orchestration, plotting, result serialization |
| `src/config.py` | Global random-seed management |
| `src/data.py` | Dataset loading (local HF cache or Hugging Face Hub) |
| `src/dataset_preprocess.py` | Date normalization, US speech filtering/truncation |
| `src/triplet_extraction.py` | LLM provider clients, prompts, async batch extraction |
| `src/triplet_grouping.py` | Agglomerative / K-Means / graph clustering and medoids |
| `src/triplet_verification.py` | Embedding-based occurrence detection and entity validation |
| `src/sentiment_analysis.py` | Daily VADER sentiment and trading-day alignment |
| `src/market_correlation.py` | Market metrics, ADF, CCF, VAR/Granger/IRF, BH FDR |
| `src/signal_comparison.py` | Aggregate news signals vs. market metrics |
| `test_*.py` | Pytest suites (network/API free, synthetic data) |
| `doc/` | LaTeX report template, bibliography, figures |
| `output/` | Generated results, cached data, and plots |
| `data/` | Local Hugging Face dataset caches (gitignored) |
| `lib/` | Vendored interactive graph assets for notebooks |
| `dataset_test.ipynb` | Verification and grouping demos |
| `relatio.ipynb` | Exploratory analysis notebook |

---

## Installation

Use Python 3.10+ (the project is developed with a local virtual environment):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run all commands **from the repository root**: `.env`, `data/`, and `output/`
are resolved relative to the current working directory.

### Environment variables

Create a `.env` file in the repository root (it is gitignored):

```dotenv
HF_TOKEN=...           # optional: Hugging Face Hub access for dataset downloads
MISTRAL_API_KEY=...    # required for --model-provider mistral (default)
DEEPSEEK_API_KEY=...   # required for --model-provider deepseek
GEMINI_API_KEY=...     # required for --model-provider gemini
ZAI_API_KEY=...        # required for --model-provider zai
```

Only the key for the provider you actually use is required.

### Datasets

Datasets are loaded from `data/<org>_<name>` when a local cache exists,
otherwise from the Hugging Face Hub using `HF_TOKEN`.

| Loader | Source |
| --- | --- |
| `load_reuters_financial_news_dataset` | `danidanou/Reuters_Financial_News` |
| `load_federal_reserve_speeches_dataset` | `angelo1998/ECB-FED-speeches` |
| `load_bloomberg_financial_news_dataset` | `genloop/bloomberg_financial_news_120k` |
| `load_hu_news_dataset` | `batubayk/HU-News` |
| `load_hunsum_2_abstractive_dataset` | `SZTAKI-HLT/HunSum-2-abstractive` |

The CLI pipeline uses Reuters news plus US Federal Reserve speeches filtered to
the news date span.

---

## Usage

The CLI has four subcommands: `pipeline`, `analyze`, `sentiment`, and `compare`.
Running without a subcommand defaults to `pipeline`.

```bash
python src/main.py --help
```

### 1. `pipeline` — extract, group, evaluate, plot

```bash
# Smoke test (small API cost)
python src/main.py pipeline \
  --num-extract 10 --num-eval 500 --top-k 3 \
  --output-dir output/smoke

# Full run (defaults: 250 extract, 10,000 evaluate, top 10)
python src/main.py pipeline --num-extract 250 --num-eval 10000
```

Key options:

| Option | Default | Description |
| --- | --- | --- |
| `--num-extract` | `250` | Articles sampled for LLM extraction |
| `--num-eval` | `10000` | Articles scanned for occurrences |
| `--top-k` | `10` | Largest triplet groups to evaluate |
| `--model-provider` | `mistral` | `mistral`, `deepseek`, `gemini`, or `zai` |
| `--model` | provider default | Override the provider model |
| `--threshold` | `0.50` | Cosine similarity for occurrence detection |
| `--distance-threshold` | `0.35` | Agglomerative clustering distance threshold |
| `--entity-check` | off | Require agent and patient phrase matches |
| `--article-chunk-size` | `2500` | Articles streamed per RAM-safe chunk |
| `--batch-size` | `256` | Sentence embedding batch size |
| `--seed` | `42` | Random seed for reproducibility |
| `--force-extract` | off | Re-extract even if cached triplets exist |

Extracted triplets are cached at
`<output-dir>/news_triplets_<provider>_<num-extract>.json` and reused on later
runs. Point `--extracted-triplets-path` at an existing file to skip extraction:

```bash
python src/main.py pipeline \
  --extracted-triplets-path output/news_triplets_mistral_250.json \
  --num-eval 50000
```

**Outputs**

| File | Content |
| --- | --- |
| `output/evaluated_triplets.json` | Full per-triplet match details and daily sentence totals |
| `output/evaluated_triplets_summary.csv` | One row per ranked triplet |
| `output/plots/triplet_NN_occurrences.png` | Monthly occurrence rate per triplet |
| `output/plots/all_triplets_timeline.png` | Combined timeline overview |

### 2. `analyze` — market alignment, CCF, ADF, VAR

```bash
# Generate a ticker-config template from the ranked triplets
python src/main.py analyze \
  --generate-ticker-config output/triplet_tickers_config.json

# Cross-correlation + stationarity + VAR
python src/main.py analyze \
  --ticker-config output/triplet_tickers_config.json \
  --metrics log_return,abs_return,log_volume_change \
  --max-lags 5 --top-k 10

# Skip the expensive VAR stage / analyze aggregates only / restrict dates
python src/main.py analyze --ticker-config output/triplet_tickers_config.json --skip-var
python src/main.py analyze --aggregate-only --skip-var
python src/main.py analyze --start-date 2007-01-01 --end-date 2012-12-31
```

Market data can come from:

- local CSV/Parquet files via `--market-files` (requires `date` and `close`;
  `open`, `high`, `low`, `volume` are optional),
- a per-triplet `--ticker-config` JSON mapping,
- or the `--ticker` fallback (default `SPY`), downloaded with `yfinance` and
  cached under `<output-dir>/cache/`.

Supported metrics: `log_return`, `abs_return`, `sq_return`,
`garman_klass_vol` (needs OHLC), `log_volume_change`.

Triplet series in the CCF and VAR stages use the **sentence match rate**
(`matches_above_threshold` / evaluated sentences per day) when the evaluated
JSON contains `daily_sentence_totals`; older files fall back to matched-article
counts. The summary records which series was used in `triplet_series_metric`.

Interpretation of `peak_lag`:

- `> 0` — news leads the market by that many days/periods (potential signal),
- `< 0` — the market leads the news (news is reactive),
- `0` — contemporaneous co-movement.

**Outputs:** `market_cross_correlation_summary.csv`,
`market_cross_correlation_details.json`, `market_var_summary.csv`,
`market_var_comparison_summary.csv`, and CCF/IRF plots under `output/plots/`.

### 3. `sentiment` — daily news sentiment

```bash
python src/main.py sentiment --text-source Headline

# Only compute sentiment, no market model
python src/main.py sentiment --skip-var

# Recompute after changing the text source
python src/main.py sentiment --text-source Headline+Summary --force-recompute
```

Computes daily VADER metrics (mean and absolute mean compound score, standard
deviation, positive/negative counts and ratios, news intensity) and writes
`output/daily_news_sentiment.csv`. With VAR enabled, it runs a three-way
comparison: sentiment only, triplets only, and both.

### 4. `compare` — aggregate news signals vs. market

```bash
python src/main.py compare
python src/main.py compare --ticker "SPY,^VIX,^TNX,XLF,KRE"
python src/main.py compare --ticker "SPY,^VIX" --aggregation weekly --confirmed-only
python src/main.py compare --triplet 1 --ticker SPY
```

Correlates six aggregate signals against market metrics:

| Signal | Definition |
| --- | --- |
| `triplet_count` | Matched articles per period |
| `triplet_rate` | Matched sentences / evaluated sentences per period |
| `triplet_rate_change` | Period-over-period difference of `triplet_rate` (`rate_t − rate_{t−1}`) |
| `mean_sentiment` | Article-weighted mean compound score |
| `mean_abs_sentiment` | Article-weighted mean absolute compound score |
| `news_volume` | Articles published per period |

`--aggregation {daily,weekly,monthly}` resamples both news signals and market
metrics before correlating. Non-daily runs write suffixed files such as
`signal_correlation_summary_weekly.csv` and
`plots/signal_correlation_heatmap_weekly.png`. The rate change is taken between
the aggregated periods (weekly rate minus previous weekly rate), not as the mean
of the daily differences.

`--ticker` also accepts a comma-separated list. Multi-ticker runs add a
`ticker` column to the summary, lag, and series CSVs and write one heatmap per
ticker, e.g. `plots/signal_correlation_heatmap_weekly_SPY.png`. FDR flags are
computed within each ticker's available signal × metric tests.
`--market-files` remains single-ticker only.

**Per-triplet comparison (`--triplet RANK`)**

```bash
# Triplet #1 (1-based position in output/evaluated_triplets.json)
python src/main.py compare --triplet 1 --ticker SPY,^VIX
```

`--triplet` takes the 1-based rank/position of a group in
`output/evaluated_triplets.json`. It then

- restricts `triplet_count`, `triplet_rate`, and `triplet_rate_change` to that
  triplet's matches (labels become `Triplet #N ...`), and
- adds `triplet_sentiment`: the daily mean absolute compound score of the
  distinct articles matched by that triplet, rolled forward to the next trading
  session like the other news signals. Days without a match stay NaN, so the
  correlation only sees days with coverage.

`mean_sentiment`, `mean_abs_sentiment`, and `news_volume` remain aggregate and
act as context. Article-level scores are computed with VADER for the matched
articles only (the news dataset is loaded just for these runs), so a triplet run
costs a one-off dataset load.

---

## Tests

```bash
python -m pytest test_market_correlation.py test_entity_validation.py \
  test_plotting.py test_signal_comparison.py -q
```

The suites use synthetic data and fake embedding models — no network, API keys,
or dataset downloads are required. Run pytest with explicit files (not
`python -m pytest` across the repo) to avoid collecting notebooks and caches.

Quick sanity checks:

```bash
python -m compileall src
python src/main.py --help
```

---

## Reproducibility notes

- Fix `--seed` (default `42`) when comparing runs; it controls article sampling
  and clustering.
- Triplet occurrence rates use the daily sentence match rate when
  `daily_sentence_totals` are present in the evaluated JSON; older results fall
  back to matched-article counts. The two modes are not directly comparable.
- The LLM extraction stage is the only paid/non-deterministic step, so cached
  extraction JSON files should be kept when comparing downstream analyses.
- The `doc/` directory builds the project report with `pdflatex` + BibTeX
  (`doc/Makefile`).

---

## Project context

MSc Laboratory II project, BME — *Adattudomány és Mesterséges Intelligencia*
(Data Science and Artificial Intelligence) specialization. The LaTeX report
source lives in `doc/template.tex` with references in `doc/references.bib`.
