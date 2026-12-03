"""
Main program for end-to-end triplet extraction, grouping, evaluation, and temporal plotting.

Workflow:
1. Load preprocessed datasets (news_df, fed_df).
2. Extract triplets from 250 articles using Mistral API.
3. Group triplets via Agglomerative Clustering and select top 10 medoids by group size.
4. Evaluate top 10 triplets across 10,000 articles for semantic occurrence.
5. Plot occurrence timelines for each triplet by date and save plots.
6. Persist evaluated triplet results to JSON and CSV.
"""

import argparse
import asyncio
import json
import sys
import warnings
from pathlib import Path
from typing import Any

# Suppress statsmodels / pandas date index and frequency warnings
try:
    from statsmodels.tools.sm_exceptions import ValueWarning
    warnings.simplefilter("ignore", ValueWarning)
except ImportError:
    pass
warnings.filterwarnings("ignore", category=FutureWarning, module="statsmodels")

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd

from src.config import DEFAULT_RANDOM_SEED, set_random_seed
from src.data import load_all_preprocessed_data, load_saved_triplets
from src.market_correlation import (
    generate_ticker_config_template,
    run_market_cross_correlation_analysis,
)
from src.signal_comparison import run_signal_correlation_comparison
from src.triplet_extraction import (
    NEWS_SYSTEM_INSTRUCTION,
    extract_text_triplets_batch,
    get_deepseek_client,
    get_gemini_client,
    get_mistral_client,
    get_zai_client,
)
from src.triplet_grouping import group_triplets
from src.triplet_verification import (
    evaluate_triplets_on_articles_batch,
    get_embedding_model,
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Triplet Extraction, Grouping, Evaluation, and Market Cross-Correlation Pipeline"
    )

    # Subparsers for commands
    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    # 1. Pipeline command (triplet extraction, grouping, evaluation, and plotting)
    pipeline_parser = subparsers.add_parser(
        "pipeline",
        help="Run the end-to-end triplet extraction, grouping, evaluation, and plotting pipeline",
    )
    pipeline_parser.add_argument(
        "--num-extract",
        type=int,
        default=250,
        help="Number of articles to extract triplets from via Mistral (default: 250)",
    )
    pipeline_parser.add_argument(
        "--num-eval",
        type=int,
        default=10000,
        help="Number of articles to evaluate extracted triplets against (default: 10000)",
    )
    pipeline_parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of top triplet groups to evaluate by group size (default: 10)",
    )
    pipeline_parser.add_argument(
        "--model-provider",
        type=str,
        default="mistral",
        help="Model provider (default: mistral)",
    )
    pipeline_parser.add_argument(
        "--model",
        type=str,
        default="",
        help="Model name (default: ministral-8b-2512 for Mistral, deepseek-flash for DeepSeek, gemini-3.5-flash-lite for Gemini, glm-4.7-lite for Zai)",
    )
    pipeline_parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Cosine similarity threshold for occurrence detection (default: 0.50)",
    )
    pipeline_parser.add_argument(
        "--distance-threshold",
        type=float,
        default=0.35,
        help="Distance threshold for agglomerative clustering (default: 0.35)",
    )
    pipeline_parser.add_argument(
        "--wait-time",
        type=float,
        default=0.3,
        help="Wait time between Mistral API calls in seconds (default: 0.3)",
    )
    pipeline_parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Output directory for results and plots (default: output)",
    )
    pipeline_parser.add_argument(
        "--extracted-triplets-path",
        type=str,
        default=None,
        help="Path to save or load extracted triplets (default: <output-dir>/news_triplets_<num-extract>.json)",
    )
    pipeline_parser.add_argument(
        "--force-extract",
        action="store_true",
        help="Force re-extraction of triplets even if extracted JSON already exists",
    )
    pipeline_parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for sentence embedding encoding (default: 256)",
    )
    pipeline_parser.add_argument(
        "--article-chunk-size",
        type=int,
        default=2500,
        help="Number of articles to stream and evaluate per chunk to stay within RAM limits (default: 2500)",
    )
    pipeline_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help=f"Random seed for sampling (default: {DEFAULT_RANDOM_SEED})",
    )
    pipeline_parser.add_argument(
        "--entity-check",
        action="store_true",
        help="Require agent and patient phrase matches after semantic retrieval",
    )

    # 2. Analyze command (market alignment, stationarity ADF, and cross-correlation)
    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Run financial market data alignment, stationarity testing, and cross-correlation analysis",
    )
    analyze_parser.add_argument(
        "--evaluated-triplets-path",
        type=str,
        default="output/evaluated_triplets.json",
        help="Path to saved evaluated triplets JSON (default: output/evaluated_triplets.json)",
    )
    analyze_parser.add_argument(
        "--market-files",
        type=str,
        nargs="*",
        default=None,
        help="Path(s) to local market data CSV/Parquet file(s) (optional; fallback to SPY download if omitted)",
    )
    analyze_parser.add_argument(
        "--ticker",
        type=str,
        default="SPY",
        help="Fallback market ticker if no files or config provided (default: SPY)",
    )
    analyze_parser.add_argument(
        "--ticker-config",
        type=str,
        default=None,
        help="Path to JSON file specifying 0+ tickers for each triplet group (e.g. [{'rank': 1, 'tickers': ['SPY', '^TNX']}, ...])",
    )
    analyze_parser.add_argument(
        "--generate-ticker-config",
        type=str,
        default=None,
        help="Path to generate a starter JSON ticker config template from evaluated triplets and exit",
    )
    analyze_parser.add_argument(
        "--metrics",
        type=str,
        default="log_return,abs_return,log_volume_change",
        help="Comma-separated financial metrics to analyze (e.g. log_return,abs_return,sq_return,garman_klass_vol,log_volume_change)",
    )
    analyze_parser.add_argument(
        "--max-lags",
        type=int,
        default=5,
        help="Maximum lag days for cross-correlation analysis in both directions (default: 5)",
    )
    analyze_parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of top triplet groups to analyze individually (-1 for all, default: 10)",
    )
    analyze_parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level for ADF stationarity test and 95%% confidence intervals (default: 0.05)",
    )
    analyze_parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Output directory for plots and summary tables (default: output)",
    )
    analyze_parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Optional start date filter (YYYY-MM-DD)",
    )
    analyze_parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="Optional end date filter (YYYY-MM-DD)",
    )
    analyze_parser.add_argument(
        "--individual-only",
        action="store_true",
        help="Analyze individual triplets only (skip aggregate analysis)",
    )
    analyze_parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Analyze aggregate occurrences only (skip individual triplets)",
    )
    analyze_parser.add_argument(
        "--force-diff",
        action="store_true",
        help="Force first-differencing on triplet counts regardless of ADF test result",
    )
    analyze_parser.add_argument(
        "--confirmed-only",
        action="store_true",
        help="Count only entity-confirmed matches from evaluated results",
    )
    analyze_parser.add_argument(
        "--skip-var",
        action="store_true",
        help="Skip Vector Autoregression (VAR) and System-wide Granger causality analysis",
    )
    analyze_parser.add_argument(
        "--var-max-lags",
        type=int,
        default=5,
        help="Maximum lag order to consider for VAR model lag selection (default: 5)",
    )
    analyze_parser.add_argument(
        "--var-irf-periods",
        type=int,
        default=10,
        help="Number of forecast periods for Impulse Response Functions (default: 10)",
    )
    analyze_parser.add_argument(
        "--var-top-k",
        type=int,
        default=8,
        help="Number of prominent triplet groups to include in the VAR system (default: 8)",
    )

    analyze_parser.add_argument(
        "--sentiment-file",
        type=str,
        default=None,
        help="Path to daily sentiment CSV to include in 3-way VAR comparison (default: output/daily_news_sentiment.csv if present)",
    )
    analyze_parser.add_argument(
        "--run-sentiment-var",
        action="store_true",
        help="Run 3-way VAR comparison (only sentiment, only triplets, both)",
    )

    # -------------------------------------------------------------------------
    # Subcommand: sentiment
    # -------------------------------------------------------------------------
    sentiment_parser = subparsers.add_parser(
        "sentiment",
        help="Calculate daily news sentiment metrics and run 3-way VAR comparison (only sentiment vs. only triplets vs. both)",
    )
    sentiment_parser.add_argument(
        "--sentiment-output-path",
        type=str,
        default="output/daily_news_sentiment.csv",
        help="Path to save the computed daily sentiment CSV (default: output/daily_news_sentiment.csv)",
    )
    sentiment_parser.add_argument(
        "--force-recompute",
        action="store_true",
        help="Force recalculation of daily sentiment even if the output CSV already exists",
    )
    sentiment_parser.add_argument(
        "--text-source",
        type=str,
        default="Headline",
        choices=["Headline", "Summary", "Headline+Summary"],
        help="Article field to score for sentiment (default: Headline)",
    )
    sentiment_parser.add_argument(
        "--skip-var",
        action="store_true",
        help="Only calculate and save daily sentiment scores (skip VAR analysis)",
    )
    sentiment_parser.add_argument(
        "--evaluated-triplets-path",
        type=str,
        default="output/evaluated_triplets.json",
        help="Path to saved evaluated triplets JSON (default: output/evaluated_triplets.json)",
    )
    sentiment_parser.add_argument(
        "--ticker",
        type=str,
        default="SPY",
        help="Market ticker for VAR analysis (default: SPY)",
    )
    sentiment_parser.add_argument(
        "--ticker-config",
        type=str,
        default=None,
        help="Optional path to JSON file specifying ticker mapping per triplet",
    )
    sentiment_parser.add_argument(
        "--market-files",
        nargs="*",
        default=None,
        help="Path(s) to local market data CSV/Parquet file(s)",
    )
    sentiment_parser.add_argument(
        "--metrics",
        type=str,
        default="log_return,abs_return",
        help="Comma-separated financial metrics to analyze in VAR (default: log_return,abs_return)",
    )
    sentiment_parser.add_argument(
        "--var-max-lags",
        type=int,
        default=5,
        help="Maximum lag order to consider for VAR model (default: 5)",
    )
    sentiment_parser.add_argument(
        "--var-irf-periods",
        type=int,
        default=10,
        help="Forecast periods for Impulse Response Functions (default: 10)",
    )
    sentiment_parser.add_argument(
        "--var-top-k",
        type=int,
        default=8,
        help="Number of prominent triplet groups to include in VAR (default: 8)",
    )
    sentiment_parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level (default: 0.05)",
    )
    sentiment_parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Output directory (default: output)",
    )

    # -------------------------------------------------------------------------
    # Subcommand: compare
    # -------------------------------------------------------------------------
    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare aggregate triplet count/rate and daily sentiment/news volume against market returns and volume",
    )
    compare_parser.add_argument(
        "--evaluated-triplets-path",
        type=str,
        default="output/evaluated_triplets.json",
        help="Path to saved evaluated triplets JSON (default: output/evaluated_triplets.json)",
    )
    compare_parser.add_argument(
        "--sentiment-file",
        type=str,
        default="output/daily_news_sentiment.csv",
        help="Path to daily sentiment CSV (default: output/daily_news_sentiment.csv)",
    )
    compare_parser.add_argument(
        "--market-files",
        type=str,
        nargs="*",
        default=None,
        help="Path(s) to local market data CSV/Parquet file(s) (optional; fallback to ticker download)",
    )
    compare_parser.add_argument(
        "--ticker",
        type=str,
        default="SPY",
        help="Market ticker(s) to compare against, comma-separated (e.g. 'SPY,^VIX,^TNX'; default: SPY)",
    )
    compare_parser.add_argument(
        "--metrics",
        type=str,
        default="log_return,abs_return,log_volume_change",
        help="Comma-separated market metrics (default: log_return,abs_return,log_volume_change)",
    )
    compare_parser.add_argument(
        "--max-lags",
        type=int,
        default=5,
        help="Maximum lag in aggregation periods for the correlation scan (default: 5)",
    )
    compare_parser.add_argument(
        "--aggregation",
        type=str,
        default="daily",
        choices=["daily", "weekly", "monthly"],
        help="Aggregate news signals and market metrics before correlating (default: daily)",
    )
    compare_parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="FDR significance level (default: 0.05)",
    )
    compare_parser.add_argument(
        "--confirmed-only",
        action="store_true",
        help="Count only entity-confirmed triplet matches",
    )
    compare_parser.add_argument(
        "--triplet",
        type=int,
        default=None,
        metavar="RANK",
        help=(
            "Restrict the triplet count/rate/rate-change signals to this triplet "
            "rank (1-based position in the evaluated triplets JSON) and add the "
            "mean absolute sentiment of the articles containing it"
        ),
    )
    compare_parser.add_argument(
        "--text-source",
        type=str,
        default="Headline",
        choices=["Headline", "Summary", "Headline+Summary"],
        help="Article field used if sentiment must be recomputed (default: Headline)",
    )
    compare_parser.add_argument(
        "--force-sentiment-recompute",
        action="store_true",
        help="Recompute daily sentiment even if the cache exists",
    )
    compare_parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Optional start date filter (YYYY-MM-DD)",
    )
    compare_parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="Optional end date filter (YYYY-MM-DD)",
    )
    compare_parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Output directory (default: output)",
    )

    # Backwards compatibility: if invoked without a subcommand, default to 'pipeline'
    if len(sys.argv) > 1 and sys.argv[1] not in ["pipeline", "analyze", "sentiment", "compare", "-h", "--help"]:
        sys.argv.insert(1, "pipeline")
    elif len(sys.argv) == 1:
        sys.argv.append("pipeline")

    return parser.parse_args()



def plot_triplet_occurrences(
    evaluated_results: list[dict[str, Any]],
    output_dir: Path,
) -> list[Path]:
    """
    Plots semantic and entity-confirmed occurrence timelines by date.

    When evaluated results carry ``daily_sentence_totals``, monthly bars show the
    normalized sentence match rate (matched sentences / evaluated sentences)
    instead of raw article counts. Legacy results without those totals fall back
    to article counts.
    """

    def get_match_sets(result: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        confirmed_matches = result.get("matches", [])
        rejected_matches = result.get("rejected_matches", [])
        return confirmed_matches + rejected_matches, confirmed_matches

    def get_sentence_denominator(result: dict[str, Any]) -> float:
        """Total evaluated sentences across all calendar days for one result."""
        totals = result.get("daily_sentence_totals") or {}
        total = 0.0
        for value in totals.values():
            try:
                amount = float(value)
            except (TypeError, ValueError):
                continue
            if amount > 0:
                total += amount
        return total

    def get_matched_sentences(matches: list[dict[str, Any]]) -> float:
        """Total above-threshold sentences across a set of matches."""
        total = 0.0
        for match in matches:
            try:
                total += float(match.get("matches_above_threshold", 1))
            except (TypeError, ValueError):
                total += 1.0
        return total

    def get_monthly_counts(matches: list[dict[str, Any]]) -> pd.Series:
        dates = []
        for match in matches:
            date_value = match.get("date")
            if date_value is not None and pd.notna(date_value):
                dates.append(pd.to_datetime(str(date_value), utc=True))
        if not dates:
            return pd.Series(dtype=int)
        return (
            pd.Series(dates)
            .dt.tz_localize(None)
            .dt.to_period("M")
            .value_counts()
            .sort_index()
        )

    def get_monthly_matched_sentences(matches: list[dict[str, Any]]) -> pd.Series:
        """Sum ``matches_above_threshold`` per month across a set of matches."""
        monthly: dict[pd.Period, float] = {}
        for match in matches:
            date_value = match.get("date")
            if date_value is None or pd.isna(date_value):
                continue
            try:
                timestamp = pd.to_datetime(str(date_value), utc=True)
            except (TypeError, ValueError):
                continue
            if pd.isna(timestamp):
                continue
            try:
                amount = float(match.get("matches_above_threshold", 1))
            except (TypeError, ValueError):
                amount = 1.0
            period = timestamp.tz_localize(None).to_period("M")
            monthly[period] = monthly.get(period, 0.0) + amount
        if not monthly:
            return pd.Series(dtype=float)
        return pd.Series(monthly).sort_index()

    def get_monthly_sentence_totals(result: dict[str, Any]) -> pd.Series:
        """Aggregate daily evaluated-sentence counts into monthly denominators."""
        monthly: dict[pd.Period, float] = {}
        for day, total in (result.get("daily_sentence_totals") or {}).items():
            try:
                timestamp = pd.to_datetime(str(day), utc=True)
                amount = float(total)
            except (TypeError, ValueError):
                continue
            if pd.isna(timestamp) or amount <= 0:
                continue
            period = timestamp.tz_localize(None).to_period("M")
            monthly[period] = monthly.get(period, 0.0) + amount
        if not monthly:
            return pd.Series(dtype=float)
        return pd.Series(monthly).sort_index()

    def get_monthly_rate(
        monthly_matched: pd.Series,
        monthly_totals: pd.Series,
        months: pd.Index,
    ) -> pd.Series:
        """Monthly matched sentences / evaluated sentences over a shared index."""
        values = {}
        for month in months:
            denominator = float(monthly_totals.get(month, 0.0))
            if denominator > 0:
                values[month] = float(monthly_matched.get(month, 0.0)) / denominator
            else:
                values[month] = 0.0
        return pd.Series(values, dtype=float)

    def plot_monthly_comparison(
        axis: Any,
        semantic_counts: pd.Series,
        confirmed_counts: pd.Series,
        date_format: str,
        normalized: bool = False,
    ) -> None:
        months = semantic_counts.index.union(confirmed_counts.index).sort_values()
        month_dates = pd.to_datetime([str(month) for month in months], utc=True)
        x_values = mdates.date2num(month_dates.to_pydatetime())
        semantic_values = [semantic_counts.get(month, 0) for month in months]
        confirmed_values = [confirmed_counts.get(month, 0) for month in months]

        semantic_label = "Semantic match rate" if normalized else "Semantic match"
        confirmed_label = (
            "Entity-confirmed match rate" if normalized else "Entity-confirmed match"
        )
        axis.bar(
            x_values - 6,
            semantic_values,
            width=10,
            color="#9aa7b8",
            alpha=0.85,
            label=semantic_label,
        )
        axis.bar(
            x_values + 6,
            confirmed_values,
            width=10,
            color="#1f77b4",
            edgecolor="#0d47a1",
            alpha=0.9,
            label=confirmed_label,
        )
        if normalized:
            axis.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=1))
        axis.xaxis_date()
        axis.xaxis.set_major_formatter(mdates.DateFormatter(date_format))
        axis.xaxis.set_major_locator(mdates.AutoDateLocator())
        axis.legend(fontsize=8)

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved_plot_paths: list[Path] = []

    # Normalize only when every result has usable sentence denominators, so a
    # single plot never mixes rates and article counts.
    denominators = [get_sentence_denominator(res) for res in evaluated_results]
    normalized = bool(evaluated_results) and all(total > 0 for total in denominators)
    if any(total > 0 for total in denominators) and not normalized:
        print(
            "Warning: only some evaluated triplets contain daily sentence totals; "
            "falling back to article-count plots."
        )

    # Styling settings
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # 1. Individual plots for each triplet
    for idx, res in enumerate(evaluated_results):
        rank = idx + 1
        triplet_str = res["triplet_str"]
        found_articles = res["found_articles"]
        checked_articles = res["checked_articles"]
        semantic_matches, confirmed_matches = get_match_sets(res)

        fig, ax = plt.subplots(figsize=(10, 5), dpi=150)

        if normalized:
            monthly_totals = get_monthly_sentence_totals(res)
            semantic_monthly = get_monthly_matched_sentences(semantic_matches)
            confirmed_monthly = get_monthly_matched_sentences(confirmed_matches)
            months = (
                semantic_monthly.index.union(confirmed_monthly.index)
                .union(monthly_totals.index)
                .sort_values()
            )
            semantic_series = get_monthly_rate(semantic_monthly, monthly_totals, months)
            confirmed_series = get_monthly_rate(confirmed_monthly, monthly_totals, months)
        else:
            semantic_series = get_monthly_counts(semantic_matches)
            confirmed_series = get_monthly_counts(confirmed_matches)

        if not semantic_series.empty or not confirmed_series.empty:
            plot_monthly_comparison(
                ax, semantic_series, confirmed_series, "%Y-%m", normalized=normalized
            )
            plt.xticks(rotation=45, ha="right", fontsize=9)
        else:
            ax.text(
                0.5,
                0.5,
                f"No occurrences found in {checked_articles} articles (Threshold: {res.get('threshold', 0.5)})",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=12,
                color="#666666",
            )

        # Title formatting (truncate if very long)
        title_str = triplet_str if len(triplet_str) <= 75 else triplet_str[:72] + "..."
        denominator = denominators[idx]
        if normalized:
            semantic_rate = get_matched_sentences(semantic_matches) / denominator
            confirmed_rate = get_matched_sentences(confirmed_matches) / denominator
            summary_line = (
                f"Semantic: {semantic_rate:.2%} | Entity-confirmed: {confirmed_rate:.2%} "
                f"of {int(denominator):,} evaluated sentences"
            )
        else:
            summary_line = (
                f"Semantic: {len(semantic_matches)} | Entity-confirmed: "
                f"{found_articles} / {checked_articles} articles"
            )
        ax.set_title(
            f"Rank #{rank}: \"{title_str}\"\n{summary_line}",
            fontsize=11,
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel("Date", fontsize=10, labelpad=8)
        ax.set_ylabel(
            "Matched Sentences / Evaluated Sentences" if normalized else "Article Count",
            fontsize=10,
            labelpad=8,
        )
        ax.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        plot_file = plots_dir / f"triplet_{rank:02d}_occurrences.png"
        fig.savefig(plot_file)
        plt.close(fig)
        saved_plot_paths.append(plot_file)

    # 2. Combined timeline overview plot
    num_triplets = len(evaluated_results)
    if num_triplets > 0:
        fig, axes = plt.subplots(
            nrows=(num_triplets + 1) // 2,
            ncols=2,
            figsize=(16, 3 * ((num_triplets + 1) // 2)),
            dpi=150,
            sharex=False,
        )
        axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

        for idx, (res, ax) in enumerate(zip(evaluated_results, axes_flat)):
            rank = idx + 1
            triplet_str = res["triplet_str"]
            short_title = triplet_str if len(triplet_str) <= 45 else triplet_str[:42] + "..."
            semantic_matches, confirmed_matches = get_match_sets(res)

            if normalized:
                monthly_totals = get_monthly_sentence_totals(res)
                semantic_monthly = get_monthly_matched_sentences(semantic_matches)
                confirmed_monthly = get_monthly_matched_sentences(confirmed_matches)
                months = (
                    semantic_monthly.index.union(confirmed_monthly.index)
                    .union(monthly_totals.index)
                    .sort_values()
                )
                semantic_series = get_monthly_rate(semantic_monthly, monthly_totals, months)
                confirmed_series = get_monthly_rate(confirmed_monthly, monthly_totals, months)
            else:
                semantic_series = get_monthly_counts(semantic_matches)
                confirmed_series = get_monthly_counts(confirmed_matches)

            if not semantic_series.empty or not confirmed_series.empty:
                plot_monthly_comparison(ax, semantic_series, confirmed_series, "%Y", normalized=normalized)
            else:
                ax.text(0.5, 0.5, "0 occurrences", ha="center", va="center", transform=ax.transAxes, color="#888888")

            denominator = denominators[idx]
            if normalized:
                semantic_rate = get_matched_sentences(semantic_matches) / denominator
                confirmed_rate = get_matched_sentences(confirmed_matches) / denominator
                title_suffix = f"semantic: {semantic_rate:.2%}, confirmed: {confirmed_rate:.2%}"
            else:
                title_suffix = (
                    f"semantic: {len(semantic_matches)}, confirmed: {res['found_articles']}"
                )
            ax.set_title(
                f"#{rank}: {short_title} ({title_suffix})",
                fontsize=9,
                fontweight="bold",
            )
            ax.tick_params(axis="both", labelsize=8)
            ax.grid(True, linestyle=":", alpha=0.4)

        # Hide any unused subplots
        for j in range(len(evaluated_results), len(axes_flat)):
            fig.delaxes(axes_flat[j])

        fig.suptitle(
            "Top Triplet Occurrence Rates Timeline Across Evaluated Articles"
            if normalized
            else "Top Triplet Occurrences Timeline Across Evaluated Articles",
            fontsize=13,
            fontweight="bold",
            y=1.002,
        )
        plt.tight_layout()
        combined_file = plots_dir / "all_triplets_timeline.png"
        fig.savefig(combined_file, bbox_inches="tight")
        plt.close(fig)
        saved_plot_paths.append(combined_file)

    return saved_plot_paths


def save_evaluation_results(
    evaluated_results: list[dict[str, Any]],
    top_groups: list[dict[str, Any]],
    output_dir: Path,
) -> tuple[Path, Path]:
    """
    Saves evaluated triplet results to JSON and a summary CSV.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "evaluated_triplets.json"
    csv_path = output_dir / "evaluated_triplets_summary.csv"

    # Enrich evaluated results with group statistics
    enriched_results: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for idx, res in enumerate(evaluated_results):
        rank = idx + 1
        group_info = top_groups[idx] if idx < len(top_groups) else {}
        group_size = group_info.get("size", 1)
        coherence = group_info.get("coherence", 1.0)
        group_members = group_info.get("triplet_strings", [])

        # Clean matches for JSON serialization
        clean_matches = []
        for m in res["matches"]:
            date_val = m.get("date")
            clean_matches.append(
                {
                    "article_idx": int(m["article_idx"]) if hasattr(m["article_idx"], "item") else m["article_idx"],
                    "headline": str(m.get("headline", "")),
                    "date": date_val.isoformat() if isinstance(date_val, (pd.Timestamp, pd.Period)) else str(date_val),
                    "max_similarity": float(m["max_similarity"]),
                    "matches_above_threshold": int(m.get("matches_above_threshold", 1)),
                    "best_match": str(m["best_match"]),
                }
            )
            if "entity_match" in m:
                clean_matches[-1].update(
                    {
                        "entity_match": bool(m["entity_match"]),
                        "entity_reason": str(m.get("entity_reason", "")),
                    }
                )

        clean_rejected_matches = []
        for m in res.get("rejected_matches", []):
            date_val = m.get("date")
            clean_rejected_matches.append(
                {
                    "article_idx": int(m["article_idx"]) if hasattr(m["article_idx"], "item") else m["article_idx"],
                    "headline": str(m.get("headline", "")),
                    "date": date_val.isoformat() if isinstance(date_val, (pd.Timestamp, pd.Period)) else str(date_val),
                    "max_similarity": float(m["max_similarity"]),
                    "matches_above_threshold": int(m.get("matches_above_threshold", 1)),
                    "best_match": str(m["best_match"]),
                    "entity_match": bool(m.get("entity_match", False)),
                    "entity_reason": str(m.get("entity_reason", "")),
                }
            )

        triplet_obj = res["triplet"]
        triplet_clean = {
            "agent": triplet_obj.get("agent", "") if isinstance(triplet_obj, dict) else "",
            "verb": triplet_obj.get("verb", "") if isinstance(triplet_obj, dict) else "",
            "patient": triplet_obj.get("patient", "") if isinstance(triplet_obj, dict) else "",
        } if isinstance(triplet_obj, dict) else str(triplet_obj)

        daily_sentence_totals = {
            str(day): int(total)
            for day, total in (res.get("daily_sentence_totals") or {}).items()
        }
        daily_article_totals = {
            str(day): int(total)
            for day, total in (res.get("daily_article_totals") or {}).items()
        }

        record = {
            "rank": rank,
            "triplet": triplet_clean,
            "triplet_str": res["triplet_str"],
            "group_size": int(group_size),
            "group_coherence": float(coherence),
            "group_members": group_members,
            "checked_articles": int(res["checked_articles"]),
            "found_articles": int(res["found_articles"]),
            "occurrence_rate": float(res["found_articles"] / max(1, res["checked_articles"])),
            "daily_sentence_totals": daily_sentence_totals,
            "daily_article_totals": daily_article_totals,
            "matches": clean_matches,
        }
        if "rejected_matches" in res:
            record["rejected_matches"] = clean_rejected_matches
        enriched_results.append(record)

        summary_rows.append(
            {
                "rank": rank,
                "triplet_str": res["triplet_str"],
                "agent": triplet_clean["agent"] if isinstance(triplet_clean, dict) else "",
                "verb": triplet_clean["verb"] if isinstance(triplet_clean, dict) else "",
                "patient": triplet_clean["patient"] if isinstance(triplet_clean, dict) else "",
                "group_size": group_size,
                "group_coherence": round(coherence, 4),
                "found_articles": res["found_articles"],
                "checked_articles": res["checked_articles"],
                "occurrence_rate_pct": round(res["found_articles"] / max(1, res["checked_articles"]) * 100, 2),
            }
        )
        if "rejected_matches" in res:
            summary_rows[-1]["entity_rejected_articles"] = len(res["rejected_matches"])

    # Save JSON
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(enriched_results, f, indent=2, ensure_ascii=False)

    # Save CSV
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(csv_path, index=False)

    return json_path, csv_path


async def run_pipeline(args: argparse.Namespace) -> None:
    set_random_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    extracted_path = (
        Path(args.extracted_triplets_path)
        if args.extracted_triplets_path
        else output_dir / f"news_triplets_{args.model_provider}_{args.num_extract}.json"
    )

    print("\n" + "=" * 80)
    print("STARTING TRIPLET EXTRACTION, GROUPING & EVALUATION PIPELINE")
    print("=" * 80)
    print(f"Extraction articles: {args.num_extract} | Model: {args.model}")
    print(f"Clustering method : Agglomerative (distance_threshold: {args.distance_threshold})")
    print(f"Top-K groups      : {args.top_k}")
    print(
        f"Evaluation sample : {args.num_eval} articles "
        f"(similarity threshold: {args.threshold}, entity check: {args.entity_check})"
    )
    print(f"Output directory  : {output_dir}")
    print("=" * 80 + "\n")

    # -------------------------------------------------------------------------
    # STEP 1: Load preprocessed datasets
    # -------------------------------------------------------------------------
    print("[1/5] Loading preprocessed datasets...")
    news_df, fed_df = load_all_preprocessed_data()
    print(f"Loaded news_df with {len(news_df):,} articles.")
    print(f"News date range: {news_df['Date'].min()} to {news_df['Date'].max()}")
    print(f"Loaded fed_df with {len(fed_df):,} speeches.\n")

    # -------------------------------------------------------------------------
    # STEP 2: Extract triplets using Mistral API (or load cached)
    # -------------------------------------------------------------------------
    print(f"[2/5] Triplet extraction from {args.num_extract} articles...")
    if extracted_path.exists() and not args.force_extract:
        print(f"Found existing extracted triplets at: {extracted_path}")
        print("Reusing existing extraction. (Use --force-extract to re-run API calls).")
        saved_triplets = load_saved_triplets(extracted_path)
    else:
        print(f"Connecting to {args.model_provider} API (model: {args.model})...")
        if args.model_provider.lower() == "mistral":
            client = get_mistral_client()
            model = args.model if args.model != "" else "ministral-8b-2512"
        elif args.model_provider.lower() == "deepseek":
            client = get_deepseek_client()
            model = args.model if args.model != "" else "deepseek-flash"
        elif args.model_provider.lower() == "gemini":
            client = get_gemini_client()
            model = args.model if args.model != "" else "gemini-3.5-flash-lite"
        elif args.model_provider.lower() == "zai":
            client = get_zai_client()
            model = args.model if args.model != "" else "glm-4.7-lite"
        else:
            print(f"Error: Unsupported model provider '{args.model_provider}'. Supported providers: mistral, deepseek, gemini, zai.")
            sys.exit(1)
        await extract_text_triplets_batch(
            client=client,
            df=news_df,
            text_column="Article",
            system_instruction=NEWS_SYSTEM_INSTRUCTION,
            num_texts=args.num_extract,
            output_path=extracted_path,
            model=model,
            wait_time=args.wait_time,
            random_state=args.seed,
            verbose=False,
        )
        saved_triplets = load_saved_triplets(extracted_path)

    print(f"Total unique triplets extracted: {len(saved_triplets)}\n")
    if not saved_triplets:
        print("Error: No triplets were extracted or loaded. Exiting.")
        sys.exit(1)

    # -------------------------------------------------------------------------
    # STEP 3: Agglomerative grouping & pick top-10 by group size
    # -------------------------------------------------------------------------
    print(f"[3/5] Grouping triplets with Agglomerative Clustering (threshold: {args.distance_threshold})...")
    embedding_model = get_embedding_model("all-MiniLM-L6-v2")

    grouping_result = group_triplets(
        triplets=saved_triplets,
        model=embedding_model,
        method="agglomerative",
        distance_threshold=args.distance_threshold,
        random_state=args.seed,
    )

    all_groups = grouping_result["groups"]
    print(f"Formed {len(all_groups)} clusters across {len(saved_triplets)} triplets.")

    # Select top-K groups by size
    top_groups = all_groups[: args.top_k]
    top_triplets = [g["best_triplet"] for g in top_groups]

    print("\n" + "-" * 80)
    print(f"TOP {len(top_triplets)} TRIPLET GROUPS (BY GROUP SIZE):")
    print("-" * 80)
    for i, g in enumerate(top_groups, start=1):
        print(
            f"#{i:02d} [Size: {g['size']:2d} | Coherence: {g['coherence']:.3f}] Representative: \"{g['best_triplet_str']}\""
        )
        if g["size"] > 1:
            for member in g["triplet_strings"]:
                if member != g["best_triplet_str"]:
                    print(f"     -> \"{member}\"")
    print("-" * 80 + "\n")

    # -------------------------------------------------------------------------
    # STEP 4: Evaluate top-10 triplets on articles
    # -------------------------------------------------------------------------
    print(f"[4/5] Evaluating top {len(top_triplets)} triplets on {args.num_eval:,} articles...")
    evaluated_results = evaluate_triplets_on_articles_batch(
        triplets=top_triplets,
        articles_df=news_df,
        x=args.num_eval,
        threshold=args.threshold,
        model=embedding_model,
        batch_size=args.batch_size,
        article_chunk_size=args.article_chunk_size,
        random_state=args.seed,
        print_summary=True,
        entity_check=args.entity_check,
    )

    # -------------------------------------------------------------------------
    # STEP 5: Plot occurrences by date & persist results
    # -------------------------------------------------------------------------
    print("\n[5/5] Generating temporal occurrence plots and saving results...")
    plot_paths = plot_triplet_occurrences(
        evaluated_results=evaluated_results,
        output_dir=output_dir,
    )
    print(f"Saved {len(plot_paths)} plots to: {output_dir / 'plots'}")

    json_path, csv_path = save_evaluation_results(
        evaluated_results=evaluated_results,
        top_groups=top_groups,
        output_dir=output_dir,
    )
    print(f"Saved full evaluated results to: {json_path}")
    print(f"Saved summary table to          : {csv_path}")

    print("\n" + "=" * 80)
    print("PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
    print("=" * 80)


def run_sentiment_pipeline(args: argparse.Namespace) -> None:
    from src.sentiment_analysis import load_or_compute_daily_sentiment
    print("\n" + "=" * 80)
    print("DAILY NEWS SENTIMENT CALCULATION & 3-WAY VAR ANALYSIS")
    print("=" * 80)
    print(f"Sentiment output path : {args.sentiment_output_path}")
    print(f"Text source column    : {args.text_source}")
    print(f"Force recompute       : {args.force_recompute}")
    print(f"Run 3-way VAR         : {not args.skip_var}")
    print("=" * 80 + "\n")

    daily_sent_df = load_or_compute_daily_sentiment(
        cache_path=args.sentiment_output_path,
        force_recompute=args.force_recompute,
        text_source=args.text_source,
    )

    tot_arts = max(1, daily_sent_df["total_articles"].sum())
    print("\n" + "-" * 60)
    print("DAILY SENTIMENT COMPUTATION COMPLETED")
    print("-" * 60)
    print(f"Total days analyzed   : {len(daily_sent_df):,}")
    print(f"Date range            : {daily_sent_df['date'].min().strftime('%Y-%m-%d')} to {daily_sent_df['date'].max().strftime('%Y-%m-%d')}")
    print(f"Total news articles   : {tot_arts:,}")
    print(f"Mean compound score   : {daily_sent_df['mean_sentiment'].mean():.4f}")
    print(f"Very Positive (>= 0.5): {daily_sent_df['num_very_positive'].sum():,} ({daily_sent_df['num_very_positive'].sum() / tot_arts * 100:.1f}%)")
    print(f"Positive [0.05, 0.5)  : {daily_sent_df['num_positive'].sum():,} ({daily_sent_df['num_positive'].sum() / tot_arts * 100:.1f}%)")
    print(f"Neutral (-0.05, 0.05) : {daily_sent_df['num_neutral'].sum():,} ({daily_sent_df['num_neutral'].sum() / tot_arts * 100:.1f}%)")
    print(f"Negative (-0.5, -0.05]: {daily_sent_df['num_negative'].sum():,} ({daily_sent_df['num_negative'].sum() / tot_arts * 100:.1f}%)")
    print(f"Very Negative (<= -0.5): {daily_sent_df['num_very_negative'].sum():,} ({daily_sent_df['num_very_negative'].sum() / tot_arts * 100:.1f}%)")
    print("-" * 60 + "\n")

    if not args.skip_var:
        metrics_list = (
            [m.strip() for m in args.metrics.split(",") if m.strip()]
            if args.metrics
            else ["log_return", "abs_return"]
        )
        run_market_cross_correlation_analysis(
            evaluated_triplets_path=args.evaluated_triplets_path,
            market_files=args.market_files,
            ticker=args.ticker,
            ticker_config_path=args.ticker_config,
            metrics=metrics_list,
            max_lags=args.var_max_lags,
            top_k=args.var_top_k,
            alpha=args.alpha,
            output_dir=args.output_dir,
            run_var=True,
            var_max_lags=args.var_max_lags,
            var_irf_periods=args.var_irf_periods,
            var_top_k=args.var_top_k,
            sentiment_file=args.sentiment_output_path,
            run_sentiment_var=True,
        )


def main():
    args = parse_arguments()
    if args.command == "pipeline":
        asyncio.run(run_pipeline(args))
    elif args.command == "analyze":
        if args.generate_ticker_config:
            generate_ticker_config_template(
                evaluated_triplets_path=args.evaluated_triplets_path,
                output_path=args.generate_ticker_config,
                default_ticker=args.ticker,
            )
            return

        metrics_list = (
            [m.strip() for m in args.metrics.split(",") if m.strip()]
            if args.metrics
            else None
        )
        run_market_cross_correlation_analysis(
            evaluated_triplets_path=args.evaluated_triplets_path,
            market_files=args.market_files,
            ticker=args.ticker,
            ticker_config_path=args.ticker_config,
            metrics=metrics_list,
            max_lags=args.max_lags,
            top_k=args.top_k,
            alpha=args.alpha,
            output_dir=args.output_dir,
            analyze_individual=not args.aggregate_only,
            analyze_aggregate=not args.individual_only,
            run_var=not args.skip_var,
            var_max_lags=args.var_max_lags,
            var_irf_periods=args.var_irf_periods,
            var_top_k=args.var_top_k,
            force_diff_triplet=args.force_diff,
            start_date=args.start_date,
            end_date=args.end_date,
            use_confirmed_only=args.confirmed_only,
            sentiment_file=args.sentiment_file,
            run_sentiment_var=args.run_sentiment_var,
        )
    elif args.command == "sentiment":
        run_sentiment_pipeline(args)
    elif args.command == "compare":
        metrics_list = (
            [m.strip() for m in args.metrics.split(",") if m.strip()]
            if args.metrics
            else None
        )
        run_signal_correlation_comparison(
            evaluated_triplets_path=args.evaluated_triplets_path,
            sentiment_file=args.sentiment_file,
            market_files=args.market_files,
            ticker=args.ticker,
            metrics=metrics_list,
            max_lags=args.max_lags,
            alpha=args.alpha,
            output_dir=args.output_dir,
            start_date=args.start_date,
            end_date=args.end_date,
            use_confirmed_only=args.confirmed_only,
            text_source=args.text_source,
            force_sentiment_recompute=args.force_sentiment_recompute,
            aggregation=args.aggregation,
            triplet_rank=args.triplet,
        )
    else:
        print(f"Unknown command: {args.command}. Use --help for usage.")
        sys.exit(1)


if __name__ == "__main__":
    main()
