"""
News-signal vs. market correlation comparison.

Builds aggregate news signals and correlates them with market metrics
(default: SPY log return, absolute return, and log volume change):

- aggregate triplet count (matched articles per period)
- aggregate triplet occurrence rate (matched sentences / evaluated sentences)
- change in the triplet occurrence rate (period-over-period difference)
- mean sentiment
- mean absolute sentiment
- news volume (number of articles)

When a single triplet is selected (``triplet_rank`` / ``--triplet``), the count,
rate, and rate-change signals are restricted to that triplet's matches and an
extra signal is added: the mean absolute sentiment of the articles containing
that triplet. ``mean_sentiment``, ``mean_abs_sentiment``, and ``news_volume``
stay aggregate.

Signals start on the daily trading calendar and can be aggregated to weekly or
monthly periods with ``aggregation``. Correlations are reported
contemporaneously and as a lag scan in both directions. Positive lags mean the
news signal leads the market; the lag unit follows the aggregation.
"""

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.market_correlation import (
    align_triplet_counts_to_trading_days,
    benjamini_hochberg_correction,
    compute_financial_metrics,
    load_market_data,
    parse_news_day,
)
from src.sentiment_analysis import align_sentiment_to_trading_days

SIGNAL_LABELS: dict[str, str] = {
    "triplet_count": "Aggregate triplet count",
    "triplet_article_rate": "Aggregate matched-article rate",
    "triplet_rate": "Aggregate triplet occurrence rate",
    "triplet_rate_change": "Change in triplet occurrence rate",
    "mean_sentiment": "Mean sentiment",
    "mean_abs_sentiment": "Mean absolute sentiment",
    "news_volume": "News volume",
}

# Added to the signal set only when a specific triplet is selected with
# ``triplet_rank`` (see ``signal_label_map``).
TRIPLET_SENTIMENT_SIGNAL = "triplet_sentiment"

AGGREGATIONS: dict[str, str | None] = {
    "daily": None,
    "weekly": "W-FRI",
    "monthly": "ME",
}

METRIC_LABELS: dict[str, str] = {
    "log_return": "log return",
    "abs_return": "abs return",
    "sq_return": "squared return",
    "garman_klass_vol": "Garman-Klass vol",
    "log_volume_change": "volume change",
}


def _finite(value: Any, default: float = np.nan) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if np.isfinite(result) else default


def signal_label_map(
    aggregation: str = "daily",
    triplet_rank: int | None = None,
) -> dict[str, str]:
    """
    Signal keys -> display labels, ordered for the correlation table/heatmap.

    ``news_volume`` picks up the aggregation period. With ``triplet_rank`` the
    triplet-derived signals are relabelled for that triplet and the
    matched-article sentiment signal is inserted before ``news_volume``.
    """
    if triplet_rank is None:
        triplet_labels = {
            "triplet_count": SIGNAL_LABELS["triplet_count"],
            "triplet_article_rate": SIGNAL_LABELS["triplet_article_rate"],
            "triplet_rate": SIGNAL_LABELS["triplet_rate"],
            "triplet_rate_change": SIGNAL_LABELS["triplet_rate_change"],
        }
    else:
        triplet_labels = {
            "triplet_count": f"Triplet #{triplet_rank} matched articles",
            "triplet_article_rate": f"Triplet #{triplet_rank} matched-article rate",
            "triplet_rate": f"Triplet #{triplet_rank} occurrence rate",
            "triplet_rate_change": f"Change in Triplet #{triplet_rank} occurrence rate",
        }

    labels: dict[str, str] = {}
    for key, label in SIGNAL_LABELS.items():
        if key == "news_volume":
            continue
        labels[key] = triplet_labels.get(key, label)
        if key == "mean_abs_sentiment" and triplet_rank is not None:
            labels[TRIPLET_SENTIMENT_SIGNAL] = (
                f"Mean abs sentiment of Triplet #{triplet_rank} articles"
            )
    labels["news_volume"] = f"{aggregation.capitalize()} news volume"
    return labels


def resolve_triplet(
    evaluated_data: Sequence[dict[str, Any]],
    triplet_rank: int,
) -> dict[str, Any]:
    """
    Select one evaluated triplet group by its 1-based rank/position.

    ``rank`` is the field stored in the evaluated triplets JSON (``--rank 1``
    in the analysis output); when it is absent, the position in the list is
    used, so ranks and positions agree for the standard outputs.
    """
    if not evaluated_data:
        raise ValueError("No evaluated triplets available.")
    if not isinstance(triplet_rank, (int, np.integer)) or isinstance(triplet_rank, bool):
        raise TypeError(f"triplet_rank must be an integer, got {triplet_rank!r}.")
    if triplet_rank < 1 or triplet_rank > len(evaluated_data):
        ranks = ", ".join(
            str(item.get("rank", position + 1))
            for position, item in enumerate(evaluated_data)
        )
        raise ValueError(
            f"triplet_rank {triplet_rank} is out of range; "
            f"available ranks: {ranks}."
        )

    for item in evaluated_data:
        if item.get("rank") == triplet_rank:
            return item
    return evaluated_data[triplet_rank - 1]


def validate_aggregation(aggregation: str) -> str:
    normalized = (aggregation or "daily").strip().lower()
    if normalized not in AGGREGATIONS:
        raise ValueError(
            f"Unsupported aggregation '{aggregation}'. "
            f"Choose one of: {', '.join(AGGREGATIONS)}"
        )
    return normalized


def _align_sentence_totals_to_trading_days(
    daily_sentence_totals: dict[str, Any],
    trading_index: pd.DatetimeIndex,
) -> pd.Series:
    """
    Roll daily evaluated-sentence totals onto the next trading session.

    Mirrors the roll-forward rule used by
    ``market_correlation.align_triplet_counts_to_trading_days`` so the rate
    denominator can be aggregated across weeks/months with the same weights.
    """
    totals = pd.Series(0.0, index=trading_index, dtype=float)
    if not daily_sentence_totals or len(trading_index) == 0:
        return totals

    first_day = trading_index[0]
    last_day = trading_index[-1]
    trading_values = trading_index.values

    # Accumulate per target day in a dict, then apply once: label-based
    # ``.loc`` updates cost ~100 µs each and there are thousands of keys.
    targets: dict[pd.Timestamp, float] = {}
    for date_value, raw_total in daily_sentence_totals.items():
        try:
            amount = float(raw_total)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(amount) or amount <= 0:
            continue
        news_day = parse_news_day(date_value)
        if news_day is None:
            continue

        if news_day > last_day:
            continue
        if news_day < first_day:
            if (first_day - news_day).days > 3:
                continue
            target = first_day
        else:
            position = np.searchsorted(trading_values, news_day, side="left")
            if position >= len(trading_values):
                continue
            target = pd.Timestamp(trading_values[position])

        targets[target] = targets.get(target, 0.0) + amount

    if targets:
        totals = totals.add(pd.Series(targets, dtype=float), fill_value=0.0)
        if totals.index.equals(trading_index):
            # ``.add()`` rebuilds the index and drops its frequency; restore the
            # original trading-calendar index (values are identical).
            totals.index = trading_index

    return totals


def _matched_article_abs_sentiment(
    matches: Sequence[dict[str, Any]],
    trading_index: pd.DatetimeIndex,
    article_abs_sentiment: pd.Series,
    use_confirmed_only: bool = False,
) -> tuple[pd.Series, pd.Series]:
    """
    Sum of ``|compound|`` and article count for matched articles, per trading day.

    Each matched article is counted once (``article_idx`` de-duplicated) and its
    publication date is rolled forward to the next trading session with the same
    rule as the triplet counts and sentence totals.
    """
    sums_by_day: dict[str, float] = {}
    counts_by_day: dict[str, float] = {}
    seen: set[int] = set()

    for match in matches:
        if use_confirmed_only and not match.get("entity_match"):
            continue
        article_idx = match.get("article_idx")
        if article_idx is None:
            continue
        try:
            article_idx = int(article_idx)
        except (TypeError, ValueError):
            continue
        if article_idx in seen:
            continue

        value = article_abs_sentiment.get(article_idx, np.nan)
        if value is None or not np.isfinite(float(value)):
            continue
        date_value = match.get("date")
        if not date_value:
            continue
        news_day = parse_news_day(date_value)
        if news_day is None:
            continue

        key = news_day.isoformat()
        seen.add(article_idx)
        sums_by_day[key] = sums_by_day.get(key, 0.0) + float(value)
        counts_by_day[key] = counts_by_day.get(key, 0.0) + 1.0

    sums = _align_sentence_totals_to_trading_days(sums_by_day, trading_index)
    counts = _align_sentence_totals_to_trading_days(counts_by_day, trading_index)
    return sums, counts


def build_daily_signal_frame(
    evaluated_data: Sequence[dict[str, Any]],
    daily_sentiment_df: pd.DataFrame,
    trading_days: pd.Series | np.ndarray | list[Any],
    use_confirmed_only: bool = False,
    triplet_rank: int | None = None,
    article_abs_sentiment: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Build the aggregate daily news signals on the market trading calendar.

    Triplet count uses every evaluated match (or only entity-confirmed matches
    when ``use_confirmed_only``). The article rate is the number of matched
    articles divided by the shared daily evaluated-article total. It requires
    ``daily_article_totals`` on the evaluated records. The sentence-level
    occurrence rate is matched sentences summed across groups divided by the
    shared daily evaluated-sentence total; it can exceed 1 because each sentence
    is counted once per triplet group and requires ``daily_sentence_totals``.

    ``triplet_rate_change`` is the first difference of the daily occurrence rate
    (``rate_t - rate_{t-1}``); the first trading day is NaN.

    With ``triplet_rank`` only that triplet's matches feed the count, rate, and
    rate-change signals, and ``triplet_sentiment`` is added: the mean absolute
    compound score of the distinct articles matched by that triplet on the day,
    computed from ``article_abs_sentiment`` (index = ``article_idx``). Days
    without a match are NaN. The sentiment means and news volume stay aggregate.

    Sentiment means are set to NaN on trading days with zero news articles, so
    no-news days do not enter sentiment correlations as artificial zeros.
    """
    trading_index = pd.DatetimeIndex(pd.to_datetime(pd.Series(trading_days))).tz_localize(None).normalize()
    trading_index = trading_index.drop_duplicates().sort_values()
    # Several Series binops below share this calendar index object and can clear
    # its frequency; remember it so the finished frame keeps the same metadata
    # as the caller's trading calendar.
    calendar_freq = trading_index.freq

    if triplet_rank is not None:
        selected_items: Sequence[dict[str, Any]] = [
            resolve_triplet(evaluated_data, triplet_rank)
        ]
        if article_abs_sentiment is None:
            raise ValueError(
                "article_abs_sentiment is required when triplet_rank is set."
            )
    else:
        selected_items = evaluated_data

    all_matches: list[dict[str, Any]] = []
    rate_records: list[dict[str, Any]] = []
    article_total_records: list[dict[str, Any]] = []
    for item in selected_items:
        all_matches.extend(item.get("matches", []))
        if item.get("daily_sentence_totals"):
            rate_records.append(item)
        if item.get("daily_article_totals"):
            article_total_records.append(item)

    count_series = align_triplet_counts_to_trading_days(
        all_matches,
        trading_index,
        use_confirmed_only=use_confirmed_only,
    ).reindex(trading_index)

    if article_total_records:
        shared_article_totals = article_total_records[0]["daily_article_totals"]
        for other in article_total_records[1:]:
            if dict(other["daily_article_totals"]) != dict(shared_article_totals):
                print(
                    "Warning: evaluated triplets have different daily article totals; "
                    "using the first record's totals for the aggregate article rate."
                )
                break
        article_totals = _align_sentence_totals_to_trading_days(
            shared_article_totals, trading_index
        )
        article_rate_series = count_series.div(
            article_totals.where(article_totals > 0)
        ).fillna(0.0)
    else:
        article_totals = pd.Series(0.0, index=trading_index, dtype=float)
        article_rate_series = pd.Series(np.nan, index=trading_index, dtype=float)
        print(
            "Warning: evaluated triplets have no 'daily_article_totals'; "
            "the matched-article rate is unavailable."
        )

    if rate_records:
        shared_totals = rate_records[0]["daily_sentence_totals"]
        for other in rate_records[1:]:
            if dict(other["daily_sentence_totals"]) != dict(shared_totals):
                print(
                    "Warning: evaluated triplets have different daily sentence totals; "
                    "using the first record's totals for the aggregate rate."
                )
                break

        rate_matches = [m for item in rate_records for m in item.get("matches", [])]
        summed_rate = align_triplet_counts_to_trading_days(
            rate_matches,
            trading_index,
            use_confirmed_only=use_confirmed_only,
            daily_sentence_totals=shared_totals,
        ).reindex(trading_index)
        rate_series = summed_rate
        sentence_totals = _align_sentence_totals_to_trading_days(
            shared_totals, trading_index
        )
    else:
        rate_series = pd.Series(np.nan, index=trading_index, dtype=float)
        sentence_totals = pd.Series(0.0, index=trading_index, dtype=float)
        print(
            "Warning: evaluated triplets have no 'daily_sentence_totals'; "
            "the aggregate occurrence rate is unavailable."
        )

    aligned_sentiment = align_sentiment_to_trading_days(
        daily_sentiment_df, trading_index
    ).set_index("date").reindex(trading_index)

    news_volume = aligned_sentiment["total_articles"].fillna(0).astype(float)
    has_news = news_volume > 0

    mean_sentiment = aligned_sentiment["mean_sentiment"].astype(float).where(has_news)
    if "mean_abs_sentiment" in aligned_sentiment.columns:
        mean_abs_sentiment = (
            aligned_sentiment["mean_abs_sentiment"].astype(float).where(has_news)
        )
    else:
        mean_abs_sentiment = pd.Series(np.nan, index=trading_index, dtype=float)
        print(
            "Warning: daily sentiment data has no 'mean_abs_sentiment' column; "
            "recompute sentiment to include it."
        )

    triplet_sentiment: pd.Series | None = None
    triplet_sentiment_sum: pd.Series | None = None
    triplet_sentiment_n: pd.Series | None = None
    if triplet_rank is not None:
        triplet_sentiment_sum, triplet_sentiment_n = _matched_article_abs_sentiment(
            all_matches,
            trading_index,
            article_abs_sentiment,  # type: ignore[arg-type]
            use_confirmed_only=use_confirmed_only,
        )
        triplet_sentiment = triplet_sentiment_sum.div(
            triplet_sentiment_n.where(triplet_sentiment_n > 0)
        ).where(triplet_sentiment_n > 0)

    columns: dict[str, Any] = {
        "triplet_count": count_series.astype(float),
        "triplet_article_rate": article_rate_series.astype(float),
        "triplet_rate": rate_series.astype(float),
        "triplet_rate_change": rate_series.astype(float).diff(),
        "mean_sentiment": mean_sentiment,
        "mean_abs_sentiment": mean_abs_sentiment,
    }
    if triplet_sentiment is not None:
        columns[TRIPLET_SENTIMENT_SIGNAL] = triplet_sentiment.astype(float)
    columns["news_volume"] = news_volume
    # Internal denominators, used to build weighted period aggregates.
    columns["_article_total"] = article_totals.astype(float)
    columns["_sentence_total"] = sentence_totals.astype(float)
    if triplet_sentiment_sum is not None and triplet_sentiment_n is not None:
        columns["_triplet_sentiment_sum"] = triplet_sentiment_sum.astype(float)
        columns["_triplet_sentiment_n"] = triplet_sentiment_n.astype(float)

    if calendar_freq is not None and trading_index.freq is None:
        trading_index.freq = calendar_freq
    frame = pd.DataFrame(columns, index=trading_index)
    frame.index.name = "date"
    return frame


def aggregate_signal_frame(
    daily_frame: pd.DataFrame,
    aggregation: str = "daily",
) -> pd.DataFrame:
    """
    Aggregate the daily signal frame to weekly or monthly periods.

    - ``triplet_count`` and ``news_volume``: period sums.
    - ``triplet_article_rate``: matched articles are summed and divided by the
      summed evaluated-article denominator, so the period rate is properly
      weighted.
    - ``triplet_rate``: matched sentences are summed and divided by the summed
      evaluated-sentence denominator, so the period rate is properly weighted.
    - ``triplet_rate_change``: period-over-period difference of the aggregated
      rate (``rate_t - rate_{t-1}``), not the mean of the daily differences.
    - ``mean_sentiment`` / ``mean_abs_sentiment``: article-weighted period
      means; periods without news stay NaN.
    - ``triplet_sentiment``: article-weighted period mean over the matched
      articles of the selected triplet; periods without a match stay NaN.

    Internal denominator columns (``_article_total``, ``_sentence_total``,
    ``_triplet_sentiment_*``) are consumed here and dropped from the output.
    """
    aggregation = validate_aggregation(aggregation)
    rule = AGGREGATIONS[aggregation]
    if rule is None:
        internal = [
            column
            for column in (
                "_article_total",
                "_sentence_total",
                "_triplet_sentiment_sum",
                "_triplet_sentiment_n",
            )
            if column in daily_frame.columns
        ]
        return daily_frame.drop(columns=internal, errors="ignore").copy()

    volume = daily_frame["news_volume"].astype(float)
    grouped = daily_frame.resample(rule)

    result = pd.DataFrame(index=grouped.size().index)
    result["triplet_count"] = grouped["triplet_count"].sum(min_count=1)
    if "_article_total" in daily_frame.columns:
        article_denominator = grouped["_article_total"].sum(min_count=1)
        result["triplet_article_rate"] = result["triplet_count"].div(
            article_denominator.where(article_denominator > 0)
        )
    else:
        result["triplet_article_rate"] = np.nan
    result["news_volume"] = grouped["news_volume"].sum(min_count=1)

    numerator = (
        daily_frame["triplet_rate"].astype(float)
        * daily_frame["_sentence_total"].astype(float)
    ).fillna(0.0)
    denominator = daily_frame["_sentence_total"].astype(float).fillna(0.0)
    period_numerator = numerator.resample(rule).sum()
    period_denominator = denominator.resample(rule).sum()
    result["triplet_rate"] = period_numerator.div(
        period_denominator.where(period_denominator > 0)
    )
    result["triplet_rate_change"] = result["triplet_rate"].diff()

    total_articles = volume.resample(rule).sum()
    for column in ("mean_sentiment", "mean_abs_sentiment"):
        weighted = (daily_frame[column].astype(float) * volume).resample(rule).sum(
            min_count=1
        )
        result[column] = weighted.div(total_articles.where(total_articles > 0))

    if {"_triplet_sentiment_sum", "_triplet_sentiment_n"}.issubset(daily_frame.columns):
        matched_sum = (
            daily_frame["_triplet_sentiment_sum"].astype(float).resample(rule).sum()
        )
        matched_n = (
            daily_frame["_triplet_sentiment_n"].astype(float).resample(rule).sum()
        )
        result[TRIPLET_SENTIMENT_SIGNAL] = matched_sum.div(
            matched_n.where(matched_n > 0)
        ).where(matched_n > 0)

    columns = [
        "triplet_count",
        "triplet_article_rate",
        "triplet_rate",
        "triplet_rate_change",
        "mean_sentiment",
        "mean_abs_sentiment",
    ]
    if TRIPLET_SENTIMENT_SIGNAL in result.columns:
        columns.append(TRIPLET_SENTIMENT_SIGNAL)
    columns.append("news_volume")

    result = result[columns]
    result.index.name = "date"
    return result


def aggregate_market_metrics(
    daily_market: pd.DataFrame,
    aggregation: str = "daily",
    requested_metrics: Sequence[str] | None = None,
) -> pd.DataFrame:
    """
    Aggregate daily market metrics to weekly or monthly periods.

    Period log returns are the sum of daily log returns (equivalently the
    close-to-close log return), absolute/squared returns are recomputed from
    that period return, and volume change is the log change in average period
    volume versus the previous period. Unrecognized metrics fall back to means.
    """
    aggregation = validate_aggregation(aggregation)
    rule = AGGREGATIONS[aggregation]
    if rule is None:
        return daily_market.copy()

    metrics = list(requested_metrics) if requested_metrics else [
        column for column in daily_market.columns
        if column not in {"date", "open", "high", "low", "close", "volume"}
    ]
    grouped = daily_market.resample(rule)
    result = pd.DataFrame(index=grouped.size().index)

    period_log_return = (
        grouped["log_return"].sum(min_count=1)
        if "log_return" in daily_market.columns
        else pd.Series(np.nan, index=result.index, dtype=float)
    )

    for metric in metrics:
        if metric == "log_volume_change":
            if "volume" in daily_market.columns:
                period_volume = grouped["volume"].mean()
                previous_volume = period_volume.shift(1).replace(0, np.nan)
                result[metric] = np.log(period_volume / previous_volume)
            continue
        if metric not in daily_market.columns:
            continue
        if metric == "log_return":
            result[metric] = period_log_return
        elif metric == "abs_return":
            result[metric] = period_log_return.abs()
        elif metric == "sq_return":
            result[metric] = period_log_return.pow(2)
        elif metric == "garman_klass_vol":
            result[metric] = grouped["garman_klass_vol"].apply(
                lambda values: float(np.sqrt(np.nansum(values.to_numpy(dtype=float) ** 2)))
                if values.notna().any()
                else np.nan
            )
        else:
            result[metric] = grouped[metric].mean()

    result.index.name = "date"
    return result


def _lagged_correlation(
    signal: pd.Series,
    metric: pd.Series,
    lag: int,
) -> dict[str, float]:
    """Pearson correlation at one lag; positive lag means signal leads."""
    if lag > 0:
        x = signal.shift(lag)
        y = metric
    elif lag < 0:
        x = signal
        y = metric.shift(-lag)
    else:
        x = signal
        y = metric

    mask = x.notna() & y.notna()
    n_obs = int(mask.sum())
    if n_obs < 3:
        return {"r": np.nan, "p": np.nan, "n_obs": n_obs}

    x_valid = x[mask].to_numpy(dtype=float)
    y_valid = y[mask].to_numpy(dtype=float)
    if np.unique(x_valid).size < 2 or np.unique(y_valid).size < 2:
        return {"r": np.nan, "p": np.nan, "n_obs": n_obs}

    r, p = stats.pearsonr(x_valid, y_valid)
    return {"r": float(r), "p": float(p), "n_obs": n_obs}


def _same_day_spearman(signal: pd.Series, metric: pd.Series) -> dict[str, float]:
    mask = signal.notna() & metric.notna()
    if int(mask.sum()) < 3:
        return {"rho": np.nan, "p": np.nan}
    x = signal[mask].to_numpy(dtype=float)
    y = metric[mask].to_numpy(dtype=float)
    if np.unique(x).size < 2 or np.unique(y).size < 2:
        return {"rho": np.nan, "p": np.nan}
    rho, p = stats.spearmanr(x, y)
    return {"rho": float(rho), "p": float(p)}


def _load_daily_sentiment(
    sentiment_file: str | Path,
    text_source: str,
    force_recompute: bool,
) -> pd.DataFrame:
    """Load cached daily sentiment, recomputing when the abs-sentiment column is missing."""
    from src.sentiment_analysis import (
        compute_daily_sentiment,
        load_or_compute_daily_sentiment,
    )

    path = Path(sentiment_file)
    sentiment_df = load_or_compute_daily_sentiment(
        cache_path=path,
        force_recompute=force_recompute,
        text_source=text_source,
    )

    if "mean_abs_sentiment" not in sentiment_df.columns:
        print(
            "Daily sentiment cache predates 'mean_abs_sentiment'; "
            "recomputing sentiment to add it..."
        )
        from src.data import load_all_preprocessed_data

        news_df, _ = load_all_preprocessed_data()
        sentiment_df = compute_daily_sentiment(
            news_df=news_df,
            text_source=text_source,
            output_csv_path=path,
        )

    return sentiment_df


def _plot_correlation_heatmap(
    summary_df: pd.DataFrame,
    output_path: Path,
    labels: dict[str, str] | None = None,
) -> None:
    label_source = labels or SIGNAL_LABELS
    signals = [s for s in label_source if s in set(summary_df["signal"])]
    metrics = list(dict.fromkeys(summary_df["target_metric"]))
    aggregation = (
        str(summary_df["aggregation"].iloc[0])
        if "aggregation" in summary_df.columns and len(summary_df)
        else "daily"
    )
    label_map = dict(zip(summary_df["signal"], summary_df["signal_label"]))

    same_day = np.full((len(signals), len(metrics)), np.nan)
    peak = np.full((len(signals), len(metrics)), np.nan)
    peak_lags = np.zeros((len(signals), len(metrics)), dtype=int)

    for _, row in summary_df.iterrows():
        i = signals.index(row["signal"])
        j = metrics.index(row["target_metric"])
        same_day[i, j] = row["same_day_r"]
        peak[i, j] = row["peak_r"]
        peak_lags[i, j] = int(row["peak_lag"])

    finite_same = np.abs(same_day[np.isfinite(same_day)])
    finite_peak = np.abs(peak[np.isfinite(peak)])
    limit_same = max(0.05, float(finite_same.max())) if finite_same.size else 0.05
    limit_peak = max(0.05, float(finite_peak.max())) if finite_peak.size else 0.05

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), dpi=150)
    panels = [
        (axes[0], same_day, limit_same, "Same-period Pearson r", False),
        (
            axes[1],
            peak,
            limit_peak,
            f"Peak Pearson r over lags ({aggregation})",
            True,
        ),
    ]

    for ax, matrix, limit, title, annotate_lag in panels:
        image = ax.imshow(
            matrix,
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            aspect="auto",
        )
        ax.set_xticks(range(len(metrics)))
        ax.set_xticklabels(
            [METRIC_LABELS.get(m, m) for m in metrics], rotation=20, ha="right"
        )
        ax.set_yticks(range(len(signals)))
        ax.set_yticklabels([label_map.get(s, s) for s in signals])
        ax.set_title(title, fontsize=11, fontweight="bold")

        for i in range(len(signals)):
            for j in range(len(metrics)):
                value = matrix[i, j]
                if not np.isfinite(value):
                    continue
                if annotate_lag:
                    text = f"{value:.2f}\nL{peak_lags[i, j]:+d}"
                else:
                    text = f"{value:.2f}"
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="black" if abs(value) < 0.6 * limit else "white",
                )

        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"{aggregation.capitalize()} news signals vs. market correlations",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _run_single_ticker_signal_correlation_comparison(
    evaluated_triplets_path: str | Path = "output/evaluated_triplets.json",
    sentiment_file: str | Path = "output/daily_news_sentiment.csv",
    market_files: list[str] | None = None,
    ticker: str = "SPY",
    metrics: list[str] | None = None,
    max_lags: int = 5,
    alpha: float = 0.05,
    output_dir: str | Path = "output",
    start_date: str | None = None,
    end_date: str | None = None,
    use_confirmed_only: bool = False,
    text_source: str = "Headline",
    force_sentiment_recompute: bool = False,
    min_obs: int | None = None,
    aggregation: str = "daily",
    cache_dir: str | Path | None = None,
    triplet_rank: int | None = None,
) -> dict[str, Any]:
    """
    Compare aggregate news signals with market metrics.

    ``aggregation`` is one of ``daily`` (default), ``weekly``, or ``monthly``.
    Daily signals are built on the trading calendar first and then aggregated,
    so weekly/monthly rates and sentiment stay weighted by their daily
    denominators/article counts.

    ``triplet_rank`` (1-based) restricts the count/rate/rate-change signals to
    that evaluated triplet and adds the mean absolute sentiment of its matched
    articles. The news-load cost for article-level scoring is paid only in that
    mode.

    For every signal × metric pair, reports the same-period Pearson/Spearman
    correlations and the strongest Pearson correlation over lags
    ``[-max_lags, +max_lags]``. Positive peak lags mean news leads the market;
    the lag unit follows the aggregation.

    Returns a dict with ``summary_df``, ``lag_df``, ``signal_df``,
    ``summary_path``, ``lag_path``, ``signal_path``, and ``plot_path``.
    """
    aggregation = validate_aggregation(aggregation)
    eval_path = Path(evaluated_triplets_path)
    if not eval_path.exists():
        raise FileNotFoundError(f"Evaluated triplets file not found: {eval_path}")

    with open(eval_path, "r", encoding="utf-8") as handle:
        evaluated_data = json.load(handle)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading daily sentiment from {sentiment_file}...")
    sentiment_df = _load_daily_sentiment(
        sentiment_file=sentiment_file,
        text_source=text_source,
        force_recompute=force_sentiment_recompute,
    )

    all_relevant_dates = []
    for item in evaluated_data:
        for match in item.get("matches", []):
            date_value = match.get("date")
            if date_value:
                all_relevant_dates.append(
                    pd.to_datetime(str(date_value), utc=True).tz_localize(None)
                )
    if "date" in sentiment_df.columns and len(sentiment_df):
        all_relevant_dates.extend(
            pd.to_datetime(sentiment_df["date"]).dt.tz_localize(None).tolist()
        )

    if all_relevant_dates:
        start_date = start_date or (
            min(all_relevant_dates) - pd.Timedelta(days=14)
        ).strftime("%Y-%m-%d")
        end_date = end_date or (
            max(all_relevant_dates) + pd.Timedelta(days=14)
        ).strftime("%Y-%m-%d")

    print(f"Loading market data for {ticker}...")
    resolved_cache_dir = Path(cache_dir) if cache_dir is not None else out_dir / "cache"
    raw_market = load_market_data(
        files=market_files,
        ticker=ticker,
        start_date=start_date,
        end_date=end_date,
        cache_dir=resolved_cache_dir,
    )
    daily_market = compute_financial_metrics(raw_market).set_index("date")
    trading_days = pd.DatetimeIndex(daily_market.index).tz_localize(None).normalize()

    article_abs_sentiment: pd.Series | None = None
    if triplet_rank is not None:
        selected_triplet = resolve_triplet(evaluated_data, triplet_rank)
        article_indices = [
            int(match["article_idx"])
            for match in selected_triplet.get("matches", [])
            if match.get("article_idx") is not None
            and not (use_confirmed_only and not match.get("entity_match"))
        ]
        if article_indices:
            from src.sentiment_analysis import compute_article_abs_sentiment

            print(
                f"Triplet #{triplet_rank}: {selected_triplet.get('triplet_str', '')!r} — "
                f"scoring {len(set(article_indices)):,} matched articles..."
            )
            article_abs_sentiment = compute_article_abs_sentiment(
                article_indices, text_source=text_source
            )
        else:
            print(
                f"Warning: triplet #{triplet_rank} has no usable matches; "
                "its sentiment signal will be empty."
            )
            article_abs_sentiment = pd.Series(dtype=float)

    daily_signal_df = build_daily_signal_frame(
        evaluated_data,
        sentiment_df,
        trading_days,
        use_confirmed_only=use_confirmed_only,
        triplet_rank=triplet_rank,
        article_abs_sentiment=article_abs_sentiment,
    )
    signal_df = aggregate_signal_frame(daily_signal_df, aggregation)

    if triplet_rank is not None and TRIPLET_SENTIMENT_SIGNAL in signal_df.columns:
        covered = int(signal_df[TRIPLET_SENTIMENT_SIGNAL].notna().sum())
        print(
            f"Triplet #{triplet_rank}: sentiment signal available for "
            f"{covered} of {len(signal_df)} {aggregation} periods with matches."
        )

    requested_metrics = metrics or ["log_return", "abs_return", "log_volume_change"]
    market_df = aggregate_market_metrics(
        daily_market, aggregation, requested_metrics=requested_metrics
    )
    minimum_obs = min_obs if min_obs is not None else max(20, 2 * max_lags + 10)
    available_metrics = [
        metric
        for metric in requested_metrics
        if metric in market_df.columns
        and int(market_df[metric].notna().sum()) >= minimum_obs
    ]
    if not available_metrics:
        raise ValueError(
            "None of the requested market metrics are available with enough "
            f"observations (>= {minimum_obs}): {requested_metrics}"
        )

    label_map = signal_label_map(aggregation, triplet_rank)
    print(
        f"Comparing {len(label_map)} news signals with "
        f"{len(available_metrics)} market metrics over {len(signal_df)} "
        f"{aggregation} periods..."
    )

    summary_rows: list[dict[str, Any]] = []
    lag_rows: list[dict[str, Any]] = []

    for signal_name, signal_label in label_map.items():
        signal_series = signal_df[signal_name]
        for metric in available_metrics:
            metric_series = market_df[metric]

            same_day = _lagged_correlation(signal_series, metric_series, 0)
            spearman = _same_day_spearman(signal_series, metric_series)

            lag_results: dict[int, dict[str, float]] = {}
            for lag in range(-max_lags, max_lags + 1):
                result = _lagged_correlation(signal_series, metric_series, lag)
                lag_results[lag] = result
                lag_rows.append(
                    {
                        "aggregation": aggregation,
                        "signal": signal_name,
                        "signal_label": signal_label,
                        "target_metric": metric,
                        "lag": lag,
                        "n_obs": result["n_obs"],
                        "pearson_r": result["r"],
                        "pearson_p": result["p"],
                    }
                )

            valid_lags = {
                lag: result
                for lag, result in lag_results.items()
                if np.isfinite(result["r"])
            }
            if valid_lags:
                peak_lag, peak_result = max(
                    valid_lags.items(),
                    key=lambda item: (abs(item[1]["r"]), -abs(item[0])),
                )
            else:
                peak_lag, peak_result = 0, {"r": np.nan, "p": np.nan, "n_obs": 0}

            summary_rows.append(
                {
                    "aggregation": aggregation,
                    "signal": signal_name,
                    "signal_label": signal_label,
                    "target_metric": metric,
                    "n_obs": same_day["n_obs"],
                    "same_day_r": same_day["r"],
                    "same_day_p": same_day["p"],
                    "spearman_r": spearman["rho"],
                    "spearman_p": spearman["p"],
                    "peak_lag": peak_lag,
                    "peak_r": peak_result["r"],
                    "peak_p": peak_result["p"],
                    "peak_n_obs": peak_result["n_obs"],
                }
            )

    summary_df = pd.DataFrame(summary_rows)

    def _fdr_flags(p_values: pd.Series) -> list[bool]:
        cleaned = [p if np.isfinite(p) else 1.0 for p in p_values]
        return benjamini_hochberg_correction(cleaned, alpha)

    summary_df["same_day_fdr_significant"] = _fdr_flags(summary_df["same_day_p"])
    summary_df["peak_fdr_significant"] = _fdr_flags(summary_df["peak_p"])

    summary_path = out_dir / (
        "signal_correlation_summary.csv"
        if aggregation == "daily"
        else f"signal_correlation_summary_{aggregation}.csv"
    )
    lag_path = out_dir / (
        "signal_correlation_by_lag.csv"
        if aggregation == "daily"
        else f"signal_correlation_by_lag_{aggregation}.csv"
    )
    signal_path = out_dir / f"signal_{aggregation}_series.csv"
    plot_path = out_dir / "plots" / (
        "signal_correlation_heatmap.png"
        if aggregation == "daily"
        else f"signal_correlation_heatmap_{aggregation}.png"
    )

    summary_df.to_csv(summary_path, index=False)
    pd.DataFrame(lag_rows).to_csv(lag_path, index=False)
    signal_df.reset_index().to_csv(signal_path, index=False)
    _plot_correlation_heatmap(summary_df, plot_path, labels=label_map)

    scope = f", triplet #{triplet_rank}" if triplet_rank is not None else ""
    print("\n" + "=" * 100)
    print(f"{aggregation.upper()} NEWS SIGNAL CORRELATIONS ({ticker}{scope})")
    print("=" * 100)
    display = summary_df.copy()
    display["same_day_r"] = display["same_day_r"].map(lambda v: f"{v:+.3f}")
    display["same_day_p"] = display["same_day_p"].map(lambda v: f"{v:.4f}")
    display["peak_r"] = display["peak_r"].map(lambda v: f"{v:+.3f}")
    display["peak_p"] = display["peak_p"].map(lambda v: f"{v:.4f}")
    display["peak_lag"] = display["peak_lag"].map(lambda v: f"{v:+d}")
    display["same_day_fdr_significant"] = display["same_day_fdr_significant"].map(
        {True: "yes", False: "no"}
    )
    display["peak_fdr_significant"] = display["peak_fdr_significant"].map(
        {True: "yes", False: "no"}
    )
    print(
        display[
            [
                "signal_label",
                "target_metric",
                "same_day_r",
                "same_day_p",
                "spearman_r",
                "peak_lag",
                "peak_r",
                "peak_p",
                "same_day_fdr_significant",
                "peak_fdr_significant",
            ]
        ].to_string(index=False)
    )
    print("=" * 100)
    print(
        f"Positive peak lag = news leads the market; negative = market leads news "
        f"(lag unit: {aggregation} period)."
    )
    print(f"Saved correlation summary to: {summary_path}")
    print(f"Saved lag-by-lag correlations to: {lag_path}")
    print(f"Saved {aggregation} signal series to: {signal_path}")
    print(f"Saved heatmap to: {plot_path}")

    return {
        "aggregation": aggregation,
        "triplet_rank": triplet_rank,
        "label_map": label_map,
        "summary_df": summary_df,
        "lag_df": pd.DataFrame(lag_rows),
        "signal_df": signal_df,
        "summary_path": summary_path,
        "lag_path": lag_path,
        "signal_path": signal_path,
        "plot_path": plot_path,
    }


def _normalize_tickers(ticker: str | Sequence[str]) -> list[str]:
    """Parse a comma-separated ticker string or a sequence into unique tickers."""
    if isinstance(ticker, str):
        raw_tickers = ticker.split(",")
    elif isinstance(ticker, Sequence):
        raw_tickers = list(ticker)
    else:
        raw_tickers = [str(ticker)]

    tickers: list[str] = []
    for value in raw_tickers:
        cleaned = str(value).strip()
        if cleaned and cleaned not in tickers:
            tickers.append(cleaned)
    if not tickers:
        raise ValueError("At least one market ticker is required.")
    return tickers


def _ticker_slug(ticker: str) -> str:
    """Filesystem-safe ticker fragment (``^VIX`` -> ``VIX``)."""
    return "".join(c if c.isalnum() else "_" for c in ticker).strip("_") or "ticker"


def _run_multi_ticker_signal_correlation_comparison(
    tickers: list[str],
    evaluated_triplets_path: str | Path = "output/evaluated_triplets.json",
    sentiment_file: str | Path = "output/daily_news_sentiment.csv",
    metrics: list[str] | None = None,
    max_lags: int = 5,
    alpha: float = 0.05,
    output_dir: str | Path = "output",
    start_date: str | None = None,
    end_date: str | None = None,
    use_confirmed_only: bool = False,
    text_source: str = "Headline",
    force_sentiment_recompute: bool = False,
    min_obs: int | None = None,
    aggregation: str = "daily",
    triplet_rank: int | None = None,
) -> dict[str, Any]:
    """Run the signal comparison independently for several tickers and merge the outputs."""
    if len(tickers) < 2:
        raise ValueError("Multi-ticker comparison requires at least two tickers.")

    aggregation = validate_aggregation(aggregation)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    shared_cache_dir = out_dir / "cache"

    tmp_root = out_dir / ".multi_ticker_tmp"
    shutil.rmtree(tmp_root, ignore_errors=True)

    summary_frames: list[pd.DataFrame] = []
    lag_frames: list[pd.DataFrame] = []
    signal_frames: list[pd.DataFrame] = []
    plot_paths: list[Path] = []
    failed: list[tuple[str, str]] = []
    label_map: dict[str, str] | None = None

    try:
        for ticker in tickers:
            try:
                result = _run_single_ticker_signal_correlation_comparison(
                    evaluated_triplets_path=evaluated_triplets_path,
                    sentiment_file=sentiment_file,
                    ticker=ticker,
                    metrics=metrics,
                    max_lags=max_lags,
                    alpha=alpha,
                    output_dir=tmp_root / _ticker_slug(ticker),
                    start_date=start_date,
                    end_date=end_date,
                    use_confirmed_only=use_confirmed_only,
                    text_source=text_source,
                    force_sentiment_recompute=force_sentiment_recompute,
                    min_obs=min_obs,
                    aggregation=aggregation,
                    cache_dir=shared_cache_dir,
                    triplet_rank=triplet_rank,
                )
            except Exception as exc:
                failed.append((ticker, str(exc)))
                print(f"Warning: skipping ticker '{ticker}': {exc}")
                continue

            summary = result["summary_df"].copy()
            summary.insert(0, "ticker", ticker)
            summary_frames.append(summary)

            lag_frame = result["lag_df"].copy()
            lag_frame.insert(0, "ticker", ticker)
            lag_frames.append(lag_frame)

            signal_frame = result["signal_df"].reset_index()
            signal_frame.insert(0, "ticker", ticker)
            signal_frames.append(signal_frame)

            heatmap_stem = (
                "signal_correlation_heatmap"
                if aggregation == "daily"
                else f"signal_correlation_heatmap_{aggregation}"
            )
            plot_path = plots_dir / f"{heatmap_stem}_{_ticker_slug(ticker)}.png"
            label_map = result.get("label_map") or signal_label_map(aggregation, triplet_rank)
            _plot_correlation_heatmap(summary, plot_path, labels=label_map)
            plot_paths.append(plot_path)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    if not summary_frames:
        details = "; ".join(f"{tk}: {err}" for tk, err in failed) or "no tickers succeeded"
        raise ValueError(f"Signal comparison failed for every ticker ({details}).")

    summary_df = pd.concat(summary_frames, ignore_index=True)
    lag_df = pd.concat(lag_frames, ignore_index=True)
    signal_df = pd.concat(signal_frames, ignore_index=True)

    summary_path = out_dir / (
        "signal_correlation_summary.csv"
        if aggregation == "daily"
        else f"signal_correlation_summary_{aggregation}.csv"
    )
    lag_path = out_dir / (
        "signal_correlation_by_lag.csv"
        if aggregation == "daily"
        else f"signal_correlation_by_lag_{aggregation}.csv"
    )
    signal_path = out_dir / f"signal_{aggregation}_series.csv"

    summary_df.to_csv(summary_path, index=False)
    lag_df.to_csv(lag_path, index=False)
    signal_df.to_csv(signal_path, index=False)

    scope = f" — TRIPLET #{triplet_rank}" if triplet_rank is not None else ""
    print("\n" + "=" * 110)
    print(
        f"{aggregation.upper()} NEWS SIGNAL CORRELATIONS — {len(tickers)} TICKERS{scope}"
    )
    print("=" * 110)
    display = summary_df[
        [
            "ticker",
            "signal_label",
            "target_metric",
            "same_day_r",
            "same_day_p",
            "peak_lag",
            "peak_r",
            "peak_p",
            "same_day_fdr_significant",
            "peak_fdr_significant",
        ]
    ].copy()
    display["same_day_r"] = display["same_day_r"].map(lambda v: f"{v:+.3f}")
    display["same_day_p"] = display["same_day_p"].map(lambda v: f"{v:.4f}")
    display["peak_r"] = display["peak_r"].map(lambda v: f"{v:+.3f}")
    display["peak_p"] = display["peak_p"].map(lambda v: f"{v:.4f}")
    display["peak_lag"] = display["peak_lag"].map(lambda v: f"{v:+d}")
    display["same_day_fdr_significant"] = display["same_day_fdr_significant"].map(
        {True: "yes", False: "no"}
    )
    display["peak_fdr_significant"] = display["peak_fdr_significant"].map(
        {True: "yes", False: "no"}
    )
    print(display.to_string(index=False))
    print("=" * 110)
    n_signals = len(label_map) if label_map else len(SIGNAL_LABELS)
    n_metrics = summary_df["target_metric"].nunique()
    print(
        f"FDR flags are computed per ticker over its "
        f"{n_signals} × {n_metrics} signal × metric tests."
    )
    print(
        "Positive peak lag = news leads the market; negative = market leads news "
        f"(lag unit: {aggregation} period)."
    )
    if failed:
        print("Skipped tickers: " + ", ".join(f"{tk} ({err})" for tk, err in failed))
    print(f"Saved correlation summary to: {summary_path}")
    print(f"Saved lag-by-lag correlations to: {lag_path}")
    print(f"Saved {aggregation} signal series to: {signal_path}")
    for path in plot_paths:
        print(f"Saved heatmap to: {path}")

    return {
        "aggregation": aggregation,
        "tickers": tickers,
        "triplet_rank": triplet_rank,
        "label_map": label_map,
        "summary_df": summary_df,
        "lag_df": lag_df,
        "signal_df": signal_df,
        "summary_path": summary_path,
        "lag_path": lag_path,
        "signal_path": signal_path,
        "plot_path": plot_paths[0] if plot_paths else None,
        "plot_paths": plot_paths,
        "failed_tickers": failed,
    }


def run_signal_correlation_comparison(
    evaluated_triplets_path: str | Path = "output/evaluated_triplets.json",
    sentiment_file: str | Path = "output/daily_news_sentiment.csv",
    market_files: list[str] | None = None,
    ticker: str | Sequence[str] = "SPY",
    metrics: list[str] | None = None,
    max_lags: int = 5,
    alpha: float = 0.05,
    output_dir: str | Path = "output",
    start_date: str | None = None,
    end_date: str | None = None,
    use_confirmed_only: bool = False,
    text_source: str = "Headline",
    force_sentiment_recompute: bool = False,
    min_obs: int | None = None,
    aggregation: str = "daily",
    triplet_rank: int | None = None,
) -> dict[str, Any]:
    """
    Compare aggregate news signals with market metrics for one or more tickers.

    ``ticker`` accepts a comma-separated string (``"SPY,^VIX,^TNX"``) or a
    sequence. With one ticker the historical single-ticker outputs are written
    unchanged. With multiple tickers every output gains a ``ticker`` column and
    one heatmap per ticker is written; FDR correction is applied within each
    ticker's available signal × metric tests.

    ``aggregation`` is one of ``daily`` (default), ``weekly``, or ``monthly``.
    Daily signals are built on the trading calendar first and then aggregated,
    so weekly/monthly rates and sentiment stay weighted by their daily
    denominators/article counts.

    ``triplet_rank`` (1-based) restricts the count/rate/rate-change signals to
    one evaluated triplet and adds the mean absolute sentiment of the articles
    containing it (``triplet_sentiment``).
    """
    tickers = _normalize_tickers(ticker)
    if len(tickers) == 1:
        return _run_single_ticker_signal_correlation_comparison(
            evaluated_triplets_path=evaluated_triplets_path,
            sentiment_file=sentiment_file,
            market_files=market_files,
            ticker=tickers[0],
            metrics=metrics,
            max_lags=max_lags,
            alpha=alpha,
            output_dir=output_dir,
            start_date=start_date,
            end_date=end_date,
            use_confirmed_only=use_confirmed_only,
            text_source=text_source,
            force_sentiment_recompute=force_sentiment_recompute,
            min_obs=min_obs,
            aggregation=aggregation,
            triplet_rank=triplet_rank,
        )

    if market_files:
        raise ValueError(
            "market_files can only be used with a single ticker; "
            "omit --market-files when comparing multiple tickers."
        )

    return _run_multi_ticker_signal_correlation_comparison(
        tickers=tickers,
        evaluated_triplets_path=evaluated_triplets_path,
        sentiment_file=sentiment_file,
        metrics=metrics,
        max_lags=max_lags,
        alpha=alpha,
        output_dir=output_dir,
        start_date=start_date,
        end_date=end_date,
        use_confirmed_only=use_confirmed_only,
        text_source=text_source,
        force_sentiment_recompute=force_sentiment_recompute,
        min_obs=min_obs,
        aggregation=aggregation,
        triplet_rank=triplet_rank,
    )
