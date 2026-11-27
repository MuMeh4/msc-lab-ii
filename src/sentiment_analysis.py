"""
Daily News Sentiment Calculation and Market Alignment Module.

Computes fine-grained daily sentiment scores from financial news headlines/summaries:
- Average compound sentiment score
- Average absolute compound sentiment score (news intensity / emotional strength)
- Standard deviation of sentiment
- Count of very positive (compound >= 0.5)
- Count of positive (0.05 <= compound < 0.5)
- Count of neutral (-0.05 < compound < 0.05)
- Count of negative (-0.5 < compound <= -0.05)
- Count of very negative (compound <= -0.5)
- Positive / negative ratios and sentiment spread (pos - neg)

Provides functions to:
- Persist daily sentiment data to CSV for every day in the news dataset.
- Roll forward / aggregate weekend and holiday news to market trading days.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm


def _get_vader_analyzer():
    """Initializes and returns NLTK's SentimentIntensityAnalyzer, downloading lexicon if needed."""
    import nltk
    try:
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        return SentimentIntensityAnalyzer()
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        return SentimentIntensityAnalyzer()


_NEWS_DATASET_CACHE: pd.DataFrame | None = None


def _load_news_dataset() -> pd.DataFrame:
    """
    Load the preprocessed Reuters frame once per process.

    Article-level scoring runs several times in multi-ticker/multi-aggregation
    jobs, and each load takes tens of seconds.
    """
    global _NEWS_DATASET_CACHE
    if _NEWS_DATASET_CACHE is None:
        from src.data import load_all_preprocessed_data

        print("Loading Reuters news dataset for article-level sentiment...")
        _NEWS_DATASET_CACHE, _ = load_all_preprocessed_data()
    return _NEWS_DATASET_CACHE


def compute_daily_sentiment(
    news_df: pd.DataFrame,
    text_source: str = "Headline",
    output_csv_path: str | Path | None = None,
    batch_size: int = 10000,
) -> pd.DataFrame:
    """
    Computes daily aggregated sentiment metrics from news articles.

    Args:
        news_df: DataFrame containing at least 'Date' and the specified text column ('Headline', etc.).
        text_source: Column name to analyze ('Headline', 'Summary', or 'Headline+Summary').
        output_csv_path: Optional path to save the resulting daily sentiment CSV.
        batch_size: Batch size for progress logging.

    Returns:
        pd.DataFrame indexed or sorted by 'date' with sentiment metrics.
    """
    print(f"Initializing VADER sentiment analyzer for column '{text_source}'...")
    sia = _get_vader_analyzer()

    df = news_df.copy()
    if "Date" in df.columns:
        df["date"] = pd.to_datetime(df["Date"], utc=True)
    elif "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], utc=True)
    else:
        raise ValueError("news_df must contain a 'Date' or 'date' column.")

    df = df.dropna(subset=["date"])
    # Convert timestamp to calendar date (normalized to midnight UTC / date string)
    df["cal_date"] = df["date"].dt.date

    # Prepare text to score
    texts = _select_article_texts(df, text_source)

    print(f"Scoring {len(texts):,} articles for sentiment...")
    compounds: list[float] = []

    # Fast iteration
    for i in tqdm(range(0, len(texts), batch_size), desc="Sentiment scoring"):
        batch = texts[i : i + batch_size]
        for t in batch:
            if not t.strip():
                compounds.append(0.0)
            else:
                compounds.append(float(sia.polarity_scores(t)["compound"]))

    df["compound"] = compounds

    # Classify each article into sentiment categories:
    # Very Positive: >= 0.5 | Positive: [0.05, 0.5) | Neutral: (-0.05, 0.05)
    # Negative: (-0.5, -0.05] | Very Negative: <= -0.5
    df["is_very_pos"] = df["compound"] >= 0.5
    df["is_pos"] = (df["compound"] >= 0.05) & (df["compound"] < 0.5)
    df["is_neutral"] = (df["compound"] > -0.05) & (df["compound"] < 0.05)
    df["is_neg"] = (df["compound"] > -0.5) & (df["compound"] <= -0.05)
    df["is_very_neg"] = df["compound"] <= -0.5

    print("Aggregating sentiment by calendar day...")
    grouped = df.groupby("cal_date")
    daily_records = []

    for cal_date, grp in grouped:
        total_arts = len(grp)
        num_vpos = int(grp["is_very_pos"].sum())
        num_pos = int(grp["is_pos"].sum())
        num_neu = int(grp["is_neutral"].sum())
        num_neg = int(grp["is_neg"].sum())
        num_vneg = int(grp["is_very_neg"].sum())

        mean_cmp = float(grp["compound"].mean())
        mean_abs_cmp = float(grp["compound"].abs().mean())
        std_cmp = float(grp["compound"].std()) if total_arts > 1 else 0.0
        if np.isnan(std_cmp):
            std_cmp = 0.0

        pos_ratio = (num_pos + num_vpos) / max(1, total_arts)
        neg_ratio = (num_neg + num_vneg) / max(1, total_arts)
        sentiment_spread = pos_ratio - neg_ratio

        daily_records.append({
            "date": pd.Timestamp(cal_date),
            "total_articles": total_arts,
            "mean_sentiment": round(mean_cmp, 5),
            "mean_abs_sentiment": round(mean_abs_cmp, 5),
            "std_sentiment": round(std_cmp, 5),
            "num_very_positive": num_vpos,
            "num_positive": num_pos,
            "num_neutral": num_neu,
            "num_negative": num_neg,
            "num_very_negative": num_vneg,
            "pos_ratio": round(pos_ratio, 5),
            "neg_ratio": round(neg_ratio, 5),
            "sentiment_spread": round(sentiment_spread, 5),
        })

    daily_df = pd.DataFrame(daily_records).sort_values("date").reset_index(drop=True)

    if output_csv_path:
        out_p = Path(output_csv_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        # Format date as YYYY-MM-DD string for CSV persistence
        save_df = daily_df.copy()
        save_df["date"] = save_df["date"].dt.strftime("%Y-%m-%d")
        save_df.to_csv(out_p, index=False)
        print(f"Saved daily sentiment data ({len(save_df)} days) to: {out_p}")

    return daily_df


def _select_article_texts(df: pd.DataFrame, text_source: str) -> list[str]:
    """Column selection used by every VADER scoring routine."""
    if (
        text_source == "Headline+Summary"
        and "Headline" in df.columns
        and "Summary" in df.columns
    ):
        return (df["Headline"].fillna("") + ". " + df["Summary"].fillna("")).astype(str).tolist()
    if text_source in df.columns:
        return df[text_source].fillna("").astype(str).tolist()
    if "Headline" in df.columns:
        print(f"Warning: '{text_source}' not found. Falling back to 'Headline'.")
        return df["Headline"].fillna("").astype(str).tolist()
    raise ValueError(f"No suitable text column found for sentiment (checked '{text_source}', 'Headline').")


def compute_article_abs_sentiment(
    article_indices: Sequence[Any],
    text_source: str = "Headline",
    news_df: pd.DataFrame | None = None,
    batch_size: int = 10000,
) -> pd.Series:
    """
    Absolute VADER compound score for specific news articles.

    Args:
        article_indices: row labels of the news frame, i.e. the ``article_idx``
            values stored in the evaluated triplets JSON.
        text_source: Column used for scoring ('Headline', 'Summary', or
            'Headline+Summary').
        news_df: Optional preloaded news frame; loaded from disk when omitted.
        batch_size: Batch size for progress logging.

    Returns:
        pd.Series indexed by ``article_idx`` with ``|compound|`` values. Indices
        that are not present in the news frame are omitted.
    """
    wanted = sorted({int(idx) for idx in article_indices})
    if not wanted:
        return pd.Series(dtype=float)

    if news_df is None:
        news_df = _load_news_dataset()

    present = [idx for idx in wanted if idx in news_df.index]
    if len(present) < len(wanted):
        print(
            f"Warning: {len(wanted) - len(present)} of {len(wanted)} article "
            "indices are missing from the news dataset."
        )
    if not present:
        return pd.Series(dtype=float)

    rows = news_df.loc[present]
    texts = _select_article_texts(rows, text_source)

    print(f"Scoring {len(texts):,} matched articles for sentiment...")
    sia = _get_vader_analyzer()
    values: list[float] = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Matched-article scoring"):
        for text in texts[i : i + batch_size]:
            if not text.strip():
                values.append(0.0)
            else:
                values.append(abs(float(sia.polarity_scores(text)["compound"])))

    return pd.Series(values, index=pd.Index(present, name="article_idx"), dtype=float)


def load_or_compute_daily_sentiment(
    news_df: pd.DataFrame | None = None,
    cache_path: str | Path = "output/daily_news_sentiment.csv",
    force_recompute: bool = False,
    text_source: str = "Headline",
) -> pd.DataFrame:
    """
    Loads daily sentiment CSV if available; otherwise computes it from news_df and saves to cache.
    """
    p = Path(cache_path)
    if p.exists() and not force_recompute:
        print(f"Loading cached daily sentiment data from: {p}")
        df = pd.read_csv(p)
        df["date"] = pd.to_datetime(df["date"])
        return df.sort_values("date").reset_index(drop=True)

    if news_df is None:
        from src.data import load_all_preprocessed_data
        print("News DataFrame not provided. Loading Reuters news dataset...")
        news_df, _ = load_all_preprocessed_data()

    return compute_daily_sentiment(
        news_df=news_df,
        text_source=text_source,
        output_csv_path=p,
    )


def align_sentiment_to_trading_days(
    daily_sentiment_df: pd.DataFrame,
    trading_days: np.ndarray | list[Any] | pd.Series,
) -> pd.DataFrame:
    """
    Rolls forward weekend and holiday news sentiment to the next trading day.

    News dated before the first trading day or after the last trading day is
    dropped: it falls outside the ticker's market-data window and must not be
    dumped onto the boundary sessions (a pre-window backlog would otherwise be
    summed into the first trading day).

    For count metrics (num_very_positive, num_positive, etc.): sums counts into the next trading day.
    For mean_sentiment / mean_abs_sentiment: weighted average by total_articles across the days rolled into that session.
    For sentiment_spread / ratios: recalculated from rolled counts.

    Args:
        daily_sentiment_df: Calendar-day sentiment DataFrame containing 'date' and sentiment columns.
        trading_days: Array of trading day timestamps.

    Returns:
        pd.DataFrame indexed by trading days with rolled sentiment features.
    """
    sent_df = daily_sentiment_df.copy()
    sent_df["date"] = pd.to_datetime(sent_df["date"]).dt.normalize().dt.tz_localize(None)

    t_days = pd.to_datetime(pd.Series(trading_days)).dt.normalize().dt.tz_localize(None).drop_duplicates().sort_values().values
    trading_day_set = set(pd.Timestamp(d) for d in t_days)
    if len(t_days) == 0:
        return pd.DataFrame(columns=sent_df.columns.drop("trading_day", errors="ignore"))

    # Map each calendar date to the next available trading day. Vectorized with
    # one binary search over the sorted trading calendar instead of scanning it
    # per date (the daily frame spans a few thousand calendar days).
    sent_values = sent_df["date"].to_numpy(dtype="datetime64[ns]")
    positions = np.searchsorted(t_days, sent_values, side="left")
    # Dates outside the market-data window map to NaT: they are dropped rather
    # than piled onto the first/last trading day.
    in_window = (
        (sent_values >= t_days[0])
        & (sent_values <= t_days[-1])
        & (positions < len(t_days))
    )
    mapped = np.full(sent_values.shape, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    mapped[in_window] = t_days[positions[in_window]]
    sent_df["trading_day"] = pd.Series(mapped, index=sent_df.index)
    grouped = sent_df.dropna(subset=["trading_day"]).copy()
    has_abs = "mean_abs_sentiment" in grouped.columns

    # Article-weighted means: precompute weight * value and do one groupby sum
    # instead of a per-session Python loop over a few thousand sessions.
    weights = grouped["total_articles"].astype(float)
    grouped["_w_mean"] = grouped["mean_sentiment"].astype(float) * weights
    if has_abs:
        grouped["_w_abs"] = grouped["mean_abs_sentiment"].astype(float) * weights

    count_cols = [
        "total_articles",
        "num_very_positive",
        "num_positive",
        "num_neutral",
        "num_negative",
        "num_very_negative",
    ]
    sum_cols = count_cols + ["_w_mean"] + (["_w_abs"] if has_abs else [])
    sums = grouped.groupby("trading_day")[sum_cols].sum()

    total = sums["total_articles"].astype(float)
    safe = total.where(total > 0)
    weighted_mean = (sums["_w_mean"] / safe).fillna(0.0)
    if has_abs:
        weighted_abs = (sums["_w_abs"] / safe).fillna(0.0)
    else:
        weighted_abs = pd.Series(0.0, index=sums.index)
    pos_ratio = ((sums["num_positive"] + sums["num_very_positive"]) / safe).fillna(0.0)
    neg_ratio = ((sums["num_negative"] + sums["num_very_negative"]) / safe).fillna(0.0)

    out = pd.DataFrame(index=sums.index)

    def _round5(series: pd.Series) -> pd.Series:
        # Python's round() to match the previous per-session implementation
        # exactly: numpy's vectorized rounding can differ by 1 ULP on ties.
        return series.map(lambda v: round(float(v), 5))

    out["total_articles"] = sums["total_articles"].astype(int)
    out["mean_sentiment"] = _round5(weighted_mean)
    out["mean_abs_sentiment"] = _round5(weighted_abs)
    for col in count_cols[1:]:
        out[col] = sums[col].astype(int)
    out["pos_ratio"] = _round5(pos_ratio)
    out["neg_ratio"] = _round5(neg_ratio)
    # Spread uses the unrounded ratios, matching the per-session implementation.
    out["sentiment_spread"] = _round5(pos_ratio - neg_ratio)

    # Every trading day appears in the output; sessions without news get zeros.
    full_index = pd.DatetimeIndex(sorted(trading_day_set), name="date")
    out = out.reindex(full_index)
    out[count_cols] = out[count_cols].fillna(0).astype(int)
    for col in ["mean_sentiment", "mean_abs_sentiment", "pos_ratio", "neg_ratio", "sentiment_spread"]:
        out[col] = out[col].fillna(0.0)

    column_order = [
        "date",
        "total_articles",
        "mean_sentiment",
        "mean_abs_sentiment",
        "num_very_positive",
        "num_positive",
        "num_neutral",
        "num_negative",
        "num_very_negative",
        "pos_ratio",
        "neg_ratio",
        "sentiment_spread",
    ]
    result_df = out.reset_index()
    return result_df[column_order]
