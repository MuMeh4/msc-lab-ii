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

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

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


def compute_daily_sentiment(
    news_df: pd.DataFrame,
    text_source: str = "Headline",
    output_csv_path: Optional[Union[str, Path]] = None,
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
    if text_source == "Headline+Summary" and "Headline" in df.columns and "Summary" in df.columns:
        texts = (df["Headline"].fillna("") + ". " + df["Summary"].fillna("")).astype(str).tolist()
    elif text_source in df.columns:
        texts = df[text_source].fillna("").astype(str).tolist()
    elif "Headline" in df.columns:
        print(f"Warning: '{text_source}' not found. Falling back to 'Headline'.")
        texts = df["Headline"].fillna("").astype(str).tolist()
    else:
        raise ValueError(f"No suitable text column found for sentiment (checked '{text_source}', 'Headline').")

    print(f"Scoring {len(texts):,} articles for sentiment...")
    compounds: List[float] = []
    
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


def load_or_compute_daily_sentiment(
    news_df: Optional[pd.DataFrame] = None,
    cache_path: Union[str, Path] = "output/daily_news_sentiment.csv",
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
    trading_days: Union[np.ndarray, List[Any], pd.Series],
) -> pd.DataFrame:
    """
    Rolls forward weekend and holiday news sentiment to the next trading day.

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

    # Map each calendar date to the next available trading day
    day_to_trading: Dict[pd.Timestamp, Optional[pd.Timestamp]] = {}
    for d in sent_df["date"]:
        ts = pd.Timestamp(d)
        if ts in trading_day_set:
            day_to_trading[ts] = ts
        else:
            # Find next trading day >= ts
            future = t_days[t_days >= ts.to_datetime64()]
            day_to_trading[ts] = pd.Timestamp(future[0]) if len(future) > 0 else None

    sent_df["trading_day"] = sent_df["date"].map(day_to_trading)
    aligned_grp = sent_df.dropna(subset=["trading_day"]).groupby("trading_day")

    aligned_records = []
    # Initialize all trading days with zeros if not in news
    trading_days_sorted = sorted(trading_day_set)
    grouped_days = set()

    for t_day, grp in aligned_grp:
        t_ts = pd.Timestamp(t_day)
        grouped_days.add(t_ts)
        tot_arts = int(grp["total_articles"].sum())
        num_vpos = int(grp["num_very_positive"].sum())
        num_pos = int(grp["num_positive"].sum())
        num_neu = int(grp["num_neutral"].sum())
        num_neg = int(grp["num_negative"].sum())
        num_vneg = int(grp["num_very_negative"].sum())

        # Weighted average mean_sentiment
        if tot_arts > 0:
            weighted_mean = float((grp["mean_sentiment"] * grp["total_articles"]).sum() / tot_arts)
            if "mean_abs_sentiment" in grp.columns:
                weighted_abs = float(
                    (grp["mean_abs_sentiment"] * grp["total_articles"]).sum() / tot_arts
                )
            else:
                weighted_abs = 0.0
            pos_ratio = (num_pos + num_vpos) / tot_arts
            neg_ratio = (num_neg + num_vneg) / tot_arts
            sentiment_spread = pos_ratio - neg_ratio
        else:
            weighted_mean = 0.0
            weighted_abs = 0.0
            pos_ratio = 0.0
            neg_ratio = 0.0
            sentiment_spread = 0.0

        aligned_records.append({
            "date": t_ts,
            "total_articles": tot_arts,
            "mean_sentiment": round(weighted_mean, 5),
            "mean_abs_sentiment": round(weighted_abs, 5),
            "num_very_positive": num_vpos,
            "num_positive": num_pos,
            "num_neutral": num_neu,
            "num_negative": num_neg,
            "num_very_negative": num_vneg,
            "pos_ratio": round(pos_ratio, 5),
            "neg_ratio": round(neg_ratio, 5),
            "sentiment_spread": round(sentiment_spread, 5),
        })

    # Fill any trading days with 0 news
    for t_ts in trading_days_sorted:
        if t_ts not in grouped_days:
            aligned_records.append({
                "date": t_ts,
                "total_articles": 0,
                "mean_sentiment": 0.0,
                "mean_abs_sentiment": 0.0,
                "num_very_positive": 0,
                "num_positive": 0,
                "num_neutral": 0,
                "num_negative": 0,
                "num_very_negative": 0,
                "pos_ratio": 0.0,
                "neg_ratio": 0.0,
                "sentiment_spread": 0.0,
            })

    result_df = pd.DataFrame(aligned_records).sort_values("date").reset_index(drop=True)
    return result_df
