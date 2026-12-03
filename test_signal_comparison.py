import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.signal_comparison import (
    SIGNAL_LABELS,
    TRIPLET_SENTIMENT_SIGNAL,
    aggregate_market_metrics,
    aggregate_signal_frame,
    build_daily_signal_frame,
    resolve_triplet,
    run_signal_correlation_comparison,
    signal_label_map,
)


def _trading_days(n: int = 40) -> pd.DatetimeIndex:
    return pd.date_range("2021-01-04", periods=n, freq="B")


def _sentiment_frame(dates: pd.DatetimeIndex) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    totals = rng.integers(5, 25, size=len(dates))
    mean_sent = rng.uniform(-0.4, 0.4, size=len(dates))
    mean_abs = np.abs(mean_sent) + rng.uniform(0.05, 0.4, size=len(dates))
    return pd.DataFrame(
        {
            "date": dates,
            "total_articles": totals,
            "mean_sentiment": mean_sent,
            "mean_abs_sentiment": mean_abs,
            "std_sentiment": rng.uniform(0.1, 0.5, size=len(dates)),
            "num_very_positive": 0,
            "num_positive": 0,
            "num_neutral": totals,
            "num_negative": 0,
            "num_very_negative": 0,
            "pos_ratio": 0.0,
            "neg_ratio": 0.0,
            "sentiment_spread": 0.0,
        }
    )


def _evaluated_records(dates: pd.DatetimeIndex) -> list:
    totals = {date.strftime("%Y-%m-%d"): 100 for date in dates}
    article_totals = {date.strftime("%Y-%m-%d"): 10 for date in dates}
    first = dates[0]
    second = dates[1]
    return [
        {
            "rank": 1,
            "triplet_str": "alpha",
            "matches": [
                {
                    "date": first.strftime("%Y-%m-%dT12:00:00Z"),
                    "matches_above_threshold": 2,
                    "article_idx": 10,
                },
                {
                    "date": second.strftime("%Y-%m-%dT12:00:00Z"),
                    "matches_above_threshold": 1,
                    "article_idx": 11,
                },
            ],
            "daily_sentence_totals": totals,
            "daily_article_totals": article_totals,
        },
        {
            "rank": 2,
            "triplet_str": "beta",
            "matches": [
                {
                    "date": first.strftime("%Y-%m-%dT12:00:00Z"),
                    "matches_above_threshold": 3,
                    "article_idx": 12,
                }
            ],
            "daily_sentence_totals": totals,
            "daily_article_totals": article_totals,
        },
    ]


def test_build_daily_signal_frame_counts_rates_and_masks():
    dates = _trading_days(5)
    sentiment = _sentiment_frame(dates)
    sentiment.loc[2, "total_articles"] = 0

    frame = build_daily_signal_frame(_evaluated_records(dates), sentiment, dates)

    # Two matched articles on the first day, one on the second.
    assert frame.loc[dates[0], "triplet_count"] == 2
    assert frame.loc[dates[1], "triplet_count"] == 1
    assert frame.loc[dates[2], "triplet_count"] == 0

    # Two matched articles / 10 evaluated articles = 0.2 on day one.
    assert np.isclose(frame.loc[dates[0], "triplet_article_rate"], 0.2)
    assert np.isclose(frame.loc[dates[1], "triplet_article_rate"], 0.1)

    # (2 + 3) matched sentences / 100 evaluated sentences = 0.05 on day one.
    assert np.isclose(frame.loc[dates[0], "triplet_rate"], 0.05)
    assert np.isclose(frame.loc[dates[1], "triplet_rate"], 1 / 100)

    # No-news days are excluded from sentiment means rather than treated as 0.
    assert pd.isna(frame.loc[dates[2], "mean_sentiment"])
    assert pd.isna(frame.loc[dates[2], "mean_abs_sentiment"])
    assert frame.loc[dates[2], "news_volume"] == 0


def test_run_signal_correlation_comparison_outputs(tmp_path):
    dates = _trading_days(60)
    sentiment = _sentiment_frame(dates)
    records = _evaluated_records(dates)

    eval_path = tmp_path / "evaluated.json"
    eval_path.write_text(json.dumps(records))

    sentiment_path = tmp_path / "sentiment.csv"
    sentiment.to_csv(sentiment_path, index=False)

    rng = np.random.default_rng(11)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, size=len(dates))))
    volume = rng.integers(1_000_000, 5_000_000, size=len(dates))
    market_path = tmp_path / "market.csv"
    pd.DataFrame(
        {"Date": dates.strftime("%Y-%m-%d"), "Close": close, "Volume": volume}
    ).to_csv(market_path, index=False)

    result = run_signal_correlation_comparison(
        evaluated_triplets_path=eval_path,
        sentiment_file=sentiment_path,
        market_files=[str(market_path)],
        max_lags=2,
        output_dir=tmp_path / "out",
    )

    summary = result["summary_df"]
    assert len(summary) == len(SIGNAL_LABELS) * 3
    assert set(summary["signal"]) == set(SIGNAL_LABELS)
    assert set(summary["target_metric"]) == {
        "log_return",
        "abs_return",
        "log_volume_change",
    }
    assert "same_day_fdr_significant" in summary.columns
    assert "peak_fdr_significant" in summary.columns

    assert result["summary_path"].exists()
    assert result["lag_path"].exists()
    assert result["signal_path"].exists()
    assert result["plot_path"].exists()

    lag_df = pd.read_csv(result["lag_path"])
    assert lag_df["lag"].min() == -2
    assert lag_df["lag"].max() == 2
    assert len(lag_df) == len(SIGNAL_LABELS) * 3 * 5

    daily = pd.read_csv(result["signal_path"])
    assert list(daily.columns[:8]) == [
        "date",
        "triplet_count",
        "triplet_article_rate",
        "triplet_rate",
        "triplet_rate_change",
        "mean_sentiment",
        "mean_abs_sentiment",
        "news_volume",
    ]


def test_aggregate_signal_frame_weighted_weekly():
    dates = pd.date_range("2021-01-04", periods=10, freq="B")
    daily = pd.DataFrame(
        {
            "triplet_count": [2, 3, 0, 0, 1, 0, 0, 0, 0, 0],
            "triplet_rate": [0.1, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "mean_sentiment": [0.1, -0.3] + [np.nan] * 8,
            "mean_abs_sentiment": [0.2, 0.4] + [np.nan] * 8,
            "news_volume": [10, 20, 0, 0, 5, 0, 0, 0, 0, 0],
            "_sentence_total": [100, 100, 100, 100, 100] + [0] * 5,
        },
        index=dates,
    )

    weekly = aggregate_signal_frame(daily, "weekly")

    # First week ends Friday 2021-01-08.
    first_week = weekly.loc[pd.Timestamp("2021-01-08")]
    assert first_week["triplet_count"] == 6
    assert first_week["news_volume"] == 35
    # (0.1*100 + 0.5*100) / (5*100) = 0.12
    assert np.isclose(first_week["triplet_rate"], 0.12)
    # Article-weighted sentiment: (0.1*10 + -0.3*20) / 35.
    assert np.isclose(first_week["mean_sentiment"], -5 / 35)

    # Second week has no news, so sentiment stays missing but volume is zero.
    second_week = weekly.loc[pd.Timestamp("2021-01-15")]
    assert second_week["news_volume"] == 0
    assert pd.isna(second_week["mean_sentiment"])
    assert "_sentence_total" not in weekly.columns


def test_aggregate_market_metrics_recomputes_period_returns():
    dates = pd.date_range("2021-01-04", periods=10, freq="B")
    daily = pd.DataFrame(
        {
            "log_return": [0.01, -0.02, 0.03, 0.0, 0.01, 0.02, 0.0, -0.01, 0.01, 0.0],
            "abs_return": [0.01, 0.02, 0.03, 0.0, 0.01, 0.02, 0.0, 0.01, 0.01, 0.0],
            "volume": [100.0, 110.0, 120.0, 130.0, 140.0, 200.0, 210.0, 220.0, 230.0, 240.0],
        },
        index=dates,
    )

    weekly = aggregate_market_metrics(
        daily, "weekly", requested_metrics=["log_return", "abs_return", "log_volume_change"]
    )

    first_week = weekly.loc[pd.Timestamp("2021-01-08")]
    expected_return = daily.loc[:pd.Timestamp("2021-01-08"), "log_return"].sum()
    assert np.isclose(first_week["log_return"], expected_return)
    assert np.isclose(first_week["abs_return"], abs(expected_return))

    second_week = weekly.loc[pd.Timestamp("2021-01-15")]
    first_volume = daily.loc[:pd.Timestamp("2021-01-08"), "volume"].mean()
    second_volume = daily.loc["2021-01-11":, "volume"].mean()
    assert np.isclose(second_week["log_volume_change"], np.log(second_volume / first_volume))


def test_run_signal_correlation_comparison_weekly_outputs(tmp_path):
    dates = _trading_days(120)
    sentiment = _sentiment_frame(dates)
    records = _evaluated_records(dates)

    eval_path = tmp_path / "evaluated.json"
    eval_path.write_text(json.dumps(records))

    sentiment_path = tmp_path / "sentiment.csv"
    sentiment.to_csv(sentiment_path, index=False)

    rng = np.random.default_rng(17)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, size=len(dates))))
    volume = rng.integers(1_000_000, 5_000_000, size=len(dates))
    market_path = tmp_path / "market.csv"
    pd.DataFrame(
        {"Date": dates.strftime("%Y-%m-%d"), "Close": close, "Volume": volume}
    ).to_csv(market_path, index=False)

    result = run_signal_correlation_comparison(
        evaluated_triplets_path=eval_path,
        sentiment_file=sentiment_path,
        market_files=[str(market_path)],
        max_lags=2,
        aggregation="weekly",
        output_dir=tmp_path / "out",
    )

    assert result["aggregation"] == "weekly"
    summary = result["summary_df"]
    assert len(summary) == len(SIGNAL_LABELS) * 3
    assert set(summary["aggregation"]) == {"weekly"}
    assert summary["n_obs"].min() >= 20

    assert result["summary_path"].name == "signal_correlation_summary_weekly.csv"
    assert result["lag_path"].name == "signal_correlation_by_lag_weekly.csv"
    assert result["signal_path"].name == "signal_weekly_series.csv"
    assert result["plot_path"].name == "signal_correlation_heatmap_weekly.png"
    for path in (
        result["summary_path"],
        result["lag_path"],
        result["signal_path"],
        result["plot_path"],
    ):
        assert Path(path).exists()

    weekly = pd.read_csv(result["signal_path"])
    assert len(weekly) <= len(dates) // 4
    assert list(weekly.columns[:8]) == [
        "date",
        "triplet_count",
        "triplet_article_rate",
        "triplet_rate",
        "triplet_rate_change",
        "mean_sentiment",
        "mean_abs_sentiment",
        "news_volume",
    ]


def test_triplet_rate_change_is_first_difference():
    dates = _trading_days(10)
    sentiment = _sentiment_frame(dates)
    frame = build_daily_signal_frame(_evaluated_records(dates), sentiment, dates)

    # Day 1: (2 + 3)/100 = 0.05, day 2: 1/100, no matched sentences afterwards.
    assert np.isclose(frame.loc[dates[0], "triplet_rate"], 0.05)
    assert np.isclose(frame.loc[dates[1], "triplet_rate"], 0.01)
    assert np.isnan(frame.loc[dates[0], "triplet_rate_change"])
    assert np.isclose(frame.loc[dates[1], "triplet_rate_change"], -0.04)
    assert np.isclose(frame.loc[dates[2], "triplet_rate_change"], -0.01)
    assert np.isclose(frame.loc[dates[3], "triplet_rate_change"], 0.0)

    # Weekly change is taken between aggregated periods, not between days.
    weekly = aggregate_signal_frame(frame, "weekly")
    first_week = weekly.loc[pd.Timestamp("2021-01-08")]
    second_week = weekly.loc[pd.Timestamp("2021-01-15")]
    # (2 + 1 + 3) matched sentences / (5 days x 100 evaluated) = 0.012, then 0.
    assert np.isclose(first_week["triplet_rate"], 0.012)
    assert np.isnan(first_week["triplet_rate_change"])
    assert np.isclose(second_week["triplet_rate"], 0.0)
    assert np.isclose(second_week["triplet_rate_change"], -0.012)


def test_build_daily_signal_frame_triplet_specific_signals():
    dates = _trading_days(10)
    sentiment = _sentiment_frame(dates)
    records = _evaluated_records(dates)
    abs_scores = pd.Series({10: 0.4, 11: 0.6, 12: 0.9})

    triplet1 = build_daily_signal_frame(
        records, sentiment, dates, triplet_rank=1, article_abs_sentiment=abs_scores
    )
    triplet2 = build_daily_signal_frame(
        records, sentiment, dates, triplet_rank=2, article_abs_sentiment=abs_scores
    )
    aggregate = build_daily_signal_frame(records, sentiment, dates)

    # Triplet 1 ("alpha") matches one article on each of the first two days.
    assert triplet1.loc[dates[0], "triplet_count"] == 1
    assert triplet1.loc[dates[1], "triplet_count"] == 1
    assert np.isclose(triplet1.loc[dates[0], "triplet_rate"], 0.02)
    assert np.isclose(triplet1.loc[dates[1], "triplet_rate"], 0.01)

    # Triplet 2 ("beta") matches a single article on the first day only.
    assert triplet2.loc[dates[0], "triplet_count"] == 1
    assert np.isclose(triplet2.loc[dates[0], "triplet_rate"], 0.03)
    assert triplet2.loc[dates[1], "triplet_count"] == 0

    # Mean |compound| of the distinct articles containing the selected triplet.
    assert np.isclose(triplet1.loc[dates[0], TRIPLET_SENTIMENT_SIGNAL], 0.4)
    assert np.isclose(triplet1.loc[dates[1], TRIPLET_SENTIMENT_SIGNAL], 0.6)
    assert np.isnan(triplet1.loc[dates[2], TRIPLET_SENTIMENT_SIGNAL])
    assert np.isclose(triplet2.loc[dates[0], TRIPLET_SENTIMENT_SIGNAL], 0.9)
    assert TRIPLET_SENTIMENT_SIGNAL not in aggregate.columns

    # Aggregate sentiment/volume context is untouched by the triplet selection.
    pd.testing.assert_series_equal(
        triplet1["mean_abs_sentiment"], aggregate["mean_abs_sentiment"]
    )
    pd.testing.assert_series_equal(triplet1["news_volume"], aggregate["news_volume"])

    # Weekly value is the article-weighted mean: (0.4 + 0.6) / 2 = 0.5.
    weekly = aggregate_signal_frame(triplet1, "weekly")
    assert np.isclose(
        weekly.loc[pd.Timestamp("2021-01-08"), TRIPLET_SENTIMENT_SIGNAL], 0.5
    )
    assert np.isnan(weekly.loc[pd.Timestamp("2021-01-15"), TRIPLET_SENTIMENT_SIGNAL])
    assert "_triplet_sentiment_sum" not in weekly.columns
    assert "_sentence_total" not in weekly.columns


def test_signal_label_map_and_triplet_resolution():
    default = signal_label_map("weekly")
    assert set(default) == set(SIGNAL_LABELS)
    assert default["news_volume"] == "Weekly news volume"
    assert TRIPLET_SENTIMENT_SIGNAL not in default

    scoped = signal_label_map("daily", triplet_rank=3)
    assert set(scoped) == set(SIGNAL_LABELS) | {TRIPLET_SENTIMENT_SIGNAL}
    keys = list(scoped)
    assert keys.index(TRIPLET_SENTIMENT_SIGNAL) < keys.index("news_volume")
    assert scoped["triplet_count"] == "Triplet #3 matched articles"
    assert scoped["triplet_rate_change"] == "Change in Triplet #3 occurrence rate"
    assert "Triplet #3" in scoped[TRIPLET_SENTIMENT_SIGNAL]

    records = _evaluated_records(_trading_days(3))
    assert resolve_triplet(records, 1)["triplet_str"] == "alpha"
    assert resolve_triplet(records, 2)["triplet_str"] == "beta"
    with pytest.raises(ValueError):
        resolve_triplet(records, 3)


def test_run_signal_correlation_comparison_triplet_mode(tmp_path, monkeypatch):
    import src.sentiment_analysis as sentiment_module

    dates = _trading_days(60)
    sentiment = _sentiment_frame(dates)
    records = _evaluated_records(dates)

    eval_path = tmp_path / "evaluated.json"
    eval_path.write_text(json.dumps(records))

    sentiment_path = tmp_path / "sentiment.csv"
    sentiment.to_csv(sentiment_path, index=False)

    rng = np.random.default_rng(23)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, size=len(dates))))
    volume = rng.integers(1_000_000, 5_000_000, size=len(dates))
    market_path = tmp_path / "market.csv"
    pd.DataFrame(
        {"Date": dates.strftime("%Y-%m-%d"), "Close": close, "Volume": volume}
    ).to_csv(market_path, index=False)

    def _fake_scores(indices, **kwargs):
        return pd.Series({int(idx): 0.1 * int(idx) for idx in indices})

    monkeypatch.setattr(sentiment_module, "compute_article_abs_sentiment", _fake_scores)

    result = run_signal_correlation_comparison(
        evaluated_triplets_path=eval_path,
        sentiment_file=sentiment_path,
        market_files=[str(market_path)],
        max_lags=2,
        output_dir=tmp_path / "out",
        triplet_rank=2,
    )

    summary = result["summary_df"]
    assert result["triplet_rank"] == 2
    assert result["label_map"] == signal_label_map("daily", 2)
    assert set(summary["signal"]) == set(SIGNAL_LABELS) | {TRIPLET_SENTIMENT_SIGNAL}
    assert len(summary) == len(SIGNAL_LABELS) * 3 + 3

    triplet_labels = summary.loc[
        summary["signal"] == TRIPLET_SENTIMENT_SIGNAL, "signal_label"
    ].unique()
    assert list(triplet_labels) == ["Mean abs sentiment of Triplet #2 articles"]

    signals = pd.read_csv(result["signal_path"])
    assert TRIPLET_SENTIMENT_SIGNAL in signals.columns
    # Article 12 is matched by triplet 2 on the first day: |0.1 * 12| = 1.2.
    assert np.isclose(signals.loc[0, TRIPLET_SENTIMENT_SIGNAL], 1.2)
    assert signals[TRIPLET_SENTIMENT_SIGNAL].notna().sum() == 1

    assert result["plot_path"].exists()
