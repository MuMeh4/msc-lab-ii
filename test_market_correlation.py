from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.market_correlation import (
    align_triplet_counts_to_trading_days,
    check_stationarity,
    compute_cross_correlation,
    compute_financial_metrics,
)


def test_compute_financial_metrics():
    # Sample 4 days of market data
    dates = pd.date_range("2020-01-01", periods=4, freq="D")
    df = pd.DataFrame({
        "date": dates,
        "open": [100.0, 102.0, 101.0, 105.0],
        "high": [105.0, 106.0, 104.0, 108.0],
        "low": [98.0, 100.0, 99.0, 103.0],
        "close": [102.0, 101.0, 105.0, 107.0],
        "volume": [1000, 1200, 1100, 1500],
    })

    metrics_df = compute_financial_metrics(df)

    assert "log_return" in metrics_df.columns
    assert "abs_return" in metrics_df.columns
    assert "sq_return" in metrics_df.columns
    assert "garman_klass_vol" in metrics_df.columns
    assert "log_volume_change" in metrics_df.columns

    # Check length (first row dropped due to shift)
    assert len(metrics_df) == 3

    # Check log return for day 2: ln(101 / 102)
    expected_r1 = np.log(101.0 / 102.0)
    assert np.isclose(metrics_df.loc[0, "log_return"], expected_r1)
    assert np.isclose(metrics_df.loc[0, "abs_return"], abs(expected_r1))
    assert np.isclose(metrics_df.loc[0, "sq_return"], expected_r1 ** 2)

    # Check Garman-Klass volatility proxy calculation
    # GK = sqrt(0.5 * ln(H/L)^2 - (2*ln(2)-1) * ln(C/O)^2)
    h, l, c, o = 106.0, 100.0, 101.0, 102.0
    expected_gk = np.sqrt(0.5 * (np.log(h/l)**2) - (2*np.log(2) - 1) * (np.log(c/o)**2))
    assert np.isclose(metrics_df.loc[0, "garman_klass_vol"], expected_gk)


def test_align_triplet_counts_and_weekend_rollover():
    # Trading days: Friday 2023-01-06 and Monday 2023-01-09
    trading_days = [
        pd.Timestamp("2023-01-06"),
        pd.Timestamp("2023-01-09"),
        pd.Timestamp("2023-01-10"),
    ]

    matches = [
        {"date": "2023-01-06T10:00:00Z"},  # Friday -> should be on Friday
        {"date": "2023-01-07T12:00:00Z"},  # Saturday -> rolls to Monday
        {"date": "2023-01-08T09:00:00Z"},  # Sunday -> rolls to Monday
        {"date": "2023-01-09T08:00:00Z"},  # Monday -> on Monday
        # No occurrences on Tuesday 2023-01-10 -> should be 0
    ]

    counts = align_triplet_counts_to_trading_days(matches, trading_days)

    assert len(counts) == 3
    assert counts.loc[pd.Timestamp("2023-01-06")] == 1
    # Monday has 1 from Saturday + 1 from Sunday + 1 from Monday = 3
    assert counts.loc[pd.Timestamp("2023-01-09")] == 3
    # Tuesday has 0 occurrences
    assert counts.loc[pd.Timestamp("2023-01-10")] == 0


def test_align_triplet_match_rates_with_sentence_totals():
    trading_days = [
        pd.Timestamp("2023-01-06"),
        pd.Timestamp("2023-01-09"),
        pd.Timestamp("2023-01-10"),
    ]

    matches = [
        {"date": "2023-01-06T10:00:00Z", "matches_above_threshold": 2},
        {"date": "2023-01-07T12:00:00Z", "matches_above_threshold": 1},
        {"date": "2023-01-08T09:00:00Z", "matches_above_threshold": 3},
        {"date": "2023-01-09T08:00:00Z", "matches_above_threshold": 0},
    ]
    daily_sentence_totals = {
        "2023-01-06": 10,
        "2023-01-07": 5,
        "2023-01-08": 5,
        "2023-01-09": 10,
    }

    rates = align_triplet_counts_to_trading_days(
        matches,
        trading_days,
        daily_sentence_totals=daily_sentence_totals,
    )

    assert rates.name == "triplet_match_rate"
    assert np.isclose(rates.loc[pd.Timestamp("2023-01-06")], 2 / 10)
    # Weekend accumulates numerator and denominator before dividing:
    # (1 + 3 + 0 matched sentences) / (5 + 5 + 10 evaluated sentences)
    assert np.isclose(rates.loc[pd.Timestamp("2023-01-09")], 4 / 20)
    assert np.isclose(rates.loc[pd.Timestamp("2023-01-10")], 0.0)


def test_align_triplet_match_rates_confirmed_only():
    trading_days = [pd.Timestamp("2023-01-06")]
    matches = [
        {"date": "2023-01-06T10:00:00Z", "matches_above_threshold": 4, "entity_match": False},
    ]

    all_rates = align_triplet_counts_to_trading_days(
        matches,
        trading_days,
        daily_sentence_totals={"2023-01-06": 10},
    )
    confirmed_rates = align_triplet_counts_to_trading_days(
        matches,
        trading_days,
        use_confirmed_only=True,
        daily_sentence_totals={"2023-01-06": 10},
    )

    assert np.isclose(all_rates.loc[pd.Timestamp("2023-01-06")], 0.4)
    assert np.isclose(confirmed_rates.loc[pd.Timestamp("2023-01-06")], 0.0)


def test_stationarity_differencing():
    np.random.seed(42)
    # Heavy trend / random walk (non-stationary)
    n = 200
    non_stat = pd.Series(np.cumsum(np.random.randn(n) + 0.5))

    transformed, res = check_stationarity(non_stat, alpha=0.05, name="Trending")

    # Should detect non-stationarity and apply differencing
    assert res.was_differenced is True
    assert res.is_stationary is True
    assert len(transformed) == n - 1


def test_cross_correlation_predictive_lead():
    # Synthetic test where X leads Y by 2 days (predictive power)
    np.random.seed(42)
    n = 300
    x_raw = np.random.randn(n)
    # y[t] = x[t-2] + small noise
    y_raw = np.zeros(n)
    y_raw[2:] = 0.8 * x_raw[:-2] + 0.2 * np.random.randn(n - 2)

    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    triplet_s = pd.Series(x_raw, index=dates)
    metric_s = pd.Series(y_raw, index=dates)

    res = compute_cross_correlation(
        triplet_series=triplet_s,
        market_metric_series=metric_s,
        target_metric_name="return",
        max_lags=4,
    )

    # Peak lag should be exactly +2
    assert res.peak_lag == 2
    assert res.peak_significant is True
    assert res.peak_correlation > 0.6
    assert "LEAD" in res.lead_lag_interpretation


def test_cross_correlation_market_reactive_lag():
    # Synthetic test where market Y leads news X by 1 day (reactive)
    np.random.seed(42)
    n = 300
    y_raw = np.random.randn(n)
    # x[t] = y[t-1] + noise -> market leads news by 1 day
    x_raw = np.zeros(n)
    x_raw[1:] = 0.8 * y_raw[:-1] + 0.2 * np.random.randn(n - 1)

    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    triplet_s = pd.Series(x_raw, index=dates)
    metric_s = pd.Series(y_raw, index=dates)

    res = compute_cross_correlation(
        triplet_series=triplet_s,
        market_metric_series=metric_s,
        target_metric_name="return",
        max_lags=4,
    )

    # Peak lag should be exactly -1 (meaning market leads triplet)
    assert res.peak_lag == -1
    assert res.peak_significant is True
    assert res.peak_correlation > 0.6
    assert "Market LEADS" in res.lead_lag_interpretation


def test_run_market_cross_correlation_analysis_with_custom_files(tmp_path):
    from src.market_correlation import run_market_cross_correlation_analysis

    # 1. Create a dummy evaluated_triplets.json
    dummy_triplets = [
        {
            "rank": 1,
            "triplet": {"agent": "Fed", "verb": "cut", "patient": "rates"},
            "triplet_str": "Fed cut rates",
            "group_size": 5,
            "matches": [
                {"date": "2021-01-04T10:00:00Z"},
                {"date": "2021-01-05T12:00:00Z"},
                {"date": "2021-01-06T14:00:00Z"},
                {"date": "2021-01-08T16:00:00Z"},
                {"date": "2021-01-09T08:00:00Z"},  # Weekend -> rolls to Monday
            ],
        }
    ]
    eval_json = tmp_path / "evaluated_triplets.json"
    import json
    with open(eval_json, "w") as f:
        json.dump(dummy_triplets, f)

    # 2. Create custom market data CSV
    dates = pd.date_range("2021-01-01", periods=100, freq="B")  # Business days
    np.random.seed(123)
    market_df = pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Open": 100 + np.cumsum(np.random.randn(100)),
        "High": 105 + np.cumsum(np.random.randn(100)),
        "Low": 95 + np.cumsum(np.random.randn(100)),
        "Close": 100 + np.cumsum(np.random.randn(100)),
        "Volume": np.random.randint(1000, 5000, size=100),
    })
    market_csv = tmp_path / "custom_market.csv"
    market_df.to_csv(market_csv, index=False)

    out_dir = tmp_path / "output"
    results = run_market_cross_correlation_analysis(
        evaluated_triplets_path=eval_json,
        market_files=[str(market_csv)],
        max_lags=3,
        output_dir=out_dir,
    )

    assert results["summary_csv"].exists()
    assert results["details_json"].exists()
    assert len(results["summary_df"]) > 0


def test_load_triplet_tickers_config_formats(tmp_path):
    from src.market_correlation import (
        get_tickers_for_triplet,
        load_triplet_tickers_config,
    )
    import json

    # Format 1: List of dicts with 0+ tickers
    cfg_list = [
        {"rank": 1, "tickers": ["SPY", "^TNX"]},
        {"rank": 2, "tickers": ["XLF"]},
        {"rank": 3, "tickers": []},  # 0 tickers
    ]
    path_1 = tmp_path / "cfg1.json"
    with open(path_1, "w") as f:
        json.dump(cfg_list, f)

    map_1 = load_triplet_tickers_config(path_1)
    assert get_tickers_for_triplet(1, "any", map_1) == ["SPY", "^TNX"]
    assert get_tickers_for_triplet(2, "any", map_1) == ["XLF"]
    assert get_tickers_for_triplet(3, "any", map_1) == []  # 0 tickers
    assert get_tickers_for_triplet(4, "any", map_1, fallback_ticker="FALLBACK") == ["FALLBACK"]

    # Format 2: List of lists (rank 1, 2, 3)
    cfg_lists = [["SPY"], [], ["AAPL"]]
    path_2 = tmp_path / "cfg2.json"
    with open(path_2, "w") as f:
        json.dump(cfg_lists, f)

    map_2 = load_triplet_tickers_config(path_2)
    assert get_tickers_for_triplet(1, "any", map_2) == ["SPY"]
    assert get_tickers_for_triplet(2, "any", map_2) == []
    assert get_tickers_for_triplet(3, "any", map_2) == ["AAPL"]

    # Format 3: Dict
    cfg_dict = {"1": ["SPY"], "2": []}
    path_3 = tmp_path / "cfg3.json"
    with open(path_3, "w") as f:
        json.dump(cfg_dict, f)

    map_3 = load_triplet_tickers_config(path_3)
    assert get_tickers_for_triplet(1, "any", map_3) == ["SPY"]
    assert get_tickers_for_triplet(2, "any", map_3) == []


def test_run_analysis_with_triplet_ticker_config(tmp_path):
    from src.market_correlation import run_market_cross_correlation_analysis
    import json

    dummy_triplets = [
        {
            "rank": 1,
            "triplet_str": "Tri One",
            "group_size": 2,
            "matches": [{"date": f"2021-01-{i:02d}T10:00:00Z"} for i in range(4, 25)],
        },
        {
            "rank": 2,
            "triplet_str": "Tri Two",
            "group_size": 3,
            "matches": [{"date": f"2021-01-{i:02d}T10:00:00Z"} for i in range(4, 25)],
        },
    ]
    eval_json = tmp_path / "eval.json"
    with open(eval_json, "w") as f:
        json.dump(dummy_triplets, f)

    # Market CSV
    dates = pd.date_range("2021-01-01", periods=100, freq="B")
    market_df = pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Close": 100 + np.cumsum(np.random.randn(100)),
    })
    market_csv = tmp_path / "market.csv"
    market_df.to_csv(market_csv, index=False)

    # Config: Triplet 1 -> [market_csv], Triplet 2 -> [] (0 tickers)
    ticker_cfg = [
        {"rank": 1, "tickers": [str(market_csv)]},
        {"rank": 2, "tickers": []},
    ]
    cfg_json = tmp_path / "ticker_cfg.json"
    with open(cfg_json, "w") as f:
        json.dump(ticker_cfg, f)

    out_dir = tmp_path / "output_cfg"
    results = run_market_cross_correlation_analysis(
        evaluated_triplets_path=eval_json,
        ticker_config_path=cfg_json,
        max_lags=3,
        output_dir=out_dir,
    )

    summary_df = results["summary_df"]
    # Only Rank 1 and ALL should be in summary_df (Rank 2 was skipped because it had 0 tickers)
    ranks_present = set(summary_df["rank"].tolist())
    assert 1 in ranks_present
    assert 2 not in ranks_present


def test_run_var_analysis_joint_granger_and_irf(tmp_path):
    from src.market_correlation import run_var_analysis
    np.random.seed(42)
    n = 200
    dates = pd.date_range("2021-01-01", periods=n, freq="B")

    # Generate synthetic triplets
    t1_counts = np.random.poisson(lam=2, size=n).astype(float)
    t2_counts = np.random.poisson(lam=1, size=n).astype(float)

    # Returns predicted by past triplet counts (Granger causal relationship)
    returns = np.zeros(n)
    returns[1:] = 0.4 * (t1_counts[:-1] - t1_counts[:-1].mean()) + 0.1 * np.random.randn(n - 1)

    market_df = pd.DataFrame({
        "date": dates,
        "log_return": returns,
        "close": 100 + np.cumsum(returns),
    })

    # Prepare dummy triplets data
    triplets_data = [
        {
            "rank": 1,
            "triplet_str": "Fed cuts rates",
            "group_size": 10,
            "matches": [
                {"date": dates[i].strftime("%Y-%m-%dT10:00:00Z")}
                for i in range(n)
                for _ in range(int(t1_counts[i]))
            ],
        },
        {
            "rank": 2,
            "triplet_str": "Oil prices surge",
            "group_size": 5,
            "matches": [
                {"date": dates[i].strftime("%Y-%m-%dT10:00:00Z")}
                for i in range(n)
                for _ in range(int(t2_counts[i]))
            ],
        },
    ]

    plots_dir = tmp_path / "var_plots"
    var_res = run_var_analysis(
        market_df=market_df,
        triplets_data=triplets_data,
        ticker_name="TEST_SPY",
        target_metric="log_return",
        max_lags=3,
        irf_periods=10,
        alpha=0.05,
        plots_dir=plots_dir,
    )

    assert var_res is not None
    assert var_res.ticker == "TEST_SPY"
    assert var_res.target_metric == "log_return"
    assert var_res.selected_lag >= 1
    assert var_res.n_obs > 150
    assert len(var_res.triplet_names) == 2
    assert var_res.joint_granger_stat >= 0
    assert 0.0 <= var_res.joint_granger_pvalue <= 1.0
    # Because returns were explicitly generated from past t1_counts, joint Granger should be highly significant
    assert var_res.is_joint_significant is True
    assert var_res.joint_granger_pvalue < 0.05

    # Check individual Granger causality
    assert len(var_res.individual_granger) == 2
    t1_gc = next(item for item in var_res.individual_granger if "Fed" in item["triplet_str"])
    assert t1_gc["is_significant"] is True

    # Check IRF plot exists
    assert var_res.irf_plot_path is not None
    assert Path(var_res.irf_plot_path).exists()


def test_run_analysis_with_var_end_to_end(tmp_path):
    from src.market_correlation import run_market_cross_correlation_analysis
    import json
    np.random.seed(42)
    n = 120
    dates = pd.date_range("2021-01-01", periods=n, freq="B")

    dummy_triplets = [
        {
            "rank": 1,
            "triplet_str": "Central bank stimulus",
            "group_size": 5,
            "matches": [{"date": dates[i].strftime("%Y-%m-%dT10:00:00Z")} for i in range(10, 80, 2)],
        },
        {
            "rank": 2,
            "triplet_str": "Employment declines",
            "group_size": 4,
            "matches": [{"date": dates[i].strftime("%Y-%m-%dT10:00:00Z")} for i in range(15, 85, 3)],
        },
    ]
    eval_json = tmp_path / "eval_var.json"
    with open(eval_json, "w") as f:
        json.dump(dummy_triplets, f)

    market_df = pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Open": 100 + np.random.randn(n),
        "High": 102 + np.random.randn(n),
        "Low": 98 + np.random.randn(n),
        "Close": 101 + np.cumsum(np.random.randn(n)),
        "Volume": [10000] * n,
    })
    market_csv = tmp_path / "market_var.csv"
    market_df.to_csv(market_csv, index=False)

    out_dir = tmp_path / "output_var_test"
    results = run_market_cross_correlation_analysis(
        evaluated_triplets_path=eval_json,
        market_files=[str(market_csv)],
        ticker="SPY",
        max_lags=3,
        run_var=True,
        var_max_lags=2,
        var_irf_periods=5,
        output_dir=out_dir,
    )

    assert "var_results" in results
    assert len(results["var_results"]) >= 1
    assert (out_dir / "market_var_summary.csv").exists()
    assert (out_dir / "market_cross_correlation_details.json").exists()


def test_sentiment_computation_and_trading_day_rollover(tmp_path):
    from src.sentiment_analysis import compute_daily_sentiment, align_sentiment_to_trading_days

    # Friday, Saturday, Sunday, Monday
    articles = pd.DataFrame({
        "Date": [
            "2021-01-08 10:00:00+00:00",  # Friday (very positive)
            "2021-01-09 12:00:00+00:00",  # Saturday (very positive)
            "2021-01-10 14:00:00+00:00",  # Sunday (very negative)
            "2021-01-11 08:00:00+00:00",  # Monday (neutral)
        ],
        "Headline": [
            "Company reports phenomenal record profit and soaring dividend growth",
            "Huge rally as economic growth beats all market expectations",
            "Disastrous catastrophic bankruptcy liquidation and crash panic",
            "Company announces normal regular quarterly meeting schedule",
        ],
    })

    out_csv = tmp_path / "daily_sentiment.csv"
    daily = compute_daily_sentiment(articles, output_csv_path=out_csv)

    assert out_csv.exists()
    assert len(daily) == 4
    assert daily["total_articles"].sum() == 4
    assert daily["num_very_positive"].sum() >= 1
    assert daily["num_very_negative"].sum() >= 1
    assert "mean_abs_sentiment" in daily.columns
    assert (daily["mean_abs_sentiment"] >= daily["mean_sentiment"].abs() - 1e-9).all()

    # Test rollover: Friday 2021-01-08 and Monday 2021-01-11
    trading_days = [pd.Timestamp("2021-01-08"), pd.Timestamp("2021-01-11"), pd.Timestamp("2021-01-12")]
    aligned = align_sentiment_to_trading_days(daily, trading_days)

    assert len(aligned) == 3
    # Friday has 1
    fri_row = aligned[aligned["date"] == pd.Timestamp("2021-01-08")].iloc[0]
    assert fri_row["total_articles"] == 1
    # Monday has 3 (Sat + Sun + Mon)
    mon_row = aligned[aligned["date"] == pd.Timestamp("2021-01-11")].iloc[0]
    assert mon_row["total_articles"] == 3
    # Tuesday has 0
    tue_row = aligned[aligned["date"] == pd.Timestamp("2021-01-12")].iloc[0]
    assert tue_row["total_articles"] == 0

    # Mean absolute sentiment rolls up as an article-weighted average too.
    sat_sun_mon = daily[daily["date"].isin(pd.to_datetime([
        "2021-01-09", "2021-01-10", "2021-01-11"
    ]))]
    expected_abs = float(
        (sat_sun_mon["mean_abs_sentiment"] * sat_sun_mon["total_articles"]).sum()
        / sat_sun_mon["total_articles"].sum()
    )
    assert abs(mon_row["mean_abs_sentiment"] - round(expected_abs, 5)) < 1e-9


def test_alignment_drops_news_outside_market_window(tmp_path):
    """Pre-window news must not be dumped onto the first trading day."""
    from src.sentiment_analysis import compute_daily_sentiment, align_sentiment_to_trading_days

    articles = pd.DataFrame({
        "Date": [
            "2006-06-05 10:00:00+00:00",  # long before the ticker's market data
            "2006-06-06 10:00:00+00:00",
            "2021-01-08 10:00:00+00:00",  # Friday, in-window
            "2021-01-09 12:00:00+00:00",  # Saturday, rolls to Monday
        ],
        "Headline": [
            "Ancient market turmoil and crash panic spreads",
            "Old crisis bankruptcy liquidation disaster",
            "Company reports phenomenal record profit and soaring dividend growth",
            "Huge rally as economic growth beats all market expectations",
        ],
    })

    daily = compute_daily_sentiment(articles, output_csv_path=tmp_path / "daily.csv")

    # Market data starts in 2021: everything before is out of window.
    trading_days = [
        pd.Timestamp("2021-01-08"),
        pd.Timestamp("2021-01-11"),
        pd.Timestamp("2021-01-12"),
    ]
    aligned = align_sentiment_to_trading_days(daily, trading_days)

    assert len(aligned) == 3
    fri_row = aligned[aligned["date"] == pd.Timestamp("2021-01-08")].iloc[0]
    mon_row = aligned[aligned["date"] == pd.Timestamp("2021-01-11")].iloc[0]
    # Only the in-window Friday article lands on Friday...
    assert fri_row["total_articles"] == 1
    # ...and Saturday rolls to Monday; the 2006 backlog is dropped entirely.
    assert mon_row["total_articles"] == 1
    assert int(aligned["total_articles"].sum()) == 2


def test_3_way_var_comparison_sentiment_triplets_both(tmp_path):
    from src.market_correlation import run_sentiment_triplet_var_comparison

    np.random.seed(42)
    n = 200
    dates = pd.date_range("2021-01-01", periods=n, freq="B")

    # Generate synthetic triplets
    t1_counts = np.random.poisson(lam=2, size=n).astype(float)
    t2_counts = np.random.poisson(lam=1, size=n).astype(float)

    # Returns
    returns = np.random.randn(n) * 0.01

    market_df = pd.DataFrame({
        "date": dates,
        "log_return": returns,
        "close": 100 + np.cumsum(returns),
    })

    triplets_data = [
        {
            "rank": 1,
            "triplet_str": "Fed cuts rates",
            "group_size": 10,
            "matches": [
                {"date": dates[i].strftime("%Y-%m-%dT10:00:00Z")}
                for i in range(n)
                for _ in range(int(t1_counts[i]))
            ],
        },
        {
            "rank": 2,
            "triplet_str": "Oil prices surge",
            "group_size": 5,
            "matches": [
                {"date": dates[i].strftime("%Y-%m-%dT10:00:00Z")}
                for i in range(n)
                for _ in range(int(t2_counts[i]))
            ],
        },
    ]

    # Daily sentiment
    sentiment_df = pd.DataFrame({
        "date": dates,
        "total_articles": np.random.randint(10, 50, size=n),
        "mean_sentiment": np.random.uniform(-0.5, 0.5, size=n),
        "std_sentiment": np.random.uniform(0.1, 0.3, size=n),
        "num_very_positive": np.random.randint(0, 10, size=n),
        "num_positive": np.random.randint(5, 20, size=n),
        "num_neutral": np.random.randint(5, 20, size=n),
        "num_negative": np.random.randint(0, 10, size=n),
        "num_very_negative": np.random.randint(0, 5, size=n),
        "pos_ratio": np.random.uniform(0.2, 0.6, size=n),
        "neg_ratio": np.random.uniform(0.1, 0.4, size=n),
        "sentiment_spread": np.random.uniform(-0.3, 0.3, size=n),
    })

    plots_dir = tmp_path / "var_comp_plots"
    comp_res = run_sentiment_triplet_var_comparison(
        market_df=market_df,
        triplets_data=triplets_data,
        daily_sentiment_df=sentiment_df,
        ticker_name="SPY_TEST",
        target_metric="log_return",
        max_lags=2,
        irf_periods=5,
        plots_dir=plots_dir,
    )

    assert comp_res is not None
    assert comp_res.ticker == "SPY_TEST"
    assert comp_res.target_metric == "log_return"

    # Check Model 1 (only sentiment)
    assert comp_res.model_only_sentiment.model_name == "Only Sentiment"
    assert comp_res.model_only_sentiment.selected_lag >= 1
    assert comp_res.model_only_sentiment.irf_plot_path is not None
    assert Path(comp_res.model_only_sentiment.irf_plot_path).exists()

    # Check Model 2 (only triplets)
    assert comp_res.model_only_triplets.model_name == "Only Triplets"
    assert comp_res.model_only_triplets.selected_lag >= 1
    assert comp_res.model_only_triplets.irf_plot_path is not None
    assert Path(comp_res.model_only_triplets.irf_plot_path).exists()

    # Check Model 3 (both)
    assert comp_res.model_both.model_name == "Both (Triplets + Sentiment)"
    assert comp_res.model_both.selected_lag >= 1
    assert comp_res.model_both.triplets_granger_pvalue is not None
    assert comp_res.model_both.sentiment_granger_pvalue is not None
    assert comp_res.model_both.irf_plot_path is not None
    assert Path(comp_res.model_both.irf_plot_path).exists()


def test_varx_model_math_and_block_exogeneity():
    from src.market_correlation import VARXModel
    np.random.seed(42)
    n = 150
    dates = pd.date_range("2021-01-01", periods=n, freq="B")

    # Exogenous news driver x
    x = np.random.randn(n)
    # Endogenous y explained by past y and past x
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 0.3 * y[t-1] + 0.5 * x[t-1] + 0.1 * np.random.randn()

    endog_s = pd.Series(y, index=dates, name="return")
    exog_dict = {
        "x_driver": pd.Series(x, index=dates),
        "x_noise": pd.Series(np.random.randn(n), index=dates),
    }

    varx = VARXModel(endog_s, exog_dict)
    varx.fit(p=2)

    # In VARX with 1 endog and 2 exog with p=2:
    # k = 1 (const) + 2 (y lags) + 4 (exog lags) = 7 parameters
    assert varx.k_params == 7
    assert varx.nobs == n - 2
    assert varx.aic < 0

    # Block test on x_driver should be highly significant
    f_stat, p_val, df = varx.test_block_exogeneity(["x_driver"])
    assert f_stat > 10.0
    assert p_val < 0.001

    # Block test on pure noise should be non-significant
    f_noise, p_noise, _ = varx.test_block_exogeneity(["x_noise"])
    assert p_noise > 0.05

    # IRF simulation
    irf, lower, upper = varx.compute_irf("x_driver", periods=5)
    assert len(irf) == 6
    # Impact at horizon 1 should match beta_1 (~0.5)
    assert np.isclose(irf[1], 0.5, atol=0.2)
