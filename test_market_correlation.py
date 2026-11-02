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
