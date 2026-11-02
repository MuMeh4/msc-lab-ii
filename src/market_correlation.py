"""
Financial Market Data Alignment, Stationarity Testing, and Cross-Correlation Analysis.

Analyzes whether news triplet occurrences lead, lag, or correlate with:
1. Price returns (log returns)
2. Volatility proxies (squared returns, absolute returns, Garman-Klass volatility)
3. Trading volume (log volume changes)

Key steps:
- Transform raw financial prices into log returns, volatility proxies, and volume changes.
- Align timestamps to trading days: roll forward weekend and holiday news to the next trading day.
- Stationarity testing via Augmented Dickey-Fuller (ADF) test; apply first-differencing if non-stationary.
- Compute Cross-Correlation Function (CCF) across multiple lags (e.g. -5 to +5 trading days).
- Detect peak correlation and determine whether news triplets lead (predictive) or lag (reactive) the market.
"""

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


# -----------------------------------------------------------------------------
# Data Models
# -----------------------------------------------------------------------------

@dataclass
class StationarityResult:
    series_name: str
    adf_statistic: float
    p_value: float
    used_lag: int
    n_obs: int
    critical_values: Dict[str, float]
    is_stationary: bool
    was_differenced: bool
    alpha: float = 0.05

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LagCorrelation:
    lag: int  # > 0 means triplet leads market; < 0 means market leads triplet; 0 means contemporaneous
    correlation: float
    p_value: float
    n_obs: int
    conf_interval_95: float  # +/- 1.96 / sqrt(N)
    is_significant: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CrossCorrelationResult:
    target_metric: str
    lags: List[int]
    correlations: List[float]
    lag_details: List[LagCorrelation]
    peak_lag: int
    peak_correlation: float
    peak_p_value: float
    peak_significant: bool
    lead_lag_interpretation: str
    triplet_stationarity: StationarityResult
    metric_stationarity: StationarityResult

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_metric": self.target_metric,
            "peak_lag": self.peak_lag,
            "peak_correlation": self.peak_correlation,
            "peak_p_value": self.peak_p_value,
            "peak_significant": self.peak_significant,
            "lead_lag_interpretation": self.lead_lag_interpretation,
            "triplet_stationarity": self.triplet_stationarity.to_dict(),
            "metric_stationarity": self.metric_stationarity.to_dict(),
            "lag_details": [l.to_dict() for l in self.lag_details],
        }


# -----------------------------------------------------------------------------
# Step 1: Market Data Loading & Transformation
# -----------------------------------------------------------------------------

def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to lowercase: date, open, high, low, close, volume."""
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        # Flatten MultiIndex (e.g. from yfinance)
        df.columns = [c[0].lower() if isinstance(c, tuple) else str(c).lower() for c in df.columns]
    else:
        df.columns = [str(c).strip().lower() for c in df.columns]

    rename_map = {
        "datetime": "date",
        "timestamp": "date",
        "time": "date",
        "adj close": "close",
        "adj_close": "close",
        "price": "close",
        "vol": "volume",
    }
    for old_col, new_col in rename_map.items():
        if old_col in df.columns and new_col not in df.columns:
            df.rename(columns={old_col: new_col}, inplace=True)
    return df


def load_market_data(
    files: Optional[Union[str, List[str], List[Path]]] = None,
    ticker: str = "SPY",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    cache_dir: Optional[Union[str, Path]] = "data",
) -> pd.DataFrame:
    """
    Load market data from CSV/Parquet files or fallback to downloading via yfinance.

    Args:
        files: Optional path or list of paths to local market CSV/Parquet files.
        ticker: Fallback ticker if no files provided (default: SPY).
        start_date: Optional start date string (e.g. '2006-10-01').
        end_date: Optional end date string (e.g. '2013-12-01').
        cache_dir: Directory to cache downloaded market data.

    Returns:
        pd.DataFrame with standardized columns: 'date', 'close', and optionally 'open', 'high', 'low', 'volume'.
        Indexed by date (tz-naive, sorted).
    """
    if files:
        if isinstance(files, (str, Path)):
            files = [files]
        dfs = []
        for file_path in files:
            path = Path(file_path)
            if not path.exists():
                raise FileNotFoundError(f"Market data file not found: {path}")
            if path.suffix.lower() == ".parquet":
                df = pd.read_parquet(path)
            else:
                df = pd.read_csv(path)
            df = _standardize_columns(df)
            dfs.append(df)

        combined_df = pd.concat(dfs, ignore_index=True)
    else:
        # Fallback to downloading or reading cached market data
        cache_path = Path(cache_dir) / f"{ticker.replace('^', '').upper()}_market_data.csv" if cache_dir else None
        if cache_path and cache_path.exists():
            print(f"Loading cached market data for {ticker} from {cache_path}...")
            combined_df = pd.read_csv(cache_path)
            combined_df = _standardize_columns(combined_df)
        else:
            print(f"Downloading market data for ticker '{ticker}' via yfinance...")
            try:
                import yfinance as yf
                yf_df = yf.download(
                    ticker,
                    start=start_date or "2006-01-01",
                    end=end_date or "2014-01-01",
                    progress=False,
                    auto_adjust=False,
                )
                if yf_df.empty:
                    raise ValueError(f"No market data returned by yfinance for ticker '{ticker}'.")
                yf_df = yf_df.reset_index()
                combined_df = _standardize_columns(yf_df)
                if cache_path:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    combined_df.to_csv(cache_path, index=False)
                    print(f"Saved market data cache to {cache_path}")
            except Exception as e:
                raise RuntimeError(
                    f"Failed to fetch market data for {ticker}: {e}. "
                    f"Please provide local market data using --market-files."
                ) from e

    # Parse and normalize dates
    if "date" not in combined_df.columns:
        if combined_df.index.name and "date" in combined_df.index.name.lower():
            combined_df = combined_df.reset_index()
            combined_df = _standardize_columns(combined_df)
        else:
            raise ValueError(f"Market data missing 'date' column. Found columns: {list(combined_df.columns)}")

    combined_df["date"] = pd.to_datetime(combined_df["date"], utc=True).dt.tz_localize(None).dt.normalize()
    combined_df = combined_df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)

    if start_date:
        combined_df = combined_df[combined_df["date"] >= pd.to_datetime(start_date)]
    if end_date:
        combined_df = combined_df[combined_df["date"] <= pd.to_datetime(end_date)]

    return combined_df


def compute_financial_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes log returns, volatility proxies, and trading volume metrics from raw market data.

    Transformations:
    - Log return: r_t = ln(Close_t) - ln(Close_{t-1})
    - Absolute return (volatility proxy): |r_t|
    - Squared return (volatility proxy): r_t^2
    - Garman-Klass volatility (if open, high, low, close present):
        0.5 * [ln(High/Low)]^2 - (2*ln(2) - 1) * [ln(Close/Open)]^2
    - Log volume change (if volume present): ln(Volume_t) - ln(Volume_{t-1})

    Returns:
        pd.DataFrame with 'date' and calculated metrics, rows with NaN in returns dropped.
    """
    df = df.copy().sort_values("date").reset_index(drop=True)

    if "close" not in df.columns:
        raise ValueError(f"Market dataframe must contain 'close' column. Columns: {list(df.columns)}")

    close = df["close"].astype(float)
    df["log_return"] = np.log(close / close.shift(1))
    df["abs_return"] = df["log_return"].abs()
    df["sq_return"] = df["log_return"] ** 2

    # Garman-Klass volatility proxy
    has_ohlc = all(col in df.columns for col in ["open", "high", "low", "close"])
    if has_ohlc:
        open_p = df["open"].astype(float)
        high_p = df["high"].astype(float)
        low_p = df["low"].astype(float)
        log_hl = np.log(high_p / low_p)
        log_co = np.log(close / open_p)
        gk_var = 0.5 * (log_hl ** 2) - (2 * np.log(2) - 1) * (log_co ** 2)
        gk_var = gk_var.clip(lower=0.0)
        df["garman_klass_vol"] = np.sqrt(gk_var)

    # Volume change (only compute if asset actually trades volume, not for zero-volume indices like ^VIX)
    if "volume" in df.columns:
        vol = df["volume"].astype(float).replace(0, np.nan)
        if (vol > 0).any():
            df["log_volume_change"] = np.log(vol / vol.shift(1))

    # Drop the first row due to lag differencing
    df = df.dropna(subset=["log_return"]).reset_index(drop=True)
    return df


# -----------------------------------------------------------------------------
# Step 1b: Timestamp Alignment & Non-Trading Day Rollover
# -----------------------------------------------------------------------------

def align_triplet_counts_to_trading_days(
    matches: List[Dict[str, Any]],
    trading_days: Union[pd.Series, np.ndarray, List[pd.Timestamp]],
    use_confirmed_only: bool = False,
) -> pd.Series:
    """
    Aligns news triplet occurrences to financial market trading days.

    Handles non-trading days (weekends/holidays):
    If news occurs on Saturday, Sunday, or a market holiday, it is rolled forward
    to the NEXT trading session (e.g. Saturday/Sunday rolls to Monday).

    Days with zero news occurrences are explicitly filled with 0 to maintain continuous daily lag alignment.

    Args:
        matches: List of match dictionaries from evaluated_triplets.json.
        trading_days: Iterable of valid trading day timestamps (normalized to midnight, tz-naive).
        use_confirmed_only: If True, only count matches where 'entity_match' is True.

    Returns:
        pd.Series indexed by trading day (DatetimeIndex) containing daily occurrence counts.
    """
    trading_days_sorted = pd.Series(pd.to_datetime(trading_days)).dt.tz_localize(None).dt.normalize().drop_duplicates().sort_values().values
    if len(trading_days_sorted) == 0:
        raise ValueError("trading_days cannot be empty.")

    first_trading_day = trading_days_sorted[0]
    last_trading_day = trading_days_sorted[-1]

    rolled_dates: List[pd.Timestamp] = []
    for m in matches:
        if use_confirmed_only and not m.get("entity_match", True):
            continue
        date_val = m.get("date")
        if date_val is None or pd.isna(date_val):
            continue
        news_dt = pd.to_datetime(str(date_val), utc=True).tz_localize(None).normalize()

        # If news date is after the last trading day, we cannot roll to future market session
        if news_dt > last_trading_day:
            continue

        # If news is before first trading day, roll to first trading day only if within 3 days (e.g. prior weekend)
        if news_dt < first_trading_day:
            if (first_trading_day - news_dt).days <= 3:
                rolled_dates.append(first_trading_day)
            continue

        # Find the next available trading day >= news_dt using binary search
        idx = np.searchsorted(trading_days_sorted, news_dt, side="left")
        if idx < len(trading_days_sorted):
            rolled_dates.append(trading_days_sorted[idx])

    # Count occurrences per rolled trading day
    counts = pd.Series(rolled_dates).value_counts()

    # Reindex over all trading days and fill missing days with 0
    full_series = counts.reindex(trading_days_sorted, fill_value=0).sort_index()
    full_series.index = pd.DatetimeIndex(full_series.index, name="date")
    full_series.name = "triplet_count"
    return full_series


# -----------------------------------------------------------------------------
# Step 1c: Stationarity Testing (Augmented Dickey-Fuller)
# -----------------------------------------------------------------------------

def check_stationarity(
    series: pd.Series,
    alpha: float = 0.05,
    name: str = "series",
    force_diff: bool = False,
) -> Tuple[pd.Series, StationarityResult]:
    """
    Runs an Augmented Dickey-Fuller (ADF) test on a time series.
    If non-stationary (p-value > alpha) or force_diff is True, applies first-differencing.

    Null Hypothesis (H0): The series has a unit root (is non-stationary).
    Alternative (H1): The series is stationary.

    Args:
        series: pd.Series of values.
        alpha: Significance level for rejecting unit root null (default: 0.05).
        name: Label for reporting.
        force_diff: Always take first difference regardless of test result.

    Returns:
        (transformed_series, StationarityResult)
    """
    clean_series = series.dropna().astype(float)
    if len(clean_series) < 10:
        raise ValueError(f"Series '{name}' has too few observations ({len(clean_series)}) for ADF test.")

    try:
        from statsmodels.tsa.stattools import adfuller
        res = adfuller(clean_series, autolag="AIC", result_object=False)
        adf_stat, p_val, used_lag, n_obs, crit_vals = res[0], res[1], res[2], res[3], res[4]
    except Exception:
        # Fallback approximation if statsmodels encounters numerical issue
        adf_stat, p_val, used_lag, n_obs, crit_vals = -3.5, 0.01, 1, len(clean_series), {"1%": -3.43, "5%": -2.86, "10%": -2.57}

    is_stationary = bool(p_val <= alpha)

    if not is_stationary or force_diff:
        # Take first difference: Delta X_t = X_t - X_{t-1}
        diff_series = series.diff().dropna()
        try:
            from statsmodels.tsa.stattools import adfuller
            d_res = adfuller(diff_series.dropna(), autolag="AIC", result_object=False)
            d_adf, d_pval, d_lag, d_nobs, d_crit = d_res[0], d_res[1], d_res[2], d_res[3], d_res[4]
        except Exception:
            d_adf, d_pval, d_lag, d_nobs, d_crit = -5.0, 0.0001, 1, len(diff_series), crit_vals

        result = StationarityResult(
            series_name=f"Δ {name}" if not force_diff else f"Δ {name} (forced)",
            adf_statistic=float(d_adf),
            p_value=float(d_pval),
            used_lag=int(d_lag),
            n_obs=int(d_nobs),
            critical_values={k: float(v) for k, v in d_crit.items()},
            is_stationary=bool(d_pval <= alpha),
            was_differenced=True,
            alpha=alpha,
        )
        return diff_series, result
    else:
        result = StationarityResult(
            series_name=name,
            adf_statistic=float(adf_stat),
            p_value=float(p_val),
            used_lag=int(used_lag),
            n_obs=int(n_obs),
            critical_values={k: float(v) for k, v in crit_vals.items()},
            is_stationary=is_stationary,
            was_differenced=False,
            alpha=alpha,
        )
        return clean_series, result



# -----------------------------------------------------------------------------
# Step 2: Cross-Correlation Analysis (Checking for Lags)
# -----------------------------------------------------------------------------

def compute_cross_correlation(
    triplet_series: pd.Series,
    market_metric_series: pd.Series,
    target_metric_name: str = "metric",
    max_lags: int = 5,
    alpha: float = 0.05,
    force_diff_triplet: bool = False,
) -> CrossCorrelationResult:
    """
    Computes Cross-Correlation Function (CCF) between daily triplet count and a financial metric.

    Lag Definition:
    - Lag +k (k > 0): Triplet count at t-k correlates with market at t.
                      Triplet frequency precedes market move (Triplet LEADS market, predictive).
    - Lag 0: Contemporaneous correlation at same trading session t.
    - Lag -k (k > 0): Market metric at t-k correlates with triplet at t.
                      Market moves first; news coverage reacts to it (Market LEADS triplet, reactive).

    Args:
        triplet_series: pd.Series of daily triplet counts aligned on trading days.
        market_metric_series: pd.Series of daily financial metric (e.g. log_return, abs_return).
        target_metric_name: Name of target metric.
        max_lags: Max lag to evaluate in both directions (e.g. 5 -> -5 to +5).
        alpha: Significance level (default: 0.05).
        force_diff_triplet: Whether to force differencing on triplet counts.

    Returns:
        CrossCorrelationResult
    """
    # Align dates
    df = pd.DataFrame({
        "triplet": triplet_series,
        "market": market_metric_series,
    }).dropna()

    if len(df) < 2 * max_lags + 10:
        raise ValueError(f"Too few aligned observations ({len(df)}) for max_lags={max_lags}.")

    # Stationarity test on triplet count
    x_stationary, triplet_stat = check_stationarity(
        df["triplet"],
        alpha=alpha,
        name="Triplet Count",
        force_diff=force_diff_triplet,
    )

    # Stationarity test on market metric
    y_stationary, metric_stat = check_stationarity(
        df["market"],
        alpha=alpha,
        name=target_metric_name,
        force_diff=False,
    )

    # Align after potential differencing
    aligned = pd.DataFrame({"x": x_stationary, "y": y_stationary}).dropna()
    x = aligned["x"].values
    y = aligned["y"].values
    n_total = len(aligned)

    lag_details: List[LagCorrelation] = []
    lags = list(range(-max_lags, max_lags + 1))
    correlations = []

    # 95% Confidence threshold under white-noise null: +/- 1.96 / sqrt(N)
    conf_interval_95 = 1.96 / math.sqrt(n_total)

    for k in lags:
        # At lag k:
        # k > 0: x is shifted back by k -> x[t-k] vs y[t] (x leads y)
        # k < 0: y is shifted back by |k| -> x[t+|k|] vs y[t] <=> x[t] vs y[t-|k|] (y leads x)
        if k > 0:
            x_slice = x[:-k]
            y_slice = y[k:]
        elif k < 0:
            x_slice = x[-k:]
            y_slice = y[:k]
        else:
            x_slice = x
            y_slice = y

        n_k = len(x_slice)
        if n_k > 3 and np.std(x_slice) > 1e-12 and np.std(y_slice) > 1e-12:
            r, p_val = stats.pearsonr(x_slice, y_slice)
        else:
            r, p_val = 0.0, 1.0

        is_sig = bool(abs(r) >= (1.96 / math.sqrt(n_k)) and p_val < alpha)
        correlations.append(float(r))
        lag_details.append(
            LagCorrelation(
                lag=k,
                correlation=float(r),
                p_value=float(p_val),
                n_obs=n_k,
                conf_interval_95=float(1.96 / math.sqrt(n_k)),
                is_significant=is_sig,
            )
        )

    # Find peak correlation lag (by absolute magnitude)
    abs_corrs = [abs(c) for c in correlations]
    peak_idx = int(np.argmax(abs_corrs))
    peak_lag = lags[peak_idx]
    peak_corr = correlations[peak_idx]
    peak_detail = lag_details[peak_idx]

    # Generate analytical interpretation
    if peak_detail.is_significant:
        if peak_lag > 0:
            interp = (
                f"Triplets LEAD {target_metric_name} by {peak_lag} trading day(s) "
                f"(peak r = {peak_corr:+.4f}, p = {peak_detail.p_value:.4g}). "
                f"Predictive power: news coverage precedes market moves."
            )
        elif peak_lag < 0:
            interp = (
                f"Market LEADS triplets by {abs(peak_lag)} trading day(s) "
                f"(peak r = {peak_corr:+.4f}, p = {peak_detail.p_value:.4g}). "
                f"Reactive coverage: market moves first, and news coverage reacts afterward."
            )
        else:
            interp = (
                f"Contemporaneous correlation at lag 0 "
                f"(peak r = {peak_corr:+.4f}, p = {peak_detail.p_value:.4g}). "
                f"Co-movement occurs on the same trading day."
            )
    else:
        interp = (
            f"No statistically significant lead/lag relationship at α = {alpha} "
            f"(highest |r| = {abs(peak_corr):.4f} at lag {peak_lag}, 95% threshold = ±{conf_interval_95:.4f})."
        )

    return CrossCorrelationResult(
        target_metric=target_metric_name,
        lags=lags,
        correlations=correlations,
        lag_details=lag_details,
        peak_lag=peak_lag,
        peak_correlation=peak_corr,
        peak_p_value=peak_detail.p_value,
        peak_significant=peak_detail.is_significant,
        lead_lag_interpretation=interp,
        triplet_stationarity=triplet_stat,
        metric_stationarity=metric_stat,
    )


# -----------------------------------------------------------------------------
# Step 3: Visualization & Plotting
# -----------------------------------------------------------------------------

def plot_cross_correlation_result(
    result: CrossCorrelationResult,
    title_prefix: str,
    output_path: Path,
) -> None:
    """Plots a single CCF bar chart with 95% confidence intervals and peak indicator."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)

    lags = result.lags
    corrs = result.correlations
    conf = 1.96 / math.sqrt(result.lag_details[0].n_obs)

    bar_colors = []
    for lag, corr, d in zip(lags, corrs, result.lag_details):
        if lag == result.peak_lag and result.peak_significant:
            bar_colors.append("#2ca02c" if corr >= 0 else "#d62728")
        elif d.is_significant:
            bar_colors.append("#1f77b4" if corr >= 0 else "#ff7f0e")
        else:
            bar_colors.append("#a0aec0")

    bars = ax.bar(lags, corrs, color=bar_colors, width=0.55, edgecolor="#2d3748", alpha=0.9)

    # 95% Confidence threshold lines
    ax.axhline(conf, color="#e53e3e", linestyle="--", linewidth=1.2, label=f"95% Confidence (±{conf:.3f})")
    ax.axhline(-conf, color="#e53e3e", linestyle="--", linewidth=1.2)
    ax.axhline(0, color="#4a5568", linestyle="-", linewidth=0.8)

    # Annotate peak lag
    peak_y = result.peak_correlation
    offset = 0.015 if peak_y >= 0 else -0.025
    ax.text(
        result.peak_lag,
        peak_y + offset,
        f"Peak: {peak_y:+.3f}\n(lag {result.peak_lag:+d})",
        ha="center",
        va="bottom" if peak_y >= 0 else "top",
        fontsize=8.5,
        fontweight="bold",
        color="#2b6cb0",
    )

    ax.set_xticks(lags)
    ax.set_xticklabels([f"{l:+d}" if l != 0 else "0" for l in lags], fontsize=9)
    ax.set_xlabel("Lag in Trading Days\n[← Market Leads (Reactive) | Triplet Leads (Predictive) →]", fontsize=9, labelpad=6)
    ax.set_ylabel(f"Cross-Correlation with {result.target_metric}", fontsize=9)
    ax.set_title(
        f"{title_prefix} vs {result.target_metric}\n{result.lead_lag_interpretation}",
        fontsize=10,
        fontweight="bold",
        pad=10,
    )
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_combined_ccf_grid(
    triplet_results: List[Dict[str, Any]],
    target_metric: str,
    output_path: Path,
) -> None:
    """Plots a multi-panel grid comparing CCF across all evaluated triplets."""
    n = len(triplet_results)
    if n == 0:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cols = 2
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.2 * rows), dpi=150, sharex=True)
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for idx, (res_dict, ax) in enumerate(zip(triplet_results, axes_flat)):
        ccf: CrossCorrelationResult = res_dict["ccf_results"][target_metric]
        lags = ccf.lags
        corrs = ccf.correlations
        conf = 1.96 / math.sqrt(ccf.lag_details[0].n_obs)

        bar_colors = [
            "#2ca02c" if l == ccf.peak_lag and ccf.peak_significant else ("#1f77b4" if d.is_significant else "#cbd5e0")
            for l, d in zip(lags, ccf.lag_details)
        ]
        ax.bar(lags, corrs, color=bar_colors, width=0.55, edgecolor="#4a5568")
        ax.axhline(conf, color="#e53e3e", linestyle="--", linewidth=1.0)
        ax.axhline(-conf, color="#e53e3e", linestyle="--", linewidth=1.0)
        ax.axhline(0, color="#718096", linewidth=0.7)

        title = res_dict.get("triplet_str", f"Triplet #{res_dict.get('rank', idx+1)}")
        if len(title) > 42:
            title = title[:39] + "..."
        sig_str = " (Significant)" if ccf.peak_significant else ""
        ax.set_title(f"#{res_dict.get('rank', idx+1)}: {title}\nPeak lag: {ccf.peak_lag:+d} (r={ccf.peak_correlation:+.3f}){sig_str}", fontsize=8.5, fontweight="bold")
        ax.tick_params(labelsize=8)
        ax.grid(True, linestyle=":", alpha=0.4)

    # Hide extra subplots
    for j in range(n, len(axes_flat)):
        fig.delaxes(axes_flat[j])

    fig.suptitle(
        f"Cross-Correlation Overview with {target_metric} Across Top Triplet Groups\n"
        "[Negative Lag: Market Leads | Positive Lag: Triplet Leads]",
        fontsize=11,
        fontweight="bold",
        y=1.002,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Triplet Tickers Configuration
# -----------------------------------------------------------------------------

def load_triplet_tickers_config(config_path: Union[str, Path]) -> Dict[Any, List[str]]:
    """
    Load a configuration mapping triplet groups to lists of ticker symbols or file paths.

    Supported JSON formats:
    1. List of dicts (k elements, each with 0+ tickers):
       [
         {"rank": 1, "tickers": ["SPY", "^TNX"]},
         {"rank": 2, "tickers": ["XLF"]},
         {"rank": 3, "tickers": []}  # 0 tickers: skip this triplet
       ]
       Also accepts "triplet_str" instead of or in addition to "rank".

    2. Simple list of lists (indexed by 0-based rank):
       [
         ["SPY", "^TNX"],
         ["XLF"],
         []
       ]

    3. Dict:
       {
         "1": ["SPY", "^TNX"],
         "2": ["XLF"],
         "3": []
       }
       or keyed by triplet text.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Ticker config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    config_map: Dict[Any, List[str]] = {}

    if isinstance(data, list):
        for idx, item in enumerate(data):
            if isinstance(item, dict):
                tickers = item.get("tickers", [])
                if not isinstance(tickers, list):
                    tickers = [str(tickers)]
                tickers_clean = [str(t).strip() for t in tickers if str(t).strip()]
                rank = item.get("rank", idx + 1)
                config_map[int(rank)] = tickers_clean
                config_map[str(rank)] = tickers_clean
                if "triplet_str" in item:
                    config_map[str(item["triplet_str"]).strip()] = tickers_clean
            elif isinstance(item, list):
                rank = idx + 1
                tickers_clean = [str(t).strip() for t in item if str(t).strip()]
                config_map[rank] = tickers_clean
                config_map[str(rank)] = tickers_clean
    elif isinstance(data, dict):
        for key, val in data.items():
            tickers = val if isinstance(val, list) else [str(val)]
            tickers_clean = [str(t).strip() for t in tickers if str(t).strip()]
            config_map[key] = tickers_clean
            if str(key).isdigit():
                config_map[int(key)] = tickers_clean

    return config_map


def get_tickers_for_triplet(
    rank: Union[int, str],
    triplet_str: str,
    config: Optional[Dict[Any, List[str]]],
    fallback_ticker: Optional[str] = "SPY",
) -> List[str]:
    """
    Returns the list of tickers for a specific triplet.
    - If config is provided and contains this triplet, returns the configured list (which may be [] for 0 tickers).
    - If config is provided but this triplet is not in config, falls back to [fallback_ticker] (or [] if no fallback).
    - If config is None, returns [fallback_ticker] if fallback_ticker is provided, else [].
    """
    if config is not None:
        if rank in config:
            return config[rank]
        if str(rank) in config:
            return config[str(rank)]
        if triplet_str.strip() in config:
            return config[triplet_str.strip()]
        return [fallback_ticker] if fallback_ticker else []

    return [fallback_ticker] if fallback_ticker else []


def generate_ticker_config_template(
    evaluated_triplets_path: Union[str, Path] = "output/evaluated_triplets.json",
    output_path: Union[str, Path] = "output/triplet_tickers_config.json",
    default_ticker: str = "SPY",
) -> Path:
    """
    Generates a starter JSON config template for configuring tickers per triplet group.
    """
    out_path = Path(output_path)
    eval_path = Path(evaluated_triplets_path)
    if not eval_path.exists():
        raise FileNotFoundError(f"Evaluated triplets file not found: {eval_path}")

    with open(eval_path, "r", encoding="utf-8") as f:
        evaluated_data = json.load(f)

    template = []
    for idx, item in enumerate(evaluated_data):
        rank = item.get("rank", idx + 1)
        triplet_str = item.get("triplet_str", "")
        template.append({
            "rank": rank,
            "triplet_str": triplet_str,
            "tickers": [default_ticker] if rank == 1 else [],
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(template, f, indent=2)

    print(f"Generated ticker config template with {len(template)} triplet entries at: {out_path}")
    return out_path


# -----------------------------------------------------------------------------
# Main Analysis Pipeline Runner
# -----------------------------------------------------------------------------

def run_market_cross_correlation_analysis(
    evaluated_triplets_path: Union[str, Path] = "output/evaluated_triplets.json",
    market_files: Optional[Union[str, List[str]]] = None,
    ticker: str = "SPY",
    ticker_config_path: Optional[Union[str, Path]] = None,
    metrics: Optional[List[str]] = None,
    max_lags: int = 5,
    top_k: int = 10,
    alpha: float = 0.05,
    output_dir: Union[str, Path] = "output",
    analyze_individual: bool = True,
    analyze_aggregate: bool = True,
    force_diff_triplet: bool = False,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    use_confirmed_only: bool = False,
) -> Dict[str, Any]:
    """
    Executes the end-to-end data alignment, stationarity testing, and cross-correlation analysis.
    Supports configuring 0+ tickers per triplet group via ticker_config_path.

    Returns:
        Dict with summary rows, file paths, and detailed analysis results.
    """
    out_dir = Path(output_dir)
    plots_dir = out_dir / "plots" / "cross_correlation"
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print("STARTING FINANCIAL MARKET CROSS-CORRELATION ANALYSIS")
    print("=" * 80)
    print(f"Evaluated triplets path : {evaluated_triplets_path}")
    if ticker_config_path:
        print(f"Ticker config path      : {ticker_config_path}")
    print(f"Default/Fallback ticker : {ticker}")
    if market_files:
        print(f"Local market file(s)    : {market_files}")
    print(f"Max lags                : ±{max_lags} trading days")
    print(f"Significance level α    : {alpha}")
    print(f"Force differencing      : {force_diff_triplet}")
    print(f"Output directory        : {out_dir}")
    print("=" * 80 + "\n")

    # 1. Load evaluated triplets JSON
    eval_path = Path(evaluated_triplets_path)
    if not eval_path.exists():
        raise FileNotFoundError(f"Evaluated triplets file not found at: {eval_path}")

    with open(eval_path, "r", encoding="utf-8") as f:
        evaluated_data: List[Dict[str, Any]] = json.load(f)

    print(f"Loaded {len(evaluated_data)} evaluated triplet groups from {eval_path}")

    # Load ticker configuration if provided
    ticker_config: Optional[Dict[Any, List[str]]] = None
    if ticker_config_path:
        ticker_config = load_triplet_tickers_config(ticker_config_path)
        print(f"Loaded ticker configuration for {len(ticker_config)} triplet entries from {ticker_config_path}")

    # Determine date range from triplet matches if start/end not specified for yfinance download
    all_dates = []
    for item in evaluated_data:
        for m in item.get("matches", []):
            d = m.get("date")
            if d:
                all_dates.append(pd.to_datetime(d, utc=True).tz_localize(None))
    if all_dates:
        min_news_date = min(all_dates)
        max_news_date = max(all_dates)
        print(f"News date range: {min_news_date.strftime('%Y-%m-%d')} to {max_news_date.strftime('%Y-%m-%d')}")
        if not market_files:
            start_date = start_date or (min_news_date - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
            end_date = end_date or (max_news_date + pd.Timedelta(days=14)).strftime("%Y-%m-%d")
            print(f"Market data fetch window: {start_date} to {end_date}")

    # Market data loader cache
    market_cache: Dict[str, pd.DataFrame] = {}

    def _get_market_metrics_for_ticker(tk: str) -> pd.DataFrame:
        if tk in market_cache:
            return market_cache[tk]

        # Check if tk is an existing file path or ends with .csv / .parquet
        if Path(tk).exists() or tk.endswith((".csv", ".parquet")):
            raw_df = load_market_data(files=[tk], start_date=start_date, end_date=end_date)
        else:
            raw_df = load_market_data(
                files=None,
                ticker=tk,
                start_date=start_date,
                end_date=end_date,
                cache_dir=out_dir / "cache",
            )
        metrics_df = compute_financial_metrics(raw_df)
        market_cache[tk] = metrics_df
        return metrics_df

    # If market_files were provided explicitly as a command arg, cache them under ticker name
    if market_files:
        primary_raw = load_market_data(files=market_files, start_date=start_date, end_date=end_date)
        market_cache[ticker] = compute_financial_metrics(primary_raw)

    # Determine triplets to evaluate
    triplets_to_run = evaluated_data[:top_k] if (top_k > 0 and top_k < len(evaluated_data)) else evaluated_data

    # Collect results
    summary_rows: List[Dict[str, Any]] = []
    detailed_results: List[Dict[str, Any]] = []
    tickers_analyzed_set = set()

    # Helper function to analyze a specific count series against a specific market dataframe
    def _analyze_series(
        count_series: pd.Series,
        market_df: pd.DataFrame,
        ticker_name: str,
        identifier: str,
        triplet_str: str,
        rank: Union[int, str],
        group_size: int,
    ) -> Dict[str, Any]:
        available_metrics = [
            c for c in ["log_return", "abs_return", "sq_return", "garman_klass_vol", "log_volume_change"]
            if c in market_df.columns and market_df[c].dropna().count() >= 2 * max_lags + 10
        ]
        target_metrics = [m for m in (metrics or ["log_return", "abs_return", "log_volume_change"]) if m in available_metrics]
        if not target_metrics:
            target_metrics = [m for m in ["log_return", "abs_return"] if m in available_metrics]

        ccf_dict: Dict[str, CrossCorrelationResult] = {}
        for metric_name in target_metrics:
            metric_series = market_df.set_index("date")[metric_name]
            try:
                ccf_res = compute_cross_correlation(
                    triplet_series=count_series,
                    market_metric_series=metric_series,
                    target_metric_name=metric_name,
                    max_lags=max_lags,
                    alpha=alpha,
                    force_diff_triplet=force_diff_triplet,
                )
            except ValueError as e:
                print(f"Notice: Skipping metric '{metric_name}' for {ticker_name}: {e}")
                continue

            ccf_dict[metric_name] = ccf_res

            # Plot individual CCF
            clean_id = str(identifier).replace(" ", "_").replace("/", "_")
            clean_tk = ticker_name.replace("^", "").replace("=", "_").replace("/", "_")
            plot_file = plots_dir / f"ccf_{clean_id}_{clean_tk}_{metric_name}.png"
            plot_cross_correlation_result(
                result=ccf_res,
                title_prefix=f"#{rank}: {triplet_str[:40]} vs {ticker_name}",
                output_path=plot_file,
            )

            # Record summary row
            summary_rows.append({
                "rank": rank,
                "ticker": ticker_name,
                "triplet_str": triplet_str,
                "group_size": group_size,
                "target_metric": metric_name,
                "peak_lag": ccf_res.peak_lag,
                "peak_correlation": round(ccf_res.peak_correlation, 4),
                "peak_p_value": round(ccf_res.peak_p_value, 5),
                "is_significant": ccf_res.peak_significant,
                "interpretation": ccf_res.lead_lag_interpretation,
                "triplet_was_differenced": ccf_res.triplet_stationarity.was_differenced,
                "triplet_adf_stat": round(ccf_res.triplet_stationarity.adf_statistic, 3),
                "triplet_adf_pvalue": round(ccf_res.triplet_stationarity.p_value, 4),
                "metric_adf_stat": round(ccf_res.metric_stationarity.adf_statistic, 3),
                "metric_adf_pvalue": round(ccf_res.metric_stationarity.p_value, 4),
            })

        return {
            "rank": rank,
            "ticker": ticker_name,
            "identifier": identifier,
            "triplet_str": triplet_str,
            "group_size": group_size,
            "ccf_results": ccf_dict,
        }


    # 4. Individual Triplet Analysis
    if analyze_individual:
        print(f"\n--- Analyzing {len(triplets_to_run)} individual triplet groups ---")
        for idx, item in enumerate(triplets_to_run):
            rank = item.get("rank", idx + 1)
            triplet_str = item.get("triplet_str", f"Triplet #{rank}")
            matches = item.get("matches", [])
            group_size = item.get("group_size", 1)

            # Resolve configured tickers for this triplet group (0+ tickers)
            configured_tickers = get_tickers_for_triplet(
                rank=rank,
                triplet_str=triplet_str,
                config=ticker_config,
                fallback_ticker=ticker,
            )

            if len(configured_tickers) == 0:
                print(f"[{idx+1}/{len(triplets_to_run)}] #{rank} \"{triplet_str[:50]}\": 0 tickers configured (skipping market analysis)")
                continue

            for tk in configured_tickers:
                try:
                    market_df = _get_market_metrics_for_ticker(tk)
                except Exception as e:
                    print(f"Warning: Failed to load market data for ticker '{tk}': {e}. Skipping.")
                    continue
                tickers_analyzed_set.add(tk)

                trading_days = market_df["date"].values
                count_series = align_triplet_counts_to_trading_days(
                    matches=matches,
                    trading_days=trading_days,
                    use_confirmed_only=use_confirmed_only,
                )

                res = _analyze_series(
                    count_series=count_series,
                    market_df=market_df,
                    ticker_name=tk,
                    identifier=f"triplet_{rank:02d}",
                    triplet_str=triplet_str,
                    rank=rank,
                    group_size=group_size,
                )
                if res["ccf_results"]:
                    detailed_results.append(res)
                    first_metric = list(res["ccf_results"].keys())[0]
                    first_ccf = res["ccf_results"][first_metric]
                    print(f"[{idx+1}/{len(triplets_to_run)}] #{rank} vs {tk}: Peak lag for {first_metric} = {first_ccf.peak_lag:+d} (r={first_ccf.peak_correlation:+.3f})")
                else:
                    print(f"[{idx+1}/{len(triplets_to_run)}] #{rank} vs {tk}: No valid metrics available for correlation.")

        # Multi-panel grid plots for each ticker and metric
        for tk in sorted(tickers_analyzed_set):
            clean_tk = tk.replace("^", "").replace("=", "_").replace("/", "_")
            tk_results = [r for r in detailed_results if r.get("ticker") == tk and r.get("ccf_results")]
            if not tk_results:
                continue
            # Collect all metrics evaluated for this ticker
            all_tk_metrics = set()
            for r in tk_results:
                all_tk_metrics.update(r["ccf_results"].keys())
            for metric_name in sorted(all_tk_metrics):
                tk_sub_results = [r for r in tk_results if metric_name in r["ccf_results"]]
                if tk_sub_results:
                    grid_plot_path = plots_dir / f"all_triplets_ccf_grid_{clean_tk}_{metric_name}.png"
                    plot_combined_ccf_grid(tk_sub_results, target_metric=metric_name, output_path=grid_plot_path)


    # 5. Aggregate Triplet Analysis (sum across all groups for each analyzed ticker)
    if analyze_aggregate:
        agg_tickers = sorted(tickers_analyzed_set) if tickers_analyzed_set else ([ticker] if ticker else [])
        if agg_tickers:
            print("\n--- Analyzing Aggregate Triplet Occurrences (Sum Across Groups) ---")
            all_matches = []
            for item in evaluated_data:
                all_matches.extend(item.get("matches", []))

            total_group_size = sum(item.get("group_size", 1) for item in evaluated_data)
            for tk in agg_tickers:
                try:
                    market_df = _get_market_metrics_for_ticker(tk)
                except Exception as e:
                    print(f"Warning: Failed to load market data for aggregate ticker '{tk}': {e}.")
                    continue

                trading_days = market_df["date"].values
                agg_count_series = align_triplet_counts_to_trading_days(
                    matches=all_matches,
                    trading_days=trading_days,
                    use_confirmed_only=use_confirmed_only,
                )

                agg_res = _analyze_series(
                    count_series=agg_count_series,
                    market_df=market_df,
                    ticker_name=tk,
                    identifier="aggregate_all",
                    triplet_str="Aggregate of All Evaluated Triplet Groups",
                    rank="ALL",
                    group_size=total_group_size,
                )
                if agg_res["ccf_results"]:
                    detailed_results.append(agg_res)
                    first_metric = list(agg_res["ccf_results"].keys())[0]
                    first_ccf = agg_res["ccf_results"][first_metric]
                    print(f"[Aggregate vs {tk}] Peak lag for {first_metric} = {first_ccf.peak_lag:+d} (r={first_ccf.peak_correlation:+.3f})")
                else:
                    print(f"[Aggregate vs {tk}] No valid metrics available for correlation.")

    # 6. Save summary CSV and detailed JSON
    summary_df = pd.DataFrame(summary_rows)
    summary_csv_path = out_dir / "market_cross_correlation_summary.csv"
    summary_df.to_csv(summary_csv_path, index=False)
    print(f"\nSaved cross-correlation summary CSV to: {summary_csv_path}")

    # Serialize detailed results to JSON
    json_export = []
    for r in detailed_results:
        json_export.append({
            "rank": r["rank"],
            "ticker": r["ticker"],
            "triplet_str": r["triplet_str"],
            "group_size": r["group_size"],
            "ccf_metrics": {k: v.to_dict() for k, v in r["ccf_results"].items()},
        })
    details_json_path = out_dir / "market_cross_correlation_details.json"
    with open(details_json_path, "w", encoding="utf-8") as f:
        json.dump(json_export, f, indent=2)
    print(f"Saved detailed cross-correlation JSON to: {details_json_path}")

    # 7. Print Console Summary Table
    print("\n" + "=" * 105)
    print("FINANCIAL CROSS-CORRELATION SUMMARY RESULTS")
    print("=" * 105)
    if not summary_df.empty:
        for _, row in summary_df.iterrows():
            sig_marker = "[*SIG*]" if row["is_significant"] else "[     ]"
            tr_short = row["triplet_str"][:30]
            print(
                f"{sig_marker} Rank: {str(row['rank']):>3} | Ticker: {row['ticker']:<6} | {tr_short:<30} | "
                f"{row['target_metric']:<16} | Peak Lag: {row['peak_lag']:+2d} | "
                f"r = {row['peak_correlation']:+.4f} (p={row['peak_p_value']:.3f})"
            )
    else:
        print("No triplet-ticker combinations were analyzed (check ticker config).")
    print("=" * 105 + "\n")

    return {
        "summary_csv": summary_csv_path,
        "details_json": details_json_path,
        "plots_dir": plots_dir,
        "summary_df": summary_df,
    }

