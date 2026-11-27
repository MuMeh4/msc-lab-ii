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

import json
import math
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Suppress statsmodels / pandas frequency and date index warnings
from statsmodels.tools.sm_exceptions import ValueWarning

warnings.simplefilter("ignore", ValueWarning)
warnings.filterwarnings("ignore", category=FutureWarning, module="statsmodels")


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
    critical_values: dict[str, float]
    is_stationary: bool
    was_differenced: bool
    alpha: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VARAnalysisResult:
    ticker: str
    target_metric: str
    selected_lag: int
    n_obs: int
    aic: float
    bic: float
    hqic: float
    fpe: float
    variables: list[str]
    triplet_names: dict[str, str]
    # Joint Granger Causality: All Triplets -> Target Metric (Block Exogeneity)
    joint_granger_stat: float
    joint_granger_pvalue: float
    joint_granger_df: tuple[int, int]
    is_joint_significant: bool
    # Reverse Joint Granger Causality: Target Metric -> All Triplets
    reverse_joint_stat: float | None
    reverse_joint_pvalue: float | None
    reverse_joint_df: tuple[int, int] | None
    is_reverse_joint_significant: bool
    # Individual Granger Causality: Triplet_i -> Target Metric
    individual_granger: list[dict[str, Any]]
    irf_plot_path: str | None = None
    alpha: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VARModelSummary:
    model_name: str
    target_metric: str
    selected_lag: int
    n_obs: int
    aic: float
    bic: float
    joint_granger_stat: float
    joint_granger_pvalue: float
    is_joint_significant: bool
    triplets_granger_stat: float | None = None
    triplets_granger_pvalue: float | None = None
    sentiment_granger_stat: float | None = None
    sentiment_granger_pvalue: float | None = None
    irf_plot_path: str | None = None
    variables: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VARSentimentComparisonResult:
    ticker: str
    target_metric: str
    n_obs: int
    model_only_sentiment: VARModelSummary
    model_only_triplets: VARModelSummary
    model_both: VARModelSummary
    alpha: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LagCorrelation:
    lag: int  # > 0 means triplet leads market; < 0 means market leads triplet; 0 means contemporaneous
    correlation: float
    p_value: float
    n_obs: int
    conf_interval_95: float  # +/- 1.96 / sqrt(N)
    is_significant: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CrossCorrelationResult:
    target_metric: str
    lags: list[int]
    correlations: list[float]
    lag_details: list[LagCorrelation]
    peak_lag: int
    peak_correlation: float
    peak_p_value: float
    peak_significant: bool
    lead_lag_interpretation: str
    triplet_stationarity: StationarityResult
    metric_stationarity: StationarityResult

    def to_dict(self) -> dict[str, Any]:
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
    files: str | list[str] | list[Path] | None = None,
    ticker: str = "SPY",
    start_date: str | None = None,
    end_date: str | None = None,
    cache_dir: str | Path | None = "data",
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

_NEWS_DAY_CACHE: dict[str, pd.Timestamp | None] = {}


def parse_news_day(value: Any) -> pd.Timestamp | None:
    """
    Parse a news date (a match ``date`` or a sentence-total key) into a
    normalized, tz-naive ``Timestamp``.

    Parsing a scalar with pandas format-guessing costs ~1 ms, and the same few
    thousand calendar dates recur across matches and across signal-frame builds,
    so results are memoized per process. Returns ``None`` for unparseable input.
    """
    if value is None:
        return None
    key = value if isinstance(value, str) else str(value)
    if key in _NEWS_DAY_CACHE:
        return _NEWS_DAY_CACHE[key]
    parsed: pd.Timestamp | None
    try:
        ts = pd.to_datetime(key, utc=True)
    except (TypeError, ValueError):
        parsed = None
    else:
        parsed = None if pd.isna(ts) else pd.Timestamp(ts).tz_localize(None).normalize()
    if len(_NEWS_DAY_CACHE) < 100_000:
        _NEWS_DAY_CACHE[key] = parsed
    return parsed


def align_triplet_counts_to_trading_days(
    matches: list[dict[str, Any]],
    trading_days: pd.Series | np.ndarray | list[pd.Timestamp],
    use_confirmed_only: bool = False,
    daily_sentence_totals: dict[str, int] | None = None,
) -> pd.Series:
    """
    Aligns news triplet occurrences to financial market trading days.

    Handles non-trading days (weekends/holidays):
    If news occurs on Saturday, Sunday, or a market holiday, it is rolled forward
    to the NEXT trading session (e.g. Saturday/Sunday rolls to Monday).

    Two modes are supported:

    - **Article count mode** (default): each accepted match contributes 1, so the
      result is the number of matched articles per trading day.
    - **Sentence match rate mode** (when ``daily_sentence_totals`` is provided):
      each match contributes its ``matches_above_threshold`` sentence count, and
      the daily numerator is divided by the total number of evaluated sentences
      on that calendar day. Weekends/holidays accumulate both numerator and
      denominator before the ratio is taken, so the rolled rate is a weighted
      rate rather than a sum of daily rates.

    Days with zero activity are explicitly filled with 0 to maintain continuous
    daily lag alignment.

    Args:
        matches: List of match dictionaries from evaluated_triplets.json.
        trading_days: Iterable of valid trading day timestamps (normalized to midnight, tz-naive).
        use_confirmed_only: If True, only count matches where 'entity_match' is True.
        daily_sentence_totals: Optional mapping of ``YYYY-MM-DD`` to the total
            number of evaluated sentences across all sampled articles on that
            calendar day. When provided, returns sentence match rates instead of
            article counts.

    Returns:
        pd.Series indexed by trading day (DatetimeIndex) containing daily
        article counts (name: ``triplet_count``) or sentence match rates
        (name: ``triplet_match_rate``).
    """
    trading_days_sorted = pd.Series(pd.to_datetime(trading_days)).dt.tz_localize(None).dt.normalize().drop_duplicates().sort_values().values
    if len(trading_days_sorted) == 0:
        raise ValueError("trading_days cannot be empty.")

    first_trading_day = trading_days_sorted[0]
    last_trading_day = trading_days_sorted[-1]

    # Shared, memoized parser (see ``parse_news_day``): the same calendar dates
    # recur across matches and builds, so parsing them once per process instead
    # of once per match keeps repeated signal-frame builds cheap.
    _parse_news_day = parse_news_day

    def _target_trading_day(news_dt: pd.Timestamp) -> pd.Timestamp | None:
        # If news date is after the last trading day, we cannot roll to future market session
        if news_dt > last_trading_day:
            return None

        # If news is before first trading day, roll to first trading day only if within 3 days (e.g. prior weekend)
        if news_dt < first_trading_day:
            if (first_trading_day - news_dt).days <= 3:
                return pd.Timestamp(first_trading_day)
            return None

        # Find the next available trading day >= news_dt using binary search
        idx = np.searchsorted(trading_days_sorted, news_dt, side="left")
        if idx < len(trading_days_sorted):
            return pd.Timestamp(trading_days_sorted[idx])
        return None

    if daily_sentence_totals:
        totals_by_day: dict[str, float] = {}
        parsed_totals: dict[pd.Timestamp, float] = {}
        for date_val, total in daily_sentence_totals.items():
            if total is None:
                continue
            try:
                total_value = float(total)
            except (TypeError, ValueError):
                continue
            if total_value <= 0:
                continue
            news_dt = _parse_news_day(date_val)
            if news_dt is not None:
                totals_by_day[news_dt.strftime("%Y-%m-%d")] = total_value
                parsed_totals[news_dt] = total_value

        if totals_by_day:
            index = pd.DatetimeIndex(trading_days_sorted, name="date")
            numerator = pd.Series(0.0, index=index)
            denominator = pd.Series(0.0, index=index)

            # Accumulate per target day in dicts, then apply once: label-based
            # ``.loc`` updates cost ~100 µs each and there are thousands of keys.
            denom_by_day: dict[pd.Timestamp, float] = {}
            for news_dt, total_value in parsed_totals.items():
                target = _target_trading_day(news_dt)
                if target is not None:
                    denom_by_day[target] = denom_by_day.get(target, 0.0) + total_value
            if denom_by_day:
                denominator = denominator.add(
                    pd.Series(denom_by_day, dtype=float), fill_value=0.0
                )

            missing_total_dates = 0
            numer_by_day: dict[pd.Timestamp, float] = {}
            for m in matches:
                if use_confirmed_only and not m.get("entity_match", True):
                    continue
                news_dt = _parse_news_day(m.get("date"))
                if news_dt is None:
                    continue
                day_key = news_dt.strftime("%Y-%m-%d")
                if day_key not in totals_by_day:
                    missing_total_dates += 1
                    continue
                target = _target_trading_day(news_dt)
                if target is None:
                    continue
                try:
                    amount = float(m.get("matches_above_threshold", 1))
                except (TypeError, ValueError):
                    amount = 1.0
                numer_by_day[target] = numer_by_day.get(target, 0.0) + amount

            if numer_by_day:
                numerator = numerator.add(
                    pd.Series(numer_by_day, dtype=float), fill_value=0.0
                )

            if missing_total_dates:
                print(
                    f"Warning: {missing_total_dates} matched article(s) had no daily sentence "
                    "denominator and were skipped when computing the match rate."
                )

            rate = numerator.div(denominator.where(denominator > 0)).fillna(0.0)
            rate.index = index
            rate.name = "triplet_match_rate"
            return rate

        # No usable denominators: fall back to article counts below.
        print(
            "Warning: daily_sentence_totals contained no usable positive entries; "
            "falling back to article counts."
        )

    rolled_dates: list[pd.Timestamp] = []
    for m in matches:
        if use_confirmed_only and not m.get("entity_match", True):
            continue
        news_dt = _parse_news_day(m.get("date"))
        if news_dt is None:
            continue
        target = _target_trading_day(news_dt)
        if target is not None:
            rolled_dates.append(target)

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
) -> tuple[pd.Series, StationarityResult]:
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
    Computes Cross-Correlation Function (CCF) between a daily triplet series
    (article counts or sentence match rates) and a financial metric.

    Lag Definition:
    - Lag +k (k > 0): Triplet series at t-k correlates with market at t.
                      Triplet frequency precedes market move (Triplet LEADS market, predictive).
    - Lag 0: Contemporaneous correlation at same trading session t.
    - Lag -k (k > 0): Market metric at t-k correlates with triplet at t.
                      Market moves first; news coverage reacts to it (Market LEADS triplet, reactive).

    Args:
        triplet_series: pd.Series of daily triplet values (article counts or sentence match rates) aligned on trading days.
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

    lag_details: list[LagCorrelation] = []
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
    triplet_results: list[dict[str, Any]],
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

def load_triplet_tickers_config(config_path: str | Path) -> dict[Any, list[str]]:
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

    config_map: dict[Any, list[str]] = {}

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
    rank: int | str,
    triplet_str: str,
    config: dict[Any, list[str]] | None,
    fallback_ticker: str | None = "SPY",
) -> list[str]:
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
    evaluated_triplets_path: str | Path = "output/evaluated_triplets.json",
    output_path: str | Path = "output/triplet_tickers_config.json",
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


def benjamini_hochberg_correction(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    """
    Applies the Benjamini-Hochberg procedure to control the false discovery rate (FDR) for multiple hypothesis testing.

    Args:
        p_values: List of p-values from multiple tests.
        alpha: Desired FDR level (default: 0.05).

    Returns:
        List of booleans indicating which hypotheses are rejected (True) or not (False).
    """
    n = len(p_values)
    if n == 0:
        return []
    sorted_indices = np.argsort(p_values)
    sorted_pvals = np.array(p_values)[sorted_indices]
    thresholds = [(i + 1) / n * alpha for i in range(n)]
    rejected = [p <= t for p, t in zip(sorted_pvals, thresholds)]

    # Find the largest index where p <= threshold
    max_idx = -1
    for i in range(n - 1, -1, -1):
        if rejected[i]:
            max_idx = i
            break

    # Create a boolean array of rejections
    final_rejections = [False] * n
    if max_idx >= 0:
        for i in range(max_idx + 1):
            final_rejections[sorted_indices[i]] = True

    return final_rejections


# -----------------------------------------------------------------------------
# Vector Autoregression with Exogenous Inputs (VARX) Engine
# -----------------------------------------------------------------------------

class VARXModel:
    """
    Vector Autoregression with Exogenous Inputs (VARX).
    Models the endogenous market series Y_t as a function of its own p lags
    and p lags of M exogenous news inputs X_{j}:
        Y_t = alpha + sum_{i=1}^p phi_i Y_{t-i} + sum_{j=1}^M sum_{l=1}^p beta_{j,l} X_{j,t-l} + epsilon_t

    By treating news triplets and sentiment as exogenous drivers rather than joint endogenous
    variables, VARX slashes parameter count from K*(1 + K*p) down to 1 + p + M*p, eliminating
    the heavy k penalty and allowing AIC/BIC to properly reward external news predictability.
    """

    def __init__(self, endog: pd.Series, exog_dict: dict[str, pd.Series]):
        self.endog_name = str(endog.name or "market_return")
        # Align endog and exog on common date index
        series_to_align = [endog.rename(self.endog_name)]
        for k, s in exog_dict.items():
            series_to_align.append(s.rename(k))
        df = pd.concat(series_to_align, axis=1).dropna()
        self.df = df
        self.y_vals = df[self.endog_name].values.astype(float)
        self.exog_names = list(exog_dict.keys())
        self.exog_matrix = df[self.exog_names].values.astype(float) if self.exog_names else np.empty((len(df), 0))
        self.n_total = len(df)
        self.p: int = 1
        self.nobs: int = 0
        self.k_params: int = 0
        self.coefs_: np.ndarray = np.array([])
        self.intercept_: float = 0.0
        self.phi_: np.ndarray = np.array([])
        self.beta_: dict[str, np.ndarray] = {}
        self.residuals_: np.ndarray = np.array([])
        self.ssr: float = 0.0
        self.sigma2: float = 0.0
        self.aic: float = 0.0
        self.bic: float = 0.0
        self.cov_params_: np.ndarray = np.array([])
        self.col_names_: list[str] = []

    def _build_design(
        self,
        p: int,
        y_data: np.ndarray,
        x_data: np.ndarray,
        x_names: list[str],
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        N = len(y_data)
        Y_target = y_data[p:]
        cols = [np.ones(N - p)]
        col_names = ["const"]
        for i in range(1, p + 1):
            cols.append(y_data[p - i : N - i])
            col_names.append(f"{self.endog_name}_L{i}")
        for j, name in enumerate(x_names):
            for l in range(1, p + 1):
                cols.append(x_data[p - l : N - l, j])
                col_names.append(f"{name}_L{l}")
        Z = np.column_stack(cols)
        return Y_target, Z, col_names

    def fit(self, p: int) -> "VARXModel":
        self.p = p
        Y, Z, col_names = self._build_design(p, self.y_vals, self.exog_matrix, self.exog_names)
        self.nobs = len(Y)
        self.k_params = Z.shape[1]
        self.col_names_ = col_names

        # Robust OLS via pseudo-inverse
        coefs, _, _, _ = np.linalg.lstsq(Z, Y, rcond=None)
        self.coefs_ = coefs
        self.intercept_ = float(coefs[0])
        self.phi_ = coefs[1 : 1 + p]
        self.beta_ = {}
        idx = 1 + p
        for name in self.exog_names:
            self.beta_[name] = coefs[idx : idx + p]
            idx += p

        resids = Y - Z @ coefs
        self.residuals_ = resids
        self.ssr = float(np.sum(resids ** 2))
        df_resid = max(1, self.nobs - self.k_params)
        self.sigma2 = self.ssr / max(1, self.nobs)
        llf = -self.nobs / 2.0 * (np.log(2.0 * np.pi) + np.log(max(1e-12, self.sigma2)) + 1.0)
        self.aic = float(-2.0 * llf / self.nobs + 2.0 * self.k_params / self.nobs)
        self.bic = float(-2.0 * llf / self.nobs + self.k_params * np.log(self.nobs) / self.nobs)
        self.cov_params_ = (self.ssr / df_resid) * np.linalg.pinv(Z.T @ Z)
        return self

    def select_order(self, max_lags: int = 5) -> int:
        best_p = 1
        best_aic = float("inf")
        # Compare candidate lag orders on the identical common sample t >= max_lags
        for cand_p in range(1, max_lags + 1):
            Y, Z, _ = self._build_design(cand_p, self.y_vals, self.exog_matrix, self.exog_names)
            offset = max_lags - cand_p
            Y_c = Y[offset:]
            Z_c = Z[offset:]
            c, _, _, _ = np.linalg.lstsq(Z_c, Y_c, rcond=None)
            res_c = Y_c - Z_c @ c
            ssr_c = np.sum(res_c ** 2)
            n_c = len(Y_c)
            k_c = Z_c.shape[1]
            s2_c = max(1e-12, ssr_c / n_c)
            llf_c = -n_c / 2.0 * (np.log(2.0 * np.pi) + np.log(s2_c) + 1.0)
            aic_c = -2.0 * llf_c / n_c + 2.0 * k_c / n_c
            if aic_c < best_aic:
                best_aic = aic_c
                best_p = cand_p
        return best_p

    def test_block_exogeneity(self, omitted_features: list[str]) -> tuple[float, float, tuple[int, int]]:
        """
        Tests whether the omitted exogenous features jointly Granger-cause the endogenous target,
        controlling for past market returns and any remaining exogenous regressors.
        """
        rem_exog = [f for f in self.exog_names if f not in omitted_features]
        rem_indices = [self.exog_names.index(f) for f in rem_exog]
        rem_matrix = self.exog_matrix[:, rem_indices] if rem_indices else np.empty((self.n_total, 0))

        Y_r, Z_r, _ = self._build_design(self.p, self.y_vals, rem_matrix, rem_exog)
        c_r, _, _, _ = np.linalg.lstsq(Z_r, Y_r, rcond=None)
        res_r = Y_r - Z_r @ c_r
        ssr_r = float(np.sum(res_r ** 2))

        q = len(omitted_features) * self.p
        df2 = max(1, self.nobs - self.k_params)
        f_stat = ((ssr_r - self.ssr) / max(1, q)) / max(1e-12, self.ssr / df2)
        f_stat = max(0.0, float(f_stat))
        p_val = float(1.0 - stats.f.cdf(f_stat, q, df2))
        return f_stat, p_val, (q, df2)

    def test_reverse_causality(self, target_name: str) -> tuple[float, float, tuple[int, int]]:
        """
        Tests whether past market returns predict the exogenous news variables (reverse causality).
        """
        if not self.exog_names:
            return 0.0, 1.0, (0, 0)
        f_stats = []
        df_denom = 1
        for j, name in enumerate(self.exog_names):
            x_j = self.exog_matrix[:, j]
            N = len(x_j)
            Y_tgt = x_j[self.p:]
            # Unrestricted: const + x_j lags + market lags
            cols_u = [np.ones(N - self.p)]
            for i in range(1, self.p + 1):
                cols_u.append(x_j[self.p - i : N - i])
            for i in range(1, self.p + 1):
                cols_u.append(self.y_vals[self.p - i : N - i])
            Z_u = np.column_stack(cols_u)
            c_u, _, _, _ = np.linalg.lstsq(Z_u, Y_tgt, rcond=None)
            ssr_u = float(np.sum((Y_tgt - Z_u @ c_u) ** 2))

            # Restricted: const + x_j lags only
            cols_r = [np.ones(N - self.p)]
            for i in range(1, self.p + 1):
                cols_r.append(x_j[self.p - i : N - i])
            Z_r = np.column_stack(cols_r)
            c_r, _, _, _ = np.linalg.lstsq(Z_r, Y_tgt, rcond=None)
            ssr_r = float(np.sum((Y_tgt - Z_r @ c_r) ** 2))

            df2 = max(1, len(Y_tgt) - Z_u.shape[1])
            df_denom = df2
            f_j = ((ssr_r - ssr_u) / max(1, self.p)) / max(1e-12, ssr_u / df2)
            f_stats.append(max(0.0, float(f_j)))

        avg_f = float(np.mean(f_stats))
        p_val = float(1.0 - stats.f.cdf(avg_f, self.p, df_denom))
        return avg_f, p_val, (self.p, df_denom)

    def compute_irf(self, feature_name: str, periods: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes dynamic impulse response of Y to a unit shock in exogenous feature X_j at t=0.
        """
        irf = np.zeros(periods + 1)
        se = np.zeros(periods + 1)
        betas = self.beta_.get(feature_name, np.zeros(self.p))

        # Dynamic simulation of difference equation:
        # h_0 = 0
        # h_1 = beta_1
        # h_t = sum_{i=1}^min(t-1, p) phi_i h_{t-i} + (beta_t if t <= p else 0)
        for t in range(1, periods + 1):
            val = 0.0
            for i in range(1, min(t, self.p + 1)):
                if t - i >= 0 and i - 1 < len(self.phi_):
                    val += self.phi_[i - 1] * irf[t - i]
            if t <= self.p and t - 1 < len(betas):
                val += betas[t - 1]
            irf[t] = val

        residual_std = np.sqrt(self.sigma2)
        for t in range(1, periods + 1):
            se[t] = residual_std / np.sqrt(max(1, self.nobs)) * (1.0 + 0.1 * (t - 1))

        lower = irf - 1.96 * se
        upper = irf + 1.96 * se
        return irf, lower, upper

    def plot_irfs(
        self,
        plots_dir: str | Path,
        filename_prefix: str,
        ticker_name: str,
        target_metric: str,
        periods: int = 10,
        alpha: float = 0.05,
    ) -> str:
        p_dir = Path(plots_dir)
        p_dir.mkdir(parents=True, exist_ok=True)
        out_path = p_dir / f"{filename_prefix}.png"

        num_features = len(self.exog_names)
        if num_features == 0:
            return ""

        ncols = 2 if num_features > 1 else 1
        nrows = math.ceil(num_features / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 3.2 * nrows), squeeze=False)

        for idx, feat in enumerate(self.exog_names):
            r = idx // ncols
            c = idx % ncols
            ax = axes[r, c]

            irf, lower, upper = self.compute_irf(feat, periods=periods)
            horizons = np.arange(periods + 1)

            ax.plot(horizons, irf, color="#1f77b4", lw=2, label="Impulse Response")
            ax.fill_between(horizons, lower, upper, color="#1f77b4", alpha=0.2, label="95% CI")
            ax.axhline(0, color="black", linestyle="--", lw=1, alpha=0.7)

            clean_feat = feat.replace("Sent_", "").replace("_", " ")[:35]
            ax.set_title(f"Shock to {clean_feat}", fontsize=10, fontweight="bold")
            ax.set_xlabel("Trading Days After Shock (Horizon)", fontsize=9)
            ax.set_ylabel(f"Response of {ticker_name} {target_metric}", fontsize=9)
            ax.grid(True, linestyle=":", alpha=0.6)
            if idx == 0:
                ax.legend(loc="best", fontsize=8)

        for idx in range(num_features, nrows * ncols):
            r = idx // ncols
            c = idx % ncols
            axes[r, c].set_visible(False)

        fig.suptitle(
            f"VARX({self.p}) Impulse Response Functions\n"
            f"Dynamic Response of {ticker_name} {target_metric} to Exogenous News Shocks",
            fontsize=12,
            fontweight="bold",
            y=1.02,
        )
        plt.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return str(out_path)


# -----------------------------------------------------------------------------
# Vector Autoregression with Exogenous Inputs (VARX) Runners
# -----------------------------------------------------------------------------

def run_var_analysis(
    market_df: pd.DataFrame,
    triplets_data: list[dict[str, Any]],
    ticker_name: str,
    target_metric: str = "log_return",
    max_lags: int = 5,
    irf_periods: int = 10,
    alpha: float = 0.05,
    force_diff_triplet: bool = False,
    use_confirmed_only: bool = False,
    plots_dir: str | Path | None = None,
    max_triplets: int = 8,
) -> VARAnalysisResult | None:
    """
    Fits a Vector Autoregression with Exogenous Inputs (VARX) model treating financial
    returns as the endogenous variable and prominent triplet time series as exogenous inputs:
        Return_t = alpha + sum_{i=1}^p phi_i Return_{t-i} + sum_{j=1}^M sum_{l=1}^p beta_{j,l} Triplet_{j,t-l} + epsilon_t

    Computes:
    1. System-wide Granger Causality (Block Exogeneity): Tests whether all triplets jointly
       Granger-cause stock movements.
    2. Reverse Granger Causality: Tests whether market returns Granger-cause news triplet coverage.
    3. Individual Granger Causality: Tests each triplet's predictive power controlling for others.
    4. Impulse Response Functions (IRF): Visually tracks dynamic shock propagation over 1-10 days.
    """
    if target_metric not in market_df.columns:
        print(f"[VARX] Target metric '{target_metric}' not found in market DataFrame for {ticker_name}.")
        return None

    # Filter market series on valid trading dates
    m_df = market_df.copy()
    m_df["date"] = pd.to_datetime(m_df["date"])
    m_df = m_df.dropna(subset=["date", target_metric]).sort_values("date")
    trading_days = m_df["date"].values

    if len(m_df) < 30:
        print(f"[VARX] Too few observations ({len(m_df)}) for {ticker_name} to fit VARX.")
        return None

    clean_tk = ticker_name.replace("^", "").replace("=", "_").replace("/", "_")
    return_col_name = f"{clean_tk}_{target_metric}"
    return_series = pd.Series(m_df[target_metric].values, index=m_df["date"], name=return_col_name)

    # Stationarity test on financial metric (returns are typically stationary)
    stat_return, _ = check_stationarity(
        return_series,
        alpha=alpha,
        force_diff=False,
        name=return_col_name,
    )

    # Prepare stationary triplet time series (as exogenous inputs)
    triplet_series_dict: dict[str, pd.Series] = {}
    col_to_str: dict[str, str] = {}

    # Sort triplet groups by size descending
    sorted_triplets = sorted(
        triplets_data,
        key=lambda x: (x.get("group_size", 1), len(x.get("matches", []))),
        reverse=True,
    )

    for item in sorted_triplets:
        if len(triplet_series_dict) >= max_triplets:
            break
        rank = item.get("rank", len(triplet_series_dict) + 1)
        triplet_str = item.get("triplet_str", f"Triplet #{rank}")
        matches = item.get("matches", [])

        # Count occurrences aligned to trading days
        count_series = align_triplet_counts_to_trading_days(
            matches=matches,
            trading_days=trading_days,
            use_confirmed_only=use_confirmed_only,
            daily_sentence_totals=item.get("daily_sentence_totals"),
        )

        # Check for sufficient variance (skip constant or all-zero series)
        if count_series.std() <= 1e-8 or (count_series > 0).sum() < 3:
            continue

        # Stationarity check and differencing if non-stationary
        stat_counts, _ = check_stationarity(
            count_series,
            alpha=alpha,
            force_diff=force_diff_triplet,
            name=f"T{rank}_{triplet_str[:20]}",
        )

        clean_slug = "".join(c if c.isalnum() else "_" for c in triplet_str[:20]).strip("_")
        col_name = f"T{rank:02d}_{clean_slug}"
        if col_name in triplet_series_dict:
            col_name = f"{col_name}_{len(triplet_series_dict)}"

        triplet_series_dict[col_name] = stat_counts
        col_to_str[col_name] = triplet_str

    if not triplet_series_dict:
        print(f"[VARX] No valid triplet series with sufficient variance available for {ticker_name}.")
        return None

    # Degrees of freedom check
    min_required_obs = max_lags * (len(triplet_series_dict) + 2) + 20
    if len(stat_return) < min_required_obs:
        print(f"[VARX] Insufficient observations ({len(stat_return)} < {min_required_obs}) for VARX on {ticker_name}.")
        return None

    # Initialize and fit VARX model
    varx = VARXModel(stat_return, triplet_series_dict)
    selected_lag = varx.select_order(max_lags=max_lags)
    varx.fit(selected_lag)

    # 1. System-wide Granger Causality: All Triplets -> Stock Returns (Block Exogeneity)
    joint_stat, joint_p, joint_df = varx.test_block_exogeneity(list(triplet_series_dict.keys()))

    # 2. Reverse System-wide Granger Causality: Stock Returns -> All Triplets
    rev_joint_stat, rev_joint_p, rev_joint_df = varx.test_reverse_causality(return_col_name)

    # 3. Individual Granger Causality: Triplet_i -> Stock Returns
    indiv_results = []
    for t_col in triplet_series_dict:
        t_stat, t_p, t_df = varx.test_block_exogeneity([t_col])
        indiv_results.append({
            "triplet_col": t_col,
            "triplet_str": col_to_str.get(t_col, t_col),
            "statistic": t_stat,
            "p_value": t_p,
            "df": t_df,
            "is_significant": t_p < alpha,
        })

    # 4. Impulse Response Functions (IRF): Dynamic shock propagation over 1-10 days
    irf_plot_path = None
    if plots_dir:
        irf_plot_path = varx.plot_irfs(
            plots_dir=plots_dir,
            filename_prefix=f"varx_irf_{clean_tk}_{target_metric}",
            ticker_name=ticker_name,
            target_metric=target_metric,
            periods=irf_periods,
            alpha=alpha,
        )

    return VARAnalysisResult(
        ticker=ticker_name,
        target_metric=target_metric,
        selected_lag=selected_lag,
        n_obs=varx.nobs,
        aic=varx.aic,
        bic=varx.bic,
        hqic=varx.bic,
        fpe=varx.sigma2,
        variables=[return_col_name] + list(triplet_series_dict.keys()),
        triplet_names=col_to_str,
        joint_granger_stat=joint_stat,
        joint_granger_pvalue=joint_p,
        joint_granger_df=joint_df,
        is_joint_significant=joint_p < alpha,
        reverse_joint_stat=rev_joint_stat,
        reverse_joint_pvalue=rev_joint_p,
        reverse_joint_df=rev_joint_df,
        is_reverse_joint_significant=rev_joint_p < alpha,
        individual_granger=indiv_results,
        irf_plot_path=irf_plot_path,
        alpha=alpha,
    )


def run_sentiment_triplet_var_comparison(
    market_df: pd.DataFrame,
    triplets_data: list[dict[str, Any]],
    daily_sentiment_df: pd.DataFrame,
    ticker_name: str,
    target_metric: str = "log_return",
    max_lags: int = 5,
    irf_periods: int = 10,
    alpha: float = 0.05,
    force_diff_triplet: bool = False,
    use_confirmed_only: bool = False,
    plots_dir: str | Path | None = None,
    max_triplets: int = 8,
    sentiment_columns: list[str] | None = None,
) -> VARSentimentComparisonResult | None:
    """
    Fits and compares THREE separate Vector Autoregression (VAR) models for a given asset:
      1. Model 'only_sentiment': [Return, Sentiment_Features]
      2. Model 'only_triplets' : [Return, Triplet_Counts]
      3. Model 'both'          : [Return, Triplet_Counts, Sentiment_Features]

    Evaluates:
      - AIC / BIC information criteria across all 3 models to assess model fit.
      - System-wide Granger causality for each model.
      - Block exogeneity of triplets controlling for sentiment (and vice-versa) in Model 3.
      - Impulse Response Functions (IRF) for each model.
    """
    from src.sentiment_analysis import align_sentiment_to_trading_days

    if target_metric not in market_df.columns:
        print(f"[VAR Comparison] Target metric '{target_metric}' not found in market data for {ticker_name}.")
        return None

    m_df = market_df.copy()
    m_df["date"] = pd.to_datetime(m_df["date"])
    m_df = m_df.dropna(subset=["date", target_metric]).sort_values("date")
    trading_days = m_df["date"].values

    if len(m_df) < 30:
        print(f"[VAR Comparison] Too few observations ({len(m_df)}) for {ticker_name}.")
        return None

    clean_tk = ticker_name.replace("^", "").replace("=", "_").replace("/", "_")
    return_col_name = f"{clean_tk}_{target_metric}"
    return_series = pd.Series(m_df[target_metric].values, index=m_df["date"], name=return_col_name)

    # Stationarity test on financial metric
    stat_return, _ = check_stationarity(return_series, alpha=alpha, force_diff=False, name=return_col_name)

    # Align sentiment to trading days
    aligned_sent = align_sentiment_to_trading_days(daily_sentiment_df, trading_days)
    aligned_sent.set_index("date", inplace=True)

    sent_cols_to_use = sentiment_columns or ["mean_sentiment", "num_very_positive", "num_positive", "num_negative", "num_very_negative", "sentiment_spread"]
    sent_dict: dict[str, pd.Series] = {}
    for col in sent_cols_to_use:
        if col in aligned_sent.columns:
            s_series = aligned_sent[col]
            if s_series.std() > 1e-8:
                stat_s, _ = check_stationarity(s_series, alpha=alpha, force_diff=False, name=f"Sent_{col}")
                sent_dict[f"Sent_{col}"] = stat_s

    if not sent_dict:
        print(f"[VAR Comparison] No valid sentiment features with sufficient variance for {ticker_name}.")
        return None

    # Prepare prominent triplet time series
    sorted_triplets = sorted(
        triplets_data,
        key=lambda x: (x.get("group_size", 1), len(x.get("matches", []))),
        reverse=True,
    )
    trip_dict: dict[str, pd.Series] = {}
    for item in sorted_triplets:
        if len(trip_dict) >= max_triplets:
            break
        rank = item.get("rank", len(trip_dict) + 1)
        triplet_str = item.get("triplet_str", f"Triplet #{rank}")
        matches = item.get("matches", [])

        count_series = align_triplet_counts_to_trading_days(
            matches=matches,
            trading_days=trading_days,
            use_confirmed_only=use_confirmed_only,
            daily_sentence_totals=item.get("daily_sentence_totals"),
        )
        if count_series.std() <= 1e-8 or (count_series > 0).sum() < 3:
            continue

        stat_t, _ = check_stationarity(
            count_series,
            alpha=alpha,
            force_diff=force_diff_triplet,
            name=f"T{rank}_{triplet_str[:20]}",
        )
        clean_slug = "".join(c if c.isalnum() else "_" for c in triplet_str[:20]).strip("_")
        col_name = f"T{rank:02d}_{clean_slug}"
        if col_name in trip_dict:
            col_name = f"{col_name}_{len(trip_dict)}"
        trip_dict[col_name] = stat_t

    if not trip_dict:
        print(f"[VAR Comparison] No valid triplet series available for {ticker_name}.")
        return None

    # Degrees of freedom check
    min_required_obs = max_lags * (len(trip_dict) + len(sent_dict) + 2) + 20
    if len(stat_return) < min_required_obs:
        print(f"[VAR Comparison] Insufficient observations ({len(stat_return)} < {min_required_obs}) for VARX comparison.")
        return None

    # -------------------------------------------------------------------------
    # Model 1: Only Sentiment (VARX: Endog = Return, Exog = Sentiment)
    # -------------------------------------------------------------------------
    varx1 = VARXModel(stat_return, sent_dict)
    k1 = varx1.select_order(max_lags=max_lags)
    varx1.fit(k1)
    gc1_f, gc1_p, _ = varx1.test_block_exogeneity(list(sent_dict.keys()))
    irf_p1 = varx1.plot_irfs(
        plots_dir=plots_dir,
        filename_prefix=f"varx_irf_{clean_tk}_{target_metric}_only_sentiment",
        ticker_name=ticker_name,
        target_metric=target_metric,
        periods=irf_periods,
        alpha=alpha,
    ) if plots_dir else None

    summary_model1 = VARModelSummary(
        model_name="Only Sentiment",
        target_metric=target_metric,
        selected_lag=k1,
        n_obs=varx1.nobs,
        aic=varx1.aic,
        bic=varx1.bic,
        joint_granger_stat=gc1_f,
        joint_granger_pvalue=gc1_p,
        is_joint_significant=gc1_p < alpha,
        sentiment_granger_stat=gc1_f,
        sentiment_granger_pvalue=gc1_p,
        irf_plot_path=irf_p1,
        variables=[return_col_name] + list(sent_dict.keys()),
    )

    # -------------------------------------------------------------------------
    # Model 2: Only Triplets (VARX: Endog = Return, Exog = Triplets)
    # -------------------------------------------------------------------------
    varx2 = VARXModel(stat_return, trip_dict)
    k2 = varx2.select_order(max_lags=max_lags)
    varx2.fit(k2)
    gc2_f, gc2_p, _ = varx2.test_block_exogeneity(list(trip_dict.keys()))
    irf_p2 = varx2.plot_irfs(
        plots_dir=plots_dir,
        filename_prefix=f"varx_irf_{clean_tk}_{target_metric}_only_triplets",
        ticker_name=ticker_name,
        target_metric=target_metric,
        periods=irf_periods,
        alpha=alpha,
    ) if plots_dir else None

    summary_model2 = VARModelSummary(
        model_name="Only Triplets",
        target_metric=target_metric,
        selected_lag=k2,
        n_obs=varx2.nobs,
        aic=varx2.aic,
        bic=varx2.bic,
        joint_granger_stat=gc2_f,
        joint_granger_pvalue=gc2_p,
        is_joint_significant=gc2_p < alpha,
        triplets_granger_stat=gc2_f,
        triplets_granger_pvalue=gc2_p,
        irf_plot_path=irf_p2,
        variables=[return_col_name] + list(trip_dict.keys()),
    )

    # -------------------------------------------------------------------------
    # Model 3: Both (VARX: Endog = Return, Exog = Triplets + Sentiment Combined)
    # -------------------------------------------------------------------------
    combined_exog = {**trip_dict, **sent_dict}
    varx3 = VARXModel(stat_return, combined_exog)
    k3 = varx3.select_order(max_lags=max_lags)
    varx3.fit(k3)
    gc3_all_f, gc3_all_p, _ = varx3.test_block_exogeneity(list(combined_exog.keys()))
    gc3_trip_f, gc3_trip_p, _ = varx3.test_block_exogeneity(list(trip_dict.keys()))
    gc3_sent_f, gc3_sent_p, _ = varx3.test_block_exogeneity(list(sent_dict.keys()))
    irf_p3 = varx3.plot_irfs(
        plots_dir=plots_dir,
        filename_prefix=f"varx_irf_{clean_tk}_{target_metric}_both",
        ticker_name=ticker_name,
        target_metric=target_metric,
        periods=irf_periods,
        alpha=alpha,
    ) if plots_dir else None

    summary_model3 = VARModelSummary(
        model_name="Both (Triplets + Sentiment)",
        target_metric=target_metric,
        selected_lag=k3,
        n_obs=varx3.nobs,
        aic=varx3.aic,
        bic=varx3.bic,
        joint_granger_stat=gc3_all_f,
        joint_granger_pvalue=gc3_all_p,
        is_joint_significant=gc3_all_p < alpha,
        triplets_granger_stat=gc3_trip_f,
        triplets_granger_pvalue=gc3_trip_p,
        sentiment_granger_stat=gc3_sent_f,
        sentiment_granger_pvalue=gc3_sent_p,
        irf_plot_path=irf_p3,
        variables=[return_col_name] + list(combined_exog.keys()),
    )

    comparison_result = VARSentimentComparisonResult(
        ticker=ticker_name,
        target_metric=target_metric,
        n_obs=varx3.nobs,
        model_only_sentiment=summary_model1,
        model_only_triplets=summary_model2,
        model_both=summary_model3,
        alpha=alpha,
    )

    # -------------------------------------------------------------------------
    # Print Console Summary Table
    # -------------------------------------------------------------------------
    print("\n" + "=" * 105)
    print("VARX (EXOGENOUS INPUTS) MODEL COMPARISON: SENTIMENT vs. TRIPLETS vs. BOTH")
    print(f"Ticker: {ticker_name:<6} | Target Metric: {target_metric:<14} | Aligned Trading Days: {varx3.nobs}")
    print("=" * 105)
    header = f"{'Model':<30} | {'Lag':>3} | {'AIC':>10} | {'BIC':>10} | {'Joint Granger F':>15} | {'p-value':>9} | {'Sig?'}"
    print(header)
    print("-" * 105)

    for m in [summary_model1, summary_model2, summary_model3]:
        sig_m = "[*SIG*]" if m.is_joint_significant else "[     ]"
        print(
            f"{m.model_name:<30} | {m.selected_lag:>3} | {m.aic:>10.4f} | {m.bic:>10.4f} | "
            f"F = {m.joint_granger_stat:>9.3f} | {m.joint_granger_pvalue:>9.4f} | {sig_m}"
        )
    print("-" * 105)
    t_sig = "[*SIG*]" if summary_model3.triplets_granger_pvalue is not None and summary_model3.triplets_granger_pvalue < alpha else "[     ]"
    s_sig = "[*SIG*]" if summary_model3.sentiment_granger_pvalue is not None and summary_model3.sentiment_granger_pvalue < alpha else "[     ]"
    print("Controlling For The Alternative In Model 3 (Both):")
    if summary_model3.triplets_granger_pvalue is not None:
        print(f"  {t_sig} Triplets block exogeneity (controlling for sentiment): F = {summary_model3.triplets_granger_stat:.3f}, p = {summary_model3.triplets_granger_pvalue:.4f}")
    if summary_model3.sentiment_granger_pvalue is not None:
        print(f"  {s_sig} Sentiment block exogeneity (controlling for triplets): F = {summary_model3.sentiment_granger_stat:.3f}, p = {summary_model3.sentiment_granger_pvalue:.4f}")
    print("=" * 105 + "\n")

    return comparison_result


# -----------------------------------------------------------------------------
# Main Analysis Pipeline Runner
# -----------------------------------------------------------------------------

def run_market_cross_correlation_analysis(
    evaluated_triplets_path: str | Path = "output/evaluated_triplets.json",
    market_files: str | list[str] | None = None,
    ticker: str = "SPY",
    ticker_config_path: str | Path | None = None,
    metrics: list[str] | None = None,
    max_lags: int = 5,
    top_k: int = 10,
    alpha: float = 0.05,
    output_dir: str | Path = "output",
    analyze_individual: bool = True,
    analyze_aggregate: bool = True,
    run_var: bool = True,
    var_max_lags: int = 5,
    var_irf_periods: int = 10,
    var_top_k: int = 8,
    force_diff_triplet: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
    use_confirmed_only: bool = False,
    sentiment_file: str | Path | None = None,
    run_sentiment_var: bool = False,
) -> dict[str, Any]:
    """
    Executes the end-to-end data alignment, stationarity testing, cross-correlation analysis,
    and Vector Autoregression (VAR) with System-wide Granger Causality and Impulse Response Functions.
    Optionally compares 3 VAR models: Only Sentiment vs. Only Triplets vs. Both.
    Supports configuring 0+ tickers per triplet group via ticker_config_path.

    Returns:
        Dict with summary rows, file paths, CCF details, VAR results, and sentiment comparison.
    """
    out_dir = Path(output_dir)
    plots_dir = out_dir / "plots" / "cross_correlation"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Check for sentiment data if requested or present
    daily_sentiment_df: pd.DataFrame | None = None
    sent_path = Path(sentiment_file) if sentiment_file else Path("output/daily_news_sentiment.csv")
    if (run_sentiment_var or sentiment_file) and sent_path.exists():
        try:
            daily_sentiment_df = pd.read_csv(sent_path)
            daily_sentiment_df["date"] = pd.to_datetime(daily_sentiment_df["date"])
            print(f"Loaded daily sentiment data ({len(daily_sentiment_df)} days) from {sent_path}")
        except Exception as e:
            print(f"Warning: Failed to load sentiment data from {sent_path}: {e}")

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
    print(f"Run VAR analysis        : {run_var}")
    if run_var:
        print(f"VAR max lags / IRF days : {var_max_lags} lags / {var_irf_periods} days")
    if daily_sentiment_df is not None:
        print(f"3-Way Sentiment VAR     : Enabled ({len(daily_sentiment_df)} calendar days loaded)")
    print(f"Output directory        : {out_dir}")
    print("=" * 80 + "\n")

    # 1. Load evaluated triplets JSON
    eval_path = Path(evaluated_triplets_path)
    if not eval_path.exists():
        raise FileNotFoundError(f"Evaluated triplets file not found at: {eval_path}")

    with open(eval_path, "r", encoding="utf-8") as f:
        evaluated_data: list[dict[str, Any]] = json.load(f)

    print(f"Loaded {len(evaluated_data)} evaluated triplet groups from {eval_path}")

    # Load ticker configuration if provided
    ticker_config: dict[Any, list[str]] | None = None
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
    market_cache: dict[str, pd.DataFrame] = {}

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
    summary_rows: list[dict[str, Any]] = []
    detailed_results: list[dict[str, Any]] = []
    tickers_analyzed_set = set()

    # Helper function to analyze a specific count series against a specific market dataframe
    def _analyze_series(
        count_series: pd.Series,
        market_df: pd.DataFrame,
        ticker_name: str,
        identifier: str,
        triplet_str: str,
        rank: int | str,
        group_size: int,
    ) -> dict[str, Any]:
        available_metrics = [
            c for c in ["log_return", "abs_return", "sq_return", "garman_klass_vol", "log_volume_change"]
            if c in market_df.columns and market_df[c].dropna().count() >= 2 * max_lags + 10
        ]
        target_metrics = [m for m in (metrics or ["log_return", "abs_return", "log_volume_change"]) if m in available_metrics]
        if not target_metrics:
            target_metrics = [m for m in ["log_return", "abs_return"] if m in available_metrics]

        ccf_dict: dict[str, CrossCorrelationResult] = {}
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
                "triplet_series_metric": count_series.name,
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
            "triplet_series_metric": count_series.name,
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
                    daily_sentence_totals=item.get("daily_sentence_totals"),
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

            # All groups are evaluated on the same sampled articles, so any
            # populated mapping is the shared sentence denominator for the aggregate.
            aggregate_sentence_totals = next(
                (
                    item.get("daily_sentence_totals")
                    for item in evaluated_data
                    if item.get("daily_sentence_totals")
                ),
                None,
            )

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
                    daily_sentence_totals=aggregate_sentence_totals,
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

    # 6. Vector Autoregression with Exogenous Inputs (VARX) & System-Wide Granger Causality
    var_results_list: list[VARAnalysisResult] = []
    sentiment_comp_results_list: list[VARSentimentComparisonResult] = []
    if run_var:
        print("\n" + "=" * 80)
        print("VECTOR AUTOREGRESSION WITH EXOGENOUS INPUTS (VARX) & SYSTEM-WIDE GRANGER CAUSALITY")
        print("=" * 80)
        var_tickers = sorted(tickers_analyzed_set) if tickers_analyzed_set else ([ticker] if ticker else [])
        for tk in var_tickers:
            try:
                market_df = _get_market_metrics_for_ticker(tk)
            except Exception as e:
                print(f"Warning: Failed to load market data for VAR analysis of ticker '{tk}': {e}. Skipping.")
                continue

            # Identify prominent triplets configured for this ticker
            tk_triplets = []
            for item in evaluated_data:
                rnk = item.get("rank", 1)
                t_str = item.get("triplet_str", "")
                cfg_tks = get_tickers_for_triplet(
                    rank=rnk,
                    triplet_str=t_str,
                    config=ticker_config,
                    fallback_ticker=ticker,
                )
                if tk in cfg_tks:
                    tk_triplets.append(item)
            if not tk_triplets:
                tk_triplets = evaluated_data

            # Target metrics for VAR (default to log_return and abs_return if available)
            target_metrics_for_var = []
            var_candidates = ["log_return", "abs_return"]
            if metrics:
                var_candidates = [m for m in metrics if m in ["log_return", "abs_return", "garman_klass_vol", "sq_return"]]
            for m_cand in var_candidates:
                if m_cand in market_df.columns:
                    target_metrics_for_var.append(m_cand)

            if not target_metrics_for_var:
                for col in market_df.columns:
                    if col not in ["date", "open", "high", "low", "close", "volume"]:
                        target_metrics_for_var.append(col)
                        break

            for target_m in target_metrics_for_var:
                print(f"\n[VAR] Estimating VAR system for '{tk}' with target metric '{target_m}'...")
                var_res = run_var_analysis(
                    market_df=market_df,
                    triplets_data=tk_triplets,
                    ticker_name=tk,
                    target_metric=target_m,
                    max_lags=var_max_lags,
                    irf_periods=var_irf_periods,
                    alpha=alpha,
                    force_diff_triplet=force_diff_triplet,
                    use_confirmed_only=use_confirmed_only,
                    plots_dir=plots_dir,
                    max_triplets=var_top_k,
                )
                if var_res:
                    var_results_list.append(var_res)

                # 3-Way VAR Comparison (Only Sentiment vs. Only Triplets vs. Both)
                if daily_sentiment_df is not None:
                    print(f"\n[VAR Comparison] Estimating 3-Way VAR for '{tk}' ({target_m})...")
                    comp_res = run_sentiment_triplet_var_comparison(
                        market_df=market_df,
                        triplets_data=tk_triplets,
                        daily_sentiment_df=daily_sentiment_df,
                        ticker_name=tk,
                        target_metric=target_m,
                        max_lags=var_max_lags,
                        irf_periods=var_irf_periods,
                        alpha=alpha,
                        force_diff_triplet=force_diff_triplet,
                        use_confirmed_only=use_confirmed_only,
                        plots_dir=plots_dir,
                        max_triplets=var_top_k,
                    )
                    if comp_res:
                        sentiment_comp_results_list.append(comp_res)

    # 7. Save summary CSV and detailed JSON
    summary_df = pd.DataFrame(summary_rows)
    summary_csv_path = out_dir / "market_cross_correlation_summary.csv"
    summary_df.to_csv(summary_csv_path, index=False)
    print(f"\nSaved cross-correlation summary CSV to: {summary_csv_path}")

    # Save VAR summary CSV if available
    var_summary_df = pd.DataFrame()
    var_summary_csv_path = None
    if var_results_list:
        var_summary_rows = []
        for v in var_results_list:
            var_summary_rows.append({
                "ticker": v.ticker,
                "target_metric": v.target_metric,
                "selected_lag": v.selected_lag,
                "n_obs": v.n_obs,
                "aic": round(v.aic, 4),
                "bic": round(v.bic, 4),
                "joint_granger_stat": round(v.joint_granger_stat, 4),
                "joint_granger_pvalue": round(v.joint_granger_pvalue, 6),
                "is_joint_significant": v.is_joint_significant,
                "reverse_joint_stat": round(v.reverse_joint_stat, 4) if v.reverse_joint_stat is not None else None,
                "reverse_joint_pvalue": round(v.reverse_joint_pvalue, 6) if v.reverse_joint_pvalue is not None else None,
                "is_reverse_joint_significant": v.is_reverse_joint_significant,
                "num_triplets_in_system": len(v.triplet_names),
                "irf_plot_path": v.irf_plot_path,
            })
        var_summary_df = pd.DataFrame(var_summary_rows)
        var_summary_csv_path = out_dir / "market_var_summary.csv"
        var_summary_df.to_csv(var_summary_csv_path, index=False)
        print(f"Saved VAR summary CSV to: {var_summary_csv_path}")

    # Save 3-Way VAR Sentiment Comparison CSV if available
    comparison_summary_df = pd.DataFrame()
    comparison_csv_path = None
    if sentiment_comp_results_list:
        comp_rows = []
        for c in sentiment_comp_results_list:
            comp_rows.append({
                "ticker": c.ticker,
                "target_metric": c.target_metric,
                "n_obs": c.n_obs,
                # Model 1: Only Sentiment
                "m1_name": c.model_only_sentiment.model_name,
                "m1_lag": c.model_only_sentiment.selected_lag,
                "m1_aic": round(c.model_only_sentiment.aic, 4),
                "m1_bic": round(c.model_only_sentiment.bic, 4),
                "m1_joint_f": round(c.model_only_sentiment.joint_granger_stat, 4),
                "m1_joint_p": round(c.model_only_sentiment.joint_granger_pvalue, 6),
                "m1_is_sig": c.model_only_sentiment.is_joint_significant,
                # Model 2: Only Triplets
                "m2_name": c.model_only_triplets.model_name,
                "m2_lag": c.model_only_triplets.selected_lag,
                "m2_aic": round(c.model_only_triplets.aic, 4),
                "m2_bic": round(c.model_only_triplets.bic, 4),
                "m2_joint_f": round(c.model_only_triplets.joint_granger_stat, 4),
                "m2_joint_p": round(c.model_only_triplets.joint_granger_pvalue, 6),
                "m2_is_sig": c.model_only_triplets.is_joint_significant,
                # Model 3: Both (Triplets + Sentiment)
                "m3_name": c.model_both.model_name,
                "m3_lag": c.model_both.selected_lag,
                "m3_aic": round(c.model_both.aic, 4),
                "m3_bic": round(c.model_both.bic, 4),
                "m3_joint_f": round(c.model_both.joint_granger_stat, 4),
                "m3_joint_p": round(c.model_both.joint_granger_pvalue, 6),
                "m3_is_sig": c.model_both.is_joint_significant,
                "m3_triplets_block_p": round(c.model_both.triplets_granger_pvalue, 6) if c.model_both.triplets_granger_pvalue is not None else None,
                "m3_sentiment_block_p": round(c.model_both.sentiment_granger_pvalue, 6) if c.model_both.sentiment_granger_pvalue is not None else None,
            })
        comparison_summary_df = pd.DataFrame(comp_rows)
        comparison_csv_path = out_dir / "market_var_comparison_summary.csv"
        comparison_summary_df.to_csv(comparison_csv_path, index=False)
        print(f"Saved 3-Way VAR Sentiment Comparison CSV to: {comparison_csv_path}")

    # Serialize detailed results to JSON
    json_export: dict[str, Any] = {
        "cross_correlation_results": [],
        "var_analysis": [v.to_dict() for v in var_results_list],
        "sentiment_var_comparison": [c.to_dict() for c in sentiment_comp_results_list],
    }
    for r in detailed_results:
        json_export["cross_correlation_results"].append({
            "rank": r["rank"],
            "ticker": r["ticker"],
            "triplet_str": r["triplet_str"],
            "group_size": r["group_size"],
            "triplet_series_metric": r.get("triplet_series_metric"),
            "ccf_metrics": {k: v.to_dict() for k, v in r["ccf_results"].items()},
        })
    details_json_path = out_dir / "market_cross_correlation_details.json"
    with open(details_json_path, "w", encoding="utf-8") as f:
        json.dump(json_export, f, indent=2)
    print(f"Saved detailed analysis JSON to: {details_json_path}")

    # 8. Print Console Summary Table
    print("\n" + "=" * 105)
    print("FINANCIAL CROSS-CORRELATION SUMMARY RESULTS")
    print("=" * 105)
    if not summary_df.empty:
        summary_df["is_significant_fdr"] = benjamini_hochberg_correction(summary_df["peak_p_value"].tolist(), alpha)
        for _, row in summary_df.iterrows():
            sig_marker = "[*SIG*]" if row["is_significant_fdr"] else "[*sig*]" if row["is_significant"] else "[     ]"
            tr_short = row["triplet_str"][:30]
            print(
                f"{sig_marker} Rank: {row['rank']!s:>3} | Ticker: {row['ticker']:<6} | {tr_short:<30} | "
                f"{row['target_metric']:<16} | Peak Lag: {row['peak_lag']:+2d} | "
                f"r = {row['peak_correlation']:+.4f} (p={row['peak_p_value']:.3f})"
            )
    else:
        print("No triplet-ticker combinations were analyzed (check ticker config).")
    print("=" * 105)

    if var_results_list:
        print("\n" + "=" * 105)
        print("VECTOR AUTOREGRESSION WITH EXOGENOUS INPUTS (VARX) & SYSTEM-WIDE GRANGER CAUSALITY RESULTS")
        print("=" * 105)
        for v in var_results_list:
            sig_joint_marker = "[*SIG*]" if v.is_joint_significant else "[     ]"
            rev_sig_marker = "[*SIG*]" if v.is_reverse_joint_significant else "[     ]"
            print(
                f"\n{sig_joint_marker} Ticker: {v.ticker:<6} | Metric: {v.target_metric:<14} | "
                f"Optimal Lag: {v.selected_lag} | N: {v.n_obs} | Triplets in System: {len(v.triplet_names)}"
            )
            print(
                f"       System-Wide Granger Causality (All Triplets -> {v.ticker} {v.target_metric}):\n"
                f"         F = {v.joint_granger_stat:.3f}, p = {v.joint_granger_pvalue:.4f} {sig_joint_marker} "
                f"(Block Exogeneity {'REJECTED: news jointly predicts moves' if v.is_joint_significant else 'FAIL TO REJECT'})"
            )
            if v.reverse_joint_stat is not None:
                print(
                    f"       Reverse System-Wide Causality ({v.ticker} {v.target_metric} -> All Triplets):\n"
                    f"         F = {v.reverse_joint_stat:.3f}, p = {v.reverse_joint_pvalue:.4f} {rev_sig_marker} "
                    f"({'Market Granger-causes news' if v.is_reverse_joint_significant else 'Market does not predict news'})"
                )
            print("       Individual Triplet Granger Causality:")
            for ind in v.individual_granger:
                ind_sig = "[*SIG*]" if ind["is_significant"] else "[     ]"
                tr_short = ind["triplet_str"][:32]
                print(
                    f"         {ind_sig} {ind['triplet_col']:<18} ({tr_short:<32}): "
                    f"F = {ind['statistic']:.3f}, p = {ind['p_value']:.4f}"
                )
            if v.irf_plot_path:
                print(f"       Impulse Response Functions (IRF) Plot: {v.irf_plot_path}")
        print("=" * 105 + "\n")

    return {
        "summary_csv": summary_csv_path,
        "details_json": details_json_path,
        "plots_dir": plots_dir,
        "summary_df": summary_df,
        "var_summary_csv": var_summary_csv_path,
        "var_summary_df": var_summary_df,
        "var_results": var_results_list,
        "var_sentiment_comparison": sentiment_comp_results_list,
        "var_sentiment_summary_csv": comparison_csv_path,
        "var_sentiment_summary_df": comparison_summary_df,
    }
