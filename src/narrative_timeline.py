"""
Daily and weekly occurrence timelines for one evaluated narrative.

The evaluated triplet file stores one row per matching news article (with the
number of above-threshold sentence windows) plus ``daily_sentence_totals``,
the number of evaluated sentence windows per calendar day.  This module turns
those records into four series:

* daily article count,
* weekly article count,
* daily sentence match rate,
* weekly sentence match rate.

The rate denominator is the number of evaluated sentence windows, so the rate
is comparable across days and weeks with different news volume.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

PLOT_STYLE = "seaborn-v0_8-whitegrid"
BAR_COLOR = "#1f4e79"
LINE_COLOR = "#1f77b4"
TREND_COLOR = "#d97706"


def load_narrative(path: Path, rank: int) -> dict[str, Any]:
    """Return the evaluated result with the requested rank."""
    with path.open(encoding="utf-8") as handle:
        results = json.load(handle)
    for result in results:
        if int(result.get("rank", -1)) == rank:
            return result
    raise ValueError(f"No evaluated narrative with rank {rank} in {path}")


def build_series(result: dict[str, Any]) -> dict[str, pd.Series]:
    """Build daily and weekly count/rate series from one evaluated result."""
    article_rows = []
    for match in result.get("matches", []):
        date = pd.to_datetime(match["date"], utc=True).tz_localize(None).normalize()
        matched_sentences = float(match.get("matches_above_threshold", 1))
        article_rows.append((date, matched_sentences))

    matches = pd.DataFrame(article_rows, columns=["date", "matched_sentences"])

    totals = pd.Series(
        {
            pd.to_datetime(day, utc=True).tz_localize(None).normalize(): float(total)
            for day, total in (result.get("daily_sentence_totals") or {}).items()
            if float(total) > 0
        }
    ).sort_index()
    totals.index.name = "date"

    # Days without a match still belong to the time axis, but only days with
    # evaluated text can contribute to the rate denominator.
    daily_count = matches.groupby("date").size().reindex(totals.index, fill_value=0)
    daily_matched = (
        matches.groupby("date")["matched_sentences"].sum().reindex(totals.index, fill_value=0)
    )
    daily_rate = (daily_matched / totals).clip(lower=0)

    weekly_key = matches["date"].dt.to_period("W-SUN")
    weekly_totals = totals.groupby(totals.index.to_period("W-SUN")).sum().sort_index()
    weekly_index = weekly_totals.index
    weekly_count = (
        weekly_key.value_counts().reindex(weekly_index, fill_value=0).sort_index()
    )
    weekly_matched = (
        matches.groupby(weekly_key)["matched_sentences"]
        .sum()
        .reindex(weekly_index, fill_value=0)
        .sort_index()
    )
    weekly_rate = (weekly_matched / weekly_totals).clip(lower=0)

    return {
        "daily_count": daily_count,
        "weekly_count": weekly_count,
        "daily_rate": daily_rate,
        "weekly_rate": weekly_rate,
        "daily_totals": totals,
        "daily_matched": daily_matched,
        "weekly_totals": weekly_totals,
        "weekly_matched": weekly_matched,
    }


def _rolling_ratio(matched: pd.Series, totals: pd.Series, window: int) -> pd.Series:
    """Ratio of rolling sums, which avoids averaging noisy daily ratios."""
    numerator = matched.rolling(window, min_periods=max(3, window // 4)).sum()
    denominator = totals.reindex(matched.index).rolling(
        window, min_periods=max(3, window // 4)
    ).sum()
    return (numerator / denominator).dropna()


def _rolling_sum(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=max(3, window // 4)).mean()


def _style_axis(axis: plt.Axes, ylabel: str, percent: bool = False) -> None:
    axis.set_xlabel("Dátum")
    axis.set_ylabel(ylabel)
    axis.grid(True, linestyle="--", alpha=0.45)
    if percent:
        axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=2))
    axis.xaxis.set_major_locator(mdates.YearLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axis.margins(x=0.01)


def plot_daily_count(axis: plt.Axes, series: dict[str, pd.Series]) -> None:
    counts = series["daily_count"]
    axis.plot(counts.index, counts.values, color=LINE_COLOR, linewidth=0.6, alpha=0.45,
              label="Napi érték")
    axis.plot(counts.index, _rolling_sum(counts, 28).values, color=TREND_COLOR,
              linewidth=1.4, label="28 napos átlag")
    _style_axis(axis, "Találatot tartalmazó cikkek (db)")
    axis.legend(loc="upper left", fontsize=8, frameon=True)
    axis.set_title("(a) Napi cikkszám", loc="left", fontsize=10, fontweight="bold")


def plot_weekly_count(axis: plt.Axes, series: dict[str, pd.Series], panel: str = "(b)") -> None:
    counts = series["weekly_count"]
    dates = counts.index.to_timestamp()
    axis.bar(dates, counts.values, width=5.5, color=BAR_COLOR, alpha=0.75, label="Heti érték")
    axis.plot(dates, _rolling_sum(counts, 4).values, color=TREND_COLOR, linewidth=1.4,
              label="4 hetes átlag")
    _style_axis(axis, "Találatot tartalmazó cikkek (db)")
    axis.legend(loc="upper left", fontsize=8, frameon=True)
    axis.set_title(f"{panel} Heti cikkszám", loc="left", fontsize=10, fontweight="bold")


def plot_daily_rate(axis: plt.Axes, series: dict[str, pd.Series]) -> None:
    rate = series["daily_rate"]
    axis.plot(rate.index, rate.values, color=LINE_COLOR, linewidth=0.6, alpha=0.35,
              label="Napi arány")
    smooth = _rolling_ratio(series["daily_matched"], series["daily_totals"], 28)
    axis.plot(smooth.index, smooth.values, color=TREND_COLOR, linewidth=1.4,
              label="28 napos arány")
    _style_axis(axis, "Találatok / kiértékelt mondatok", percent=True)
    axis.legend(loc="upper left", fontsize=8, frameon=True)
    axis.set_title("(c) Napi arány", loc="left", fontsize=10, fontweight="bold")


def plot_weekly_rate(axis: plt.Axes, series: dict[str, pd.Series], panel: str = "(d)") -> None:
    rate = series["weekly_rate"]
    dates = rate.index.to_timestamp()
    axis.bar(dates, rate.values, width=5.5, color=BAR_COLOR, alpha=0.75, label="Heti arány")
    smooth = _rolling_ratio(series["weekly_matched"], series["weekly_totals"], 4)
    axis.plot(smooth.index.to_timestamp(), smooth.values, color=TREND_COLOR, linewidth=1.4,
              label="4 hetes arány")
    _style_axis(axis, "Találatok / kiértékelt mondatok", percent=True)
    axis.legend(loc="upper left", fontsize=8, frameon=True)
    axis.set_title(f"{panel} Heti arány", loc="left", fontsize=10, fontweight="bold")


def make_plots(result: dict[str, Any], output_dir: Path, stem: str,
               combined_panels: str = "all") -> list[Path]:
    """Save the four individual plots and one combined figure.

    ``combined_panels="weekly"`` writes a two-panel combined figure with only
    the weekly count and weekly rate, which is less noisy for the paper.
    """
    series = build_series(result)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use(PLOT_STYLE if PLOT_STYLE in plt.style.available else "default")

    panels = [
        ("daily_count", plot_daily_count),
        ("weekly_count", plot_weekly_count),
        ("daily_rate", plot_daily_rate),
        ("weekly_rate", plot_weekly_rate),
    ]

    saved: list[Path] = []
    for name, plotter in panels:
        figure, axis = plt.subplots(figsize=(8.0, 3.4), dpi=200)
        plotter(axis, series)
        figure.tight_layout()
        path = output_dir / f"{stem}_{name}.pdf"
        figure.savefig(path, bbox_inches="tight")
        plt.close(figure)
        saved.append(path)

    if combined_panels == "weekly":
        figure, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=200)
        plot_weekly_count(axes[0], series, panel="(a)")
        plot_weekly_rate(axes[1], series, panel="(b)")
        figure.tight_layout(pad=1.0)
        combined = output_dir / f"{stem}_combined_weekly.pdf"
    else:
        figure, axes = plt.subplots(2, 2, figsize=(11.2, 6.6), dpi=200)
        for axis, (_, plotter) in zip(axes.flat, panels):
            plotter(axis, series)
        figure.tight_layout(pad=1.0)
        combined = output_dir / f"{stem}_combined.pdf"
    figure.savefig(combined, bbox_inches="tight")
    plt.close(figure)
    saved.append(combined)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluated-triplets-path", type=Path,
                        default=Path("output/evaluated_triplets.json"))
    parser.add_argument("--rank", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=Path("doc/figs"))
    parser.add_argument("--stem", type=str, default="narrative_greece_bailout")
    parser.add_argument("--combined", choices=("all", "weekly"), default="all",
                        help="Panel layout of the combined figure (default: all).")
    args = parser.parse_args()

    result = load_narrative(args.evaluated_triplets_path, args.rank)
    saved = make_plots(result, args.output_dir, args.stem, args.combined)
    print(f"Narrative: {result['triplet_str']}")
    for path in saved:
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
