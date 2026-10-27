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
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DEFAULT_RANDOM_SEED, set_random_seed
from src.data import load_all_preprocessed_data, load_saved_triplets
from src.triplet_extraction import (
    NEWS_SYSTEM_INSTRUCTION,
    extract_text_triplets_batch,
    get_mistral_client,
)
from src.triplet_grouping import group_triplets
from src.triplet_verification import (
    evaluate_triplets_on_articles_batch,
    get_embedding_model,
    triplet_to_string,
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Triplet Extraction, Grouping, Evaluation, and Plotting Pipeline"
    )
    parser.add_argument(
        "--num-extract",
        type=int,
        default=250,
        help="Number of articles to extract triplets from via Mistral (default: 250)",
    )
    parser.add_argument(
        "--num-eval",
        type=int,
        default=10000,
        help="Number of articles to evaluate extracted triplets against (default: 10000)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of top triplet groups to evaluate by group size (default: 10)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="ministral-8b-2512",
        help="Mistral model name (default: ministral-8b-2512)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Cosine similarity threshold for occurrence detection (default: 0.50)",
    )
    parser.add_argument(
        "--distance-threshold",
        type=float,
        default=0.35,
        help="Distance threshold for agglomerative clustering (default: 0.35)",
    )
    parser.add_argument(
        "--wait-time",
        type=float,
        default=0.3,
        help="Wait time between Mistral API calls in seconds (default: 0.3)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Output directory for results and plots (default: output)",
    )
    parser.add_argument(
        "--extracted-triplets-path",
        type=str,
        default=None,
        help="Path to save or load extracted triplets (default: <output-dir>/news_triplets_<num-extract>.json)",
    )
    parser.add_argument(
        "--force-extract",
        action="store_true",
        help="Force re-extraction of triplets even if extracted JSON already exists",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for sentence embedding encoding (default: 256)",
    )
    parser.add_argument(
        "--article-chunk-size",
        type=int,
        default=2500,
        help="Number of articles to stream and evaluate per chunk to stay within RAM limits (default: 2500)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help=f"Random seed for sampling (default: {DEFAULT_RANDOM_SEED})",
    )
    return parser.parse_args()


def plot_triplet_occurrences(
    evaluated_results: List[Dict[str, Any]],
    output_dir: Path,
) -> List[Path]:
    """
    Plots occurrence timelines by date for each evaluated triplet and a combined summary plot.
    """
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved_plot_paths: List[Path] = []

    # Styling settings
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # 1. Individual plots for each triplet
    for idx, res in enumerate(evaluated_results):
        rank = idx + 1
        triplet_str = res["triplet_str"]
        found_articles = res["found_articles"]
        checked_articles = res["checked_articles"]
        matches = res["matches"]

        fig, ax = plt.subplots(figsize=(10, 5), dpi=150)

        if matches:
            dates = []
            for m in matches:
                d = m.get("date")
                if d is not None and pd.notna(d):
                    dates.append(pd.to_datetime(d, utc=True))

            if dates:
                dates_series = pd.Series(dates)
                monthly = dates_series.dt.tz_localize(None).dt.to_period("M").value_counts().sort_index()
                x_vals = monthly.index.to_timestamp()
                y_vals = monthly.values

                ax.bar(
                    x_vals,
                    y_vals,
                    width=25,
                    color="#1f77b4",
                    edgecolor="#0d47a1",
                    alpha=0.85,
                    label="Monthly Mentions",
                )
                if len(x_vals) > 1:
                    ax.plot(x_vals, y_vals, color="#e65100", linewidth=1.8, marker="o", markersize=4)

                ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
                ax.xaxis.set_major_locator(mdates.AutoDateLocator())
                plt.xticks(rotation=45, ha="right", fontsize=9)
            else:
                ax.text(0.5, 0.5, "No valid dates found in matches", ha="center", va="center", transform=ax.transAxes)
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
        ax.set_title(
            f"Rank #{rank}: \"{title_str}\"\nTotal Mentions: {found_articles} / {checked_articles} articles ({found_articles / max(1, checked_articles) * 100:.2f}%)",
            fontsize=11,
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel("Date", fontsize=10, labelpad=8)
        ax.set_ylabel("Articles Count", fontsize=10, labelpad=8)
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
            matches = res["matches"]

            dates = [
                pd.to_datetime(m["date"], utc=True)
                for m in matches
                if m.get("date") is not None and pd.notna(m.get("date"))
            ]
            if dates:
                series = pd.Series(dates)
                monthly = series.dt.tz_localize(None).dt.to_period("M").value_counts().sort_index()
                ax.bar(
                    monthly.index.to_timestamp(),
                    monthly.values,
                    width=25,
                    color="#2b5c8f",
                    alpha=0.8,
                )
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            else:
                ax.text(0.5, 0.5, "0 occurrences", ha="center", va="center", transform=ax.transAxes, color="#888888")

            ax.set_title(f"#{rank}: {short_title} ({res['found_articles']})", fontsize=9, fontweight="bold")
            ax.tick_params(axis="both", labelsize=8)
            ax.grid(True, linestyle=":", alpha=0.4)

        # Hide any unused subplots
        for j in range(len(evaluated_results), len(axes_flat)):
            fig.delaxes(axes_flat[j])

        fig.suptitle(
            "Top Triplet Occurrences Timeline Across Evaluated Articles",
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
    evaluated_results: List[Dict[str, Any]],
    top_groups: List[Dict[str, Any]],
    output_dir: Path,
) -> Tuple[Path, Path]:
    """
    Saves evaluated triplet results to JSON and a summary CSV.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "evaluated_triplets.json"
    csv_path = output_dir / "evaluated_triplets_summary.csv"

    # Enrich evaluated results with group statistics
    enriched_results: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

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
                    "best_match": str(m["best_match"]),
                }
            )

        triplet_obj = res["triplet"]
        triplet_clean = {
            "agent": triplet_obj.get("agent", "") if isinstance(triplet_obj, dict) else "",
            "verb": triplet_obj.get("verb", "") if isinstance(triplet_obj, dict) else "",
            "patient": triplet_obj.get("patient", "") if isinstance(triplet_obj, dict) else "",
        } if isinstance(triplet_obj, dict) else str(triplet_obj)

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
            "matches": clean_matches,
        }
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
        else output_dir / f"news_triplets_{args.num_extract}.json"
    )

    print("\n" + "=" * 80)
    print("STARTING TRIPLET EXTRACTION, GROUPING & EVALUATION PIPELINE")
    print("=" * 80)
    print(f"Extraction articles: {args.num_extract} | Model: {args.model}")
    print(f"Clustering method : Agglomerative (distance_threshold: {args.distance_threshold})")
    print(f"Top-K groups      : {args.top_k}")
    print(f"Evaluation sample : {args.num_eval} articles (similarity threshold: {args.threshold})")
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
        print(f"Connecting to Mistral API (model: {args.model})...")
        client = get_mistral_client()
        await extract_text_triplets_batch(
            client=client,
            df=news_df,
            text_column="Article",
            system_instruction=NEWS_SYSTEM_INSTRUCTION,
            num_texts=args.num_extract,
            output_path=extracted_path,
            model=args.model,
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


def main():
    args = parse_arguments()
    asyncio.run(run_pipeline(args))


if __name__ == "__main__":
    main()
