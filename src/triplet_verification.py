"""
Module for verifying semantic presence of (Agent, Verb, Patient) triplets in texts
using Sentence-BERT bi-encoder embeddings and cosine similarity.
"""

import sys

# Prevent torchvision warnings/incompatibilities if sentence_transformers imports it
sys.modules.setdefault("torchvision", None)

import re
from typing import Any

import nltk
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from src.config import DEFAULT_RANDOM_SEED

DEFAULT_ENTITY_ALIASES: dict[str, list[str]] = {
    "the federal reserve": ["the fed", "fed"],
    "federal reserve": ["the fed", "fed"],
    "european central bank": ["ecb", "the ecb"],
}


def ensure_nltk_resources() -> None:
    """Ensure required NLTK sentence tokenization models are downloaded."""
    for resource in ["punkt_tab", "punkt"]:
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


def get_embedding_model(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    """
    Ensure dependencies and return the SentenceTransformer embedding model.
    """
    ensure_nltk_resources()
    return SentenceTransformer(model_name)


def triplet_to_string(triplet: dict[str, str] | list[str] | tuple[str, ...] | str) -> str:
    """
    Reconstructs an (Agent, Verb, Patient) triplet into a natural language string.
    Supports:
      - dict format: {"agent": "...", "verb": "...", "patient": "..."}
      - list/tuple format: ["Agent", "Verb", "Patient"]
      - raw string format: "Agent Verb Patient"
    """
    if isinstance(triplet, dict):
        agent = triplet.get("agent", "").strip()
        verb = triplet.get("verb", "").strip()
        patient = triplet.get("patient", "").strip()
        return f"{agent} {verb} {patient}".strip()
    elif isinstance(triplet, (list, tuple)) and len(triplet) >= 3:
        return f"{str(triplet[0]).strip()} {str(triplet[1]).strip()} {str(triplet[2]).strip()}".strip()
    elif isinstance(triplet, str):
        return triplet.strip()
    else:
        raise ValueError(f"Unsupported triplet format: {triplet}")


def _normalize_entity_text(value: str) -> str:
    """Normalize text for case-insensitive entity phrase matching."""
    normalized = value.casefold().replace("’", "'")
    normalized = re.sub(r"['’]s\b", "", normalized)
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _date_key(value: Any) -> str | None:
    """Normalize a date-like value to a UTC calendar date string (YYYY-MM-DD)."""
    if value is None:
        return None
    try:
        timestamp = pd.to_datetime(str(value), utc=True, errors="coerce")
    except (TypeError, ValueError):
        return None
    if pd.isna(timestamp):
        return None
    return pd.Timestamp(timestamp).strftime("%Y-%m-%d")


def check_triplet_entities(
    triplet: dict[str, str] | list[str] | tuple[str, ...] | str,
    text: str,
    aliases: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """
    Check whether the triplet's agent and patient phrases occur in candidate text.

    Aliases are keyed by the canonical agent or patient phrase and may contain
    alternative spellings or abbreviations. The verb is intentionally excluded:
    semantic matching remains responsible for validating the action.
    """
    if not isinstance(text, str):
        text = ""

    if isinstance(triplet, dict):
        agent = str(triplet.get("agent", ""))
        patient = str(triplet.get("patient", ""))
    elif isinstance(triplet, (list, tuple)) and len(triplet) >= 3:
        agent = str(triplet[0])
        patient = str(triplet[2])
    else:
        # Raw strings do not expose reliable agent/patient boundaries.
        return {
            "entity_match": False,
            "agent_match": False,
            "patient_match": False,
            "matched_agent": None,
            "matched_patient": None,
            "entity_reason": "Entity validation requires structured triplets.",
        }

    normalized_text = _normalize_entity_text(text)
    alias_map = {**DEFAULT_ENTITY_ALIASES, **(aliases or {})}

    def find_phrase(value: str) -> tuple[bool, str | None]:
        candidates = [value]
        for key, values in alias_map.items():
            if _normalize_entity_text(key) == _normalize_entity_text(value):
                candidates.extend(values)
        for candidate in candidates:
            normalized_candidate = _normalize_entity_text(str(candidate))
            if normalized_candidate and re.search(
                rf"(?<!\w){re.escape(normalized_candidate)}(?!\w)", normalized_text
            ):
                return True, str(candidate)
        return False, None

    agent_match, matched_agent = find_phrase(agent)
    patient_match, matched_patient = find_phrase(patient)
    entity_match = agent_match and patient_match
    if entity_match:
        reason = "Agent and patient phrases matched."
    elif not agent_match and not patient_match:
        reason = "Neither agent nor patient matched."
    elif not agent_match:
        reason = "Agent did not match."
    else:
        reason = "Patient did not match."

    return {
        "entity_match": entity_match,
        "agent_match": agent_match,
        "patient_match": patient_match,
        "matched_agent": matched_agent,
        "matched_patient": matched_patient,
        "entity_reason": reason,
    }


def chunk_text_into_sliding_windows(text: str, window_size: int = 2, step: int = 1) -> list[str]:
    """
    Splits target text into individual sentences and overlapping sliding windows of sentences.
    Preserves multi-sentence context and passive/split constructions across clauses.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    try:
        sentences = [s.strip() for s in nltk.sent_tokenize(text) if s.strip()]
    except Exception:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]

    if not sentences:
        return [text.strip()]

    chunks: list[str] = []
    # 1. Single sentences
    for sent in sentences:
        if sent not in chunks:
            chunks.append(sent)

    # 2. Multi-sentence sliding windows (if more than 1 sentence exists)
    if len(sentences) > 1 and window_size > 1:
        for i in range(0, len(sentences) - window_size + 1, step):
            win = " ".join(sentences[i : i + window_size])
            if win not in chunks:
                chunks.append(win)

    return chunks


def check_triplet_in_text(
    triplet: dict[str, str] | list[str] | tuple[str, ...] | str,
    text: str,
    model: SentenceTransformer,
    threshold: float = 0.70,
    window_size: int = 2,
    step: int = 1,
    top_k: int = 3,
    entity_check: bool = False,
    aliases: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """
    Checks whether a given triplet is semantically present in the target text using
    Sentence-BERT embeddings and cosine similarity against sliding text windows.

    Returns:
        dict with:
            - found (bool): whether max similarity exceeds the threshold
            - threshold (float): the similarity cutoff used
            - max_similarity (float): highest cosine similarity observed
            - best_match (str): text chunk that yielded the highest similarity
            - top_matches (list): top_k matching chunks with similarity scores
            - num_chunks (int): number of evaluated sentence chunks in the text
    """
    triplet_phrase = triplet_to_string(triplet)
    chunks = chunk_text_into_sliding_windows(text, window_size=window_size, step=step)

    if not chunks:
        return {
            "triplet": triplet,
            "triplet_phrase": triplet_phrase,
            "found": False,
            "semantic_match": False,
            "entity_check_enabled": entity_check,
            **check_triplet_entities(triplet, "", aliases=aliases),
            "threshold": threshold,
            "max_similarity": 0.0,
            "best_match": None,
            "top_matches": [],
            "num_chunks": 0,
        }

    # Encode triplet and text chunks into dense vector space
    triplet_embedding = model.encode([triplet_phrase], convert_to_numpy=True)
    chunk_embeddings = model.encode(chunks, convert_to_numpy=True)

    # Compute cosine similarity
    similarities = cosine_similarity(triplet_embedding, chunk_embeddings)[0]

    # Rank matches
    ranked_indices = np.argsort(similarities)[::-1]
    top_matches = [
        {"chunk": chunks[idx], "similarity": float(similarities[idx])}
        for idx in ranked_indices[:top_k]
    ]

    max_sim = float(similarities[ranked_indices[0]])
    semantic_match = bool(max_sim >= threshold)
    entity_result = check_triplet_entities(
        triplet,
        chunks[ranked_indices[0]],
        aliases=aliases,
    )
    is_present = semantic_match and (not entity_check or entity_result["entity_match"])
    is_present_num = len([chunk for chunk in similarities if chunk >= threshold])

    return {
        "triplet": triplet,
        "triplet_phrase": triplet_phrase,
        "found": is_present,
        "found_num": is_present_num,
        "semantic_match": semantic_match,
        "entity_check_enabled": entity_check,
        **entity_result,
        "threshold": threshold,
        "max_similarity": max_sim,
        "best_match": chunks[ranked_indices[0]],
        "top_matches": top_matches,
        "num_chunks": len(chunks),
    }


def search_triplet_in_dataframe(
    triplet: dict[str, str] | list[str] | tuple[str, ...] | str,
    df: pd.DataFrame,
    text_column: str,
    model: SentenceTransformer,
    threshold: float = 0.70,
    top_k: int = 5,
) -> pd.DataFrame:
    """
    Searches for the presence of a triplet across rows of a pandas DataFrame (e.g. news_df or fed_df).
    """
    results = []
    for idx, row in df.iterrows():
        text = row[text_column]
        if not isinstance(text, str) or not text.strip():
            continue
        res = check_triplet_in_text(triplet, text, model=model, threshold=threshold, top_k=1)
        results.append(
            {
                "row_index": idx,
                "found": res["found"],
                "max_similarity": res["max_similarity"],
                "best_snippet": res["best_match"],
            }
        )

    res_df = pd.DataFrame(results)
    if not res_df.empty:
        res_df = res_df.sort_values(by="max_similarity", ascending=False).head(top_k)
    return res_df


def check_triplet_on_random_articles(
    triplet: dict[str, str] | list[str] | tuple[str, ...] | str,
    articles_df: pd.DataFrame,
    x: int = 500,
    threshold: float = 0.5,
    model: SentenceTransformer | None = None,
    window_size: int = 1,
    random_state: int | None = DEFAULT_RANDOM_SEED,
    verbose: bool = True,
    entity_check: bool = False,
    aliases: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """
    Checks semantic presence of a given triplet in a random sample of `x` articles from `articles_df`.

    Returns the per-article matches plus ``daily_sentence_totals``, a mapping of
    calendar date to the number of evaluated sentence chunks, which downstream
    market analysis uses to compute daily sentence match rates.
    """
    if model is None:
        model = get_embedding_model()

    triplet_str = triplet_to_string(triplet)
    n_samples = min(x, len(articles_df))
    sampled_df = articles_df.sample(n=n_samples, random_state=random_state)

    if verbose:
        print(f"\nTarget triplet: {triplet_str}")
        print(f"Scanning {n_samples} randomly sampled news articles (threshold >= {threshold})...")
        print("-" * 80)

    found_articles = 0
    matches = []
    rejected_matches = []
    daily_sentence_totals: dict[str, int] = {}
    daily_article_totals: dict[str, int] = {}

    for idx, row in sampled_df.iterrows():
        article_text = row.get("Article")
        if not isinstance(article_text, str) or not article_text.strip():
            continue

        res = check_triplet_in_text(
            triplet=triplet,
            text=article_text,
            model=model,
            threshold=threshold,
            window_size=window_size,
            top_k=5,
            entity_check=entity_check,
            aliases=aliases,
        )

        date_key = _date_key(row.get("Date"))
        if date_key is not None:
            daily_sentence_totals[date_key] = (
                daily_sentence_totals.get(date_key, 0) + int(res.get("num_chunks", 0))
            )
            daily_article_totals[date_key] = daily_article_totals.get(date_key, 0) + 1

        if res["found"]:
            found_articles += 1
            matches_above_threshold = res.get("found_num", 1)
            headline = row.get("Headline", "N/A")
            date = row.get("Date", "N/A")
            match = {
                "article_idx": idx,
                "headline": headline,
                "date": date,
                "max_similarity": res["max_similarity"],
                "matches_above_threshold": matches_above_threshold,
                "best_match": res["best_match"],
            }
            if entity_check:
                match.update(
                    {
                        "entity_match": res["entity_match"],
                        "entity_reason": res["entity_reason"],
                    }
                )
            matches.append(match)
            if verbose:
                print(f"\n[Article #{idx}] {date} | Headline: {headline}")
                print(f"  Max similarity: {res['max_similarity']:.4f}")
                print(f'  Matching sentence: "{res["best_match"]}"')

                for match in res["top_matches"][1:]:
                    if match["similarity"] >= threshold:
                        print(f"  Additional match ({match['similarity']:.4f}): \"{match['chunk']}\"")
        elif entity_check and res["semantic_match"]:
            rejected_matches.append(
                {
                    "article_idx": idx,
                    "headline": row.get("Headline", "N/A"),
                    "date": row.get("Date", "N/A"),
                    "max_similarity": res["max_similarity"],
                    "matches_above_threshold": res.get("found_num", 1),
                    "best_match": res["best_match"],
                    "entity_match": res["entity_match"],
                    "entity_reason": res["entity_reason"],
                }
            )

    if verbose:
        print("\n" + "-" * 80)
        print(f"Finished scan. Found triplet in {found_articles} of {n_samples} checked articles.")

    result = {
        "triplet": triplet,
        "triplet_str": triplet_str,
        "checked_articles": n_samples,
        "found_articles": found_articles,
        "matches": matches,
        "daily_sentence_totals": daily_sentence_totals,
        "daily_article_totals": daily_article_totals,
    }
    if entity_check:
        result["rejected_matches"] = rejected_matches
    return result


def evaluate_triplets_on_articles_batch(
    triplets: list[dict[str, str] | list[str] | tuple[str, ...] | str],
    articles_df: pd.DataFrame,
    x: int = 10000,
    threshold: float = 0.5,
    model: SentenceTransformer | None = None,
    window_size: int = 1,
    step: int = 1,
    batch_size: int = 256,
    article_chunk_size: int = 25000,
    random_state: int | None = DEFAULT_RANDOM_SEED,
    print_summary: bool = True,
    entity_check: bool = False,
    aliases: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    """
    High-throughput, memory-safe batched semantic evaluation of multiple triplets across articles.
    Streams articles in manageable chunks (default 25000 articles per chunk) to keep RAM usage
    minimal (< 500 MB) and avoid Out-Of-Memory (OOM) kills on large datasets (e.g. 100k+ articles).

    Returns:
        list of dicts matching evaluate_triplets_on_articles format:
            [{'triplet': ..., 'triplet_str': ..., 'checked_articles': ..., 'found_articles': ...,
              'matches': [...], 'daily_sentence_totals': {'YYYY-MM-DD': n_sentences}}, ...]

        Each match includes ``matches_above_threshold``, the number of sentence
        chunks in that article whose similarity meets the threshold. The
        ``daily_sentence_totals`` mapping records the denominator needed to turn
        daily matched-article counts into daily sentence match rates.
    """
    if model is None:
        model = get_embedding_model()

    if not triplets:
        return []

    n_samples = min(x, len(articles_df))
    sampled_df = articles_df.sample(n=n_samples, random_state=random_state)

    triplet_strings = [triplet_to_string(t) for t in triplets]
    # Pre-encode target triplets once: shape (num_triplets, embed_dim)
    triplet_embeddings = model.encode(
        triplet_strings,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    all_matches: list[list[dict[str, Any]]] = [[] for _ in triplets]
    all_rejected_matches: list[list[dict[str, Any]]] = [[] for _ in triplets]
    total_valid_articles = 0
    # Calendar date -> number of evaluated sentence chunks across all sampled articles.
    daily_sentence_totals: dict[str, int] = {}
    # Calendar date -> number of evaluated articles across all sampled articles.
    daily_article_totals: dict[str, int] = {}

    # Stream articles in chunks to prevent memory explosion
    num_chunks = int(np.ceil(n_samples / article_chunk_size))
    for chunk_idx in tqdm(range(num_chunks), desc="Processing article chunks"):
        start_row = chunk_idx * article_chunk_size
        end_row = min(start_row + article_chunk_size, n_samples)
        chunk_slice = sampled_df.iloc[start_row:end_row]

        chunk_sentences: list[str] = []
        # (row_index, headline, date, start_idx, end_idx)
        article_spans: list[tuple[Any, Any, Any, int, int]] = []

        for idx, row in chunk_slice.iterrows():
            article_text = row.get("Article")
            if not isinstance(article_text, str) or not article_text.strip():
                continue

            windows = chunk_text_into_sliding_windows(article_text, window_size=window_size, step=step)
            if not windows:
                continue

            s_idx = len(chunk_sentences)
            chunk_sentences.extend(windows)
            e_idx = len(chunk_sentences)
            date_value = row.get("Date", "N/A")
            date_key = _date_key(date_value)
            if date_key is not None:
                daily_sentence_totals[date_key] = (
                    daily_sentence_totals.get(date_key, 0) + len(windows)
                )
                daily_article_totals[date_key] = daily_article_totals.get(date_key, 0) + 1
            article_spans.append((idx, row.get("Headline", "N/A"), date_value, s_idx, e_idx))

        if not chunk_sentences:
            continue

        total_valid_articles += len(article_spans)

        # Batch encode sentences for this slice
        chunk_embeddings = model.encode(
            chunk_sentences,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        # Matrix multiply: (num_triplets, len(chunk_sentences))
        sim_matrix = np.dot(triplet_embeddings, chunk_embeddings.T)

        for t_idx in range(len(triplets)):
            t_sims = sim_matrix[t_idx]
            for row_idx, headline, date, s_idx, e_idx in article_spans:
                span_sims = t_sims[s_idx:e_idx]
                max_local_idx = int(np.argmax(span_sims))
                max_sim = float(span_sims[max_local_idx])

                if max_sim >= threshold:
                    best_match = chunk_sentences[s_idx + max_local_idx]
                    entity_result = check_triplet_entities(
                        triplets[t_idx],
                        best_match,
                        aliases=aliases,
                    )
                    match = {
                        "article_idx": row_idx,
                        "headline": headline,
                        "date": date,
                        "max_similarity": max_sim,
                        "matches_above_threshold": int(np.count_nonzero(span_sims >= threshold)),
                        "best_match": best_match,
                    }
                    if entity_check:
                        match.update(
                            {
                                "entity_match": entity_result["entity_match"],
                                "entity_reason": entity_result["entity_reason"],
                            }
                        )
                    if not entity_check or entity_result["entity_match"]:
                        all_matches[t_idx].append(match)
                    else:
                        all_rejected_matches[t_idx].append(match)

        # Free temporary allocations explicitly
        del chunk_sentences
        del article_spans
        del chunk_embeddings
        del sim_matrix

    all_results: list[dict[str, Any]] = []
    for t_idx, (triplet, triplet_str) in enumerate(zip(triplets, triplet_strings)):
        matches = all_matches[t_idx]
        all_results.append(
            {
                "triplet": triplet,
                "triplet_str": triplet_str,
                "checked_articles": total_valid_articles,
                "found_articles": len(matches),
                "matches": matches,
                "daily_sentence_totals": daily_sentence_totals,
                "daily_article_totals": daily_article_totals,
            }
        )
        if entity_check:
            all_results[-1]["rejected_matches"] = all_rejected_matches[t_idx]

    if print_summary:
        print("\n" + "=" * 80)
        print("FINAL SUMMARY ACROSS ALL TRIPLETS")
        print("=" * 80)
        for res in all_results:
            print(f"- Triplet: \"{res['triplet_str']}\" -> Found in {res['found_articles']}/{res['checked_articles']} articles")
            for match in res["matches"][:5]:
                print(f"               Sentence: {match['best_match']}, similarity: {match['max_similarity']:.4f}")
            if len(res["matches"]) > 5:
                print(f"               ... and {len(res['matches']) - 5} more matching articles.")

    return all_results


def evaluate_triplets_on_articles(
    triplets: list[dict[str, str] | list[str] | str],
    articles_df: pd.DataFrame,
    x: int = 50,
    threshold: float = 0.5,
    model: SentenceTransformer | None = None,
    window_size: int = 1,
    random_state: int | None = DEFAULT_RANDOM_SEED,
    verbose: bool = False,
    print_summary: bool = True,
    use_batch: bool = True,
    entity_check: bool = False,
    aliases: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    """
    Evaluates a collection of triplets against randomly sampled articles from `articles_df`.
    Uses high-throughput batching by default when evaluating multiple articles.
    """
    if use_batch and len(triplets) > 1 and x >= 10:
        return evaluate_triplets_on_articles_batch(
            triplets=triplets,
            articles_df=articles_df,
            x=x,
            threshold=threshold,
            model=model,
            window_size=window_size,
            random_state=random_state,
            print_summary=print_summary,
            entity_check=entity_check,
            aliases=aliases,
        )

    if model is None:
        model = get_embedding_model()

    all_results = []
    for triplet in tqdm(triplets, desc="Verifying triplets"):
        result = check_triplet_on_random_articles(
            triplet=triplet,
            articles_df=articles_df,
            x=x,
            threshold=threshold,
            model=model,
            window_size=window_size,
            random_state=random_state,
            verbose=verbose,
            entity_check=entity_check,
            aliases=aliases,
        )
        all_results.append(result)

    if print_summary:
        print("\n" + "=" * 80)
        print("FINAL SUMMARY ACROSS ALL TRIPLETS")
        print("=" * 80)
        for res in all_results:
            print(f"- Triplet: \"{res['triplet_str']}\" -> Found in {res['found_articles']}/{res['checked_articles']} articles")
            for match in res["matches"]:
                print(f"               Sentence: {match['best_match']}, similarity: {match['max_similarity']:.4f}")

    return all_results


def run_verification_test_cases(model: SentenceTransformer | None = None) -> None:
    """
    Runs reference test cases for semantic triplet verification:
      1. General domain triplet (Apple acquired Beats)
      2. Financial domain triplet (Federal Reserve raise interest rates)
    """
    if model is None:
        model = get_embedding_model()

    # Test Case 1: Example from suggestion ([Apple, acquired, Beats])
    triplet_example = ["Apple", "acquired", "Beats"]
    candidate_texts_1 = {
        "Passive Voice": (
            "In a landmark consumer electronics move, Beats was bought by Apple for roughly $3 billion. "
            "The deal bolstered Apple's upcoming music subscription platform."
        ),
        "Synonym / Phrasing Variation": (
            "Apple finalized its acquisition of headphone maker Beats Electronics yesterday. "
            "Analysts cheered the transaction across Wall Street."
        ),
        "Unrelated Text (Negative Control)": (
            "Microsoft declared a quarterly dividend payout to common shareholders. "
            "Enterprise cloud revenue showed steady acceleration in the recent fiscal period."
        ),
    }

    print(f"=== Test Case 1: Checking Triplet {triplet_example} ===\n")
    for label, text in candidate_texts_1.items():
        result = check_triplet_in_text(triplet_example, text, model=model, threshold=0.75)
        print(f"[{label}]")
        print(f"  Found (>= 0.75): {result['found']}")
        print(f"  Max Similarity : {result['max_similarity']:.4f}")
        print(f"  Best Matching Chunk: {result['best_match']}")
        print()

    # Test Case 2: Financial Triplet from Federal Reserve Domain
    fed_triplet = {
        "agent": "the Federal Reserve",
        "verb": "raise",
        "patient": "interest rates",
    }
    candidate_texts_2 = {
        "Direct Action (Past Tense + Details)": (
            "The Federal Reserve raised its benchmark interest rate by 25 basis points at the conclusion "
            "of its monetary policy meeting, citing ongoing labor market tightness."
        ),
        "Passive Voice Construction": (
            "Borrowing costs and short-term interest rates were raised by the Federal Reserve to combat "
            "persistent inflationary pressures across the core economy."
        ),
        "Negative Control (Other Central Bank)": (
            "The European Central Bank maintained its deposit facility rate unchanged at 3.75 percent, "
            "reiterating a data-dependent stance for forthcoming decisions."
        ),
    }

    print(f"=== Test Case 2: Checking Fed Triplet {fed_triplet} ===\n")
    for label, text in candidate_texts_2.items():
        res = check_triplet_in_text(fed_triplet, text, model=model, threshold=0.70)
        print(f"[{label}]")
        print(f"  Found (>= 0.70): {res['found']}")
        print(f"  Max Similarity : {res['max_similarity']:.4f}")
        print(f"  Best Matching Chunk: {res['best_match']}")
        print()
