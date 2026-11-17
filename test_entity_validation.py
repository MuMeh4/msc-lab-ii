import sys

import numpy as np
import pandas as pd
import pytest

# Mirror src/triplet_verification.py: sentence-transformers imports torchvision
# only when available, and the local torchvision package is incompatible.
# Register the stub before the importorskip checks.
sys.modules.setdefault("torchvision", None)

pytest.importorskip("nltk")
pytest.importorskip("sentence_transformers")

from src.triplet_verification import (
    check_triplet_entities,
    check_triplet_in_text,
    evaluate_triplets_on_articles_batch,
)


class FakeEmbeddingModel:
    def encode(self, values, **kwargs):
        return np.ones((len(values), 4), dtype=float)


def test_entity_validator_matches_alias_and_normalizes_possessive():
    triplet = {"agent": "Federal Reserve", "verb": "raise", "patient": "interest rates"}

    result = check_triplet_entities(triplet, "The Fed's interest rates rose.")

    assert result["entity_match"] is True
    assert result["agent_match"] is True
    assert result["patient_match"] is True


def test_entity_validator_rejects_wrong_agent():
    triplet = {"agent": "Federal Reserve", "verb": "raise", "patient": "interest rates"}

    result = check_triplet_entities(triplet, "The European Central Bank raised interest rates.")

    assert result["entity_match"] is False
    assert result["agent_match"] is False
    assert result["patient_match"] is True


def test_single_text_entity_check_is_opt_in():
    triplet = {"agent": "Federal Reserve", "verb": "raise", "patient": "interest rates"}
    text = "The European Central Bank raised interest rates."

    semantic_only = check_triplet_in_text(triplet, text, FakeEmbeddingModel(), threshold=0.5)
    entity_filtered = check_triplet_in_text(
        triplet,
        text,
        FakeEmbeddingModel(),
        threshold=0.5,
        entity_check=True,
    )

    assert semantic_only["found"] is True
    assert entity_filtered["found"] is False
    assert entity_filtered["semantic_match"] is True


def test_batch_entity_check_rejects_semantic_false_positive():
    triplet = {"agent": "Federal Reserve", "verb": "raise", "patient": "interest rates"}
    articles = pd.DataFrame(
        {
            "Article": ["The European Central Bank raised interest rates."],
            "Headline": ["Rates decision"],
            "Date": ["2026-01-01"],
        }
    )

    results = evaluate_triplets_on_articles_batch(
        [triplet],
        articles,
        x=1,
        threshold=0.5,
        model=FakeEmbeddingModel(),
        article_chunk_size=1,
        print_summary=False,
        entity_check=True,
    )

    assert results[0]["found_articles"] == 0
    assert len(results[0]["rejected_matches"]) == 1
    assert results[0]["rejected_matches"][0]["matches_above_threshold"] == 1
    assert results[0]["daily_sentence_totals"] == {"2026-01-01": 1}


def test_batch_records_matches_above_threshold_and_daily_totals():
    triplet = {"agent": "Federal Reserve", "verb": "raise", "patient": "interest rates"}
    articles = pd.DataFrame(
        {
            "Article": [
                "The Federal Reserve raised interest rates. "
                "The European Central Bank held rates. "
                "Markets rose afterwards."
            ],
            "Headline": ["Rates decision"],
            "Date": ["2026-01-01"],
        }
    )

    results = evaluate_triplets_on_articles_batch(
        [triplet],
        articles,
        x=1,
        threshold=0.5,
        model=FakeEmbeddingModel(),
        article_chunk_size=1,
        print_summary=False,
    )

    assert results[0]["found_articles"] == 1
    assert results[0]["matches"][0]["matches_above_threshold"] == 3
    assert results[0]["daily_sentence_totals"] == {"2026-01-01": 3}


def test_batch_daily_total_counts_non_matching_articles():
    triplet = {"agent": "Federal Reserve", "verb": "raise", "patient": "interest rates"}
    articles = pd.DataFrame(
        {
            "Article": ["The Federal Reserve raised interest rates. Markets rose."],
            "Headline": ["Rates decision"],
            "Date": ["2026-01-02"],
        }
    )

    results = evaluate_triplets_on_articles_batch(
        [triplet],
        articles,
        x=1,
        threshold=10.0,  # impossible threshold: no match, but sentences still count
        model=FakeEmbeddingModel(),
        article_chunk_size=1,
        print_summary=False,
    )

    assert results[0]["found_articles"] == 0
    # The denominator includes all evaluated sentences, not only matched ones.
    assert results[0]["daily_sentence_totals"] == {"2026-01-02": 2}
