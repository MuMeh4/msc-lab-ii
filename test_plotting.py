from src.main import plot_triplet_occurrences


def _result(rank: int, with_totals: bool = True):
    matches = [
        {
            "headline": "h",
            "date": "2023-01-10T12:00:00Z",
            "max_similarity": 0.8,
            "matches_above_threshold": 2,
            "best_match": "Fed raised rates.",
        },
        {
            "headline": "h2",
            "date": "2023-02-03T12:00:00Z",
            "max_similarity": 0.7,
            "matches_above_threshold": 1,
            "best_match": "Rates rose.",
        },
    ]
    result = {
        "rank": rank,
        "triplet": {"agent": "Fed", "verb": "raise", "patient": "rates"},
        "triplet_str": f"triplet {rank}",
        "checked_articles": 10,
        "found_articles": 2,
        "matches": matches,
    }
    if with_totals:
        result["daily_sentence_totals"] = {"2023-01-10": 100, "2023-02-03": 50}
    return result


def test_plot_triplet_occurrences_normalized(tmp_path):
    results = [_result(1), _result(2)]
    paths = plot_triplet_occurrences(results, tmp_path)

    assert len(paths) == 3
    assert (tmp_path / "plots" / "triplet_01_occurrences.png").exists()
    assert (tmp_path / "plots" / "all_triplets_timeline.png").exists()


def test_plot_triplet_occurrences_legacy_fallback(tmp_path):
    results = [_result(1, with_totals=False), _result(2, with_totals=False)]
    paths = plot_triplet_occurrences(results, tmp_path)

    assert len(paths) == 3
    assert (tmp_path / "plots" / "triplet_02_occurrences.png").exists()
