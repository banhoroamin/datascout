"""Tests unitaires pour la Phase 4 (score de research gap OpenAlex & parsing)."""

from datascout.ai.openalex import _parse_work, compute_gap_score


def test_compute_gap_score_ranks_virgin_topic_above_saturated() -> None:
    virgin_score, virgin_label = compute_gap_score(total_works=8, recent_works_5y=2)
    niche_score, _ = compute_gap_score(total_works=80, recent_works_5y=20)
    crowded_score, crowded_label = compute_gap_score(total_works=50_000, recent_works_5y=30_000)

    assert virgin_score >= 80.0
    assert "Très fort" in virgin_label
    assert virgin_score > niche_score > crowded_score
    assert crowded_score < 30.0
    assert "Faible" in crowded_label


def test_parse_openalex_work_handles_nested_fields() -> None:
    raw = {
        "id": "https://openalex.org/W12345",
        "title": "Wealth inequality and firm creation across French municipalities",
        "publication_year": 2024,
        "cited_by_count": 12,
        "doi": "https://doi.org/10.1234/example",
        "authorships": [
            {"author": {"display_name": "Alice Martin"}},
            {"author": {"display_name": "Bob Dupont"}},
        ],
        "primary_location": {"source": {"display_name": "Regional Studies"}},
        "open_access": {"oa_url": "https://example.org/paper.pdf"},
        "topics": [{"display_name": "Entrepreneurship"}, {"display_name": "Regional Economics"}],
    }
    work = _parse_work(raw)
    assert work.publication_year == 2024
    assert work.cited_by_count == 12
    assert work.authors == ["Alice Martin", "Bob Dupont"]
    assert work.journal == "Regional Studies"
    assert work.open_access_url == "https://example.org/paper.pdf"
    assert "Entrepreneurship" in work.topics
