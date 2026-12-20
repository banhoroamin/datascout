"""Phase 4 — Couche IA (Gemini Flash) & détection de research gaps (OpenAlex)."""

from datascout.ai.gemini import enrich_column_in_duckdb, synthesize_research_gap
from datascout.ai.models import AcademicWork, EnrichmentResult, ResearchGapReport
from datascout.ai.openalex import OpenAlexClient, compute_gap_score

__all__ = [
    "AcademicWork",
    "EnrichmentResult",
    "OpenAlexClient",
    "ResearchGapReport",
    "compute_gap_score",
    "enrich_column_in_duckdb",
    "synthesize_research_gap",
]
