"""Modèles Pydantic pour la Phase 4 (OpenAlex research gap & enrichissement Gemini)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AcademicWork(BaseModel):
    """Publication académique issue d'OpenAlex."""

    id: str
    title: str
    publication_year: int | None = None
    cited_by_count: int = 0
    authors: list[str] = Field(default_factory=list)
    journal: str | None = None
    doi: str | None = None
    open_access_url: str | None = None
    topics: list[str] = Field(default_factory=list)


class ResearchGapReport(BaseModel):
    """Évaluation du vide académique (research gap) via OpenAlex."""

    query: str
    total_works: int
    recent_works_5y: int
    median_citations_top: float = 0.0
    gap_score: float = Field(ge=0.0, le=100.0)
    gap_label: str
    top_works: list[AcademicWork] = Field(default_factory=list)
    ai_synthesis: str | None = None


class EnrichmentResult(BaseModel):
    """Résultat d'un enrichissement sémantique Gemini sur une table DuckDB."""

    table_name: str
    source_column: str
    target_column: str
    model: str
    distinct_values_processed: int
    rows_updated: int
    sample_mappings: dict[str, str] = Field(default_factory=dict)
