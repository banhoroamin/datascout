"""Modèles Pydantic pour la Phase 2 (ingestion, profiling et pivots)."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class PivotType(StrEnum):
    """Types de clés de pivot joignables détectées automatiquement."""

    CODE_INSEE = "code_insee"
    DEPARTEMENT = "departement"
    COUNTRY_ISO = "country_iso"
    YEAR = "year"
    DATE = "date"
    SIREN = "siren"
    SIRET = "siret"
    CODE_NAF = "code_naf"


class ColumnProfile(BaseModel):
    """Profil statistique et sémantique d'une colonne de table DuckDB."""

    name: str
    dtype: str
    null_count: int = 0
    null_pct: float = 0.0
    distinct_count: int = 0
    sample_values: list[str] = Field(default_factory=list)
    min_value: str | None = None
    max_value: str | None = None
    pivot_type: PivotType | None = None
    pivot_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    pivot_reason: str = ""


class TableProfile(BaseModel):
    """Profil complet d'une table ingérée dans DuckDB."""

    table_name: str
    source_slug: str | None = None
    source_file: str
    ingested_at: datetime
    row_count: int
    column_count: int
    columns: list[ColumnProfile] = Field(default_factory=list)

    @property
    def pivots(self) -> list[ColumnProfile]:
        return [c for c in self.columns if c.pivot_type is not None]


class JoinCandidate(BaseModel):
    """Paire de tables joignables via une clé de pivot commune avec chevauchement réel."""

    left_table: str
    left_column: str
    right_table: str
    right_column: str
    pivot_type: PivotType
    confidence: float = Field(ge=0.0, le=1.0)
    overlap_count: int = 0
    left_distinct: int = 0
    right_distinct: int = 0
    left_coverage_pct: float = 0.0
    right_coverage_pct: float = 0.0
