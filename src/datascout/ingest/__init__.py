"""Phase 2 — Ingestion DuckDB, profiling et détection automatique de pivots."""

from datascout.ingest.models import ColumnProfile, JoinCandidate, PivotType, TableProfile
from datascout.ingest.pivots import detect_pivot, normalize_pivot_sql
from datascout.ingest.warehouse import LabWarehouse, sanitize_table_name

__all__ = [
    "ColumnProfile",
    "JoinCandidate",
    "LabWarehouse",
    "PivotType",
    "TableProfile",
    "detect_pivot",
    "normalize_pivot_sql",
    "sanitize_table_name",
]
