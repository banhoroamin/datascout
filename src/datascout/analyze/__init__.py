"""Phase 3 — Croisement statistique, corrélations partielles, outliers et filtrage FDR."""

from datascout.analyze.engine import (
    analyze_cross,
    build_joined_frame,
    compute_partial_correlation,
    detect_pair_outliers,
)
from datascout.analyze.models import CorrelationSignal, CrossAnalysisReport, OutlierRecord

__all__ = [
    "CorrelationSignal",
    "CrossAnalysisReport",
    "OutlierRecord",
    "analyze_cross",
    "build_joined_frame",
    "compute_partial_correlation",
    "detect_pair_outliers",
]
