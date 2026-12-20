"""Modèles Pydantic pour la Phase 3 (croisements statistiques, corrélations et outliers)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from datascout.ingest.models import PivotType


class CorrelationSignal(BaseModel):
    """Signal de corrélation entre une métrique de la table gauche et une de la table droite."""

    left_table: str
    left_column: str
    right_table: str
    right_column: str
    pivot_type: PivotType | None = None
    pivot_key: str
    n_obs: int
    pearson_r: float
    pearson_p: float
    spearman_rho: float
    spearman_p: float
    q_value: float = Field(ge=0.0, le=1.0, description="p-value ajustée Benjamini-Hochberg (FDR)")
    partial_r: float | None = None
    partial_p: float | None = None
    control_column: str | None = None
    significant: bool = False
    spurious_size_warning: bool = False

    @property
    def pair_label(self) -> str:
        return f"{self.left_column} <-> {self.right_column}"


class OutlierRecord(BaseModel):
    """Entité pivot présentant un écart résiduel fort par rapport à la relation attendue."""

    pivot_value: str
    left_value: float
    right_value: float
    expected_right: float
    residual: float
    robust_z: float


class CrossAnalysisReport(BaseModel):
    """Rapport complet du croisement statistique entre deux tables sur une clé de pivot."""

    left_table: str
    right_table: str
    left_key: str
    right_key: str
    pivot_type: PivotType | None = None
    aggregation: str = "mean"
    joined_rows: int
    total_pairs_tested: int
    fdr_alpha: float
    control_column: str | None = None
    signals: list[CorrelationSignal] = Field(default_factory=list)
    top_outliers: dict[str, list[OutlierRecord]] = Field(default_factory=dict)

    @property
    def significant_signals(self) -> list[CorrelationSignal]:
        return [s for s in self.signals if s.significant]
