"""Phase 1 — Découverte automatisée et scoring de datasets sous-exploités."""

from datascout.scout.datagouv import DataGouvClient
from datascout.scout.models import DatasetCandidate, DownloadRecord, ResourceInfo, ScoreBreakdown
from datascout.scout.scoring import pick_best_resource, score_dataset

__all__ = [
    "DataGouvClient",
    "DatasetCandidate",
    "DownloadRecord",
    "ResourceInfo",
    "ScoreBreakdown",
    "pick_best_resource",
    "score_dataset",
]
