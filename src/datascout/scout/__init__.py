"""Phase 1 — Découverte automatisée multi-sources et scoring de datasets sous-exploités."""

from datascout.scout.datagouv import DataGouvClient
from datascout.scout.eurostat import EurostatClient
from datascout.scout.huggingface import HuggingFaceClient
from datascout.scout.models import DatasetCandidate, DownloadRecord, ResourceInfo, ScoreBreakdown
from datascout.scout.registry import (
    VALID_SOURCES,
    download_dataset_any,
    get_dataset_any,
    infer_source,
    parse_sources_arg,
    search_multi_sources,
)
from datascout.scout.scoring import pick_best_resource, score_dataset
from datascout.scout.worldbank import WorldBankClient

__all__ = [
    "VALID_SOURCES",
    "DataGouvClient",
    "DatasetCandidate",
    "DownloadRecord",
    "EurostatClient",
    "HuggingFaceClient",
    "ResourceInfo",
    "ScoreBreakdown",
    "WorldBankClient",
    "download_dataset_any",
    "get_dataset_any",
    "infer_source",
    "parse_sources_arg",
    "pick_best_resource",
    "score_dataset",
    "search_multi_sources",
]
