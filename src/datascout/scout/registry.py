"""Registre multi-sources unifié pour la découverte et le téléchargement (Phase 1)."""

from __future__ import annotations

import re
from pathlib import Path

import httpx

from datascout.scout.datagouv import DataGouvClient
from datascout.scout.eurostat import EurostatClient
from datascout.scout.huggingface import HuggingFaceClient
from datascout.scout.models import DatasetCandidate, DownloadRecord
from datascout.scout.scoring import DEFAULT_ALLOWED_FORMATS
from datascout.scout.worldbank import WorldBankClient

VALID_SOURCES = ("datagouv", "worldbank", "huggingface", "eurostat")

SOURCE_ALIASES: dict[str, str] = {
    "datagouv": "datagouv",
    "data.gouv.fr": "datagouv",
    "dg": "datagouv",
    "worldbank": "worldbank",
    "wb": "worldbank",
    "huggingface": "huggingface",
    "hf": "huggingface",
    "eurostat": "eurostat",
    "eu": "eurostat",
}

RE_WB_CODE = re.compile(r"^[A-Za-z]{2,}(?:\.[A-Za-z0-9_]+){2,}$")


def normalize_source_name(source: str) -> str:
    key = source.strip().lower()
    if key in SOURCE_ALIASES:
        return SOURCE_ALIASES[key]
    raise ValueError(
        f"Source '{source}' inconnue. Sources supportées : {', '.join(VALID_SOURCES)} ou 'all'."
    )


def parse_sources_arg(source_arg: str) -> list[str]:
    """Transforme '--source all' ou '--source wb,eu' en liste canonique de sources."""
    cleaned = source_arg.strip().lower()
    if cleaned in ("all", "*"):
        return list(VALID_SOURCES)

    resolved: list[str] = []
    for part in cleaned.split(","):
        if not part.strip():
            continue
        norm = normalize_source_name(part)
        if norm not in resolved:
            resolved.append(norm)
    if not resolved:
        return ["datagouv"]
    return resolved


def infer_source(dataset_id_or_slug: str, explicit_source: str | None = None) -> str:
    """Déduit automatiquement la source depuis le préfixe du slug ou le format de l'identifiant."""
    if explicit_source and explicit_source.strip().lower() not in ("", "auto", "all"):
        return normalize_source_name(explicit_source)

    raw = dataset_id_or_slug.strip()
    lower = raw.lower()
    if lower.startswith("wb-") or RE_WB_CODE.match(raw):
        return "worldbank"
    if lower.startswith("hf-") or "/" in raw:
        return "huggingface"
    if lower.startswith("eu-"):
        return "eurostat"
    return "datagouv"


def search_multi_sources(
    query: str,
    *,
    sources: list[str],
    limit: int = 15,
    pages: int = 1,
    formats: set[str] | frozenset[str] = DEFAULT_ALLOWED_FORMATS,
    organization: str | None = None,
    tag: str | None = None,
    max_reuses: int | None = None,
    min_score: float = 0.0,
) -> tuple[list[DatasetCandidate], list[str]]:
    """Interroge une ou plusieurs sources ouvertes et fusionne les candidats par score décroissant."""
    by_source: dict[str, list[DatasetCandidate]] = {}
    warnings: list[str] = []
    per_source_limit = max(limit, 15)

    for src in sources:
        norm_src = normalize_source_name(src)
        try:
            if norm_src == "datagouv":
                with DataGouvClient() as client:
                    found = client.search(
                        query,
                        page_size=40,
                        pages=pages,
                        formats=formats,
                        organization=organization,
                        tag=tag,
                        max_reuses=max_reuses,
                        min_score=min_score,
                    )[:per_source_limit]
            elif norm_src == "worldbank":
                with WorldBankClient() as client:
                    found = client.search(
                        query,
                        limit=per_source_limit,
                        max_reuses=max_reuses,
                        min_score=min_score,
                    )
            elif norm_src == "huggingface":
                with HuggingFaceClient() as client:
                    found = client.search(
                        query,
                        limit=per_source_limit,
                        formats=formats,
                        max_reuses=max_reuses,
                        min_score=min_score,
                    )
            elif norm_src == "eurostat":
                with EurostatClient() as client:
                    found = client.search(
                        query,
                        limit=per_source_limit,
                        max_reuses=max_reuses,
                        min_score=min_score,
                    )
            else:
                found = []
            if found:
                by_source[norm_src] = found
        except httpx.HTTPError as exc:
            if len(sources) == 1:
                raise
            warnings.append(f"{norm_src}: {exc}")

    if len(by_source) <= 1:
        merged = [d for bucket in by_source.values() for d in bucket]
        return merged[:limit], warnings

    # En mode multi-sources, garantit une diversité équilibrée (quota initial par source active, puis tri par score)
    quota = max(2, limit // len(by_source))
    selected: list[DatasetCandidate] = []
    overflow: list[DatasetCandidate] = []
    for bucket in by_source.values():
        selected.extend(bucket[:quota])
        overflow.extend(bucket[quota:])

    if len(selected) < limit and overflow:
        overflow.sort(key=lambda d: (d.score.total if d.score else 0.0, -d.reuses, -d.views), reverse=True)
        selected.extend(overflow[: limit - len(selected)])

    selected.sort(
        key=lambda d: (d.score.total if d.score else 0.0, -d.reuses, -d.views),
        reverse=True,
    )
    return selected[:limit], warnings


def get_dataset_any(
    dataset_id_or_slug: str,
    *,
    source: str | None = None,
    formats: set[str] | frozenset[str] | None = None,
) -> DatasetCandidate:
    """Récupère un dataset depuis la source appropriée (explicite ou auto-détectée)."""
    resolved = infer_source(dataset_id_or_slug, explicit_source=source)
    if resolved == "worldbank":
        with WorldBankClient() as client:
            return client.get_dataset(dataset_id_or_slug)
    if resolved == "huggingface":
        with HuggingFaceClient() as client:
            return client.get_dataset(dataset_id_or_slug, formats=formats)
    if resolved == "eurostat":
        with EurostatClient() as client:
            return client.get_dataset(dataset_id_or_slug)
    with DataGouvClient() as client:
        return client.get_dataset(dataset_id_or_slug, formats=formats)


def download_dataset_any(
    dataset: DatasetCandidate,
    *,
    dest_dir: Path | None = None,
    resource_id: str | None = None,
    max_size_mb: float | None = 250.0,
) -> DownloadRecord:
    """Télécharge un DatasetCandidate via le connecteur correspondant à sa source."""
    resolved = normalize_source_name(dataset.source)
    if resolved == "worldbank":
        with WorldBankClient() as client:
            return client.download_dataset(
                dataset,
                dest_dir=dest_dir,
                resource_id=resource_id,
                max_size_mb=max_size_mb,
            )
    if resolved == "huggingface":
        with HuggingFaceClient() as client:
            return client.download_dataset(
                dataset,
                dest_dir=dest_dir,
                resource_id=resource_id,
                max_size_mb=max_size_mb,
            )
    if resolved == "eurostat":
        with EurostatClient() as client:
            return client.download_dataset(
                dataset,
                dest_dir=dest_dir,
                resource_id=resource_id,
                max_size_mb=max_size_mb,
            )
    with DataGouvClient() as client:
        return client.download_dataset(
            dataset,
            dest_dir=dest_dir,
            resource_id=resource_id,
            max_size_mb=max_size_mb,
        )
