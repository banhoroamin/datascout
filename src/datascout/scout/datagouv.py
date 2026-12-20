"""Client API data.gouv.fr (recherche, inspection et téléchargement local)."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlparse

import httpx

from datascout.config import (
    DATAGOUV_API_BASE,
    DEFAULT_TIMEOUT_SECONDS,
    PROJECT_ROOT,
    RAW_DIR,
    USER_AGENT,
)
from datascout.scout.models import DatasetCandidate, DownloadRecord, ResourceInfo
from datascout.scout.scoring import DEFAULT_ALLOWED_FORMATS, pick_best_resource, score_dataset


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _parse_resource(raw: dict[str, Any]) -> ResourceInfo | None:
    url = raw.get("url") or raw.get("latest")
    res_id = raw.get("id")
    if not url or not res_id:
        return None

    metrics = raw.get("metrics") or {}
    schema = raw.get("schema") or {}
    schema_name = schema.get("name") if isinstance(schema, dict) else None

    return ResourceInfo(
        id=str(res_id),
        title=str(raw.get("title") or ""),
        format=str(raw.get("format") or ""),
        url=str(url),
        filesize=raw.get("filesize"),
        mime=raw.get("mime"),
        last_modified=_parse_dt(raw.get("last_modified")),
        created_at=_parse_dt(raw.get("created_at")),
        views=int(metrics.get("views") or 0),
        schema_name=schema_name,
    )


def _parse_dataset(raw: dict[str, Any], allowed_formats: set[str] | frozenset[str] | None) -> DatasetCandidate:
    org = raw.get("organization") or {}
    org_name = org.get("name") if isinstance(org, dict) else None
    metrics = raw.get("metrics") or {}

    resources: list[ResourceInfo] = []
    for item in raw.get("resources") or []:
        parsed = _parse_resource(item)
        if parsed is not None:
            resources.append(parsed)

    candidate = DatasetCandidate(
        source="data.gouv.fr",
        id=str(raw["id"]),
        slug=str(raw.get("slug") or raw["id"]),
        title=str(raw.get("title") or ""),
        organization=org_name,
        description=str(raw.get("description") or ""),
        page_url=str(raw.get("page") or ""),
        tags=[str(t) for t in (raw.get("tags") or [])],
        license=raw.get("license"),
        frequency=raw.get("frequency"),
        created_at=_parse_dt(raw.get("created_at")),
        last_modified=_parse_dt(raw.get("last_modified")),
        views=int(metrics.get("views") or 0),
        reuses=int(metrics.get("reuses") or 0),
        followers=int(metrics.get("followers") or 0),
        resources=resources,
    )
    candidate.best_resource = pick_best_resource(resources, allowed_formats=allowed_formats)
    candidate.score = score_dataset(candidate, allowed_formats=allowed_formats)
    return candidate


def _safe_filename(resource: ResourceInfo, fallback_stem: str) -> str:
    parsed_path = Path(urlparse(resource.url).path).name
    name = parsed_path or resource.title or fallback_stem
    # Nettoie les caractères spéciaux
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or fallback_stem
    ext = resource.normalized_format
    if ext and not name.lower().endswith(f".{ext}"):
        name = f"{name}.{ext}"
    return name


class DataGouvClient:
    """Client léger et synchrone pour l'API publique data.gouv.fr v1."""

    def __init__(
        self,
        base_url: str = DATAGOUV_API_BASE,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            follow_redirects=True,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def search(
        self,
        query: str,
        *,
        page_size: int = 40,
        pages: int = 1,
        formats: set[str] | frozenset[str] = DEFAULT_ALLOWED_FORMATS,
        organization: str | None = None,
        tag: str | None = None,
        max_reuses: int | None = None,
        min_score: float = 0.0,
    ) -> list[DatasetCandidate]:
        """Recherche des datasets sur data.gouv.fr et les trie par score de sous-exploitation."""
        allowed = {f.lower().strip() for f in formats if f.strip()}
        seen_ids: set[str] = set()
        candidates: list[DatasetCandidate] = []

        for page in range(1, max(1, pages) + 1):
            params: dict[str, Any] = {
                "q": query,
                "page": page,
                "page_size": min(100, max(1, page_size)),
            }
            if organization:
                params["organization"] = organization
            if tag:
                params["tag"] = tag

            resp = self._client.get("/datasets/", params=params)
            resp.raise_for_status()
            payload = resp.json()
            items = payload.get("data") or []
            if not items:
                break

            for raw in items:
                ds_id = str(raw.get("id") or "")
                if not ds_id or ds_id in seen_ids:
                    continue
                seen_ids.add(ds_id)

                candidate = _parse_dataset(raw, allowed_formats=allowed)
                if candidate.best_resource is None:
                    continue
                if max_reuses is not None and candidate.reuses > max_reuses:
                    continue
                if candidate.score and candidate.score.total < min_score:
                    continue
                candidates.append(candidate)

            if not payload.get("next_page"):
                break

        candidates.sort(
            key=lambda d: (d.score.total if d.score else 0.0, -d.reuses, -d.views),
            reverse=True,
        )
        return candidates

    def get_dataset(
        self,
        dataset_id_or_slug: str,
        *,
        formats: set[str] | frozenset[str] | None = None,
    ) -> DatasetCandidate:
        """Récupère les métadonnées complètes d'un dataset par son ID ou slug."""
        resp = self._client.get(f"/datasets/{dataset_id_or_slug}/")
        resp.raise_for_status()
        return _parse_dataset(resp.json(), allowed_formats=formats)

    def download_dataset(
        self,
        dataset: DatasetCandidate,
        *,
        dest_dir: Path | None = None,
        resource_id: str | None = None,
        max_size_mb: float | None = 250.0,
    ) -> DownloadRecord:
        """Télécharge la meilleure ressource (ou celle demandée) + metadata.json dans data/raw/."""
        resource: ResourceInfo | None
        if resource_id:
            resource = next((r for r in dataset.resources if r.id == resource_id), None)
            if resource is None:
                raise ValueError(f"Ressource '{resource_id}' introuvable dans le dataset '{dataset.slug}'.")
        else:
            resource = dataset.best_resource or pick_best_resource(dataset.resources)
            if resource is None:
                raise ValueError(f"Aucune ressource tabulaire exploitable trouvée pour '{dataset.slug}'.")

        max_bytes = int(max_size_mb * 1024 * 1024) if max_size_mb is not None else None
        if max_bytes is not None and resource.filesize is not None and resource.filesize > max_bytes:
            size_mb = resource.filesize / (1024 * 1024)
            raise ValueError(
                f"Ressource trop volumineuse ({size_mb:.1f} Mo > limite {max_size_mb:.0f} Mo). "
                "Passez --max-size-mb pour augmenter la limite."
            )

        base_dir = (dest_dir or RAW_DIR) / dataset.slug
        base_dir.mkdir(parents=True, exist_ok=True)
        filename = _safe_filename(resource, fallback_stem=dataset.slug)
        target_path = base_dir / filename

        bytes_written = 0
        with httpx.Client(
            timeout=httpx.Timeout(connect=15.0, read=60.0, write=30.0, pool=15.0),
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
        ) as dl_client, dl_client.stream("GET", resource.url) as response:
            response.raise_for_status()
            with target_path.open("wb") as fh:
                for chunk in response.iter_bytes(chunk_size=65_536):
                    bytes_written += len(chunk)
                    if max_bytes is not None and bytes_written > max_bytes:
                        fh.close()
                        target_path.unlink(missing_ok=True)
                        raise ValueError(
                            f"Téléchargement interrompu : le fichier dépasse {max_size_mb:.0f} Mo."
                        )
                    fh.write(chunk)

        try:
            rel_local_file = str(target_path.resolve().relative_to(PROJECT_ROOT))
        except ValueError:
            rel_local_file = str(target_path)

        record = DownloadRecord(
            downloaded_at=datetime.now(UTC),
            source=dataset.source,
            local_file=rel_local_file,
            file_size_bytes=bytes_written,
            downloaded_resource=resource,
            dataset=dataset,
        )
        metadata_path = base_dir / "metadata.json"
        metadata_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        return record
