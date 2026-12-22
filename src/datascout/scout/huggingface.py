"""Connecteur Hugging Face Hub Datasets (Parquet / CSV) — 100 % gratuit, sans clé API."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlparse

import httpx

from datascout.config import (
    DEFAULT_TIMEOUT_SECONDS,
    HUGGINGFACE_API_BASE,
    HUGGINGFACE_PARQUET_API,
    PROJECT_ROOT,
    RAW_DIR,
    USER_AGENT,
)
from datascout.scout.models import DatasetCandidate, DownloadRecord, ResourceInfo
from datascout.scout.scoring import DEFAULT_ALLOWED_FORMATS, pick_best_resource, score_dataset

# Modalités non-tabulaires (audio / vision / vidéo) à exclure pour un labo d'analyse statistique
EXCLUDED_HF_TAG_PREFIXES = (
    "modality:audio",
    "modality:image",
    "modality:video",
    "task_categories:automatic-speech-recognition",
    "task_categories:text-to-speech",
    "task_categories:audio-",
    "task_categories:image-",
    "task_categories:object-detection",
    "task_categories:video-",
)
# Estimation de taille d'après les tags size_categories de Hugging Face
SIZE_CATEGORY_BYTES: dict[str, int] = {
    "n<1k": 80_000,
    "1k<n<10k": 650_000,
    "10k<n<100k": 6_000_000,
    "100k<n<1m": 40_000_000,
    "1m<n<10m": 220_000_000,
    "10m<n<100m": 900_000_000,
    "100m<n<1b": 4_000_000_000,
    "n>1b": 15_000_000_000,
}


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def hf_repo_to_slug(repo_id: str) -> str:
    parts = repo_id.strip().strip("/").split("/", 1)
    cleaned = [re.sub(r"[^a-zA-Z0-9._-]+", "-", p).lower() for p in parts]
    return "hf-" + "--".join(cleaned)


def _estimate_size_from_tags(tags: list[str]) -> int | None:
    for tag in tags:
        lower = tag.lower()
        if lower.startswith("size_categories:"):
            cat = lower.split(":", 1)[1].strip()
            if cat in SIZE_CATEGORY_BYTES:
                return SIZE_CATEGORY_BYTES[cat]
    return None


def _clean_tags(tags: list[str]) -> list[str]:
    out: list[str] = []
    for tag in tags:
        if any(tag.startswith(p) for p in ("region:", "arxiv:", "doi:")):
            continue
        if ":" in tag:
            prefix, val = tag.split(":", 1)
            if prefix in ("task_categories", "language", "size_categories", "format"):
                out.append(val)
                continue
        out.append(tag)
    return out[:10]


def _safe_filename(resource: ResourceInfo, fallback_stem: str) -> str:
    parsed_path = Path(urlparse(resource.url).path).name
    name = parsed_path or resource.title or fallback_stem
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or fallback_stem
    ext = resource.normalized_format
    if ext and not name.lower().endswith(f".{ext}"):
        name = f"{name}.{ext}"
    return name


class HuggingFaceClient:
    """Client léger pour rechercher et télécharger des datasets tabulaires sur Hugging Face Hub."""

    def __init__(
        self,
        base_url: str = HUGGINGFACE_API_BASE,
        parquet_api_url: str = HUGGINGFACE_PARQUET_API,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.parquet_api_url = parquet_api_url.rstrip("/")
        self._client = httpx.Client(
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

    def _resolve_repo_resources(self, repo_id: str, raw_meta: dict[str, Any] | None = None) -> list[ResourceInfo]:
        """Résout les vrais fichiers Parquet/CSV téléchargeables d'un dépôt Hugging Face."""
        resources: list[ResourceInfo] = []
        mod_dt = _parse_dt((raw_meta or {}).get("lastModified"))

        # 1. Serveur officiel auto-Parquet de Hugging Face (fournit URL directe + taille exacte en octets)
        try:
            pq_resp = self._client.get(
                f"{self.parquet_api_url}/parquet",
                params={"dataset": repo_id},
            )
            if pq_resp.status_code == 200:
                pq_files = pq_resp.json().get("parquet_files") or []
                for idx, item in enumerate(pq_files):
                    url = item.get("url")
                    if not url:
                        continue
                    cfg = item.get("config") or "default"
                    split = item.get("split") or "train"
                    fname = item.get("filename") or f"{idx:04d}.parquet"
                    # Léger bonus implicite au split 'train' en le plaçant proprement
                    title = f"{cfg}/{split}/{fname}"
                    resources.append(
                        ResourceInfo(
                            id=f"pq-{cfg}-{split}-{idx}",
                            title=title,
                            format="parquet",
                            url=str(url),
                            filesize=int(item["size"]) if item.get("size") is not None else None,
                            last_modified=mod_dt,
                            schema_name="huggingface/parquet",
                        )
                    )
        except httpx.HTTPError:
            pass

        if resources:
            # Préfère les shards 'train' si présents
            train_res = [r for r in resources if "/train/" in r.title]
            return train_res + [r for r in resources if "/train/" not in r.title]

        # 2. Fallback sur les fichiers bruts (siblings) du dépôt git HF
        meta = raw_meta
        if meta is None or "siblings" not in meta:
            resp = self._client.get(f"{self.base_url}/api/datasets/{repo_id}")
            resp.raise_for_status()
            meta = resp.json()

        for idx, sib in enumerate(meta.get("siblings") or []):
            rfile = str(sib.get("rfilename") or "")
            lower = rfile.lower()
            fmt = ""
            for ext in ("parquet", "csv.gz", "csv", "tsv"):
                if lower.endswith(f".{ext}"):
                    fmt = ext
                    break
            if not fmt:
                continue
            url = f"{self.base_url}/datasets/{repo_id}/resolve/main/{rfile}"
            resources.append(
                ResourceInfo(
                    id=f"sib-{idx}",
                    title=rfile,
                    format=fmt,
                    url=url,
                    filesize=sib.get("size"),
                    last_modified=mod_dt,
                )
            )
        return resources

    def _raw_to_candidate(
        self,
        raw: dict[str, Any],
        *,
        resources: list[ResourceInfo] | None = None,
        allowed_formats: set[str] | frozenset[str] | None = DEFAULT_ALLOWED_FORMATS,
    ) -> DatasetCandidate | None:
        if raw.get("private") or raw.get("gated"):
            return None

        repo_id = str(raw.get("id") or "").strip()
        if not repo_id:
            return None

        raw_tags = [str(t) for t in (raw.get("tags") or [])]
        if any(t.lower().startswith(EXCLUDED_HF_TAG_PREFIXES) for t in raw_tags) and not any(
            t.lower() == "modality:tabular" for t in raw_tags
        ):
            return None
        mod_dt = _parse_dt(raw.get("lastModified"))
        created_dt = _parse_dt(raw.get("createdAt"))

        if resources is None:
            # Lors d'un search rapide, construit une ressource virtuelle à partir des tags format/taille
            est_size = _estimate_size_from_tags(raw_tags)
            has_parquet = any(t.lower() == "format:parquet" for t in raw_tags)
            fmt = "parquet" if has_parquet else "csv"
            placeholder = ResourceInfo(
                id="hf-auto",
                title=f"{repo_id} ({fmt.upper()})",
                format=fmt,
                url=f"{self.base_url}/datasets/{repo_id}",
                filesize=est_size,
                last_modified=mod_dt,
                schema_name="huggingface/auto" if has_parquet else None,
            )
            res_list = [placeholder]
        else:
            res_list = resources

        author = raw.get("author") or (repo_id.split("/", 1)[0] if "/" in repo_id else None)
        license_tags = [t.split(":", 1)[1] for t in raw_tags if t.startswith("license:")]

        candidate = DatasetCandidate(
            source="huggingface",
            id=repo_id,
            slug=hf_repo_to_slug(repo_id),
            title=repo_id,
            organization=str(author) if author else "Hugging Face Community",
            description=str(raw.get("description") or ""),
            page_url=f"{self.base_url}/datasets/{repo_id}",
            tags=_clean_tags(raw_tags),
            license=license_tags[0] if license_tags else None,
            created_at=created_dt,
            last_modified=mod_dt,
            views=int(raw.get("downloads") or 0),
            reuses=int(raw.get("likes") or 0),
            followers=int(raw.get("likes") or 0),
            resources=res_list,
        )
        candidate.best_resource = pick_best_resource(res_list, allowed_formats=allowed_formats)
        if candidate.best_resource is None:
            return None
        candidate.score = score_dataset(candidate, allowed_formats=allowed_formats)
        return candidate

    def search(
        self,
        query: str,
        *,
        limit: int = 20,
        formats: set[str] | frozenset[str] = DEFAULT_ALLOWED_FORMATS,
        max_reuses: int | None = None,
        min_score: float = 0.0,
    ) -> list[DatasetCandidate]:
        """Recherche des datasets publics Parquet/CSV sur Hugging Face Hub."""
        allowed = {f.lower().strip() for f in formats if f.strip()}
        hf_filters: list[str] = []
        if "parquet" in allowed:
            hf_filters.append("format:parquet")
        elif "csv" in allowed:
            hf_filters.append("format:csv")

        params: dict[str, Any] = {
            "search": query,
            "full": "true",
            "limit": min(100, max(30, limit * 3)),
        }
        if hf_filters:
            params["filter"] = hf_filters[0]

        resp = self._client.get(f"{self.base_url}/api/datasets", params=params)
        resp.raise_for_status()
        items = resp.json()
        if not isinstance(items, list):
            return []

        query_lower = query.strip().lower()
        candidates_ranked: list[tuple[int, float, DatasetCandidate]] = []
        for raw in items:
            cand = self._raw_to_candidate(raw, allowed_formats=allowed)
            if cand is None:
                continue
            if max_reuses is not None and cand.reuses > max_reuses:
                continue
            if cand.score and cand.score.total < min_score:
                continue
            # Bonus si le dataset est explicitement tabulaire et si le nom du dataset (pas seulement l'auteur) matche
            raw_tags_lower = {str(t).lower() for t in (raw.get("tags") or [])}
            is_tabular = 1 if ("modality:tabular" in raw_tags_lower or "task_categories:tabular-classification" in raw_tags_lower or "task_categories:tabular-regression" in raw_tags_lower) else 0
            ds_name_only = cand.id.split("/", 1)[-1].lower()
            name_hit = 1 if any(tok in ds_name_only for tok in query_lower.split() if len(tok) >= 2) else 0
            tier = is_tabular * 2 + name_hit
            candidates_ranked.append((tier, cand.score.total if cand.score else 0.0, cand))

        candidates_ranked.sort(
            key=lambda item: (item[0], item[1], -item[2].reuses, -item[2].views),
            reverse=True,
        )
        return [c for _, _, c in candidates_ranked[:limit]]

    def _resolve_repo_id(self, dataset_id_or_slug: str) -> str:
        raw = dataset_id_or_slug.strip().strip("/")
        if "/" in raw and not raw.startswith("hf-"):
            return raw

        slug = raw.lower()
        if slug.startswith("hf-") and "--" in slug[3:]:
            owner, name = slug[3:].split("--", 1)
            candidate_repo = f"{owner}/{name}"
            check = self._client.get(f"{self.base_url}/api/datasets/{candidate_repo}")
            if check.status_code == 200:
                return str(check.json().get("id") or candidate_repo)

            # Fallback via recherche si le nom original contenait des tirets/underscores transformés
            search_resp = self._client.get(
                f"{self.base_url}/api/datasets",
                params={"search": name.replace("-", " "), "limit": 20},
            )
            if search_resp.status_code == 200:
                for item in search_resp.json():
                    item_id = str(item.get("id") or "")
                    if hf_repo_to_slug(item_id) == slug:
                        return item_id
            return candidate_repo

        return raw

    def get_dataset(
        self,
        dataset_id_or_slug: str,
        *,
        formats: set[str] | frozenset[str] | None = None,
    ) -> DatasetCandidate:
        repo_id = self._resolve_repo_id(dataset_id_or_slug)
        resp = self._client.get(f"{self.base_url}/api/datasets/{repo_id}")
        resp.raise_for_status()
        raw = resp.json()
        actual_id = str(raw.get("id") or repo_id)
        resources = self._resolve_repo_resources(actual_id, raw_meta=raw)
        cand = self._raw_to_candidate(raw, resources=resources, allowed_formats=formats)
        if cand is None:
            raise ValueError(f"Aucune ressource tabulaire ouverte trouvée pour '{repo_id}'.")
        return cand

    def download_dataset(
        self,
        dataset: DatasetCandidate,
        *,
        dest_dir: Path | None = None,
        resource_id: str | None = None,
        max_size_mb: float | None = 250.0,
    ) -> DownloadRecord:
        """Résout et télécharge le meilleur fichier Parquet/CSV d'un dataset Hugging Face."""
        # Si le dataset vient d'un search rapide (ressource virtuelle 'hf-auto'), résout les vrais fichiers
        if len(dataset.resources) == 1 and dataset.resources[0].id == "hf-auto":
            dataset = self.get_dataset(dataset.id)

        if resource_id:
            resource = next((r for r in dataset.resources if r.id == resource_id), None)
            if resource is None:
                raise ValueError(f"Ressource '{resource_id}' introuvable dans '{dataset.id}'.")
        else:
            # Préfère un shard train sous la limite de taille si possible
            max_b = int(max_size_mb * 1024 * 1024) if max_size_mb is not None else None
            fitting = [
                r
                for r in dataset.resources
                if max_b is None or r.filesize is None or r.filesize <= max_b
            ]
            train_fitting = [r for r in fitting if "/train/" in r.title]
            pool = train_fitting or fitting or dataset.resources
            resource = pool[0] if train_fitting else pick_best_resource(pool)
            if resource is None:
                raise ValueError(f"Aucune ressource tabulaire exploitable trouvée pour '{dataset.id}'.")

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
        with (
            httpx.Client(
                timeout=httpx.Timeout(connect=15.0, read=90.0, write=30.0, pool=15.0),
                headers={"User-Agent": USER_AGENT},
                follow_redirects=True,
            ) as dl_client,
            dl_client.stream("GET", resource.url) as response,
        ):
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
            source="huggingface",
            local_file=rel_local_file,
            file_size_bytes=bytes_written,
            downloaded_resource=resource,
            dataset=dataset,
        )
        (base_dir / "metadata.json").write_text(record.model_dump_json(indent=2), encoding="utf-8")
        return record
