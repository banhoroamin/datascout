"""Connecteur World Bank Open Data (WDI & Governance) — 100 % gratuit, sans clé API."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import time
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

import httpx

from datascout.config import (
    CACHE_DIR,
    DEFAULT_TIMEOUT_SECONDS,
    PROJECT_ROOT,
    RAW_DIR,
    USER_AGENT,
    WORLDBANK_API_BASE,
)
from datascout.scout.models import DatasetCandidate, DownloadRecord, ResourceInfo
from datascout.scout.scoring import score_dataset

# Sources World Bank ciblées : 2 = World Development Indicators, 3 = Worldwide Governance Indicators
WB_CATALOG_SOURCES = ("2", "3")
CATALOG_TTL_SECONDS = 7 * 86_400

# Quelques indicateurs ultra-classiques très cités (pénalité de sous-exploitation réaliste)
HEADLINE_INDICATORS: frozenset[str] = frozenset(
    {
        "NY.GDP.MKTP.CD",
        "NY.GDP.MKTP.KD.ZG",
        "NY.GDP.PCAP.CD",
        "SP.POP.TOTL",
        "FP.CPI.TOTL.ZG",
        "SL.UEM.TOTL.ZS",
        "SI.POV.GINI",
    }
)


def _norm_text(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_str = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return ascii_str.lower()


def _tokenize(query: str) -> list[str]:
    return [tok for tok in re.split(r"[^a-z0-9]+", _norm_text(query)) if len(tok) >= 2]


def wb_code_to_slug(code: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", code.lower()).strip("-")
    return f"wb-{cleaned}"


def _code_to_metric_column(code: str) -> str:
    col = re.sub(r"[^a-z0-9]+", "_", code.lower()).strip("_")
    return f"wb_{col}" if col else "wb_value"


def _estimate_wb_popularity(code: str) -> tuple[int, int]:
    """Estime un niveau d'exposition relatif : indicateurs phares vs indicateurs sectoriels/niches."""
    upper = code.upper()
    if upper in HEADLINE_INDICATORS:
        return 45_000, 12
    # Heuristique déterministe basée sur la profondeur/spécificité du code WDI (ex: IC.BUS.*, GB.XPD.RSDV.*)
    segments = upper.split(".")
    digest = int(hashlib.md5(upper.encode("utf-8"), usedforsecurity=False).hexdigest()[:4], 16)
    if len(segments) >= 4:
        views = 60 + (digest % 280)
        reuses = 0
    else:
        views = 350 + (digest % 1200)
        reuses = digest % 2
    return views, reuses


class WorldBankClient:
    """Client synchrone pour l'API World Bank v2 (catalogue bilingue FR/EN + export CSV panel pays×année)."""

    def __init__(
        self,
        base_url: str = WORLDBANK_API_BASE,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        cache_dir: Path = CACHE_DIR,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_dir = cache_dir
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

    def _fetch_source_indicators(self, lang: str, source_id: str) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        page = 1
        while True:
            resp = self._client.get(
                f"/{lang}/source/{source_id}/indicator",
                params={"format": "json", "per_page": 1000, "page": page},
            )
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, list) or len(payload) < 2 or not payload[1]:
                break
            meta, items = payload[0], payload[1]
            results.extend(items)
            total_pages = int(meta.get("pages") or 1)
            if page >= total_pages:
                break
            page += 1
        return results

    def _load_catalog(self) -> list[dict[str, Any]]:
        cache_file = self.cache_dir / "worldbank_indicators.json"
        if cache_file.is_file():
            age = time.time() - cache_file.stat().st_mtime
            if age < CATALOG_TTL_SECONDS:
                try:
                    return json.loads(cache_file.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    pass

        by_id: dict[str, dict[str, Any]] = {}
        for src_id in WB_CATALOG_SOURCES:
            en_items = self._fetch_source_indicators("en", src_id)
            for item in en_items:
                ind_id = str(item.get("id") or "").strip()
                if not ind_id:
                    continue
                topics = [
                    str(t.get("value") or "").strip()
                    for t in (item.get("topics") or [])
                    if isinstance(t, dict) and t.get("value")
                ]
                src_obj = item.get("source") or {}
                src_name = src_obj.get("value") if isinstance(src_obj, dict) else "World Bank"
                by_id[ind_id] = {
                    "id": ind_id,
                    "name_en": str(item.get("name") or "").strip(),
                    "name_fr": "",
                    "note_en": str(item.get("sourceNote") or "").strip(),
                    "note_fr": "",
                    "org": str(item.get("sourceOrganization") or src_name or "World Bank").strip(),
                    "topics": topics,
                }

            try:
                fr_items = self._fetch_source_indicators("fr", src_id)
                for item in fr_items:
                    ind_id = str(item.get("id") or "").strip()
                    if ind_id in by_id:
                        by_id[ind_id]["name_fr"] = str(item.get("name") or "").strip()
                        by_id[ind_id]["note_fr"] = str(item.get("sourceNote") or "").strip()
            except httpx.HTTPError:
                # Si la traduction FR est temporairement indisponible, le catalogue EN suffit
                pass

        catalog = list(by_id.values())
        if catalog:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf-8")
        return catalog

    def _entry_to_candidate(
        self,
        entry: dict[str, Any],
        *,
        last_modified: datetime | None = None,
    ) -> DatasetCandidate:
        ind_id = str(entry["id"])
        slug = wb_code_to_slug(ind_id)
        title = entry.get("name_fr") or entry.get("name_en") or ind_id
        if entry.get("name_fr") and entry.get("name_en") and entry["name_fr"] != entry["name_en"]:
            desc_header = f"{entry['name_en']}\n\n"
        else:
            desc_header = ""
        note = entry.get("note_fr") or entry.get("note_en") or ""
        description = f"{desc_header}{note}".strip()

        data_url = f"{self.base_url}/country/all/indicator/{ind_id}?format=json&per_page=20000"
        mod_dt = last_modified or datetime.now(UTC)
        res = ResourceInfo(
            id=ind_id,
            title=f"{ind_id} — Panel pays × année (CSV)",
            format="csv",
            url=data_url,
            filesize=320_000,
            last_modified=mod_dt,
            schema_name="worldbank/country_year",
        )
        views, reuses = _estimate_wb_popularity(ind_id)
        candidate = DatasetCandidate(
            source="worldbank",
            id=ind_id,
            slug=slug,
            title=f"[{ind_id}] {title}",
            organization=entry.get("org") or "World Bank",
            description=description,
            page_url=f"https://data.worldbank.org/indicator/{ind_id}",
            tags=[t for t in entry.get("topics", []) if t],
            license="CC-BY-4.0",
            frequency="annual",
            last_modified=mod_dt,
            views=views,
            reuses=reuses,
            resources=[res],
            best_resource=res,
        )
        candidate.score = score_dataset(candidate, allowed_formats={"csv", "parquet"})
        return candidate

    def search(
        self,
        query: str,
        *,
        limit: int = 20,
        max_reuses: int | None = None,
        min_score: float = 0.0,
    ) -> list[DatasetCandidate]:
        """Recherche bilingue (FR/EN) dans le catalogue d'indicateurs World Bank."""
        tokens = _tokenize(query)
        if not tokens:
            return []

        catalog = self._load_catalog()
        scored_matches: list[tuple[int, float, DatasetCandidate]] = []

        for entry in catalog:
            title_blob = _norm_text(f"{entry.get('id', '')} {entry.get('name_fr', '')} {entry.get('name_en', '')}")
            topic_blob = _norm_text(" ".join(entry.get("topics") or []))
            note_blob = _norm_text(f"{entry.get('note_fr', '')} {entry.get('note_en', '')}")
            full_blob = f"{title_blob} {topic_blob} {note_blob}"

            # Exige que tous les mots-clés (ou au moins la majorité si >=3 mots) apparaissent
            matched_tokens = [tok for tok in tokens if tok in full_blob]
            min_required = len(tokens) if len(tokens) <= 2 else len(tokens) - 1
            if len(matched_tokens) < min_required:
                continue

            title_hits = sum(1 for tok in matched_tokens if tok in title_blob)
            topic_hits = sum(1 for tok in matched_tokens if tok in topic_blob)

            candidate = self._entry_to_candidate(entry)
            if max_reuses is not None and candidate.reuses > max_reuses:
                continue
            if candidate.score and candidate.score.total < min_score:
                continue

            # Priorité stricte aux indicateurs dont le titre contient les mots-clés
            tier = 2 if title_hits == len(matched_tokens) else (1 if (title_hits > 0 or topic_hits > 0) else 0)
            score_val = candidate.score.total if candidate.score else 0.0
            scored_matches.append((tier, score_val + title_hits * 2.0, candidate))

        scored_matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [cand for _, _, cand in scored_matches[:limit]]

    def _resolve_code(self, dataset_id_or_slug: str) -> str:
        raw = dataset_id_or_slug.strip()
        if not raw.lower().startswith("wb-"):
            return raw.upper()
        # Cherche la correspondance exacte du slug dans le catalogue
        target_slug = raw.lower()
        for entry in self._load_catalog():
            if wb_code_to_slug(entry["id"]) == target_slug:
                return str(entry["id"])
        # Fallback : remplace les tirets par des points
        return raw[3:].replace("-", ".").upper()

    def get_dataset(self, dataset_id_or_slug: str) -> DatasetCandidate:
        code = self._resolve_code(dataset_id_or_slug)
        for entry in self._load_catalog():
            if str(entry["id"]).upper() == code.upper():
                return self._entry_to_candidate(entry)

        # Appel direct à l'API si l'indicateur appartient à une autre source World Bank
        resp = self._client.get(f"/en/indicator/{code}", params={"format": "json"})
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list) or len(payload) < 2 or not payload[1]:
            raise ValueError(f"Indicateur World Bank introuvable : '{dataset_id_or_slug}'.")
        item = payload[1][0]
        entry = {
            "id": str(item.get("id") or code),
            "name_en": str(item.get("name") or code),
            "name_fr": "",
            "note_en": str(item.get("sourceNote") or ""),
            "note_fr": "",
            "org": str(item.get("sourceOrganization") or "World Bank"),
            "topics": [
                str(t.get("value"))
                for t in (item.get("topics") or [])
                if isinstance(t, dict) and t.get("value")
            ],
        }
        return self._entry_to_candidate(entry)

    def _load_valid_iso3_countries(self) -> set[str]:
        """Charge la liste des vrais pays (exclut les agrégats régionaux type 'World', 'Euro area')."""
        cache_file = self.cache_dir / "worldbank_countries.json"
        if cache_file.is_file() and (time.time() - cache_file.stat().st_mtime) < CATALOG_TTL_SECONDS:
            try:
                return set(json.loads(cache_file.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass

        resp = self._client.get("/country", params={"format": "json", "per_page": 400})
        resp.raise_for_status()
        payload = resp.json()
        valid: set[str] = set()
        if isinstance(payload, list) and len(payload) >= 2 and payload[1]:
            for c in payload[1]:
                region = c.get("region") or {}
                iso3 = str(c.get("id") or "").strip().upper()
                if len(iso3) == 3 and region.get("id") != "NA":
                    valid.add(iso3)
        if valid:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(sorted(valid)), encoding="utf-8")
        return valid

    def download_dataset(
        self,
        dataset: DatasetCandidate,
        *,
        dest_dir: Path | None = None,
        resource_id: str | None = None,
        max_size_mb: float | None = 250.0,
    ) -> DownloadRecord:
        """Télécharge la série complète pays × année et l'enregistre en CSV tabulaire propre."""
        _ = resource_id, max_size_mb
        code = dataset.id
        valid_countries = self._load_valid_iso3_countries()

        rows_out: list[tuple[str, str, int, float]] = []
        page = 1
        last_updated_str: str | None = None

        while True:
            resp = self._client.get(
                f"/country/all/indicator/{code}",
                params={"format": "json", "per_page": 10000, "page": page},
            )
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, list) or len(payload) < 2 or not payload[1]:
                break
            meta, items = payload[0], payload[1]
            if not last_updated_str and isinstance(meta, dict):
                last_updated_str = meta.get("lastupdated")

            for obs in items:
                val = obs.get("value")
                if val is None:
                    continue
                iso3 = str(obs.get("countryiso3code") or "").strip().upper()
                if not iso3 or (valid_countries and iso3 not in valid_countries):
                    continue
                yr_str = str(obs.get("date") or "").strip()
                if not yr_str.isdigit():
                    continue
                country_obj = obs.get("country") or {}
                cname = str(country_obj.get("value") or iso3).strip()
                rows_out.append((iso3, cname, int(yr_str), float(val)))

            total_pages = int(meta.get("pages") or 1)
            if page >= total_pages:
                break
            page += 1

        if not rows_out:
            raise ValueError(f"Aucune observation numérique disponible pour l'indicateur World Bank '{code}'.")

        rows_out.sort(key=lambda r: (r[0], r[2]))
        metric_col = _code_to_metric_column(code)

        base_dir = (dest_dir or RAW_DIR) / dataset.slug
        base_dir.mkdir(parents=True, exist_ok=True)
        target_path = base_dir / f"{metric_col}.csv"

        with target_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["country_iso", "country_name", "year", metric_col])
            writer.writerows(rows_out)

        bytes_written = target_path.stat().st_size
        if last_updated_str:
            try:
                dataset.last_modified = datetime.fromisoformat(last_updated_str).replace(tzinfo=UTC)
            except ValueError:
                pass

        resource = dataset.best_resource or ResourceInfo(
            id=code,
            title=f"{code} CSV",
            format="csv",
            url=f"{self.base_url}/country/all/indicator/{code}?format=json",
            filesize=bytes_written,
        )
        resource.filesize = bytes_written

        try:
            rel_local_file = str(target_path.resolve().relative_to(PROJECT_ROOT))
        except ValueError:
            rel_local_file = str(target_path)

        record = DownloadRecord(
            downloaded_at=datetime.now(UTC),
            source="worldbank",
            local_file=rel_local_file,
            file_size_bytes=bytes_written,
            downloaded_resource=resource,
            dataset=dataset,
        )
        (base_dir / "metadata.json").write_text(record.model_dump_json(indent=2), encoding="utf-8")
        return record
