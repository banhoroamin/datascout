"""Client OpenAlex (100 % gratuit, sans clé API) pour évaluer le research gap académique."""

from __future__ import annotations

import math
import os
import statistics
from datetime import UTC, datetime
from typing import Any, Self

import httpx

from datascout.ai.models import AcademicWork, ResearchGapReport
from datascout.config import DEFAULT_TIMEOUT_SECONDS, USER_AGENT

OPENALEX_API_BASE = "https://api.openalex.org"


def compute_gap_score(total_works: int, recent_works_5y: int) -> tuple[float, str]:
    """Calcule un score de research gap (0 à 100 : plus c'est élevé, moins le sujet est saturé)."""
    total = max(0, total_works)
    recent = max(0, recent_works_5y)

    # Décroissance logarithmique douce sur le volume total de publications
    # 0 -> 100, 10 -> ~82, 50 -> ~69, 200 -> ~57, 1000 -> ~43, 10_000 -> ~25, 100_000 -> ~8
    if total == 0:
        base = 98.0
    else:
        log_t = math.log10(total + 1)
        base = max(5.0, min(98.0, 100.0 - 18.5 * log_t))

    # Léger ajustement selon la dynamique récente (5 dernières années)
    if total > 0:
        recent_ratio = recent / total
        # Si très peu de travaux récents (<15%) sur un sujet existant -> regain d'opportunité (+4)
        if recent_ratio < 0.15:
            base = min(98.0, base + 4.0)
        # Si explosion récente sur un gros volume -> sujet très encombré (-5)
        elif recent > 500 and recent_ratio > 0.5:
            base = max(5.0, base - 5.0)

    score = round(base, 1)
    if score >= 80.0:
        label = "Très fort (territoire peu exploré)"
    elif score >= 60.0:
        label = "Fort (niche académique prometteuse)"
    elif score >= 40.0:
        label = "Modéré (champ actif, angle spécifique requis)"
    else:
        label = "Faible (littérature abondante / saturée)"
    return score, label


def _parse_work(raw: dict[str, Any]) -> AcademicWork:
    authorships = raw.get("authorships") or []
    authors: list[str] = []
    for auth in authorships[:4]:
        author_obj = auth.get("author") or {}
        name = author_obj.get("display_name")
        if name:
            authors.append(str(name))

    primary = raw.get("primary_location") or {}
    source = primary.get("source") or {}
    journal = source.get("display_name") if isinstance(source, dict) else None

    oa = raw.get("open_access") or {}
    oa_url = oa.get("oa_url") if isinstance(oa, dict) else None

    topics_raw = raw.get("topics") or raw.get("concepts") or []
    topics = [str(t["display_name"]) for t in topics_raw[:4] if isinstance(t, dict) and t.get("display_name")]

    return AcademicWork(
        id=str(raw.get("id") or ""),
        title=str(raw.get("title") or raw.get("display_name") or "Sans titre"),
        publication_year=raw.get("publication_year"),
        cited_by_count=int(raw.get("cited_by_count") or 0),
        authors=authors,
        journal=str(journal) if journal else None,
        doi=str(raw["doi"]) if raw.get("doi") else None,
        open_access_url=str(oa_url) if oa_url else None,
        topics=topics,
    )


class OpenAlexClient:
    """Client léger pour interroger la littérature académique sur OpenAlex."""

    def __init__(
        self,
        *,
        email: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        polite_email = email or os.getenv("OPENALEX_EMAIL", "").strip() or None
        ua = f"{USER_AGENT} (mailto:{polite_email})" if polite_email else USER_AGENT
        self._client = httpx.Client(
            base_url=OPENALEX_API_BASE,
            timeout=timeout,
            headers={"User-Agent": ua, "Accept": "application/json"},
            follow_redirects=True,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def search_works(
        self,
        query: str,
        *,
        per_page: int = 8,
        from_year: int | None = None,
        sort: str = "relevance_score:desc",
    ) -> tuple[int, list[AcademicWork]]:
        """Recherche des publications académiques sur OpenAlex."""
        params: dict[str, Any] = {
            "search": query,
            "per-page": min(50, max(1, per_page)),
            "sort": sort,
        }
        if from_year is not None:
            params["filter"] = f"from_publication_date:{from_year}-01-01"

        resp = self._client.get("/works", params=params)
        resp.raise_for_status()
        payload = resp.json()
        total = int((payload.get("meta") or {}).get("count") or 0)
        works = [_parse_work(item) for item in (payload.get("results") or [])]
        return total, works

    def assess_research_gap(
        self,
        query: str,
        *,
        top_k: int = 8,
        current_year: int | None = None,
    ) -> ResearchGapReport:
        """Évalue le niveau de saturation académique et retourne les papiers clés."""
        ref_year = current_year or datetime.now(UTC).year
        total_works, top_works = self.search_works(query, per_page=top_k)
        recent_works_5y, _ = self.search_works(query, per_page=1, from_year=ref_year - 5)

        citations = [w.cited_by_count for w in top_works]
        median_cit = float(statistics.median(citations)) if citations else 0.0
        gap_score, gap_label = compute_gap_score(total_works, recent_works_5y)

        return ResearchGapReport(
            query=query,
            total_works=total_works,
            recent_works_5y=recent_works_5y,
            median_citations_top=median_cit,
            gap_score=gap_score,
            gap_label=gap_label,
            top_works=top_works,
        )
