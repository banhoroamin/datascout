"""Calcul du score de sous-exploitation et sélection de la meilleure ressource."""

import math
from datetime import UTC, datetime

from datascout.scout.models import DatasetCandidate, ResourceInfo, ScoreBreakdown

# Priorité des formats tabulaires exploitables localement
FORMAT_PRIORITY: dict[str, int] = {
    "parquet": 5,
    "csv": 4,
    "csv.gz": 4,
    "tsv": 3,
    "xlsx": 2,
    "xls": 2,
    "ods": 2,
    "json": 1,
    "geojson": 1,
}

FORMAT_BASE_POINTS: dict[str, float] = {
    "parquet": 22.0,
    "csv": 18.0,
    "csv.gz": 18.0,
    "tsv": 14.0,
    "xlsx": 10.0,
    "xls": 10.0,
    "ods": 10.0,
    "json": 8.0,
    "geojson": 8.0,
}

DEFAULT_ALLOWED_FORMATS: frozenset[str] = frozenset({"csv", "csv.gz", "parquet"})


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def pick_best_resource(
    resources: list[ResourceInfo],
    allowed_formats: set[str] | frozenset[str] | None = None,
) -> ResourceInfo | None:
    """Choisit la meilleure ressource tabulaire d'un dataset."""
    allowed = {f.lower().strip() for f in allowed_formats} if allowed_formats else None
    if allowed is not None and "csv" in allowed:
        allowed.add("csv.gz")

    candidates: list[ResourceInfo] = []
    for res in resources:
        fmt = res.normalized_format
        if not fmt or fmt not in FORMAT_PRIORITY:
            continue
        if allowed is not None and fmt not in allowed:
            continue
        candidates.append(res)

    if not candidates:
        return None

    def _rank_key(res: ResourceInfo) -> tuple[int, int, int, float]:
        fmt_rank = FORMAT_PRIORITY.get(res.normalized_format, 0)
        # Évite de préférer un fichier vide/minuscule (< 5 Ko) s'il y a un vrai fichier
        size = res.filesize or 0
        non_trivial = 1 if (res.filesize is None or size >= 5_000) else 0
        # Préfère les fichiers dans la zone riche (jusqu'à 200 Mo)
        size_score = min(size, 200_000_000)
        ts = (_ensure_utc(res.last_modified) or datetime.min.replace(tzinfo=UTC)).timestamp()
        return (fmt_rank, non_trivial, size_score, ts)

    return max(candidates, key=_rank_key)


def _score_format_quality(
    best_resource: ResourceInfo | None,
    tabular_count: int,
) -> float:
    if best_resource is None:
        return 0.0
    score = FORMAT_BASE_POINTS.get(best_resource.normalized_format, 4.0)
    if best_resource.schema_name:
        score += 3.0
    elif tabular_count >= 2:
        score += 2.0
    return min(25.0, round(score, 2))


def _score_richness(
    dataset: DatasetCandidate,
    best_resource: ResourceInfo | None,
    tabular_count: int,
) -> float:
    score = 0.0

    # 1. Taille du fichier principal (0..12 pts)
    size = best_resource.filesize if best_resource else None
    if size is None:
        score += 6.0  # neutre si l'API ne renseigne pas filesize
    elif size < 2_000:
        score += 1.0
    elif size < 50_000:
        score += 5.0
    elif size < 1_000_000:
        score += 9.0
    elif size <= 100_000_000:
        score += 12.0  # sweet spot analytique (1 Mo - 100 Mo)
    elif size <= 500_000_000:
        score += 10.0
    else:
        score += 6.0

    # 2. Documentation / description (0..5 pts)
    desc_len = len((dataset.description or "").strip())
    score += min(5.0, desc_len / 120.0)

    # 3. Tags (0..3 pts)
    score += min(3.0, len(dataset.tags) * 0.75)

    # 4. Producteur identifié (0..2 pts)
    if dataset.organization:
        score += 2.0

    # 5. Multi-ressources tabulaires (séries temporelles / tables multiples) (0..3 pts)
    if tabular_count >= 2:
        score += 3.0

    return min(25.0, round(score, 2))


def _score_freshness(
    dataset: DatasetCandidate,
    best_resource: ResourceInfo | None,
    now: datetime,
) -> float:
    dates = [
        d
        for d in (_ensure_utc(dataset.last_modified), _ensure_utc(best_resource.last_modified) if best_resource else None)
        if d is not None
    ]
    if not dates:
        return 5.0

    latest = max(dates)
    age_days = max(0.0, (now - latest).total_seconds() / 86_400.0)

    if age_days <= 90:
        return 20.0
    if age_days <= 365:
        # 20 -> 16 entre 3 mois et 1 an
        return round(20.0 - 4.0 * ((age_days - 90.0) / 275.0), 2)
    if age_days <= 3 * 365:
        # 16 -> 10 entre 1 et 3 ans
        return round(16.0 - 6.0 * ((age_days - 365.0) / (2.0 * 365.0)), 2)
    if age_days <= 6 * 365:
        # 10 -> 4 entre 3 et 6 ans
        return round(10.0 - 6.0 * ((age_days - 3.0 * 365.0) / (3.0 * 365.0)), 2)
    return round(max(0.0, 4.0 - (age_days - 6.0 * 365.0) / (3.0 * 365.0) * 4.0), 2)


def _score_underexploitation(views: int, reuses: int) -> float:
    # 1. Réutilisations (0..18 pts) — cœur du signal "pépite sous-exploitée"
    reuses = max(0, reuses)
    if reuses == 0:
        reuse_pts = 18.0
    elif reuses == 1:
        reuse_pts = 13.0
    elif reuses == 2:
        reuse_pts = 9.0
    elif reuses <= 5:
        reuse_pts = 5.0
    else:
        reuse_pts = max(0.0, 4.0 - math.log1p(reuses - 5) * 1.5)

    # 2. Vues (0..12 pts) — décroissance logarithmique douce au-delà de 50 vues
    views = max(0, views)
    if views <= 50:
        view_pts = 12.0
    else:
        log_v = math.log10(views + 1)
        # log10(51) ~= 1.71 -> 12 pts ; log10(100_001) ~= 5.0 -> 0 pts
        ratio = min(1.0, max(0.0, (log_v - 1.71) / (5.0 - 1.71)))
        view_pts = 12.0 * (1.0 - ratio)

    return min(30.0, round(reuse_pts + view_pts, 2))


def score_dataset(
    dataset: DatasetCandidate,
    allowed_formats: set[str] | frozenset[str] | None = None,
    now: datetime | None = None,
) -> ScoreBreakdown:
    """Calcule le score global de sous-exploitation (0 à 100) d'un dataset."""
    ref_now = _ensure_utc(now) if now else datetime.now(UTC)
    best = dataset.best_resource or pick_best_resource(dataset.resources, allowed_formats=allowed_formats)
    tabular_count = sum(1 for r in dataset.resources if r.normalized_format in FORMAT_PRIORITY)

    fmt_pts = _score_format_quality(best, tabular_count)
    rich_pts = _score_richness(dataset, best, tabular_count)
    fresh_pts = _score_freshness(dataset, best, ref_now)
    under_pts = _score_underexploitation(dataset.views, dataset.reuses)

    total = round(min(100.0, fmt_pts + rich_pts + fresh_pts + under_pts), 1)
    return ScoreBreakdown(
        total=total,
        format_quality=fmt_pts,
        richness=rich_pts,
        freshness=fresh_pts,
        underexploitation=under_pts,
    )
