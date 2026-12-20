"""Tests unitaires pour le moteur de scoring de sous-exploitation."""

from datetime import UTC, datetime, timedelta

from datascout.scout.models import DatasetCandidate, ResourceInfo
from datascout.scout.scoring import pick_best_resource, score_dataset


def _make_resource(
    fmt: str = "csv",
    filesize: int | None = 5_000_000,
    days_ago: int = 30,
    schema_name: str | None = None,
    res_id: str = "res-1",
) -> ResourceInfo:
    now = datetime(2026, 6, 1, tzinfo=UTC)
    return ResourceInfo(
        id=res_id,
        title=f"Fichier {fmt}",
        format=fmt,
        url=f"https://example.org/data.{fmt}",
        filesize=filesize,
        last_modified=now - timedelta(days=days_ago),
        schema_name=schema_name,
    )


def test_pick_best_resource_prefers_parquet_over_csv() -> None:
    csv_res = _make_resource(fmt="csv", filesize=10_000_000, res_id="csv-1")
    parquet_res = _make_resource(fmt="parquet", filesize=2_000_000, res_id="pq-1")
    pdf_res = _make_resource(fmt="pdf", filesize=50_000_000, res_id="pdf-1")

    best = pick_best_resource([csv_res, pdf_res, parquet_res], allowed_formats={"csv", "parquet"})
    assert best is not None
    assert best.id == "pq-1"


def test_underexploited_gem_outscores_popular_old_dataset() -> None:
    now = datetime(2026, 6, 1, tzinfo=UTC)

    gem = DatasetCandidate(
        id="gem-1",
        slug="gem-entreprises",
        title="Créations et défaillances détaillées par code NAF",
        organization="INSEE",
        description="A" * 600,
        tags=["economie", "entreprises", "naf", "management"],
        last_modified=now - timedelta(days=20),
        views=80,
        reuses=0,
        resources=[
            _make_resource(fmt="parquet", filesize=8_000_000, days_ago=20, schema_name="insee/naf", res_id="r1"),
            _make_resource(fmt="csv", filesize=15_000_000, days_ago=20, res_id="r2"),
        ],
    )

    popular_old = DatasetCandidate(
        id="pop-1",
        slug="pop-old",
        title="Dataset très connu et ancien",
        organization="Ministère",
        description="Courte description",
        tags=["economie"],
        last_modified=now - timedelta(days=2200),
        views=150_000,
        reuses=45,
        resources=[_make_resource(fmt="csv", filesize=30_000, days_ago=2200, res_id="r3")],
    )

    gem_score = score_dataset(gem, now=now)
    pop_score = score_dataset(popular_old, now=now)

    assert gem_score.total > 85.0
    assert pop_score.total < 45.0
    assert gem_score.total > pop_score.total
    assert gem_score.underexploitation > pop_score.underexploitation


def test_score_handles_missing_metadata_gracefully() -> None:
    ds = DatasetCandidate(
        id="minimal",
        slug="minimal",
        title="Minimal",
        resources=[
            ResourceInfo(
                id="r1",
                title="data",
                format="csv",
                url="https://example.org/file.csv",
            )
        ],
    )
    sc = score_dataset(ds, now=datetime(2026, 6, 1, tzinfo=UTC))
    assert 0.0 < sc.total <= 100.0
