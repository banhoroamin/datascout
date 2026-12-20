"""Tests unitaires pour l'export Markdown des rapports Datascout."""

from datascout.ai.models import AcademicWork, ResearchGapReport
from datascout.analyze.models import CorrelationSignal, CrossAnalysisReport, OutlierRecord
from datascout.ingest.models import PivotType
from datascout.report import export_report_markdown


def test_export_report_markdown_contains_all_sections() -> None:
    sig = CorrelationSignal(
        left_table="entreprises",
        left_column="unites_actives",
        right_table="ifi",
        right_column="redevables_ifi",
        pivot_type=PivotType.CODE_INSEE,
        pivot_key="code_insee",
        n_obs=237,
        pearson_r=0.591,
        pearson_p=1e-23,
        spearman_rho=0.599,
        spearman_p=1e-24,
        q_value=3e-23,
        partial_r=0.591,
        partial_p=1e-22,
        control_column="population",
        significant=True,
    )
    report = CrossAnalysisReport(
        left_table="entreprises",
        right_table="ifi",
        left_key="code_commune",
        right_key="code_insee",
        pivot_type=PivotType.CODE_INSEE,
        joined_rows=237,
        total_pairs_tested=10,
        fdr_alpha=0.05,
        control_column="population",
        signals=[sig],
        top_outliers={
            sig.pair_label: [
                OutlierRecord(
                    pivot_value="75116",
                    left_value=112000.0,
                    right_value=10200.0,
                    expected_right=2040.0,
                    residual=8160.0,
                    robust_z=47.26,
                )
            ]
        },
    )
    gap = ResearchGapReport(
        query="wealth tax business creation France",
        total_works=42,
        recent_works_5y=12,
        median_citations_top=8.0,
        gap_score=70.1,
        gap_label="Fort (niche académique prometteuse)",
        top_works=[
            AcademicWork(
                id="https://openalex.org/W1",
                title="Local entrepreneurship and wealth",
                publication_year=2024,
                cited_by_count=8,
                journal="Regional Studies",
                doi="https://doi.org/10.1234/test",
            )
        ],
    )

    md = export_report_markdown(report, gap_report=gap)
    assert "# Rapport Datascout — `entreprises` × `ifi`" in md
    assert "`unites_actives`" in md
    assert "`75116`" in md
    assert "## 4. Research Gap académique (OpenAlex)" in md
    assert "70.1/100" in md
