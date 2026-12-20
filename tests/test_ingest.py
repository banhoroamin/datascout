"""Tests unitaires pour la Phase 2 (détection de pivots, ingestion DuckDB et jointures)."""

from pathlib import Path

from datascout.ingest.models import PivotType
from datascout.ingest.pivots import detect_pivot
from datascout.ingest.warehouse import LabWarehouse


def test_detect_pivots_core_types() -> None:
    p_siret, c_siret, _ = detect_pivot("siret_etab", "VARCHAR", ["73282932000074", "55210055400013"], 2)
    assert p_siret == PivotType.SIRET
    assert c_siret >= 0.9

    p_siren, c_siren, _ = detect_pivot("siren", "VARCHAR", ["732829320", "552100554"], 2)
    assert p_siren == PivotType.SIREN
    assert c_siren >= 0.9

    p_naf, c_naf, _ = detect_pivot("activite_principale", "VARCHAR", ["62.01Z", "47.11D", "70.22Z"], 3)
    assert p_naf == PivotType.CODE_NAF
    assert c_naf >= 0.85

    p_insee, c_insee, _ = detect_pivot("code_commune_insee", "VARCHAR", ["75056", "69123", "13055", "31555", "33063"], 5)
    assert p_insee == PivotType.CODE_INSEE
    assert c_insee >= 0.9

    # Un code postal ne doit PAS être classé en code INSEE
    p_cp, _, _ = detect_pivot("code_postal", "VARCHAR", ["75001", "69002", "13001", "31000", "33000"], 5)
    assert p_cp is None

    p_dept, c_dept, _ = detect_pivot("code_departement", "VARCHAR", ["75", "69", "2A", "971"], 4)
    assert p_dept == PivotType.DEPARTEMENT
    assert c_dept >= 0.85

    p_iso, c_iso, _ = detect_pivot("country_iso", "VARCHAR", ["FRA", "DEU", "USA", "JPN"], 4)
    assert p_iso == PivotType.COUNTRY_ISO
    assert c_iso >= 0.9

    p_year, c_year, _ = detect_pivot("annee", "BIGINT", ["2020", "2021", "2022", "2023"], 4)
    assert p_year == PivotType.YEAR
    assert c_year >= 0.9

    p_date, c_date, _ = detect_pivot("date_creation", "DATE", ["2024-01-15"], 1)
    assert p_date == PivotType.DATE
    assert c_date >= 0.9


def test_warehouse_ingest_and_join_candidates(tmp_path: Path) -> None:
    csv_left = tmp_path / "entreprises_naf.csv"
    csv_left.write_text(
        "siren,code_naf,departement,annee,effectif\n"
        "732829320,62.01Z,75,2023,120\n"
        "552100554,47.11D,69,2023,45\n"
        "443061841,70.22Z,1,2024,18\n",
        encoding="utf-8",
    )

    csv_right = tmp_path / "defaillances_naf.csv"
    csv_right.write_text(
        "ape_code,dept,year,nb_defaillances\n"
        "6201Z,75,2023,14\n"
        "4711D,69,2023,31\n"
        "7022Z,01,2024,9\n"
        "5610A,33,2024,55\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "test_lab.duckdb"
    with LabWarehouse(db_path=db_path) as wh:
        prof_l = wh.ingest_file(csv_left, table_name="entreprises_naf")
        prof_r = wh.ingest_file(csv_right, table_name="defaillances_naf")

        assert prof_l.row_count == 3
        assert prof_r.row_count == 4

        l_pivots = {c.name: c.pivot_type for c in prof_l.pivots}
        r_pivots = {c.name: c.pivot_type for c in prof_r.pivots}
        assert l_pivots["siren"] == PivotType.SIREN
        assert l_pivots["code_naf"] == PivotType.CODE_NAF
        assert l_pivots["departement"] == PivotType.DEPARTEMENT
        assert l_pivots["annee"] == PivotType.YEAR
        assert r_pivots["ape_code"] == PivotType.CODE_NAF
        assert r_pivots["dept"] == PivotType.DEPARTEMENT
        assert r_pivots["year"] == PivotType.YEAR

        joins = wh.find_join_candidates()
        by_pivot = {j.pivot_type: j for j in joins}

        # NAF : '62.01Z' normalisé matche '6201Z' -> 3/3 en commun !
        assert PivotType.CODE_NAF in by_pivot
        assert by_pivot[PivotType.CODE_NAF].overlap_count == 3

        # Département : '1' normalisé matche '01' -> 3/3 en commun !
        assert PivotType.DEPARTEMENT in by_pivot
        assert by_pivot[PivotType.DEPARTEMENT].overlap_count == 3

        # Année : 2023 et 2024 -> 2 en commun
        assert PivotType.YEAR in by_pivot
        assert by_pivot[PivotType.YEAR].overlap_count == 2
