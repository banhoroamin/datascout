"""Tests unitaires pour les connecteurs multi-sources (World Bank, Eurostat, Hugging Face, registre)."""

from pathlib import Path

from datascout.ingest.models import PivotType
from datascout.ingest.warehouse import LabWarehouse
from datascout.scout.eurostat import _parse_eurostat_date, _parse_toc_tsv, eurostat_code_to_slug
from datascout.scout.huggingface import _estimate_size_from_tags, hf_repo_to_slug
from datascout.scout.registry import infer_source, parse_sources_arg
from datascout.scout.worldbank import wb_code_to_slug


def test_registry_source_parsing_and_inference() -> None:
    assert parse_sources_arg("all") == ["datagouv", "worldbank", "huggingface", "eurostat"]
    assert parse_sources_arg("wb,eu,hf") == ["worldbank", "eurostat", "huggingface"]

    assert infer_source("wb-ny-gdp-mktp-kd-zg") == "worldbank"
    assert infer_source("FP.CPI.TOTL.ZG") == "worldbank"
    assert infer_source("eu-nama_10_gdp") == "eurostat"
    assert infer_source("hf-johngavin--finance-data") == "huggingface"
    assert infer_source("JohnGavin/finance-data") == "huggingface"
    assert infer_source("repertoire-des-entreprises") == "datagouv"


def test_slug_helpers_and_eurostat_toc_parser() -> None:
    assert wb_code_to_slug("FP.CPI.TOTL.ZG") == "wb-fp-cpi-totl-zg"
    assert hf_repo_to_slug("JohnGavin/finance-data") == "hf-johngavin--finance-data"
    assert eurostat_code_to_slug("nama_10_gdp") == "eu-nama_10_gdp"
    assert _estimate_size_from_tags(["format:parquet", "size_categories:10K<n<100K"]) == 6_000_000

    sample_tsv = (
        '"title"\t"code"\t"type"\t"last update of data"\t"last table structure change"\t"data start"\t"data end"\t"values"\n'
        '"Dossier racine"\t"data"\t"folder"\t" "\t" "\t" "\t" "\t\n'
        '"    Dépenses de R&D par secteur"\t"rd_e_gerdtot"\t"dataset"\t"19.03.2026"\t"19.03.2026"\t"2000"\t"2024"\t45200\n'
    )
    parsed = _parse_toc_tsv(sample_tsv)
    assert "rd_e_gerdtot" in parsed
    assert parsed["rd_e_gerdtot"]["values"] == 45200
    dt = _parse_eurostat_date("19.03.2026")
    assert dt is not None and dt.year == 2026 and dt.month == 3


def test_iso2_eurostat_joins_iso3_worldbank_in_duckdb(tmp_path: Path) -> None:
    """Vérifie qu'une table Eurostat (ISO-2: FR, DE, EL, UK + EU27_2020) joint à 100% avec World Bank (ISO-3)."""
    wb_csv = tmp_path / "wb_rd.csv"
    wb_csv.write_text(
        "country_iso,country_name,year,wb_gb_xpd_rsdv_gd_zs\n"
        "FRA,France,2023,2.22\n"
        "DEU,Germany,2023,3.13\n"
        "GRC,Greece,2023,1.49\n"
        "GBR,United Kingdom,2023,2.91\n"
        "ITA,Italy,2023,1.33\n",
        encoding="utf-8",
    )

    eu_csv = tmp_path / "eu_patent.csv"
    eu_csv.write_text(
        "DATAFLOW,freq,geo,TIME_PERIOD,OBS_VALUE\n"
        "ESTAT:PAT,A,FR,2023,10500\n"
        "ESTAT:PAT,A,DE,2023,24800\n"
        "ESTAT:PAT,A,EL,2023,410\n"
        "ESTAT:PAT,A,UK,2023,8900\n"
        "ESTAT:PAT,A,IT,2023,4900\n"
        "ESTAT:PAT,A,EU27_2020,2023,68000\n",
        encoding="utf-8",
    )

    with LabWarehouse(db_path=tmp_path / "cross_intl.duckdb") as wh:
        p_wb = wh.ingest_file(wb_csv, table_name="wb_rd")
        p_eu = wh.ingest_file(eu_csv, table_name="eu_patent")

        eu_pivots = {c.name: c.pivot_type for c in p_eu.pivots}
        wb_pivots = {c.name: c.pivot_type for c in p_wb.pivots}
        assert wb_pivots["country_iso"] == PivotType.COUNTRY_ISO
        assert eu_pivots["geo"] == PivotType.COUNTRY_ISO
        assert eu_pivots["TIME_PERIOD"] == PivotType.YEAR

        joins = wh.find_join_candidates()
        iso_joins = [j for j in joins if j.pivot_type == PivotType.COUNTRY_ISO]
        assert len(iso_joins) == 1
        # Les 5 vrais pays (FR->FRA, DE->DEU, EL->GRC, UK->GBR, IT->ITA) matchent tous !
        assert iso_joins[0].overlap_count == 5
