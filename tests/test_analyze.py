"""Tests unitaires pour la Phase 3 (corrélations, partielles, outliers et FDR)."""

from pathlib import Path

import numpy as np

from datascout.analyze.engine import analyze_cross
from datascout.ingest.warehouse import LabWarehouse


def test_analyze_detects_true_signal_size_trap_and_outliers(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 60
    depts = [f"{i:02d}" for i in range(1, n + 1)]

    # Variable de taille (population)
    population = rng.uniform(50_000, 1_500_000, size=n)

    # 1. Vrai signal indépendant de la taille : taux_innovation <-> croissance_ca
    taux_innovation = rng.uniform(0.05, 0.40, size=n)
    croissance_ca = 1.8 * taux_innovation + rng.normal(0, 0.05, size=n)
    # Injecte un outlier extrême sur le département 42
    croissance_ca[41] += 2.5

    # 2. Piège classique d'effet de taille : deux volumes qui croissent uniquement avec la population
    nb_boulangeries = 0.001 * population + rng.normal(0, 40, size=n)
    nb_pharmacies = 0.0005 * population + rng.normal(0, 20, size=n)

    # 3. Bruit pur
    bruit = rng.normal(0, 1, size=n)

    left_csv = tmp_path / "eco_left.csv"
    left_lines = ["departement,population,taux_innovation,nb_boulangeries,bruit"]
    for i in range(n):
        left_lines.append(
            f"{depts[i]},{population[i]:.1f},{taux_innovation[i]:.4f},{nb_boulangeries[i]:.1f},{bruit[i]:.4f}"
        )
    left_csv.write_text("\n".join(left_lines), encoding="utf-8")

    right_csv = tmp_path / "eco_right.csv"
    right_lines = ["dept,croissance_ca,nb_pharmacies"]
    for i in range(n):
        right_lines.append(f"{depts[i]},{croissance_ca[i]:.4f},{nb_pharmacies[i]:.1f}")
    right_csv.write_text("\n".join(right_lines), encoding="utf-8")

    db_path = tmp_path / "lab.duckdb"
    with LabWarehouse(db_path=db_path) as wh:
        wh.ingest_file(left_csv, table_name="eco_left")
        wh.ingest_file(right_csv, table_name="eco_right")

        report = analyze_cross(
            wh,
            "eco_left",
            "eco_right",
            fdr_alpha=0.05,
            min_obs=10,
            outlier_z=3.0,
        )

    assert report.joined_rows == n
    assert report.control_column == "population"

    by_pair = {s.pair_label: s for s in report.signals}

    # Vrai signal : fort, significatif après FDR, et reste fort après contrôle de la population
    true_sig = by_pair["taux_innovation <-> croissance_ca"]
    assert true_sig.significant is True
    assert true_sig.q_value < 0.01
    assert true_sig.spearman_rho > 0.75
    assert true_sig.partial_r is not None and true_sig.partial_r > 0.45
    assert true_sig.spurious_size_warning is False

    # Piège effet de taille : corrélation brute forte, mais partielle effondrée -> avertissement !
    size_trap = by_pair["nb_boulangeries <-> nb_pharmacies"]
    assert size_trap.pearson_r > 0.85
    assert size_trap.partial_r is not None
    assert abs(size_trap.pearson_r) - abs(size_trap.partial_r) > 0.5
    assert size_trap.spurious_size_warning is True

    # Bruit pur : filtré par FDR
    noise_sig = by_pair["bruit <-> croissance_ca"]
    assert noise_sig.significant is False

    # Outlier injecté sur le département 42 détecté !
    outliers = report.top_outliers.get("taux_innovation <-> croissance_ca", [])
    assert any(o.pivot_value == "42" for o in outliers)
