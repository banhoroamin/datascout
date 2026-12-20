"""Moteur statistique de croisement : agrégation DuckDB, Polars, SciPy et statsmodels."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import polars as pl
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from datascout.analyze.models import CorrelationSignal, CrossAnalysisReport, OutlierRecord
from datascout.ingest.models import PivotType, TableProfile
from datascout.ingest.pivots import normalize_pivot_sql
from datascout.ingest.warehouse import LabWarehouse

NUMERIC_SQL_PREFIXES = (
    "TINYINT",
    "SMALLINT",
    "INTEGER",
    "INT",
    "BIGINT",
    "HUGEINT",
    "UTINYINT",
    "USMALLINT",
    "UINTEGER",
    "UBIGINT",
    "FLOAT",
    "DOUBLE",
    "DECIMAL",
    "REAL",
    "NUMERIC",
)

SIZE_KEYWORDS = ("population", "pop", "habitant", "effectif", "salarie", "nb_", "nombre", "total", "count", "volume")


def _qident(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _is_numeric_dtype(dtype: str) -> bool:
    upper = dtype.upper()
    return any(upper.startswith(p) for p in NUMERIC_SQL_PREFIXES)


def _select_numeric_columns(profile: TableProfile, exclude_col: str) -> list[str]:
    """Sélectionne les colonnes numériques pertinentes (exclut les identifiants/pivots)."""
    cols: list[str] = []
    for col in profile.columns:
        if col.name == exclude_col:
            continue
        if col.pivot_type in (
            PivotType.CODE_INSEE,
            PivotType.DEPARTEMENT,
            PivotType.SIREN,
            PivotType.SIRET,
            PivotType.YEAR,
            PivotType.DATE,
        ):
            continue
        if _is_numeric_dtype(col.dtype) and col.distinct_count >= 3:
            cols.append(col.name)
    return cols


def _pivot_sql_expr(column_name: str, pivot_type: PivotType | None) -> str:
    if pivot_type is not None:
        return normalize_pivot_sql(column_name, pivot_type)
    qcol = _qident(column_name)
    return f"UPPER(TRIM(CAST({qcol} AS VARCHAR)))"


def build_joined_frame(
    warehouse: LabWarehouse,
    left_table: str,
    right_table: str,
    left_key: str,
    right_key: str,
    *,
    pivot_type: PivotType | None = None,
    agg: Literal["mean", "sum"] = "mean",
) -> tuple[pl.DataFrame, list[str], list[str]]:
    """Agrège chaque table par clé de pivot normalisée dans DuckDB et retourne un DataFrame Polars joint."""
    left_prof = warehouse.get_profile(left_table)
    right_prof = warehouse.get_profile(right_table)
    if left_prof is None:
        raise ValueError(f"Table '{left_table}' introuvable dans DuckDB.")
    if right_prof is None:
        raise ValueError(f"Table '{right_table}' introuvable dans DuckDB.")

    agg_fn = "AVG" if agg == "mean" else "SUM"
    left_nums = _select_numeric_columns(left_prof, exclude_col=left_key)
    right_nums = _select_numeric_columns(right_prof, exclude_col=right_key)

    lexpr = _pivot_sql_expr(left_key, pivot_type)
    rexpr = _pivot_sql_expr(right_key, pivot_type)

    l_selects = [f"{lexpr} AS _pivot_key", "CAST(COUNT(*) AS DOUBLE) AS \"L__row_count\""]
    l_feature_map: list[tuple[str, str]] = [("L__row_count", "_row_count")]
    for col in left_nums:
        alias = f"L__{col}"
        l_selects.append(f"{agg_fn}(CAST({_qident(col)} AS DOUBLE)) AS {_qident(alias)}")
        l_feature_map.append((alias, col))

    r_selects = [f"{rexpr} AS _pivot_key", "CAST(COUNT(*) AS DOUBLE) AS \"R__row_count\""]
    r_feature_map: list[tuple[str, str]] = [("R__row_count", "_row_count")]
    for col in right_nums:
        alias = f"R__{col}"
        r_selects.append(f"{agg_fn}(CAST({_qident(col)} AS DOUBLE)) AS {_qident(alias)}")
        r_feature_map.append((alias, col))

    sql = f"""
        WITH left_agg AS (
            SELECT {', '.join(l_selects)}
            FROM {_qident(left_table)}
            WHERE {lexpr} IS NOT NULL AND {lexpr} <> ''
            GROUP BY 1
        ),
        right_agg AS (
            SELECT {', '.join(r_selects)}
            FROM {_qident(right_table)}
            WHERE {rexpr} IS NOT NULL AND {rexpr} <> ''
            GROUP BY 1
        )
        SELECT left_agg._pivot_key,
               {', '.join(f'left_agg.{_qident(a)}' for a, _ in l_feature_map)},
               {', '.join(f'right_agg.{_qident(a)}' for a, _ in r_feature_map)}
        FROM left_agg
        INNER JOIN right_agg ON left_agg._pivot_key = right_agg._pivot_key
    """
    cursor = warehouse.conn.execute(sql)
    col_names = [desc[0] for desc in (cursor.description or [])]
    rows = cursor.fetchall()
    df = pl.DataFrame(rows, schema=col_names, orient="row") if rows else pl.DataFrame(schema=col_names)
    return df, [a for a, _ in l_feature_map], [a for a, _ in r_feature_map]


def _pick_control_column(
    df: pl.DataFrame,
    left_aliases: list[str],
    right_aliases: list[str],
    requested_control: str | None,
) -> str | None:
    """Choisit la variable de contrôle (taille/population/volume) pour la corrélation partielle."""
    all_cols = set(df.columns)
    if requested_control:
        for candidate in (requested_control, f"L__{requested_control}", f"R__{requested_control}"):
            if candidate in all_cols:
                return candidate
        raise ValueError(f"Colonne de contrôle '{requested_control}' introuvable dans la jointure.")

    # Auto-détection : cherche d'abord une colonne nommée population / effectif / nb / total
    for col in [*left_aliases, *right_aliases]:
        raw_name = col.split("__", 1)[1].lower()
        if raw_name == "_row_count":
            continue
        if any(kw in raw_name for kw in SIZE_KEYWORDS):
            series = df[col].drop_nulls()
            if series.len() >= 10 and (series.std() or 0.0) > 0:
                return col

    # Sinon utilise le nombre de lignes agrégées s'il varie (ex: nombre d'entreprises par code NAF / commune)
    for fallback in ("L__row_count", "R__row_count"):
        if fallback in all_cols:
            series = df[fallback].drop_nulls()
            if series.len() >= 10 and (series.std() or 0.0) > 0:
                return fallback

    return None


def compute_partial_correlation(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
) -> tuple[float, float] | None:
    """Calcule la corrélation partielle r(X, Y | Z) via résidus OLS (statsmodels) et test t (df = n - 3)."""
    n = len(x)
    if n < 6 or np.std(x) == 0 or np.std(y) == 0 or np.std(z) == 0:
        return None

    design = sm.add_constant(z, has_constant="add")
    resid_x = sm.OLS(x, design).fit().resid
    resid_y = sm.OLS(y, design).fit().resid

    if np.std(resid_x) == 0 or np.std(resid_y) == 0:
        return None

    r_val, _ = stats.pearsonr(resid_x, resid_y)
    r_val = float(np.clip(r_val, -1.0, 1.0))
    if abs(r_val) >= 1.0 - 1e-12:
        return r_val, 0.0

    df_dof = n - 3
    t_stat = r_val * math.sqrt(df_dof / (1.0 - r_val * r_val))
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df_dof))
    return r_val, p_val


def detect_pair_outliers(
    keys: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    z_threshold: float = 3.0,
    max_outliers: int = 10,
) -> list[OutlierRecord]:
    """Détecte les entités pivots dont le résidu (Y - Y_hat) dépasse un Z-score robuste (MAD)."""
    if len(x) < 8 or np.std(x) == 0 or np.std(y) == 0:
        return []

    model = sm.OLS(y, sm.add_constant(x, has_constant="add")).fit()
    y_hat = model.fittedvalues
    residuals = y - y_hat

    med = float(np.median(residuals))
    mad = float(np.median(np.abs(residuals - med)))
    if mad > 1e-12:
        robust_z = 0.6745 * (residuals - med) / mad
    else:
        std = float(np.std(residuals))
        if std <= 1e-12:
            return []
        robust_z = (residuals - med) / std

    records: list[OutlierRecord] = []
    for idx in range(len(keys)):
        z_val = float(robust_z[idx])
        if abs(z_val) >= z_threshold:
            records.append(
                OutlierRecord(
                    pivot_value=str(keys[idx]),
                    left_value=round(float(x[idx]), 4),
                    right_value=round(float(y[idx]), 4),
                    expected_right=round(float(y_hat[idx]), 4),
                    residual=round(float(residuals[idx]), 4),
                    robust_z=round(z_val, 2),
                )
            )

    records.sort(key=lambda r: abs(r.robust_z), reverse=True)
    return records[:max_outliers]


def _display_col(alias: str) -> str:
    return alias.split("__", 1)[1] if "__" in alias else alias


def analyze_cross(
    warehouse: LabWarehouse,
    left_table: str,
    right_table: str,
    *,
    left_key: str | None = None,
    right_key: str | None = None,
    pivot_type: PivotType | None = None,
    agg: Literal["mean", "sum"] = "mean",
    control_column: str | None = None,
    fdr_alpha: float = 0.05,
    min_obs: int = 10,
    min_abs_r: float = 0.25,
    outlier_z: float = 3.0,
    max_outliers_per_signal: int = 5,
    max_signals_with_outliers: int = 5,
) -> CrossAnalysisReport:
    """Exécute le pipeline complet Phase 3 entre deux tables DuckDB."""
    # 1. Résolution automatique de la clé de pivot si non spécifiée
    if left_key is None or right_key is None:
        joins = warehouse.find_join_candidates(min_overlap=min_obs)
        matching = [
            j
            for j in joins
            if (j.left_table == left_table and j.right_table == right_table)
            or (j.left_table == right_table and j.right_table == left_table)
        ]
        if not matching:
            raise ValueError(
                f"Aucune clé de pivot commune avec >= {min_obs} clés trouvée entre "
                f"'{left_table}' et '{right_table}'. Précisez --left-key et --right-key."
            )
        best_join = matching[0]
        if best_join.left_table == left_table:
            left_key, right_key = best_join.left_column, best_join.right_column
        else:
            left_key, right_key = best_join.right_column, best_join.left_column
        pivot_type = best_join.pivot_type

    # 2. Jointure agrégée DuckDB -> Polars
    df, l_aliases, r_aliases = build_joined_frame(
        warehouse,
        left_table,
        right_table,
        left_key,
        right_key,
        pivot_type=pivot_type,
        agg=agg,
    )

    resolved_control = _pick_control_column(df, l_aliases, r_aliases, control_column)
    pivot_label = str(pivot_type) if pivot_type else f"{left_key}={right_key}"

    # 3. Calcul de toutes les paires (Pearson + Spearman + partielle)
    raw_signals: list[CorrelationSignal] = []
    pair_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for l_col in l_aliases:
        for r_col in r_aliases:
            cols_needed = ["_pivot_key", l_col, r_col]
            use_control = resolved_control is not None and resolved_control not in (l_col, r_col)
            if use_control and resolved_control is not None:
                cols_needed.append(resolved_control)

            sub = df.select(cols_needed).drop_nulls()
            n_obs = sub.height
            if n_obs < min_obs:
                continue

            x = sub[l_col].to_numpy().astype(float)
            y = sub[r_col].to_numpy().astype(float)
            if np.std(x) == 0 or np.std(y) == 0:
                continue

            pr_r, pr_p = stats.pearsonr(x, y)
            sp_rho, sp_p = stats.spearmanr(x, y)
            if math.isnan(pr_r) or math.isnan(sp_rho):
                continue

            part_r: float | None = None
            part_p: float | None = None
            spurious = False
            ctrl_display: str | None = None

            if use_control and resolved_control is not None:
                z = sub[resolved_control].to_numpy().astype(float)
                res_part = compute_partial_correlation(x, y, z)
                if res_part is not None:
                    part_r, part_p = round(res_part[0], 4), res_part[1]
                    ctrl_display = _display_col(resolved_control)
                    if abs(float(pr_r)) >= 0.40 and (
                        abs(part_r) < 0.25
                        or part_p > 0.05
                        or (float(pr_r) * part_r < 0)
                        or (abs(float(pr_r)) - abs(part_r) >= 0.40)
                    ):
                        spurious = True

            sig = CorrelationSignal(
                left_table=left_table,
                left_column=_display_col(l_col),
                right_table=right_table,
                right_column=_display_col(r_col),
                pivot_type=pivot_type,
                pivot_key=pivot_label,
                n_obs=n_obs,
                pearson_r=round(float(pr_r), 4),
                pearson_p=float(pr_p),
                spearman_rho=round(float(sp_rho), 4),
                spearman_p=float(sp_p),
                q_value=1.0,
                partial_r=part_r,
                partial_p=part_p,
                control_column=ctrl_display,
                significant=False,
                spurious_size_warning=spurious,
            )
            raw_signals.append(sig)
            pair_arrays[sig.pair_label] = (sub["_pivot_key"].to_numpy(), x, y)

    # 4. Correction FDR Benjamini-Hochberg sur l'ensemble des tests
    if raw_signals:
        p_vals = [min(s.spearman_p, s.pearson_p) for s in raw_signals]
        _, q_vals, _, _ = multipletests(p_vals, alpha=fdr_alpha, method="fdr_bh")
        for sig, qv in zip(raw_signals, q_vals, strict=True):
            sig.q_value = float(qv)
            effect_size = max(abs(sig.pearson_r), abs(sig.spearman_rho))
            sig.significant = (sig.q_value <= fdr_alpha) and (effect_size >= min_abs_r)

    raw_signals.sort(
        key=lambda s: (
            0 if s.significant else 1,
            1 if s.spurious_size_warning else 0,
            s.q_value,
            -max(abs(s.spearman_rho), abs(s.pearson_r)),
        )
    )

    # 5. Détection d'outliers sur les meilleurs signaux significatifs
    top_outliers: dict[str, list[OutlierRecord]] = {}
    for sig in raw_signals[:max_signals_with_outliers]:
        if not sig.significant:
            continue
        keys_arr, x_arr, y_arr = pair_arrays[sig.pair_label]
        outliers = detect_pair_outliers(
            keys_arr,
            x_arr,
            y_arr,
            z_threshold=outlier_z,
            max_outliers=max_outliers_per_signal,
        )
        if outliers:
            top_outliers[sig.pair_label] = outliers

    return CrossAnalysisReport(
        left_table=left_table,
        right_table=right_table,
        left_key=left_key,
        right_key=right_key,
        pivot_type=pivot_type,
        aggregation=agg,
        joined_rows=df.height,
        total_pairs_tested=len(raw_signals),
        fdr_alpha=fdr_alpha,
        control_column=_display_col(resolved_control) if resolved_control else None,
        signals=raw_signals,
        top_outliers=top_outliers,
    )
