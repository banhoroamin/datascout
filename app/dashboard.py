"""Dashboard interactif Datascout (Streamlit + Plotly)."""

from __future__ import annotations

import httpx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from datascout.ai.gemini import synthesize_research_gap
from datascout.ai.openalex import OpenAlexClient
from datascout.analyze.engine import analyze_cross, build_joined_frame
from datascout.config import DUCKDB_PATH, RAW_DIR
from datascout.ingest.warehouse import LabWarehouse
from datascout.report import export_report_markdown
from datascout.scout.registry import VALID_SOURCES, download_dataset_any, search_multi_sources

st.set_page_config(
    page_title="Datascout — Labo d'exploration de datasets",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 Datascout — Laboratoire d'exploration & croisement de datasets")
st.caption(
    "Découverte multi-sources (data.gouv.fr, World Bank, Eurostat, Hugging Face) · "
    "Entrepôt DuckDB & Pivots · Signaux FDR & Outliers · Research Gap OpenAlex & Gemini"
)

tab_scout, tab_lab, tab_analyze, tab_gap = st.tabs(
    [
        "1. Scout Multi-Sources",
        "2. Entrepôt DuckDB & Pivots",
        "3. Croisement & Signaux",
        "4. Research Gap (OpenAlex / IA)",
    ]
)


# ---------------------------------------------------------------------------
# TAB 1 : SCOUT MULTI-SOURCES
# ---------------------------------------------------------------------------
with tab_scout:
    st.subheader("Dénicher des datasets sous-exploités (data.gouv.fr · World Bank · Eurostat · Hugging Face)")
    c1, c2 = st.columns([2, 2])
    query = c1.text_input("Mots-clés (FR ou EN)", value="innovation", placeholder="ex: innovation, inflation, entreprises...")
    selected_sources = c2.multiselect(
        "Sources ouvertes",
        options=list(VALID_SOURCES),
        default=list(VALID_SOURCES),
    )
    c3, c4, c5 = st.columns(3)
    limit = c3.slider("Résultats max", min_value=5, max_value=40, value=15)
    max_reuses = c4.number_input("Max réutilisations / likes", min_value=0, max_value=200, value=10)
    min_score = c5.slider("Score min", min_value=0, max_value=90, value=50)

    if st.button("Rechercher sur les sources sélectionnées", type="primary"):
        if not selected_sources:
            st.warning("Sélectionnez au moins une source.")
        else:
            with st.spinner(f"Interrogation de {', '.join(selected_sources)} pour « {query} »..."):
                try:
                    found, warnings = search_multi_sources(
                        query,
                        sources=selected_sources,
                        limit=limit,
                        max_reuses=int(max_reuses),
                        min_score=float(min_score),
                    )
                    for warn in warnings:
                        st.warning(f"Source partiellement indisponible : {warn}")
                    st.session_state["scout_results"] = found
                except httpx.HTTPError as exc:
                    st.error(f"Erreur réseau : {exc}")

    candidates = st.session_state.get("scout_results", [])
    if candidates:
        rows = []
        for ds in candidates:
            sc = ds.score
            res = ds.best_resource
            rows.append(
                {
                    "Source": ds.source,
                    "Score": sc.total if sc else 0.0,
                    "Format (/25)": sc.format_quality if sc else 0.0,
                    "Richesse (/25)": sc.richness if sc else 0.0,
                    "Fraîcheur (/20)": sc.freshness if sc else 0.0,
                    "Sous-expl. (/30)": sc.underexploitation if sc else 0.0,
                    "Titre": ds.title,
                    "Producteur": ds.organization or "—",
                    "Format": res.normalized_format.upper() if res else "—",
                    "Vues": ds.views,
                    "Réut.": ds.reuses,
                    "Slug": ds.slug,
                }
            )
        df_scout = pd.DataFrame(rows)
        st.dataframe(df_scout, use_container_width=True, hide_index=True)

        # Graphique Plotly empilé des 4 composantes du score
        fig_score = px.bar(
            df_scout.head(12),
            x=["Format (/25)", "Richesse (/25)", "Fraîcheur (/20)", "Sous-expl. (/30)"],
            y="Slug",
            orientation="h",
            title="Décomposition du score de sous-exploitation (top 12)",
            labels={"value": "Points", "variable": "Critère"},
        )
        fig_score.update_layout(yaxis={"categoryorder": "total ascending"}, height=400)
        st.plotly_chart(fig_score, use_container_width=True)

        st.markdown("#### Télécharger & ingérer directement dans DuckDB")
        col_dl1, col_dl2 = st.columns([3, 1])
        chosen_slug = col_dl1.selectbox(
            "Choisir un dataset",
            options=[d.slug for d in candidates],
            format_func=lambda s: f"[{next(d.source for d in candidates if d.slug == s)}] {s}",
        )
        if col_dl2.button("Télécharger + Ingérer", use_container_width=True):
            chosen_ds = next(d for d in candidates if d.slug == chosen_slug)
            with st.spinner(f"Téléchargement et ingestion de {chosen_slug} ({chosen_ds.source})..."):
                try:
                    rec = download_dataset_any(chosen_ds, max_size_mb=150.0)
                    with LabWarehouse(DUCKDB_PATH) as wh:
                        prof = wh.ingest_slug(chosen_slug, overwrite=True)
                    st.success(
                        f"Ingéré dans DuckDB : `{prof.table_name}` ({prof.row_count:,} lignes, "
                        f"{len(prof.pivots)} pivots détectés) — fichier `{rec.local_file}`."
                    )
                except (httpx.HTTPError, ValueError, OSError) as exc:
                    st.error(f"Échec : {exc}")


# ---------------------------------------------------------------------------
# TAB 2 : ENTREPÔT DUCKDB & PIVOTS
# ---------------------------------------------------------------------------
with tab_lab:
    col_head1, col_head2 = st.columns([3, 1])
    col_head1.subheader("Tables dans `data/lab.duckdb` & jointures candidates")
    if col_head2.button("Ré-ingérer data/raw/", use_container_width=True):
        with (
            st.spinner("Ingestion de data/raw/ dans DuckDB..."),
            LabWarehouse(DUCKDB_PATH) as wh,
        ):
            profs = wh.ingest_raw_dir(RAW_DIR, overwrite=False)
        st.success(f"{len(profs)} table(s) synchronisée(s).")

    with LabWarehouse(DUCKDB_PATH) as wh:
        profiles = wh.list_tables()
        joins = wh.find_join_candidates(min_confidence=0.65, min_overlap=5) if len(profiles) >= 2 else []

    if not profiles:
        st.info("Aucune table dans `data/lab.duckdb`. Téléchargez un dataset dans l'onglet Scout ou lancez `datascout ingest`.")
    else:
        tbl_rows = [
            {
                "Table": p.table_name,
                "Lignes": p.row_count,
                "Colonnes": p.column_count,
                "Pivots": ", ".join(f"{c.name} ({c.pivot_type})" for c in p.pivots) or "—",
                "Source": p.source_file,
            }
            for p in profiles
        ]
        st.dataframe(pd.DataFrame(tbl_rows), use_container_width=True, hide_index=True)

        selected_tbl = st.selectbox("Inspecter le profil d'une table", options=[p.table_name for p in profiles])
        prof = next(p for p in profiles if p.table_name == selected_tbl)
        col_df = pd.DataFrame(
            [
                {
                    "Colonne": c.name,
                    "Type": c.dtype,
                    "Nulls %": c.null_pct,
                    "Distincts": c.distinct_count,
                    "Pivot": str(c.pivot_type) if c.pivot_type else "—",
                    "Confiance": f"{c.pivot_confidence:.0%}" if c.pivot_type else "—",
                    "Exemples": ", ".join(c.sample_values[:3]),
                }
                for c in prof.columns
            ]
        )
        st.dataframe(col_df, use_container_width=True, hide_index=True)

        if joins:
            st.markdown("#### Jointures candidates vérifiées (chevauchement réel)")
            join_df = pd.DataFrame(
                [
                    {
                        "Pivot": str(j.pivot_type),
                        "Table gauche": f"{j.left_table}.{j.left_column}",
                        "Table droite": f"{j.right_table}.{j.right_column}",
                        "Clés communes": j.overlap_count,
                        "Couv. G %": j.left_coverage_pct,
                        "Couv. D %": j.right_coverage_pct,
                    }
                    for j in joins
                ]
            )
            st.dataframe(join_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# TAB 3 : CROISEMENT & SIGNAUX (PHASE 3)
# ---------------------------------------------------------------------------
with tab_analyze:
    st.subheader("Croisement statistique, contrôle de taille & détection d'outliers")

    with LabWarehouse(DUCKDB_PATH) as wh:
        profiles_a = wh.list_tables()
        joins_a = wh.find_join_candidates(min_confidence=0.65, min_overlap=10) if len(profiles_a) >= 2 else []

    if len(profiles_a) < 2:
        st.info("Ingérez au moins 2 tables dans DuckDB pour lancer un croisement.")
    else:
        join_labels = [
            f"[{j.pivot_type}] {j.left_table}.{j.left_column} × {j.right_table}.{j.right_column} ({j.overlap_count} clés)"
            for j in joins_a
        ]
        if join_labels:
            chosen_idx = st.selectbox("Jointure détectée", options=list(range(len(join_labels))), format_func=lambda i: join_labels[i])
            sel_join = joins_a[chosen_idx]
            l_tbl, l_key = sel_join.left_table, sel_join.left_column
            r_tbl, r_key = sel_join.right_table, sel_join.right_column
            p_type = sel_join.pivot_type
        else:
            t_names = [p.table_name for p in profiles_a]
            c_t1, c_t2 = st.columns(2)
            l_tbl = c_t1.selectbox("Table gauche", options=t_names)
            r_tbl = c_t2.selectbox("Table droite", options=[t for t in t_names if t != l_tbl])
            l_prof = next(p for p in profiles_a if p.table_name == l_tbl)
            r_prof = next(p for p in profiles_a if p.table_name == r_tbl)
            l_key = c_t1.selectbox("Clé gauche", options=[c.name for c in l_prof.columns])
            r_key = c_t2.selectbox("Clé droite", options=[c.name for c in r_prof.columns])
            p_type = None

        o1, o2, o3, o4 = st.columns(4)
        agg_mode = o1.selectbox("Agrégation", options=["mean", "sum"], index=0)
        fdr_alpha = o2.slider("Seuil FDR (α)", min_value=0.005, max_value=0.20, value=0.05, step=0.005)
        min_r = o3.slider("Force min |r| / |ρ|", min_value=0.10, max_value=0.80, value=0.25, step=0.05)
        outlier_z = o4.slider("Seuil Z outlier", min_value=2.0, max_value=6.0, value=3.0, step=0.5)

        if st.button("Lancer le croisement statistique", type="primary"):
            with st.spinner("Calcul des corrélations, partielles, FDR et outliers..."):
                with LabWarehouse(DUCKDB_PATH) as wh:
                    report = analyze_cross(
                        wh,
                        l_tbl,
                        r_tbl,
                        left_key=l_key,
                        right_key=r_key,
                        pivot_type=p_type,
                        agg="sum" if agg_mode == "sum" else "mean",
                        fdr_alpha=fdr_alpha,
                        min_abs_r=min_r,
                        outlier_z=outlier_z,
                        max_outliers_per_signal=10,
                        max_signals_with_outliers=10,
                    )
                    joined_df, _, _ = build_joined_frame(
                        wh,
                        l_tbl,
                        r_tbl,
                        l_key,
                        r_key,
                        pivot_type=p_type,
                        agg="sum" if agg_mode == "sum" else "mean",
                    )
                st.session_state["last_report"] = report
                st.session_state["last_joined_pd"] = joined_df.to_pandas()

        report = st.session_state.get("last_report")
        joined_pd: pd.DataFrame | None = st.session_state.get("last_joined_pd")

        if report is not None:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Entités jointes", f"{report.joined_rows:,}")
            k2.metric("Paires testées", report.total_pairs_tested)
            k3.metric("Signaux FDR", len(report.significant_signals))
            k4.metric("Contrôle taille", report.control_column or "aucune")

            if report.signals:
                sig_df = pd.DataFrame(
                    [
                        {
                            "Statut": "TAILLE?" if s.spurious_size_warning else ("SIGNAL" if s.significant else "—"),
                            "Gauche": s.left_column,
                            "Droite": s.right_column,
                            "n": s.n_obs,
                            "Pearson r": s.pearson_r,
                            "Spearman ρ": s.spearman_rho,
                            "Partielle r|Z": s.partial_r,
                            "q (FDR)": s.q_value,
                        }
                        for s in report.signals
                    ]
                )
                st.dataframe(sig_df, use_container_width=True, hide_index=True)

                # Scatter plot interactif Plotly pour le signal sélectionné
                pair_labels = [s.pair_label for s in report.signals]
                chosen_pair = st.selectbox("Visualiser le nuage de points + outliers d'un signal", options=pair_labels)
                chosen_sig = next(s for s in report.signals if s.pair_label == chosen_pair)
                st.session_state["suggested_gap_query"] = (
                    f"{chosen_sig.left_column.replace('_', ' ')} {chosen_sig.right_column.replace('_', ' ')} France"
                )

                if joined_pd is not None:
                    x_col = f"L__{chosen_sig.left_column}"
                    y_col = f"R__{chosen_sig.right_column}"
                    if x_col in joined_pd.columns and y_col in joined_pd.columns:
                        plot_df = joined_pd[["_pivot_key", x_col, y_col]].dropna().copy()
                        outlier_keys = {o.pivot_value for o in report.top_outliers.get(chosen_pair, [])}
                        plot_df["Type"] = plot_df["_pivot_key"].astype(str).apply(
                            lambda k: "Outlier" if k in outlier_keys else "Normal"
                        )
                        fig = px.scatter(
                            plot_df,
                            x=x_col,
                            y=y_col,
                            color="Type",
                            color_discrete_map={"Normal": "#2563eb", "Outlier": "#dc2626"},
                            hover_name="_pivot_key",
                            labels={x_col: chosen_sig.left_column, y_col: chosen_sig.right_column},
                            title=(
                                f"{chosen_sig.left_column} vs {chosen_sig.right_column} "
                                f"(ρ = {chosen_sig.spearman_rho:+.3f}, q = {chosen_sig.q_value:.2e})"
                            ),
                        )
                        if len(plot_df) >= 2 and plot_df[x_col].std() > 0:
                            slope, intercept = np.polyfit(plot_df[x_col], plot_df[y_col], 1)
                            xs = np.linspace(plot_df[x_col].min(), plot_df[x_col].max(), 50)
                            fig.add_trace(
                                go.Scatter(
                                    x=xs,
                                    y=slope * xs + intercept,
                                    mode="lines",
                                    name="Tendance OLS",
                                    line={"color": "#64748b", "dash": "dash"},
                                )
                            )
                        st.plotly_chart(fig, use_container_width=True)

            # Export Markdown
            md_content = export_report_markdown(report, gap_report=st.session_state.get("last_gap"))
            st.download_button(
                label="Exporter le rapport complet en Markdown (.md)",
                data=md_content,
                file_name=f"datascout_{report.left_table}_{report.right_table}.md",
                mime="text/markdown",
            )


# ---------------------------------------------------------------------------
# TAB 4 : RESEARCH GAP (OPENALEX + GEMINI FLASH)
# ---------------------------------------------------------------------------
with tab_gap:
    st.subheader("Vérification du Research Gap académique (OpenAlex gratuit + Gemini optionnel)")
    default_q = st.session_state.get(
        "suggested_gap_query",
        "wealth tax business creation municipalities France",
    )
    g1, g2, g3 = st.columns([4, 1, 1])
    gap_query = g1.text_input("Sujet ou signal à vérifier dans la littérature", value=default_q)
    gap_limit = g2.slider("Papiers", min_value=3, max_value=20, value=8)
    use_ai = g3.checkbox("Synthèse Gemini", value=False, help="Nécessite GEMINI_API_KEY dans .env")

    if st.button("Interroger OpenAlex", type="primary"):
        with st.spinner(f"Recherche OpenAlex pour « {gap_query} »..."):
            try:
                with OpenAlexClient() as oa:
                    gap_rep = oa.assess_research_gap(gap_query, top_k=gap_limit)
                if use_ai:
                    with st.spinner("Synthèse des pistes de mémoire via Gemini Flash..."):
                        try:
                            gap_rep.ai_synthesis = synthesize_research_gap(gap_rep)
                        except (RuntimeError, ValueError, httpx.HTTPError) as exc:
                            st.warning(f"Synthèse Gemini ignorée : {exc}")
                st.session_state["last_gap"] = gap_rep
            except httpx.HTTPError as exc:
                st.error(f"Erreur OpenAlex : {exc}")

    gap_rep = st.session_state.get("last_gap")
    if gap_rep is not None:
        m1, m2, m3 = st.columns(3)
        m1.metric("Score Research Gap", f"{gap_rep.gap_score:.1f} / 100")
        m2.metric("Publications totales", f"{gap_rep.total_works:,}")
        m3.metric("5 dernières années", f"{gap_rep.recent_works_5y:,}")
        st.info(f"Diagnostic : **{gap_rep.gap_label}**")

        if gap_rep.ai_synthesis:
            st.markdown("#### Synthèse Gemini Flash — Piste de mémoire")
            st.success(gap_rep.ai_synthesis)

        if gap_rep.top_works:
            works_df = pd.DataFrame(
                [
                    {
                        "Année": w.publication_year,
                        "Citations": w.cited_by_count,
                        "Titre": w.title,
                        "Revue": w.journal or "—",
                        "Auteurs": ", ".join(w.authors[:3]),
                        "DOI": w.doi or "—",
                    }
                    for w in gap_rep.top_works
                ]
            )
            st.dataframe(works_df, use_container_width=True, hide_index=True)

        if st.session_state.get("last_report") is not None:
            combined_md = export_report_markdown(st.session_state["last_report"], gap_report=gap_rep)
            st.download_button(
                label="Exporter Signal + Research Gap en Markdown (.md)",
                data=combined_md,
                file_name="datascout_brief_memoire.md",
                mime="text/markdown",
            )
