"""Enrichissement sémantique DuckDB et synthèse de pistes de mémoire via Gemini Flash."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

from datascout.ai.models import EnrichmentResult, ResearchGapReport
from datascout.config import PROJECT_ROOT
from datascout.ingest.warehouse import LabWarehouse

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def _qident(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _sanitize_col_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", raw.strip()).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"ai_{cleaned}" if cleaned else "ai_enriched"
    return cleaned[:63]


def _get_gemini_client(api_key: str | None = None) -> tuple[genai.Client, str]:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not key:
        raise RuntimeError(
            "Variable GEMINI_API_KEY absente. Ajoutez-la dans un fichier .env à la racine "
            "(voir .env.example) ou exportez GEMINI_API_KEY dans votre shell."
        )
    model = os.getenv("DATASCOUT_GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    return genai.Client(api_key=key), model


def _classify_batch(
    client: genai.Client,
    model: str,
    values: list[str],
    instruction: str,
) -> dict[str, str]:
    prompt = (
        "Tu es un assistant de structuration de données pour la recherche en économie et management.\n"
        f"Consigne : {instruction}\n\n"
        "Retourne UNIQUEMENT un objet JSON valide associant chaque valeur d'entrée exacte "
        "à sa valeur enrichie (chaîne courte ou nombre sous forme de chaîne).\n"
        f"Valeurs d'entrée (JSON) :\n{json.dumps(values, ensure_ascii=False)}"
    )
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.0,
        ),
    )
    raw_text = (response.text or "{}").strip()
    parsed: Any = json.loads(raw_text)
    if not isinstance(parsed, dict):
        raise TypeError("Réponse JSON inattendue de Gemini (objet clé -> valeur attendu).")
    return {str(k): str(v) for k, v in parsed.items()}


def enrich_column_in_duckdb(
    warehouse: LabWarehouse,
    table_name: str,
    source_column: str,
    target_column: str,
    instruction: str,
    *,
    model: str | None = None,
    api_key: str | None = None,
    max_distinct: int = 100,
    batch_size: int = 25,
) -> EnrichmentResult:
    """Enrichit les valeurs distinctes d'une colonne texte via Gemini Flash et écrit la colonne dans DuckDB."""
    profile = warehouse.get_profile(table_name)
    if profile is None:
        raise ValueError(f"Table '{table_name}' introuvable dans DuckDB.")

    col_names = {c.name for c in profile.columns}
    if source_column not in col_names:
        raise ValueError(f"Colonne '{source_column}' introuvable dans '{table_name}'.")

    safe_target = _sanitize_col_name(target_column)
    qtable = _qident(table_name)
    qsrc = _qident(source_column)
    qdst = _qident(safe_target)

    rows = warehouse.conn.execute(
        f"""
        SELECT DISTINCT CAST({qsrc} AS VARCHAR) AS val
        FROM {qtable}
        WHERE {qsrc} IS NOT NULL AND TRIM(CAST({qsrc} AS VARCHAR)) <> ''
        ORDER BY val
        LIMIT ?
        """,
        [max_distinct],
    ).fetchall()
    distinct_vals = [str(r[0]) for r in rows]
    if not distinct_vals:
        raise ValueError(f"Aucune valeur texte non-nulle dans {table_name}.{source_column}.")

    client, default_model = _get_gemini_client(api_key=api_key)
    chosen_model = model or default_model

    mapping: dict[str, str] = {}
    for start in range(0, len(distinct_vals), max(1, batch_size)):
        batch = distinct_vals[start : start + batch_size]
        batch_map = _classify_batch(client, chosen_model, batch, instruction)
        mapping.update(batch_map)

    # Injection du mapping dans DuckDB via table temporaire + mise à jour de la table cible
    warehouse.conn.execute("CREATE OR REPLACE TEMP TABLE _ds_ai_map (src VARCHAR, dst VARCHAR)")
    warehouse.conn.executemany(
        "INSERT INTO _ds_ai_map VALUES (?, ?)",
        list(mapping.items()),
    )

    if safe_target in col_names:
        warehouse.conn.execute(f"ALTER TABLE {qtable} DROP COLUMN {qdst}")

    warehouse.conn.execute(
        f"""
        CREATE OR REPLACE TABLE {qtable} AS
        SELECT t.*, m.dst AS {qdst}
        FROM {qtable} AS t
        LEFT JOIN _ds_ai_map AS m
          ON CAST(t.{qsrc} AS VARCHAR) = m.src
        """
    )
    updated_row = warehouse.conn.execute(
        f"SELECT COUNT(*) FROM {qtable} WHERE {qdst} IS NOT NULL"
    ).fetchone()
    rows_updated = int(updated_row[0]) if updated_row else 0

    # Re-profile la table pour que la nouvelle colonne soit immédiatement utilisable en Phase 3
    warehouse.profile_table(
        table_name,
        source_file=profile.source_file,
        source_slug=profile.source_slug,
    )

    return EnrichmentResult(
        table_name=table_name,
        source_column=source_column,
        target_column=safe_target,
        model=chosen_model,
        distinct_values_processed=len(distinct_vals),
        rows_updated=rows_updated,
        sample_mappings=dict(list(mapping.items())[:10]),
    )


def synthesize_research_gap(
    gap_report: ResearchGapReport,
    *,
    context: str = "",
    model: str | None = None,
    api_key: str | None = None,
) -> str:
    """Génère une synthèse concise de pistes de mémoire (Master Management/Économie) via Gemini Flash."""
    client, default_model = _get_gemini_client(api_key=api_key)
    chosen_model = model or default_model

    papers_lines = [
        f"- ({w.publication_year or '?'}) {w.title} [{w.cited_by_count} cit.] — {w.journal or 'source n/a'}"
        for w in gap_report.top_works[:8]
    ]
    papers_block = "\n".join(papers_lines) if papers_lines else "Aucun papier trouvé."

    prompt = (
        "Tu es un directeur de mémoire en Management, Économie et Stratégie.\n"
        f"Sujet / signal exploré : {gap_report.query}\n"
        f"{f'Contexte statistique : {context}' if context else ''}\n"
        f"Résultats OpenAlex : {gap_report.total_works} publications au total, "
        f"{gap_report.recent_works_5y} sur les 5 dernières années "
        f"(score de research gap : {gap_report.gap_score}/100 — {gap_report.gap_label}).\n"
        f"Publications les plus proches :\n{papers_block}\n\n"
        "Rédige en français une synthèse structurée et concise (200 mots max) :\n"
        "1. Ce qui semble déjà couvert vs l'angle encore peu exploré\n"
        "2. Une proposition concrète de question de recherche pour un mémoire de Master\n"
        "3. Les biais / variables de contrôle clés à surveiller empiriquement."
    )
    response = client.models.generate_content(model=chosen_model, contents=prompt)
    return (response.text or "").strip()
