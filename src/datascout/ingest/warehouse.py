"""Entrepôt DuckDB local (data/lab.duckdb), profiling et découverte de jointures."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

import duckdb

from datascout.config import DUCKDB_PATH, PROJECT_ROOT, RAW_DIR
from datascout.ingest.models import ColumnProfile, JoinCandidate, PivotType, TableProfile
from datascout.ingest.pivots import detect_pivot, normalize_pivot_sql
from datascout.scout.models import DownloadRecord

SUPPORTED_EXTENSIONS = (".parquet", ".csv", ".csv.gz", ".tsv")


def sanitize_table_name(raw_name: str) -> str:
    """Convertit un slug ou nom de fichier en identifiant SQL DuckDB propre."""
    name = raw_name.lower()
    for ext in SUPPORTED_EXTENSIONS:
        if name.endswith(ext):
            name = name[: -len(ext)]
            break
    name = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
    if not name or name[0].isdigit():
        name = f"ds_{name}" if name else "ds_table"
    return name[:63]


def _qident(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _qstr(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


class LabWarehouse:
    """Gestionnaire de l'entrepôt local DuckDB (`data/lab.duckdb`)."""

    def __init__(self, db_path: Path = DUCKDB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(str(self.db_path))
        self._init_meta_tables()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _init_meta_tables(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS _datascout_tables (
                table_name VARCHAR PRIMARY KEY,
                source_slug VARCHAR,
                source_file VARCHAR,
                ingested_at TIMESTAMP,
                row_count BIGINT,
                column_count INTEGER,
                profile_json VARCHAR
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS _datascout_pivots (
                table_name VARCHAR,
                column_name VARCHAR,
                pivot_type VARCHAR,
                confidence DOUBLE,
                reason VARCHAR,
                distinct_count BIGINT,
                PRIMARY KEY (table_name, column_name)
            )
            """
        )

    def table_exists(self, table_name: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM information_schema.tables WHERE table_schema = 'main' AND table_name = ?",
            [table_name],
        ).fetchone()
        return row is not None

    def _load_file_into_table(self, file_path: Path, table_name: str) -> None:
        qtable = _qident(table_name)
        qpath = _qstr(str(file_path.resolve()))
        lower = file_path.name.lower()

        if lower.endswith(".parquet"):
            self.conn.execute(f"CREATE OR REPLACE TABLE {qtable} AS SELECT * FROM read_parquet({qpath})")
            return

        if lower.endswith((".csv", ".csv.gz", ".tsv")):
            try:
                self.conn.execute(
                    f"CREATE OR REPLACE TABLE {qtable} AS "
                    f"SELECT * FROM read_csv_auto({qpath}, ignore_errors=true, sample_size=20000)"
                )
            except duckdb.Error:
                # Fallback robuste pour les CSV hétérogènes ou encodages difficiles
                self.conn.execute(
                    f"CREATE OR REPLACE TABLE {qtable} AS "
                    f"SELECT * FROM read_csv_auto({qpath}, all_varchar=true, ignore_errors=true, sample_size=20000)"
                )
            return

        raise ValueError(f"Format de fichier non supporté pour l'ingestion DuckDB : {file_path.name}")

    def profile_table(
        self,
        table_name: str,
        *,
        source_file: str = "",
        source_slug: str | None = None,
    ) -> TableProfile:
        """Calcule le profil complet et détecte les clés de pivot d'une table DuckDB."""
        qtable = _qident(table_name)
        row_count_res = self.conn.execute(f"SELECT COUNT(*) FROM {qtable}").fetchone()
        row_count = int(row_count_res[0]) if row_count_res else 0

        schema_rows = self.conn.execute(f"DESCRIBE {qtable}").fetchall()
        columns: list[ColumnProfile] = []

        for col_row in schema_rows:
            col_name = str(col_row[0])
            col_type = str(col_row[1])
            qcol = _qident(col_name)

            stats = self.conn.execute(
                f"""
                SELECT
                    COUNT(*) FILTER (WHERE {qcol} IS NULL) AS null_count,
                    COUNT(DISTINCT {qcol}) AS distinct_count,
                    CAST(MIN({qcol}) AS VARCHAR) AS min_val,
                    CAST(MAX({qcol}) AS VARCHAR) AS max_val
                FROM {qtable}
                """
            ).fetchone()

            null_count = int(stats[0]) if stats and stats[0] is not None else 0
            distinct_count = int(stats[1]) if stats and stats[1] is not None else 0
            min_val = str(stats[2]) if stats and stats[2] is not None else None
            max_val = str(stats[3]) if stats and stats[3] is not None else None
            null_pct = round((null_count / row_count) * 100.0, 2) if row_count > 0 else 0.0

            # Échantillon de valeurs distinctes non-nulles pour la détection de pivot
            sample_rows = self.conn.execute(
                f"""
                SELECT DISTINCT CAST({qcol} AS VARCHAR)
                FROM {qtable}
                WHERE {qcol} IS NOT NULL AND TRIM(CAST({qcol} AS VARCHAR)) <> ''
                LIMIT 500
                """
            ).fetchall()
            all_samples = [str(r[0]) for r in sample_rows]

            pivot_type, pivot_conf, pivot_reason = detect_pivot(
                column_name=col_name,
                dtype=col_type,
                sample_values=all_samples,
                distinct_count=distinct_count,
            )

            columns.append(
                ColumnProfile(
                    name=col_name,
                    dtype=col_type,
                    null_count=null_count,
                    null_pct=null_pct,
                    distinct_count=distinct_count,
                    sample_values=all_samples[:5],
                    min_value=min_val[:80] if min_val else None,
                    max_value=max_val[:80] if max_val else None,
                    pivot_type=pivot_type,
                    pivot_confidence=pivot_conf,
                    pivot_reason=pivot_reason,
                )
            )

        profile = TableProfile(
            table_name=table_name,
            source_slug=source_slug,
            source_file=source_file,
            ingested_at=datetime.now(UTC),
            row_count=row_count,
            column_count=len(columns),
            columns=columns,
        )
        self._save_profile(profile)
        return profile

    def _save_profile(self, profile: TableProfile) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO _datascout_tables
                (table_name, source_slug, source_file, ingested_at, row_count, column_count, profile_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                profile.table_name,
                profile.source_slug,
                profile.source_file,
                profile.ingested_at.replace(tzinfo=None),
                profile.row_count,
                profile.column_count,
                profile.model_dump_json(),
            ],
        )
        self.conn.execute("DELETE FROM _datascout_pivots WHERE table_name = ?", [profile.table_name])
        for col in profile.pivots:
            self.conn.execute(
                """
                INSERT INTO _datascout_pivots
                    (table_name, column_name, pivot_type, confidence, reason, distinct_count)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    profile.table_name,
                    col.name,
                    str(col.pivot_type),
                    col.pivot_confidence,
                    col.pivot_reason,
                    col.distinct_count,
                ],
            )

    def ingest_file(
        self,
        file_path: Path,
        *,
        table_name: str | None = None,
        source_slug: str | None = None,
        overwrite: bool = True,
    ) -> TableProfile:
        """Charge un fichier CSV/Parquet dans DuckDB, le profile et persiste ses métadonnées."""
        resolved = file_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Fichier introuvable : {file_path}")

        target_name = sanitize_table_name(table_name or source_slug or resolved.name)
        if not overwrite and self.table_exists(target_name):
            existing = self.get_profile(target_name)
            if existing is not None:
                return existing

        self._load_file_into_table(resolved, target_name)

        try:
            rel_source = str(resolved.relative_to(PROJECT_ROOT))
        except ValueError:
            rel_source = str(resolved)

        return self.profile_table(target_name, source_file=rel_source, source_slug=source_slug)

    def ingest_slug(
        self,
        slug: str,
        *,
        raw_dir: Path = RAW_DIR,
        table_name: str | None = None,
        overwrite: bool = True,
    ) -> TableProfile:
        """Ingère un dataset téléchargé dans `data/raw/<slug>/`."""
        ds_dir = raw_dir / slug
        meta_path = ds_dir / "metadata.json"
        if meta_path.is_file():
            rec = DownloadRecord.model_validate_json(meta_path.read_text(encoding="utf-8"))
            # Résolution robuste du chemin local (relatif au projet ou à data/)
            candidates = [
                PROJECT_ROOT / rec.local_file,
                PROJECT_ROOT / "data" / rec.local_file,
                ds_dir / Path(rec.local_file).name,
            ]
            data_file = next((p for p in candidates if p.is_file()), None)
            if data_file is None:
                raise FileNotFoundError(f"Fichier de données introuvable pour le slug '{slug}'.")
            return self.ingest_file(
                data_file,
                table_name=table_name or slug,
                source_slug=slug,
                overwrite=overwrite,
            )

        # Fallback si pas de metadata.json : prend le premier fichier supporté dans le dossier
        if ds_dir.is_dir():
            for path in sorted(ds_dir.iterdir()):
                if path.is_file() and path.name.lower().endswith(SUPPORTED_EXTENSIONS):
                    return self.ingest_file(
                        path,
                        table_name=table_name or slug,
                        source_slug=slug,
                        overwrite=overwrite,
                    )

        raise FileNotFoundError(f"Aucun dataset trouvé pour '{slug}' dans {raw_dir}.")

    def ingest_raw_dir(
        self,
        raw_dir: Path = RAW_DIR,
        *,
        overwrite: bool = False,
    ) -> list[TableProfile]:
        """Scanne `data/raw/` et ingère tous les datasets trouvés."""
        profiles: list[TableProfile] = []
        if not raw_dir.is_dir():
            return profiles

        for entry in sorted(raw_dir.iterdir()):
            if entry.is_dir() and not entry.name.startswith("."):
                try:
                    profiles.append(self.ingest_slug(entry.name, raw_dir=raw_dir, overwrite=overwrite))
                except FileNotFoundError:
                    continue
            elif entry.is_file() and entry.name.lower().endswith(SUPPORTED_EXTENSIONS):
                profiles.append(self.ingest_file(entry, overwrite=overwrite))
        return profiles

    def list_tables(self) -> list[TableProfile]:
        rows = self.conn.execute(
            "SELECT profile_json FROM _datascout_tables ORDER BY ingested_at DESC"
        ).fetchall()
        profiles: list[TableProfile] = []
        for (raw_json,) in rows:
            try:
                profiles.append(TableProfile.model_validate_json(raw_json))
            except (ValueError, json.JSONDecodeError):
                continue
        return profiles

    def get_profile(self, table_name: str) -> TableProfile | None:
        row = self.conn.execute(
            "SELECT profile_json FROM _datascout_tables WHERE table_name = ?",
            [table_name],
        ).fetchone()
        if row is None:
            return None
        return TableProfile.model_validate_json(row[0])

    def find_join_candidates(
        self,
        *,
        min_confidence: float = 0.65,
        min_overlap: int = 1,
    ) -> list[JoinCandidate]:
        """Identifie les paires de tables joignables et calcule leur chevauchement réel en DuckDB."""
        rows = self.conn.execute(
            """
            SELECT table_name, column_name, pivot_type, confidence, distinct_count
            FROM _datascout_pivots
            WHERE confidence >= ?
            ORDER BY table_name, column_name
            """,
            [min_confidence],
        ).fetchall()

        by_type: dict[PivotType, list[tuple[str, str, float, int]]] = {}
        for tname, cname, ptype_str, conf, dcount in rows:
            try:
                ptype = PivotType(ptype_str)
            except ValueError:
                continue
            by_type.setdefault(ptype, []).append((str(tname), str(cname), float(conf), int(dcount)))

        candidates: list[JoinCandidate] = []
        for ptype, entries in by_type.items():
            for i in range(len(entries)):
                ltable, lcol, lconf, _ = entries[i]
                for j in range(i + 1, len(entries)):
                    rtable, rcol, rconf, _ = entries[j]
                    if ltable == rtable:
                        continue

                    lexpr = normalize_pivot_sql(lcol, ptype)
                    rexpr = normalize_pivot_sql(rcol, ptype)
                    ql = _qident(ltable)
                    qr = _qident(rtable)

                    stats = self.conn.execute(
                        f"""
                        WITH l AS (
                            SELECT DISTINCT {lexpr} AS k FROM {ql} WHERE {lexpr} IS NOT NULL AND {lexpr} <> ''
                        ),
                        r AS (
                            SELECT DISTINCT {rexpr} AS k FROM {qr} WHERE {rexpr} IS NOT NULL AND {rexpr} <> ''
                        )
                        SELECT
                            (SELECT COUNT(*) FROM l) AS l_cnt,
                            (SELECT COUNT(*) FROM r) AS r_cnt,
                            (SELECT COUNT(*) FROM l INNER JOIN r ON l.k = r.k) AS ov_cnt
                        """
                    ).fetchone()

                    if not stats:
                        continue
                    l_cnt, r_cnt, ov_cnt = int(stats[0]), int(stats[1]), int(stats[2])
                    if ov_cnt < min_overlap:
                        continue

                    l_cov = round((ov_cnt / l_cnt) * 100.0, 1) if l_cnt > 0 else 0.0
                    r_cov = round((ov_cnt / r_cnt) * 100.0, 1) if r_cnt > 0 else 0.0

                    candidates.append(
                        JoinCandidate(
                            left_table=ltable,
                            left_column=lcol,
                            right_table=rtable,
                            right_column=rcol,
                            pivot_type=ptype,
                            confidence=round(min(lconf, rconf), 2),
                            overlap_count=ov_cnt,
                            left_distinct=l_cnt,
                            right_distinct=r_cnt,
                            left_coverage_pct=l_cov,
                            right_coverage_pct=r_cov,
                        )
                    )

        candidates.sort(key=lambda c: (c.overlap_count, c.confidence), reverse=True)
        return candidates
