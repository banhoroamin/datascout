"""Interface en ligne de commande (Typer + Rich) de Datascout."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import httpx
import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from datascout.ai.gemini import enrich_column_in_duckdb, synthesize_research_gap
from datascout.ai.openalex import OpenAlexClient
from datascout.analyze.engine import analyze_cross
from datascout.analyze.models import CrossAnalysisReport
from datascout.config import DUCKDB_PATH, PROJECT_ROOT, RAW_DIR
from datascout.ingest.warehouse import LabWarehouse
from datascout.report import export_report_markdown
from datascout.scout.models import DatasetCandidate, DownloadRecord
from datascout.scout.registry import (
    download_dataset_any,
    get_dataset_any,
    parse_sources_arg,
    search_multi_sources,
)

app = typer.Typer(
    name="datascout",
    help="Laboratoire local d'exploration, de croisement et de détection de signaux sur des datasets ouverts.",
    no_args_is_help=True,
)
console = Console()


def _format_bytes(size: int | None) -> str:
    if size is None:
        return "—"
    value = float(size)
    for unit in ("o", "Ko", "Mo", "Go"):
        if value < 1024.0 or unit == "Go":
            return f"{value:.1f} {unit}" if unit != "o" else f"{int(value)} o"
        value /= 1024.0
    return f"{size} o"


def _score_style(score: float) -> str:
    if score >= 75:
        return "bold green"
    if score >= 55:
        return "bold yellow"
    return "dim"


def _render_candidates_table(candidates: list[DatasetCandidate], query: str, sources_label: str) -> None:
    table = Table(
        title=f"Datascout ({escape(sources_label)}) — « {escape(query)} » ({len(candidates)})",
        show_lines=False,
        header_style="bold cyan",
    )
    table.add_column("#", justify="right", style="dim", width=2, no_wrap=True)
    table.add_column("Source", style="magenta", width=10, no_wrap=True)
    table.add_column("Score", justify="right", width=5, no_wrap=True)
    table.add_column("Dataset & Producteur", overflow="fold", min_width=22)
    table.add_column("Format", justify="right", width=12, overflow="fold")
    table.add_column("Slug (pour fetch)", overflow="fold", style="cyan", min_width=18)

    for idx, ds in enumerate(candidates, start=1):
        sc = ds.score
        total = sc.total if sc else 0.0
        org = escape(ds.organization or "—")
        title_block = f"[bold]{escape(ds.title)}[/bold]\n[dim]{org}[/dim]"
        res = ds.best_resource
        fmt_size = (
            f"{res.normalized_format.upper()}\n[dim]{_format_bytes(res.filesize)}[/dim]"
            if res
            else "—"
        )

        table.add_row(
            str(idx),
            ds.source,
            f"[{_score_style(total)}]{total:.1f}[/]",
            title_block,
            fmt_size,
            escape(ds.slug),
        )

    console.print(table)


@app.command()
def scout(
    query: str = typer.Argument(..., help="Mots-clés de recherche (ex: 'inflation', 'innovation', 'entreprises')."),
    source: str = typer.Option(
        "all",
        "--source",
        "-s",
        help="Source(s) : all, datagouv (dg), worldbank (wb), eurostat (eu), huggingface (hf) ou liste séparée par virgules.",
    ),
    limit: int = typer.Option(15, "--limit", "-n", min=1, max=100, help="Nombre maximum de résultats affichés."),
    pages: int = typer.Option(1, "--pages", min=1, max=5, help="Nombre de pages API (data.gouv.fr) à évaluer."),
    formats: str = typer.Option(
        "csv,parquet",
        "--formats",
        "-f",
        help="Formats acceptés séparés par des virgules (ex: csv,parquet,xlsx).",
    ),
    max_reuses: int | None = typer.Option(None, "--max-reuses", help="Filtrer les datasets ayant au plus N réutilisations."),
    min_score: float = typer.Option(0.0, "--min-score", help="Score minimum sur 100."),
    tag: str | None = typer.Option(None, "--tag", help="Filtrer par tag (data.gouv.fr)."),
    organization: str | None = typer.Option(None, "--org", help="Filtrer par ID ou slug d'organisation (data.gouv.fr)."),
    download: int = typer.Option(0, "--download", "-d", min=0, max=20, help="Télécharger automatiquement les N meilleurs datasets."),
    max_size_mb: float = typer.Option(100.0, "--max-size-mb", help="Taille maximale par fichier téléchargé (Mo)."),
    json_out: Annotated[
        Path | None,
        typer.Option("--json-out", help="Exporter la liste des résultats en JSON."),
    ] = None,
) -> None:
    """Recherche des datasets sous-exploités sur data.gouv.fr, World Bank, Eurostat et Hugging Face."""
    allowed_formats = {f.strip().lower() for f in formats.split(",") if f.strip()}
    try:
        sources_list = parse_sources_arg(source)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1)

    sources_label = ", ".join(sources_list)
    try:
        with console.status(f"[cyan]Interrogation de [{sources_label}] pour « {query} »...[/cyan]"):
            candidates, warnings = search_multi_sources(
                query,
                sources=sources_list,
                limit=limit,
                pages=pages,
                formats=allowed_formats,
                organization=organization,
                tag=tag,
                max_reuses=max_reuses,
                min_score=min_score,
            )
    except httpx.HTTPError as exc:
        console.print(f"[red]Erreur réseau lors de la recherche ({sources_label}) :[/red] {exc}")
        raise typer.Exit(code=1)

    for warn in warnings:
        console.print(f"[yellow]Avertissement source :[/yellow] {warn}")

    if not candidates:
        console.print(
            f"[yellow]Aucun dataset correspondant trouvé pour « {query} » sur [{sources_label}].[/yellow]"
        )
        raise typer.Exit(code=0)

    top = candidates[:limit]
    _render_candidates_table(top, query, sources_label)

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = [d.model_dump(mode="json") for d in top]
        json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        console.print(f"[green]Résultats exportés dans {json_out}[/green]")

    if download > 0:
        to_download = top[:download]
        console.print(f"\n[bold cyan]Téléchargement des {len(to_download)} meilleur(s) dataset(s)...[/bold cyan]")
        for ds in to_download:
            try:
                with console.status(f"Téléchargement de [bold]{ds.slug}[/bold] ({ds.source})..."):
                    record = download_dataset_any(ds, max_size_mb=max_size_mb)
                console.print(
                    f"  [green]OK[/green] [{ds.source}] {ds.slug} -> [bold]{record.local_file}[/bold] "
                    f"({_format_bytes(record.file_size_bytes)})"
                )
            except (httpx.HTTPError, ValueError) as exc:
                console.print(f"  [red]ÉCHEC[/red] {ds.slug} : {exc}")


@app.command()
def inspect(
    dataset_id: str = typer.Argument(..., help="Slug ou ID du dataset (ex: wb-fp-cpi-totl-zg, eu-nama_10_gdp, hf-..., slug data.gouv)."),
    source: str | None = typer.Option(None, "--source", "-s", help="Forcer la source (auto-détectée par défaut)."),
) -> None:
    """Affiche le détail complet, le score et les ressources d'un dataset (toutes sources)."""
    try:
        with console.status(f"[cyan]Récupération de {dataset_id}...[/cyan]"):
            ds = get_dataset_any(dataset_id, source=source)
    except (httpx.HTTPError, ValueError) as exc:
        console.print(f"[red]Impossible de récupérer '{dataset_id}' :[/red] {exc}")
        raise typer.Exit(code=1)

    sc = ds.score
    score_line = (
        f"[bold]{sc.total:.1f}/100[/bold] "
        f"(Format {sc.format_quality:.1f}/25 · Richesse {sc.richness:.1f}/25 · "
        f"Fraîcheur {sc.freshness:.1f}/20 · Sous-exploitation {sc.underexploitation:.1f}/30)"
        if sc
        else "—"
    )
    desc = (ds.description or "").strip()
    if len(desc) > 500:
        desc = desc[:500].rstrip() + "…"

    panel_body = (
        f"[bold]{escape(ds.title)}[/bold]\n"
        f"[dim]Source :[/dim] [magenta]{escape(ds.source)}[/magenta]  ·  "
        f"[dim]Organisation :[/dim] {escape(ds.organization or '—')}\n"
        f"[dim]Slug :[/dim] {escape(ds.slug)}  ·  [dim]ID :[/dim] {escape(ds.id)}\n"
        f"[dim]Page :[/dim] {escape(ds.page_url)}\n"
        f"[dim]Score :[/dim] {score_line}\n"
        f"[dim]Vues / Réutilisations :[/dim] {ds.views} / {ds.reuses}\n"
        f"[dim]Tags :[/dim] {escape(', '.join(ds.tags)) if ds.tags else '—'}\n\n"
        f"{escape(desc)}"
    )
    console.print(Panel(panel_body, title="Inspection Dataset", border_style="cyan"))

    res_table = Table(title=f"Ressources ({len(ds.resources)})", header_style="bold")
    res_table.add_column("ID", style="dim", max_width=16)
    res_table.add_column("Format", width=9)
    res_table.add_column("Taille", justify="right", width=11)
    res_table.add_column("Modifié le", width=12)
    res_table.add_column("Titre", overflow="fold")

    best_id = ds.best_resource.id if ds.best_resource else None
    for r in ds.resources:
        mark = " ★" if r.id == best_id else ""
        mod = r.last_modified.strftime("%Y-%m-%d") if r.last_modified else "—"
        res_table.add_row(
            r.id[:16],
            (r.normalized_format or r.format or "—").upper(),
            _format_bytes(r.filesize),
            mod,
            f"{r.title}{mark}",
        )
    console.print(res_table)


@app.command()
def fetch(
    dataset_id: str = typer.Argument(..., help="Slug ou ID du dataset (ex: wb-..., eu-..., hf-..., ou slug data.gouv)."),
    source: str | None = typer.Option(None, "--source", "-s", help="Forcer la source (auto-détectée par défaut)."),
    resource_id: str | None = typer.Option(None, "--resource-id", "-r", help="ID exact d'une ressource spécifique."),
    max_size_mb: float = typer.Option(250.0, "--max-size-mb", help="Taille maximale autorisée (Mo)."),
) -> None:
    """Télécharge un dataset (data.gouv.fr, World Bank, Eurostat ou Hugging Face) dans data/raw/."""
    try:
        with console.status(f"[cyan]Récupération des métadonnées de {dataset_id}...[/cyan]"):
            ds = get_dataset_any(dataset_id, source=source)
        with console.status(f"[cyan]Téléchargement de {ds.slug} ({ds.source})...[/cyan]"):
            record = download_dataset_any(ds, resource_id=resource_id, max_size_mb=max_size_mb)
    except (httpx.HTTPError, ValueError) as exc:
        console.print(f"[red]Échec du téléchargement :[/red] {exc}")
        raise typer.Exit(code=1)

    console.print(
        Panel(
            f"[green]Téléchargement terminé ![/green] ([magenta]{record.source}[/magenta])\n"
            f"[dim]Fichier :[/dim] [bold]{record.local_file}[/bold] ({_format_bytes(record.file_size_bytes)})\n"
            f"[dim]Métadonnées :[/dim] data/raw/{ds.slug}/metadata.json\n"
            f"[dim]Score :[/dim] {ds.score.total if ds.score else 0:.1f}/100",
            border_style="green",
        )
    )


@app.command(name="local")
def list_local() -> None:
    """Liste les datasets déjà téléchargés dans data/raw/."""
    meta_files = sorted(RAW_DIR.glob("*/metadata.json"))
    if not meta_files:
        console.print("[yellow]Aucun dataset téléchargé dans data/raw/ pour l'instant.[/yellow]")
        return

    table = Table(title=f"Datasets locaux ({len(meta_files)})", header_style="bold cyan")
    table.add_column("Source", style="magenta", width=11, no_wrap=True)
    table.add_column("Slug", style="cyan")
    table.add_column("Score", justify="right", width=6)
    table.add_column("Fichier", overflow="fold")
    table.add_column("Taille", justify="right", width=11)
    table.add_column("Téléchargé le", width=12)

    for mf in meta_files:
        try:
            rec = DownloadRecord.model_validate_json(mf.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            console.print(f"[dim]Métadonnées ignorées ({mf.parent.name}) : {exc}[/dim]")
            continue
        sc = rec.dataset.score.total if rec.dataset.score else 0.0
        table.add_row(
            rec.source,
            rec.dataset.slug,
            f"[{_score_style(sc)}]{sc:.1f}[/]",
            rec.local_file,
            _format_bytes(rec.file_size_bytes),
            rec.downloaded_at.strftime("%Y-%m-%d"),
        )
    console.print(table)


@app.command(name="ingest")
def ingest_cmd(
    target: Annotated[
        str | None,
        typer.Argument(help="Slug dans data/raw/ ou chemin vers un CSV/Parquet (omettre pour tout ingérer)."),
    ] = None,
    name: Annotated[
        str | None,
        typer.Option("--name", help="Nom personnalisé de la table DuckDB (si une cible est précisée)."),
    ] = None,
    overwrite: bool = typer.Option(True, "--overwrite/--no-overwrite", help="Remplacer la table si elle existe déjà."),
) -> None:
    """Charge un ou plusieurs datasets dans DuckDB (data/lab.duckdb), les profile et détecte les pivots."""
    with LabWarehouse(DUCKDB_PATH) as wh:
        try:
            if target is None:
                with console.status("[cyan]Ingestion et profiling de data/raw/ dans DuckDB...[/cyan]"):
                    profiles = wh.ingest_raw_dir(RAW_DIR, overwrite=overwrite)
            else:
                path = Path(target)
                with console.status(f"[cyan]Ingestion et profiling de {target}...[/cyan]"):
                    if path.is_file():
                        profiles = [wh.ingest_file(path, table_name=name, overwrite=overwrite)]
                    else:
                        profiles = [wh.ingest_slug(target, table_name=name, overwrite=overwrite)]
        except (FileNotFoundError, ValueError) as exc:
            console.print(f"[red]Erreur d'ingestion :[/red] {exc}")
            raise typer.Exit(code=1)

    if not profiles:
        console.print("[yellow]Aucun fichier CSV/Parquet trouvé à ingérer dans data/raw/.[/yellow]")
        raise typer.Exit(code=0)

    table = Table(title=f"Ingestion DuckDB terminée ({len(profiles)} table(s))", header_style="bold cyan")
    table.add_column("Table DuckDB", style="bold cyan")
    table.add_column("Lignes", justify="right")
    table.add_column("Cols", justify="right")
    table.add_column("Pivots détectés", overflow="fold")

    for prof in profiles:
        pivots_str = (
            ", ".join(f"[green]{c.name}[/green] ({c.pivot_type})" for c in prof.pivots)
            if prof.pivots
            else "[dim]aucun[/dim]"
        )
        table.add_row(
            prof.table_name,
            f"{prof.row_count:,}".replace(",", " "),
            str(prof.column_count),
            pivots_str,
        )
    console.print(table)
    console.print(f"[dim]Base DuckDB : {DUCKDB_PATH}[/dim]")


@app.command(name="tables")
def list_tables_cmd() -> None:
    """Liste les tables ingérées dans data/lab.duckdb avec leurs clés de pivot."""
    if not DUCKDB_PATH.is_file():
        console.print("[yellow]Aucune base data/lab.duckdb trouvée. Lancez d'abord `datascout ingest`.[/yellow]")
        return

    with LabWarehouse(DUCKDB_PATH) as wh:
        profiles = wh.list_tables()

    if not profiles:
        console.print("[yellow]Aucune table ingérée dans data/lab.duckdb.[/yellow]")
        return

    table = Table(title=f"Tables DuckDB ({len(profiles)})", header_style="bold cyan")
    table.add_column("Table", style="bold cyan")
    table.add_column("Lignes", justify="right")
    table.add_column("Cols", justify="right")
    table.add_column("Pivots détectés", overflow="fold")
    table.add_column("Ingéré le", width=12)

    for prof in profiles:
        pivots_str = (
            ", ".join(f"[green]{c.name}[/green] ({c.pivot_type})" for c in prof.pivots)
            if prof.pivots
            else "[dim]aucun[/dim]"
        )
        table.add_row(
            prof.table_name,
            f"{prof.row_count:,}".replace(",", " "),
            str(prof.column_count),
            pivots_str,
            prof.ingested_at.strftime("%Y-%m-%d"),
        )
    console.print(table)


@app.command(name="profile")
def profile_cmd(
    table_name: str = typer.Argument(..., help="Nom de la table DuckDB à inspecter."),
) -> None:
    """Affiche le profil détaillé colonne par colonne d'une table DuckDB."""
    with LabWarehouse(DUCKDB_PATH) as wh:
        prof = wh.get_profile(table_name)

    if prof is None:
        console.print(f"[red]Table '{table_name}' introuvable dans data/lab.duckdb.[/red]")
        raise typer.Exit(code=1)

    console.print(
        Panel(
            f"[bold]{prof.table_name}[/bold]  ·  "
            f"{prof.row_count:,} lignes × {prof.column_count} colonnes\n"
            f"[dim]Source :[/dim] {prof.source_file}\n"
            f"[dim]Pivots :[/dim] {len(prof.pivots)} détecté(s)".replace(",", " "),
            title="Profil de table DuckDB",
            border_style="cyan",
        )
    )

    col_table = Table(header_style="bold")
    col_table.add_column("Colonne", style="bold")
    col_table.add_column("Type", style="dim", width=12)
    col_table.add_column("Nulls %", justify="right", width=8)
    col_table.add_column("Distincts", justify="right", width=10)
    col_table.add_column("Pivot", width=16)
    col_table.add_column("Exemples", overflow="fold", max_width=40)

    for c in prof.columns:
        pivot_cell = (
            f"[bold green]{c.pivot_type}[/bold green] ({c.pivot_confidence:.0%})"
            if c.pivot_type
            else "[dim]—[/dim]"
        )
        samples = ", ".join(c.sample_values[:3])
        col_table.add_row(
            c.name,
            c.dtype,
            f"{c.null_pct:.1f}%",
            f"{c.distinct_count:,}".replace(",", " "),
            pivot_cell,
            samples,
        )
    console.print(col_table)


@app.command(name="pivots")
def pivots_cmd(
    min_confidence: float = typer.Option(0.65, "--min-confidence", min=0.0, max=1.0, help="Confiance minimale de pivot."),
    min_overlap: int = typer.Option(1, "--min-overlap", min=0, help="Nombre minimal de clés communes entre deux tables."),
) -> None:
    """Affiche les clés de pivot détectées et les paires de tables joignables dans DuckDB."""
    if not DUCKDB_PATH.is_file():
        console.print("[yellow]Aucune base data/lab.duckdb trouvée. Lancez d'abord `datascout ingest`.[/yellow]")
        return

    with LabWarehouse(DUCKDB_PATH) as wh:
        profiles = wh.list_tables()
        joins = wh.find_join_candidates(min_confidence=min_confidence, min_overlap=min_overlap)

    pivot_table = Table(title="Clés de pivot détectées", header_style="bold cyan")
    pivot_table.add_column("Table", style="cyan")
    pivot_table.add_column("Colonne", style="bold")
    pivot_table.add_column("Type pivot", style="green")
    pivot_table.add_column("Confiance", justify="right")
    pivot_table.add_column("Distincts", justify="right")
    pivot_table.add_column("Indice", style="dim", overflow="fold")

    pivot_rows = 0
    for prof in profiles:
        for col in prof.pivots:
            if col.pivot_confidence < min_confidence:
                continue
            pivot_rows += 1
            pivot_table.add_row(
                prof.table_name,
                col.name,
                str(col.pivot_type),
                f"{col.pivot_confidence:.0%}",
                f"{col.distinct_count:,}".replace(",", " "),
                col.pivot_reason,
            )

    if pivot_rows == 0:
        console.print("[yellow]Aucune clé de pivot détectée pour l'instant.[/yellow]")
        return
    console.print(pivot_table)

    if not joins:
        console.print(
            "[dim]Aucune paire de tables joignables trouvée (ingérez au moins 2 tables partageant un type de pivot).[/dim]"
        )
        return

    join_table = Table(title=f"Jointures candidates vérifiées ({len(joins)})", header_style="bold green")
    join_table.add_column("Pivot", style="green")
    join_table.add_column("Table gauche · colonne", style="cyan")
    join_table.add_column("Table droite · colonne", style="cyan")
    join_table.add_column("Clés communes", justify="right", style="bold")
    join_table.add_column("Couverture G / D", justify="right")

    for j in joins:
        join_table.add_row(
            str(j.pivot_type),
            f"{j.left_table}.{j.left_column}",
            f"{j.right_table}.{j.right_column}",
            f"{j.overlap_count:,}".replace(",", " "),
            f"{j.left_coverage_pct:.1f}% / {j.right_coverage_pct:.1f}%",
        )
    console.print(join_table)


def _render_analysis_report(report: CrossAnalysisReport, top: int, show_outliers: int) -> None:
    sig_count = len(report.significant_signals)
    ctrl = report.control_column or "aucune"
    console.print(
        Panel(
            f"[bold]{report.left_table}[/bold] ({report.left_key})  ×  "
            f"[bold]{report.right_table}[/bold] ({report.right_key})\n"
            f"[dim]Pivot :[/dim] {report.pivot_type or 'manuel'}  ·  "
            f"[dim]Entités jointes :[/dim] {report.joined_rows:,}  ·  "
            f"[dim]Agrégation :[/dim] {report.aggregation}\n"
            f"[dim]Paires testées :[/dim] {report.total_pairs_tested}  ·  "
            f"[dim]Signaux FDR (q ≤ {report.fdr_alpha}) :[/dim] [bold green]{sig_count}[/bold green]  ·  "
            f"[dim]Contrôle taille :[/dim] {ctrl}".replace(",", " "),
            title="Analyse croisée (Phase 3)",
            border_style="cyan",
        )
    )

    if not report.signals:
        console.print("[yellow]Aucune paire numérique exploitable avec assez d'observations.[/yellow]")
        return

    table = Table(title=f"Signaux détectés (top {min(top, len(report.signals))})", header_style="bold cyan")
    table.add_column("Statut", width=7, no_wrap=True)
    table.add_column("Gauche", style="cyan", min_width=16, overflow="fold")
    table.add_column("Droite", style="cyan", min_width=16, overflow="fold")
    table.add_column("n", justify="right", width=4, no_wrap=True)
    table.add_column("r", justify="right", width=6, no_wrap=True)
    table.add_column("ρ", justify="right", width=6, no_wrap=True)
    table.add_column("r|Z", justify="right", width=6, no_wrap=True)
    table.add_column("q (FDR)", justify="right", width=8, no_wrap=True)

    for s in report.signals[:top]:
        if s.spurious_size_warning:
            status = "[yellow]TAILLE?[/yellow]"
        elif s.significant:
            status = "[bold green]SIGNAL[/bold green]"
        else:
            status = "[dim]—[/dim]"

        part_str = f"{s.partial_r:+.3f}" if s.partial_r is not None else "—"
        q_str = f"{s.q_value:.2e}" if s.q_value < 0.001 else f"{s.q_value:.4f}"
        table.add_row(
            status,
            s.left_column,
            s.right_column,
            str(s.n_obs),
            f"{s.pearson_r:+.3f}",
            f"{s.spearman_rho:+.3f}",
            part_str,
            q_str,
        )
    console.print(table)
    console.print(
        "[dim]TAILLE? = corrélation brute forte qui s'effondre après contrôle de la variable de taille.[/dim]"
    )

    if show_outliers > 0 and report.top_outliers:
        for pair_label, records in report.top_outliers.items():
            out_table = Table(
                title=f"Outliers résiduels — {pair_label}",
                header_style="bold magenta",
            )
            out_table.add_column("Entité pivot", style="bold")
            out_table.add_column("Valeur G", justify="right")
            out_table.add_column("Valeur D", justify="right")
            out_table.add_column("Attendu D", justify="right", style="dim")
            out_table.add_column("Z robuste", justify="right", style="bold magenta")
            for rec in records[:show_outliers]:
                out_table.add_row(
                    rec.pivot_value,
                    f"{rec.left_value:.3g}",
                    f"{rec.right_value:.3g}",
                    f"{rec.expected_right:.3g}",
                    f"{rec.robust_z:+.2f}",
                )
            console.print(out_table)


@app.command(name="analyze")
def analyze_cmd(
    left_table: str = typer.Argument(..., help="Nom de la première table DuckDB."),
    right_table: str = typer.Argument(..., help="Nom de la seconde table DuckDB."),
    left_key: Annotated[str | None, typer.Option("--left-key", help="Colonne pivot gauche (auto si omis).")] = None,
    right_key: Annotated[str | None, typer.Option("--right-key", help="Colonne pivot droite (auto si omis).")] = None,
    agg: str = typer.Option("mean", "--agg", help="Agrégation par clé pivot : mean ou sum."),
    control: Annotated[
        str | None,
        typer.Option("--control", help="Colonne de contrôle pour la corrélation partielle (auto si omis)."),
    ] = None,
    alpha: float = typer.Option(0.05, "--alpha", min=0.001, max=0.5, help="Seuil FDR Benjamini-Hochberg."),
    min_obs: int = typer.Option(10, "--min-obs", min=5, help="Nombre minimal d'entités jointes par paire."),
    min_r: float = typer.Option(0.25, "--min-r", min=0.0, max=1.0, help="Force minimale |r| ou |ρ|."),
    top: int = typer.Option(15, "--top", "-n", min=1, max=100, help="Nombre de paires affichées."),
    outliers: int = typer.Option(5, "--outliers", min=0, max=20, help="Outliers affichés par signal fort."),
    json_out: Annotated[
        Path | None,
        typer.Option("--json-out", help="Exporter le rapport complet d'analyse en JSON."),
    ] = None,
    md_out: Annotated[
        Path | None,
        typer.Option("--md-out", help="Exporter le rapport complet d'analyse en Markdown (.md)."),
    ] = None,
) -> None:
    """Croise deux tables DuckDB sur clé de pivot (Pearson, Spearman, partielles, outliers, FDR)."""
    if agg not in ("mean", "sum"):
        console.print("[red]L'option --agg doit être 'mean' ou 'sum'.[/red]")
        raise typer.Exit(code=1)

    try:
        with (
            console.status(f"[cyan]Analyse croisée {left_table} × {right_table}...[/cyan]"),
            LabWarehouse(DUCKDB_PATH) as wh,
        ):
            report = analyze_cross(
                wh,
                left_table,
                right_table,
                left_key=left_key,
                right_key=right_key,
                agg="sum" if agg == "sum" else "mean",
                control_column=control,
                fdr_alpha=alpha,
                min_obs=min_obs,
                min_abs_r=min_r,
                max_outliers_per_signal=max(1, outliers),
            )
    except ValueError as exc:
        console.print(f"[red]Erreur d'analyse :[/red] {exc}")
        raise typer.Exit(code=1)

    _render_analysis_report(report, top=top, show_outliers=outliers)

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[green]Rapport exporté dans {json_out}[/green]")

    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(export_report_markdown(report), encoding="utf-8")
        console.print(f"[green]Rapport Markdown exporté dans {md_out}[/green]")


@app.command(name="scan")
def scan_cmd(
    alpha: float = typer.Option(0.05, "--alpha", min=0.001, max=0.5, help="Seuil FDR Benjamini-Hochberg."),
    min_obs: int = typer.Option(10, "--min-obs", min=5, help="Nombre minimal de clés communes."),
    min_r: float = typer.Option(0.30, "--min-r", min=0.0, max=1.0, help="Force minimale |r| ou |ρ|."),
    top: int = typer.Option(20, "--top", "-n", min=1, max=100, help="Nombre maximal de signaux affichés."),
) -> None:
    """Scanne automatiquement toutes les paires de tables joignables dans DuckDB."""
    if not DUCKDB_PATH.is_file():
        console.print("[yellow]Aucune base data/lab.duckdb trouvée. Lancez d'abord `datascout ingest`.[/yellow]")
        return

    with LabWarehouse(DUCKDB_PATH) as wh:
        joins = wh.find_join_candidates(min_overlap=min_obs)
        if not joins:
            console.print(f"[yellow]Aucune paire de tables joignables avec >= {min_obs} clés communes.[/yellow]")
            return

        all_signals = []
        seen_table_pairs: set[tuple[str, str, str]] = set()
        with console.status(f"[cyan]Scan statistique sur {len(joins)} jointure(s) candidate(s)...[/cyan]"):
            for j in joins:
                pair_id = (j.left_table, j.right_table, str(j.pivot_type))
                if pair_id in seen_table_pairs:
                    continue
                seen_table_pairs.add(pair_id)
                report = analyze_cross(
                    wh,
                    j.left_table,
                    j.right_table,
                    left_key=j.left_column,
                    right_key=j.right_column,
                    pivot_type=j.pivot_type,
                    fdr_alpha=alpha,
                    min_obs=min_obs,
                    min_abs_r=min_r,
                )
                all_signals.extend(report.significant_signals)

    if not all_signals:
        console.print("[yellow]Aucun signal statistiquement significatif trouvé après filtrage FDR.[/yellow]")
        return

    all_signals.sort(key=lambda s: (1 if s.spurious_size_warning else 0, s.q_value, -abs(s.spearman_rho)))

    table = Table(title=f"Scan global Datascout — {len(all_signals)} signal(aux) FDR", header_style="bold green")
    table.add_column("Statut", width=7, no_wrap=True)
    table.add_column("Pivot", style="green", width=10, no_wrap=True)
    table.add_column("Variable gauche", style="cyan", min_width=16, overflow="fold")
    table.add_column("Variable droite", style="cyan", min_width=16, overflow="fold")
    table.add_column("n", justify="right", width=4, no_wrap=True)
    table.add_column("ρ", justify="right", width=6, no_wrap=True)
    table.add_column("r|Z", justify="right", width=6, no_wrap=True)
    table.add_column("q (FDR)", justify="right", width=8, no_wrap=True)

    for s in all_signals[:top]:
        status = "[yellow]TAILLE?[/yellow]" if s.spurious_size_warning else "[bold green]SIGNAL[/bold green]"
        part_str = f"{s.partial_r:+.3f}" if s.partial_r is not None else "—"
        q_str = f"{s.q_value:.2e}" if s.q_value < 0.001 else f"{s.q_value:.4f}"
        table.add_row(
            status,
            s.pivot_key,
            f"{s.left_table}.{s.left_column}",
            f"{s.right_table}.{s.right_column}",
            str(s.n_obs),
            f"{s.spearman_rho:+.3f}",
            part_str,
            q_str,
        )
    console.print(table)


@app.command(name="gap")
def gap_cmd(
    query: str = typer.Argument(..., help="Sujet ou signal à vérifier dans la littérature académique (OpenAlex)."),
    limit: int = typer.Option(8, "--limit", "-n", min=1, max=25, help="Nombre de publications clés affichées."),
    ai: bool = typer.Option(False, "--ai", help="Ajouter une synthèse de pistes de mémoire via Gemini Flash."),
    context: str = typer.Option("", "--context", help="Contexte statistique optionnel transmis à Gemini (--ai)."),
    json_out: Annotated[
        Path | None,
        typer.Option("--json-out", help="Exporter le rapport OpenAlex en JSON."),
    ] = None,
) -> None:
    """Interroge OpenAlex (gratuit) pour évaluer le research gap académique d'un signal."""
    try:
        with (
            console.status(f"[cyan]Interrogation d'OpenAlex pour « {query} »...[/cyan]"),
            OpenAlexClient() as oa,
        ):
            report = oa.assess_research_gap(query, top_k=limit)
    except httpx.HTTPError as exc:
        console.print(f"[red]Erreur réseau lors de l'appel à OpenAlex :[/red] {exc}")
        raise typer.Exit(code=1)

    if ai:
        try:
            with console.status("[cyan]Synthèse des pistes de recherche via Gemini Flash...[/cyan]"):
                report.ai_synthesis = synthesize_research_gap(report, context=context)
        except (RuntimeError, ValueError) as exc:
            console.print(f"[yellow]Synthèse IA ignorée :[/yellow] {exc}")

    console.print(
        Panel(
            f"[bold]{report.query}[/bold]\n"
            f"[dim]Score Research Gap :[/dim] [{_score_style(report.gap_score)}]{report.gap_score:.1f}/100[/] "
            f"— {report.gap_label}\n"
            f"[dim]Publications OpenAlex :[/dim] {report.total_works:,} au total  ·  "
            f"{report.recent_works_5y:,} sur les 5 dernières années  ·  "
            f"médiane citations (top {len(report.top_works)}) : {report.median_citations_top:.0f}".replace(",", " "),
            title="Research Gap — OpenAlex (Phase 4)",
            border_style="cyan",
        )
    )

    if report.top_works:
        table = Table(title=f"Publications les plus proches ({len(report.top_works)})", header_style="bold cyan")
        table.add_column("Année", justify="right", width=5, no_wrap=True)
        table.add_column("Cit.", justify="right", width=6, no_wrap=True)
        table.add_column("Titre & Revue", min_width=32, overflow="fold")
        table.add_column("Auteurs", style="dim", max_width=24, overflow="fold")

        for w in report.top_works:
            journal = w.journal or "Revue non renseignée"
            title_cell = f"[bold]{w.title}[/bold]\n[dim]{journal}[/dim]"
            if w.doi:
                title_cell += f"\n[cyan]{w.doi}[/cyan]"
            table.add_row(
                str(w.publication_year or "—"),
                str(w.cited_by_count),
                title_cell,
                ", ".join(w.authors[:3]) or "—",
            )
        console.print(table)
    else:
        console.print("[green]Aucune publication directement correspondante trouvée sur OpenAlex ![/green]")

    if report.ai_synthesis:
        console.print(Panel(report.ai_synthesis, title="Synthèse Gemini Flash — Piste de mémoire", border_style="green"))

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[green]Rapport exporté dans {json_out}[/green]")


@app.command(name="enrich")
def enrich_cmd(
    table_name: str = typer.Argument(..., help="Table DuckDB à enrichir."),
    source_column: str = typer.Argument(..., help="Colonne texte source."),
    target_column: str = typer.Option(..., "--as", help="Nom de la nouvelle colonne enrichie."),
    prompt: str = typer.Option(..., "--prompt", "-p", help="Consigne de classification / extraction pour Gemini."),
    max_distinct: int = typer.Option(100, "--max-distinct", min=1, max=500, help="Nombre max de valeurs distinctes envoyées."),
    batch_size: int = typer.Option(25, "--batch-size", min=5, max=100, help="Taille des lots envoyés à Gemini."),
    model: Annotated[str | None, typer.Option("--model", help="Modèle Gemini (défaut: gemini-2.5-flash).")] = None,
    dry_run: bool = typer.Option(False, "--dry-run", help="Prévisualiser les valeurs distinctes sans appeler l'API."),
) -> None:
    """Enrichit sémantiquement une colonne texte dans DuckDB via Gemini Flash (requiert GEMINI_API_KEY)."""
    with LabWarehouse(DUCKDB_PATH) as wh:
        if dry_run:
            prof = wh.get_profile(table_name)
            if prof is None:
                console.print(f"[red]Table '{table_name}' introuvable dans data/lab.duckdb.[/red]")
                raise typer.Exit(code=1)
            col = next((c for c in prof.columns if c.name == source_column), None)
            if col is None:
                console.print(f"[red]Colonne '{source_column}' introuvable dans '{table_name}'.[/red]")
                raise typer.Exit(code=1)
            to_send = min(col.distinct_count, max_distinct)
            console.print(
                Panel(
                    f"[bold]Dry-run :[/bold] {table_name}.{source_column} -> {target_column}\n"
                    f"[dim]Valeurs distinctes à envoyer :[/dim] {to_send} (sur {col.distinct_count})\n"
                    f"[dim]Consigne :[/dim] {prompt}\n"
                    f"[dim]Exemples :[/dim] {', '.join(col.sample_values[:5])}",
                    border_style="yellow",
                )
            )
            return

        try:
            with console.status(f"[cyan]Enrichissement Gemini Flash de {table_name}.{source_column}...[/cyan]"):
                res = enrich_column_in_duckdb(
                    wh,
                    table_name,
                    source_column,
                    target_column,
                    prompt,
                    model=model,
                    max_distinct=max_distinct,
                    batch_size=batch_size,
                )
        except (RuntimeError, ValueError) as exc:
            console.print(f"[red]Erreur d'enrichissement :[/red] {exc}")
            raise typer.Exit(code=1)

    console.print(
        Panel(
            f"[green]Colonne enrichie ajoutée :[/green] [bold]{res.table_name}.{res.target_column}[/bold]\n"
            f"[dim]Modèle :[/dim] {res.model}  ·  "
            f"[dim]Valeurs distinctes traitées :[/dim] {res.distinct_values_processed}  ·  "
            f"[dim]Lignes mises à jour :[/dim] {res.rows_updated:,}".replace(",", " "),
            border_style="green",
        )
    )
    if res.sample_mappings:
        sample_table = Table(title="Exemples de mapping", header_style="bold")
        sample_table.add_column(res.source_column, style="cyan")
        sample_table.add_column(res.target_column, style="green")
        for k, v in res.sample_mappings.items():
            sample_table.add_row(k, v)
        console.print(sample_table)


@app.command(name="ui")
def ui_cmd(
    port: int = typer.Option(8501, "--port", "-p", min=1024, max=65535, help="Port du serveur Streamlit."),
) -> None:
    """Lance le dashboard interactif Streamlit + Plotly."""
    dashboard_path = PROJECT_ROOT / "app" / "dashboard.py"
    if not dashboard_path.is_file():
        console.print(f"[red]Dashboard introuvable : {dashboard_path}[/red]")
        raise typer.Exit(code=1)

    console.print(f"[cyan]Lancement du dashboard Datascout sur http://localhost:{port} ...[/cyan]")
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(dashboard_path), "--server.port", str(port)],
        check=False,
    )


if __name__ == "__main__":
    app()
