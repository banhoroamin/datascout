"""Interface en ligne de commande (Typer + Rich) de Datascout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import httpx
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from datascout.config import DUCKDB_PATH, RAW_DIR
from datascout.ingest.warehouse import LabWarehouse
from datascout.scout.datagouv import DataGouvClient
from datascout.scout.models import DatasetCandidate, DownloadRecord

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


def _render_candidates_table(candidates: list[DatasetCandidate], query: str) -> None:
    table = Table(
        title=f"Datascout — Résultats data.gouv.fr pour « {query} » ({len(candidates)} affichés)",
        show_lines=False,
        header_style="bold cyan",
    )
    table.add_column("#", justify="right", style="dim", width=3)
    table.add_column("Score", justify="right", width=6)
    table.add_column("Détail F/R/Fr/U", justify="center", style="dim", width=15)
    table.add_column("Dataset & Producteur", overflow="fold", min_width=32)
    table.add_column("Format / Taille", justify="right", width=16)
    table.add_column("Vues / Réut.", justify="right", width=13)
    table.add_column("Slug (pour fetch)", overflow="fold", style="cyan", max_width=32)

    for idx, ds in enumerate(candidates, start=1):
        sc = ds.score
        total = sc.total if sc else 0.0
        breakdown = (
            f"{sc.format_quality:.0f}/{sc.richness:.0f}/{sc.freshness:.0f}/{sc.underexploitation:.0f}"
            if sc
            else "—"
        )
        org = ds.organization or "Producteur non renseigné"
        title_block = f"[bold]{ds.title}[/bold]\n[dim]{org}[/dim]"
        res = ds.best_resource
        fmt_size = (
            f"{res.normalized_format.upper()} · {_format_bytes(res.filesize)}"
            if res
            else "—"
        )
        usage = f"{ds.views:,} / {ds.reuses}".replace(",", " ")

        table.add_row(
            str(idx),
            f"[{_score_style(total)}]{total:.1f}[/]",
            breakdown,
            title_block,
            fmt_size,
            usage,
            ds.slug,
        )

    console.print(table)
    console.print(
        "[dim]Légende Détail : F=Format (/25), R=Richesse (/25), Fr=Fraîcheur (/20), U=Sous-exploitation (/30)[/dim]"
    )


@app.command()
def scout(
    query: str = typer.Argument(..., help="Mots-clés de recherche (ex: 'entreprises économie')."),
    limit: int = typer.Option(15, "--limit", "-n", min=1, max=100, help="Nombre maximum de résultats affichés."),
    pages: int = typer.Option(1, "--pages", min=1, max=5, help="Nombre de pages API (40 résultats/page) à évaluer."),
    formats: str = typer.Option(
        "csv,parquet",
        "--formats",
        "-f",
        help="Formats acceptés séparés par des virgules (ex: csv,parquet,xlsx).",
    ),
    max_reuses: int | None = typer.Option(None, "--max-reuses", help="Filtrer les datasets ayant au plus N réutilisations."),
    min_score: float = typer.Option(0.0, "--min-score", help="Score minimum sur 100."),
    tag: str | None = typer.Option(None, "--tag", help="Filtrer par tag data.gouv.fr."),
    organization: str | None = typer.Option(None, "--org", help="Filtrer par ID ou slug d'organisation."),
    download: int = typer.Option(0, "--download", "-d", min=0, max=20, help="Télécharger automatiquement les N meilleurs datasets."),
    max_size_mb: float = typer.Option(100.0, "--max-size-mb", help="Taille maximale par fichier téléchargé (Mo)."),
    json_out: Annotated[
        Path | None,
        typer.Option("--json-out", help="Exporter la liste des résultats en JSON."),
    ] = None,
) -> None:
    """Recherche des datasets sous-exploités sur data.gouv.fr."""
    allowed_formats = {f.strip().lower() for f in formats.split(",") if f.strip()}

    try:
        with (
            console.status(f"[cyan]Interrogation de data.gouv.fr pour « {query} »...[/cyan]"),
            DataGouvClient() as client,
        ):
                candidates = client.search(
                    query,
                    page_size=40,
                    pages=pages,
                    formats=allowed_formats,
                    organization=organization,
                    tag=tag,
                    max_reuses=max_reuses,
                    min_score=min_score,
                )
    except httpx.HTTPError as exc:
        console.print(f"[red]Erreur réseau lors de l'appel à data.gouv.fr :[/red] {exc}")
        raise typer.Exit(code=1)

    if not candidates:
        console.print(
            f"[yellow]Aucun dataset correspondant trouvé pour « {query} » (formats: {', '.join(sorted(allowed_formats))}).[/yellow]"
        )
        raise typer.Exit(code=0)

    top = candidates[:limit]
    _render_candidates_table(top, query)

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = [d.model_dump(mode="json") for d in top]
        json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        console.print(f"[green]Résultats exportés dans {json_out}[/green]")

    if download > 0:
        to_download = top[:download]
        console.print(f"\n[bold cyan]Téléchargement des {len(to_download)} meilleur(s) dataset(s)...[/bold cyan]")
        with DataGouvClient() as client:
            for ds in to_download:
                try:
                    with console.status(f"Téléchargement de [bold]{ds.slug}[/bold]..."):
                        record = client.download_dataset(ds, max_size_mb=max_size_mb)
                    console.print(
                        f"  [green]OK[/green] {ds.slug} -> [bold]{record.local_file}[/bold] "
                        f"({_format_bytes(record.file_size_bytes)})"
                    )
                except (httpx.HTTPError, ValueError) as exc:
                    console.print(f"  [red]ÉCHEC[/red] {ds.slug} : {exc}")


@app.command()
def inspect(
    dataset_id: str = typer.Argument(..., help="ID ou slug du dataset sur data.gouv.fr."),
) -> None:
    """Affiche le détail complet, le score et les ressources d'un dataset data.gouv.fr."""
    try:
        with (
            console.status(f"[cyan]Récupération de {dataset_id}...[/cyan]"),
            DataGouvClient() as client,
        ):
                ds = client.get_dataset(dataset_id)
    except httpx.HTTPError as exc:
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
        f"[bold]{ds.title}[/bold]\n"
        f"[dim]Organisation :[/dim] {ds.organization or '—'}\n"
        f"[dim]Slug :[/dim] {ds.slug}\n"
        f"[dim]Page :[/dim] {ds.page_url}\n"
        f"[dim]Score :[/dim] {score_line}\n"
        f"[dim]Vues / Réutilisations :[/dim] {ds.views} / {ds.reuses}\n"
        f"[dim]Tags :[/dim] {', '.join(ds.tags) if ds.tags else '—'}\n\n"
        f"{desc}"
    )
    console.print(Panel(panel_body, title="Inspection Dataset", border_style="cyan"))

    res_table = Table(title=f"Ressources ({len(ds.resources)})", header_style="bold")
    res_table.add_column("ID", style="dim", max_width=14)
    res_table.add_column("Format", width=9)
    res_table.add_column("Taille", justify="right", width=11)
    res_table.add_column("Modifié le", width=12)
    res_table.add_column("Titre", overflow="fold")

    best_id = ds.best_resource.id if ds.best_resource else None
    for r in ds.resources:
        mark = " ★" if r.id == best_id else ""
        mod = r.last_modified.strftime("%Y-%m-%d") if r.last_modified else "—"
        res_table.add_row(
            r.id[:12],
            (r.normalized_format or r.format or "—").upper(),
            _format_bytes(r.filesize),
            mod,
            f"{r.title}{mark}",
        )
    console.print(res_table)


@app.command()
def fetch(
    dataset_id: str = typer.Argument(..., help="ID ou slug du dataset sur data.gouv.fr."),
    resource_id: str | None = typer.Option(None, "--resource-id", "-r", help="ID exact d'une ressource spécifique."),
    max_size_mb: float = typer.Option(250.0, "--max-size-mb", help="Taille maximale autorisée (Mo)."),
) -> None:
    """Télécharge la meilleure ressource (CSV/Parquet) et ses métadonnées dans data/raw/."""
    try:
        with DataGouvClient() as client:
            with console.status(f"[cyan]Récupération des métadonnées de {dataset_id}...[/cyan]"):
                ds = client.get_dataset(dataset_id)
            with console.status(f"[cyan]Téléchargement de {ds.slug}...[/cyan]"):
                record = client.download_dataset(ds, resource_id=resource_id, max_size_mb=max_size_mb)
    except (httpx.HTTPError, ValueError) as exc:
        console.print(f"[red]Échec du téléchargement :[/red] {exc}")
        raise typer.Exit(code=1)

    console.print(
        Panel(
            f"[green]Téléchargement terminé ![/green]\n"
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


if __name__ == "__main__":
    app()
