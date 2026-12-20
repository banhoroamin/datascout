"""Export Markdown structuré des rapports d'analyse et de research gap."""

from __future__ import annotations

from datetime import UTC, datetime

from datascout.ai.models import ResearchGapReport
from datascout.analyze.models import CrossAnalysisReport


def export_report_markdown(
    report: CrossAnalysisReport,
    *,
    gap_report: ResearchGapReport | None = None,
    max_signals: int = 15,
) -> str:
    """Génère un rapport Markdown complet prêt pour Obsidian, Notion ou un mémoire."""
    now_str = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    sig_count = len(report.significant_signals)
    ctrl = report.control_column or "aucune"

    lines: list[str] = [
        f"# Rapport Datascout — `{report.left_table}` × `{report.right_table}`",
        "",
        f"*Généré le {now_str}*",
        "",
        "## 1. Paramètres du croisement",
        f"- **Table gauche** : `{report.left_table}` (clé : `{report.left_key}`)",
        f"- **Table droite** : `{report.right_table}` (clé : `{report.right_key}`)",
        f"- **Pivot** : `{report.pivot_type or 'manuel'}` — **{report.joined_rows}** entités jointes (agrégation `{report.aggregation}`)",
        f"- **Filtrage statistique** : **{sig_count}** signaux FDR (`q ≤ {report.fdr_alpha}`) sur {report.total_pairs_tested} paires testées",
        f"- **Variable de contrôle (taille)** : `{ctrl}`",
        "",
        "## 2. Signaux détectés",
        "",
    ]

    if not report.signals:
        lines.append("*Aucun signal numérique calculable.*")
    else:
        lines.extend(
            [
                "| Statut | Variable gauche | Variable droite | n | Pearson r | Spearman ρ | Partielle r\\|Z | q (FDR) |",
                "|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for s in report.signals[:max_signals]:
            if s.spurious_size_warning:
                status = "TAILLE?"
            elif s.significant:
                status = "SIGNAL"
            else:
                status = "—"
            part_str = f"{s.partial_r:+.3f}" if s.partial_r is not None else "—"
            q_str = f"{s.q_value:.2e}" if s.q_value < 0.001 else f"{s.q_value:.4f}"
            lines.append(
                f"| {status} | `{s.left_column}` | `{s.right_column}` | {s.n_obs} | "
                f"{s.pearson_r:+.3f} | {s.spearman_rho:+.3f} | {part_str} | {q_str} |"
            )

    if report.top_outliers:
        lines.extend(["", "## 3. Outliers résiduels notables", ""])
        for pair_label, records in report.top_outliers.items():
            lines.append(f"### `{pair_label}`")
            lines.append("")
            lines.append("| Entité pivot | Valeur G | Valeur D | Attendu D | Z robuste |")
            lines.append("|---|---:|---:|---:|---:|")
            for rec in records:
                lines.append(
                    f"| `{rec.pivot_value}` | {rec.left_value:.4g} | {rec.right_value:.4g} | "
                    f"{rec.expected_right:.4g} | {rec.robust_z:+.2f} |"
                )
            lines.append("")

    if gap_report is not None:
        lines.extend(
            [
                "## 4. Research Gap académique (OpenAlex)",
                "",
                f"- **Requête** : « {gap_report.query} »",
                f"- **Score Research Gap** : **{gap_report.gap_score:.1f}/100** — {gap_report.gap_label}",
                f"- **Publications** : {gap_report.total_works} au total ({gap_report.recent_works_5y} sur les 5 dernières années)",
                "",
            ]
        )
        if gap_report.top_works:
            lines.append("### Publications les plus proches")
            lines.append("")
            for w in gap_report.top_works:
                doi_part = f" — {w.doi}" if w.doi else ""
                lines.append(
                    f"- **({w.publication_year or '?'})** {w.title} "
                    f"(*{w.journal or 'source n/a'}*, {w.cited_by_count} cit.){doi_part}"
                )
            lines.append("")
        if gap_report.ai_synthesis:
            lines.extend(["### Synthèse IA (Gemini Flash)", "", gap_report.ai_synthesis, ""])

    return "\n".join(lines).strip() + "\n"
