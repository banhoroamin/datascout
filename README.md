# Datascout

Laboratoire local d'exploration, de croisement statistique et de détection de *research gaps* sur des jeux de données ouverts.

## Installation (avec `uv`)

```bash
uv sync
```

## Utilisation complète (Phases 1 → 5)

### Phase 1 — Découverte multi-sources (`data.gouv.fr`, `World Bank`, `Eurostat`, `Hugging Face`)
```bash
# Rechercher sur toutes les sources simultanément (score /100)
uv run datascout scout "innovation" --limit 15

# Cibler une ou plusieurs sources (datagouv/dg, worldbank/wb, eurostat/eu, huggingface/hf)
uv run datascout scout "recherche developpement" --source wb,eu
uv run datascout scout "finance" --source hf --max-reuses 10

# Inspecter puis télécharger (la source est auto-détectée depuis wb-*, eu-*, hf-* ou slug data.gouv)
uv run datascout inspect <slug_ou_id>
uv run datascout fetch <slug_ou_id>
uv run datascout local
```

### Phase 2 — Ingestion DuckDB & Détecteur de pivots
```bash
# Charger tout data/raw/ dans data/lab.duckdb, profiler et détecter les pivots
uv run datascout ingest
uv run datascout tables
uv run datascout profile <table_name>
uv run datascout pivots
```

### Phase 3 — Croisement statistique & Signaux FDR
```bash
# Scanner automatiquement toutes les jointures candidates de data/lab.duckdb
uv run datascout scan

# Analyser une paire précise (Pearson, Spearman, partielles, outliers, FDR) + export Markdown
uv run datascout analyze <table_gauche> <table_droite> --md-out rapport.md
```

### Phase 4 — Research Gap (OpenAlex gratuit) & Gemini Flash
```bash
# Vérifier la saturation académique sur OpenAlex (100 % gratuit, sans clé API)
uv run datascout gap "wealth tax business creation municipalities France"

# Ajouter une synthèse orientée mémoire (nécessite GEMINI_API_KEY dans .env)
uv run datascout gap "wealth tax business creation municipalities France" --ai

# Enrichir sémantiquement une colonne texte dans DuckDB via Gemini Flash
uv run datascout enrich <table> <colonne> --as secteur_mgmt --prompt "Classifie en 1 secteur management"
```

### Phase 5 — Dashboard interactif (Streamlit + Plotly)
```bash
uv run datascout ui
```
