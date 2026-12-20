# Datascout

Laboratoire local d'exploration et de croisement de datasets en Python.

## Installation (avec `uv`)

```bash
uv sync
```

## Utilisation (Phase 1 — Scout `data.gouv.fr`)

Rechercher des datasets sous-exploités :

```bash
uv run datascout scout "entreprises économie" --limit 15
```

Télécharger un dataset (ressource CSV/Parquet + métadonnées JSON) dans `data/raw/` :

```bash
uv run datascout fetch <dataset_id_ou_slug>
```

Ou rechercher et télécharger automatiquement les meilleurs candidats :

```bash
uv run datascout scout "création entreprises" --limit 10 --download 2
```
