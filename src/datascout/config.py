"""Configuration centrale et chemins par défaut de Datascout."""

from pathlib import Path

DATAGOUV_API_BASE = "https://www.data.gouv.fr/api/1"
WORLDBANK_API_BASE = "https://api.worldbank.org/v2"
HUGGINGFACE_API_BASE = "https://huggingface.co"
HUGGINGFACE_PARQUET_API = "https://datasets-server.huggingface.co"
EUROSTAT_API_BASE = "https://ec.europa.eu/eurostat/api/dissemination"

USER_AGENT = "datascout/0.1.0 (+https://github.com/banhoroamin/datascout)"
DEFAULT_TIMEOUT_SECONDS = 30.0


def find_project_root() -> Path:
    """Remonte l'arborescence depuis le répertoire courant pour trouver pyproject.toml."""
    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return cwd


PROJECT_ROOT = find_project_root()
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / ".cache"
DUCKDB_PATH = DATA_DIR / "lab.duckdb"
