"""Configuration centrale et chemins par défaut de Datascout."""

from pathlib import Path

DATAGOUV_API_BASE = "https://www.data.gouv.fr/api/1"
USER_AGENT = "datascout/0.1.0 (+https://github.com/local/datascout)"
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
DUCKDB_PATH = DATA_DIR / "lab.duckdb"
