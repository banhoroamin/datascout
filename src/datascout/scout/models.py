"""Modèles Pydantic pour la phase de découverte (scout)."""

from datetime import datetime

from pydantic import BaseModel, Field


class ResourceInfo(BaseModel):
    """Représente un fichier / une ressource attachée à un dataset."""

    id: str
    title: str = ""
    format: str = ""
    url: str
    filesize: int | None = None
    mime: str | None = None
    last_modified: datetime | None = None
    created_at: datetime | None = None
    views: int = 0
    schema_name: str | None = None

    @property
    def normalized_format(self) -> str:
        fmt = (self.format or "").strip().lower().lstrip(".")
        if fmt:
            return fmt
        # Fallback léger depuis l'URL si le champ format est vide
        clean_url = self.url.split("?", 1)[0].lower()
        for ext in ("parquet", "csv.gz", "csv", "tsv", "xlsx", "xls", "ods", "geojson", "json"):
            if clean_url.endswith(f".{ext}"):
                return ext
        return ""


class ScoreBreakdown(BaseModel):
    """Détail du score de sous-exploitation (sur 100 points)."""

    total: float = Field(ge=0.0, le=100.0)
    format_quality: float = Field(ge=0.0, le=25.0)
    richness: float = Field(ge=0.0, le=25.0)
    freshness: float = Field(ge=0.0, le=20.0)
    underexploitation: float = Field(ge=0.0, le=30.0)


class DatasetCandidate(BaseModel):
    """Dataset candidat renvoyé par une source ouverte (data.gouv.fr, etc.)."""

    source: str = "data.gouv.fr"
    id: str
    slug: str
    title: str
    organization: str | None = None
    description: str = ""
    page_url: str = ""
    tags: list[str] = Field(default_factory=list)
    license: str | None = None
    frequency: str | None = None
    created_at: datetime | None = None
    last_modified: datetime | None = None
    views: int = 0
    reuses: int = 0
    followers: int = 0
    resources: list[ResourceInfo] = Field(default_factory=list)
    best_resource: ResourceInfo | None = None
    score: ScoreBreakdown | None = None


class DownloadRecord(BaseModel):
    """Métadonnées enregistrées dans data/raw/<slug>/metadata.json."""

    downloaded_at: datetime
    source: str
    local_file: str
    file_size_bytes: int
    downloaded_resource: ResourceInfo
    dataset: DatasetCandidate
