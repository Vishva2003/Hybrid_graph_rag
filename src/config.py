import os
from pathlib import Path
from typing import Dict, Optional

from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict

# ---------- project root (computed, not from env) ----------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR     = PROJECT_ROOT / "data"


class Settings(BaseSettings):
    """
    All config for Hybrid-GraphRAG.
    Env vars are auto-loaded: `QDRANT_MODE=server` maps to `qdrant_mode`.
    """

    # loads .env + case-insensitive env vars
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",          # ignore unknown env vars
    )

    # ---------- paths (defaults only; can be overridden via env) ----------
    project_root: Path = PROJECT_ROOT
    raw_dir: Path      = DATA_DIR / "raw"
    processed_dir: Path = DATA_DIR / "processed"
    indexes_dir: Path  = DATA_DIR / "indexes"
    evaluation_dir: Path = DATA_DIR / "evaluation"

    # ---------- API keys (optional — no error if missing) ----------
    openrouter_api_key: Optional[str] = None
    openrouter_site_url: Optional[str] = None
    openrouter_site_name: Optional[str] = None
    openrouter_base_url: Optional[str] = None

    # ---------- models ----------
    embedding_model: str    = "BAAI/bge-small-en-v1.5"
    vector_dim:int=384
    extractor_model: str    = "gemma4-64k:latest"
    ollama_model: str       = "gemma4-64k:latest"
    ollama_base_url: str    = "http://localhost:11434"
    reranker_model: str     = "BAAI/bge-reranker-v2-m3"
    batch_size: int         = 32

    # ---------- chunking / retrieval ----------
    chunk_size: int    = 1000
    chunk_overlap: int = 200
    batch_size:int = 3
    top_k_results: int = 20
    bm25_top_k: int    = 10
    vector_top_k: int  = 10
    rrf_k: int         = 60
    final_top_k: int   = 10

    # ---------- qdrant ----------
    qdrant_mode: str       = "local"
    qdrant_url: str        = "http://localhost:6333"
    qdrant_collection: str = "hybrid_graphrag"

    # ---------- computed paths (not env-overridable) ----------
    @computed_field
    @property
    def bm25_persist_path(self) -> Path:
        return self.indexes_dir / "bm25_index.pkl"

    @computed_field
    @property
    def graph_persist_path(self) -> Path:
        return self.indexes_dir / "graph_rag.pkl"

    @computed_field
    @property
    def qdrant_path(self) -> Path:
        return self.indexes_dir / "qdrant"

    @computed_field
    @property
    def cache_path(self) -> Path:
        return self.indexes_dir / "extraction_cache.json"

    @computed_field
    @property
    def golden_questions_path(self) -> Path:
        return self.evaluation_dir / "golden_questions.json"

    @computed_field
    @property
    def ragas_results_dir(self) -> Path:
        return self.evaluation_dir / "results"

    # ---------- lifecycle ----------
    def model_post_init(self, __context) -> None:
        """Create directories after settings are loaded."""
        for d in (
            self.raw_dir,
            self.processed_dir,
            self.indexes_dir,
            self.evaluation_dir,
            self.ragas_results_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()