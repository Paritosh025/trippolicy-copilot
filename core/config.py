from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    app_env: Literal["development", "production", "test"] = "development"
    log_level: str = "INFO"
    cors_origins: str = "http://127.0.0.1:8000,http://localhost:8000"

    openai_api_key: str = ""
    openai_model: str = "gpt-4.1-mini"
    openai_fast_model: str = "gpt-4.1-mini"  # gpt-4.1-nano was retired by OpenAI
    llm_timeout_s: float = 60.0

    tavily_api_key: str = ""
    openweather_api_key: str = ""
    aviationstack_api_key: str = ""
    aviationstack_base_url: str = "http://api.aviationstack.com/v1"
    search_cache_ttl_s: int = 900
    web_snippets_kept: int = 5

    database_url: str = ""
    # Neon/managed Postgres: the direct (non-pooled) URL is preferred for the checkpointer when present
    database_url_unpooled: str = ""
    checkpoint_sqlite_path: Path = BASE_DIR / "data" / "checkpoints.db"
    audit_db_path: Path = BASE_DIR / "data" / "audit.db"

    vector_backend: Literal["auto", "pinecone", "memory"] = "auto"
    pinecone_api_key: str = ""
    pinecone_index_name: str = "trippolicy-policies"
    pinecone_namespace: str = "travel-policy"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    local_index_dir: Path = BASE_DIR / "data" / "index"

    embedding_provider: Literal["local", "openai", "hash"] = "local"
    openai_embedding_model: str = "text-embedding-3-small"
    local_embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker: Literal["cross-encoder", "lexical", "none"] = "cross-encoder"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    model_cache_dir: Path = BASE_DIR / ".cache" / "models"

    policy_dir: Path = BASE_DIR / "data" / "policies"
    auto_seed_policies: bool = True
    chunk_size: int = 700
    chunk_overlap: int = 80
    retrieval_k: int = 5
    rerank_top_n: int = 4
    # Calibrated with eval/calibrate_grader.py for bge-small + MiniLM cross-encoder; re-run it if either changes.
    grade_accept_score: float = 0.70
    grade_reject_score: float = 0.001
    grade_reject_vector: float = 0.65
    max_rewrites: int = 2
    web_fallback_enabled: bool = True
    max_revisions: int = 3

    jwt_secret: str = ""
    jwt_ttl_minutes: int = 480
    enable_dev_login: bool = True
    # Demo deployments (e.g. a private Hugging Face Space) run in production mode but keep the role switcher.
    demo_mode: bool = False
    rate_limit_per_minute: int = 20
    max_upload_mb: int = 10
    max_audio_mb: int = 10

    stt_model: str = "whisper-1"
    tts_model: str = "tts-1"
    tts_voice: str = "alloy"

    @property
    def use_pinecone(self) -> bool:
        if self.vector_backend == "auto":
            return bool(self.pinecone_api_key)
        return self.vector_backend == "pinecone"

    @property
    def is_dev(self) -> bool:
        return self.app_env in ("development", "test")

    @property
    def dev_login_allowed(self) -> bool:
        return self.enable_dev_login and (self.is_dev or self.demo_mode)

    def readiness(self) -> dict[str, bool]:
        return {
            "openai": bool(self.openai_api_key),
            "tavily": bool(self.tavily_api_key),
            "openweather": bool(self.openweather_api_key),
            "aviationstack": bool(self.aviationstack_api_key),
            "postgres_checkpointer": bool(self.database_url or self.database_url_unpooled),
            "pinecone": self.use_pinecone,
            "jwt_secret": bool(self.jwt_secret),
        }


def _export_langsmith_env() -> None:
    """LangSmith reads os.environ, not our Settings, so copy its LANGSMITH_* values from .env (real env wins)."""
    import os

    from dotenv import dotenv_values

    values = {k: v for k, v in dotenv_values(BASE_DIR / ".env").items() if k.startswith("LANGSMITH_") and v}
    for key, value in values.items():
        os.environ.setdefault(key, value)
    if not os.environ.get("LANGSMITH_API_KEY"):
        os.environ["LANGSMITH_TRACING"] = "false"  # tracing without a key only produces 401/403 warnings


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    if settings.app_env != "test":
        _export_langsmith_env()
    return settings
