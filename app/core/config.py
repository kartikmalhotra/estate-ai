"""Application settings, loaded from the environment."""

from __future__ import annotations

import secrets
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]

Environment = Literal["local", "test", "staging", "production"]
LLMProvider = Literal["anthropic", "openai_compat"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Runtime -----------------------------------------------------------
    environment: Environment = "local"
    debug: bool = False
    service_name: str = "estate-ai"
    log_level: str = "INFO"
    log_json: bool = True

    # --- Security ----------------------------------------------------------
    secret_key: str = Field(default_factory=lambda: secrets.token_urlsafe(48))
    jwt_algorithm: str = "HS256"
    access_token_ttl_seconds: int = 60 * 30
    refresh_token_ttl_seconds: int = 60 * 60 * 24 * 14
    # NoDecode: pydantic-settings would otherwise require JSON in the env
    # file, and a comma-separated list is what people actually write.
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)

    # --- Storage -----------------------------------------------------------
    database_url: str = f"sqlite+aiosqlite:///{ROOT_DIR / 'estate.db'}"
    db_pool_size: int = 10
    db_max_overflow: int = 20
    db_echo: bool = False
    redis_url: str = "redis://127.0.0.1:6379/0"
    document_storage_dir: Path = ROOT_DIR / "storage" / "documents"
    max_upload_bytes: int = 25 * 1024 * 1024

    # --- Language models ---------------------------------------------------
    llm_provider: LLMProvider = "anthropic"
    llm_fallback_provider: LLMProvider | None = "openai_compat"
    # Extraction over a long deed on a self-hosted 7B model measured at
    # ~120s per pass, so the default has to clear that comfortably.
    llm_timeout_seconds: float = 240.0
    llm_max_retries: int = 2
    llm_max_tool_iterations: int = 8

    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-5-5"
    anthropic_extraction_model: str = "claude-sonnet-5-5"

    # Any OpenAI-compatible server: vLLM, Ollama, TGI, llama.cpp.
    openai_compat_base_url: str = "http://127.0.0.1:11434/v1"
    openai_compat_model: str = "qwen3.5:9b"
    openai_compat_api_key: str = "not-needed"

    # --- Embeddings --------------------------------------------------------
    embedding_provider: Literal["openai_compat", "none"] = "openai_compat"
    embedding_model: str = "nomic-embed-text"
    embedding_dimensions: int = 768

    # --- Document pipeline -------------------------------------------------
    tesseract_cmd: str | None = None
    ocr_dpi: int = 300
    ocr_max_pages: int = 40
    ocr_language: str = "eng"

    # --- Rate limiting -----------------------------------------------------
    rate_limit_enabled: bool = True
    rate_limit_chat_per_minute: int = 20
    rate_limit_api_per_minute: int = 240

    @field_validator(
        "llm_fallback_provider", "anthropic_api_key", "tesseract_cmd", mode="before"
    )
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        """Treat an empty env var as absent.

        ``KEY=`` in a .env file is how people disable a setting, and it should
        not fail validation as the empty string.
        """
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator("database_url")
    @classmethod
    def _normalise_db_url(cls, value: str) -> str:
        """Accept plain postgres URLs and upgrade them to the async driver."""
        if value.startswith("postgresql://"):
            return value.replace("postgresql://", "postgresql+asyncpg://", 1)
        if value.startswith("postgres://"):
            return value.replace("postgres://", "postgresql+asyncpg://", 1)
        return value

    @model_validator(mode="after")
    def _production_requires_explicit_secrets(self) -> Settings:
        if self.environment == "production":
            missing: list[str] = []
            if "SECRET_KEY" not in _env_keys():
                missing.append("SECRET_KEY")
            if self.llm_provider == "anthropic" and not self.anthropic_api_key:
                missing.append("ANTHROPIC_API_KEY")
            if not self.is_postgres:
                missing.append("DATABASE_URL (PostgreSQL required in production)")
            if missing:
                raise ValueError(
                    "Missing required production configuration: " + ", ".join(missing)
                )
        return self

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    @property
    def sync_database_url(self) -> str:
        """Alembic runs migrations synchronously, so swap in a sync driver."""
        return self.database_url.replace("+asyncpg", "+psycopg").replace("+aiosqlite", "")

    @property
    def vector_search_available(self) -> bool:
        return self.is_postgres and self.embedding_provider != "none"


def _env_keys() -> set[str]:
    import os

    keys = set(os.environ)
    env_file = ROOT_DIR / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                keys.add(line.split("=", 1)[0].strip().upper())
    return keys


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
