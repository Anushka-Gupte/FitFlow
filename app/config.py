"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    TELEGRAM_BOT_TOKEN: str = Field(min_length=1)
    TELEGRAM_WEBHOOK_SECRET: str = Field(min_length=1)
    PUBLIC_BASE_URL: str = Field(min_length=1)
    GROQ_API_KEY: str = Field(min_length=1)
    GROQ_MODEL: str = Field(min_length=1)
    DATABASE_URL: str = Field(min_length=1)
    DIRECT_DATABASE_URL: str | None = None
    DEFAULT_TIMEZONE: str = Field(min_length=1)

    @field_validator(
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_WEBHOOK_SECRET",
        "PUBLIC_BASE_URL",
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "DATABASE_URL",
        "DEFAULT_TIMEZONE",
    )
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be empty or whitespace")
        return stripped

    @field_validator("DATABASE_URL")
    @classmethod
    def must_be_psycopg_postgres_url(cls, value: str) -> str:
        if not value.startswith("postgresql+psycopg://"):
            raise ValueError("DATABASE_URL must start with 'postgresql+psycopg://'")
        return value

    @field_validator("DIRECT_DATABASE_URL")
    @classmethod
    def validate_optional_direct_database_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            return None
        if not stripped.startswith("postgresql+psycopg://"):
            raise ValueError("DIRECT_DATABASE_URL must start with 'postgresql+psycopg://'")
        return stripped


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
