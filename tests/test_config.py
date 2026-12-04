"""Tests for application configuration loading and validation."""

import pytest
from pydantic import ValidationError

from app.config import Settings

REQUIRED_ENV_VARS: dict[str, str] = {
    "TELEGRAM_BOT_TOKEN": "123456:test-token",
    "TELEGRAM_WEBHOOK_SECRET": "test-webhook-secret",
    "PUBLIC_BASE_URL": "https://example.com",
    "GROQ_API_KEY": "gsk_test_key",
    "GROQ_MODEL": "llama-3.3-70b-versatile",
    "DATABASE_URL": "postgresql+psycopg://fitflow:fitflow@localhost:5432/fitflow",
    "DEFAULT_TIMEZONE": "UTC",
}


def _set_valid_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in REQUIRED_ENV_VARS.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("DIRECT_DATABASE_URL", raising=False)
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)


def test_settings_loads_without_test_or_direct_database_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_valid_env(monkeypatch)
    settings = Settings(_env_file=None)
    assert settings.TELEGRAM_BOT_TOKEN == REQUIRED_ENV_VARS["TELEGRAM_BOT_TOKEN"]
    assert settings.DATABASE_URL == REQUIRED_ENV_VARS["DATABASE_URL"]
    assert settings.DIRECT_DATABASE_URL is None
    assert settings.DEFAULT_TIMEZONE == "UTC"


def test_settings_normalizes_blank_direct_database_url_to_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_valid_env(monkeypatch)
    monkeypatch.setenv("DIRECT_DATABASE_URL", "   ")
    settings = Settings(_env_file=None)
    assert settings.DIRECT_DATABASE_URL is None


def test_settings_accepts_valid_direct_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_valid_env(monkeypatch)
    direct_url = "postgresql+psycopg://fitflow:fitflow@ep-demo.us-east-2.aws.neon.tech:5432/fitflow"
    monkeypatch.setenv("DIRECT_DATABASE_URL", direct_url)
    settings = Settings(_env_file=None)
    assert settings.DIRECT_DATABASE_URL == direct_url


def test_settings_rejects_invalid_direct_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_valid_env(monkeypatch)
    monkeypatch.setenv("DIRECT_DATABASE_URL", "postgresql://user:pass@host:5432/db")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("missing_key", list(REQUIRED_ENV_VARS.keys()))
def test_settings_raises_when_required_var_missing(
    monkeypatch: pytest.MonkeyPatch, missing_key: str
) -> None:
    _set_valid_env(monkeypatch)
    monkeypatch.delenv(missing_key, raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("blank_key", list(REQUIRED_ENV_VARS.keys()))
def test_settings_raises_when_required_var_blank(
    monkeypatch: pytest.MonkeyPatch, blank_key: str
) -> None:
    _set_valid_env(monkeypatch)
    monkeypatch.setenv(blank_key, "   ")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_rejects_non_psycopg_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_valid_env(monkeypatch)
    monkeypatch.setenv("DATABASE_URL", "sqlite:///local.db")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
