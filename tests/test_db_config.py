"""Tests for SQLAlchemy runtime engine and Alembic direct URL configuration."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from app.config import get_settings
from app.db.session import create_db_engine, get_engine

BASE_ENV: dict[str, str] = {
    "TELEGRAM_BOT_TOKEN": "123456:test-token",
    "TELEGRAM_WEBHOOK_SECRET": "test-webhook-secret",
    "PUBLIC_BASE_URL": "https://example.com",
    "GROQ_API_KEY": "gsk_test_key",
    "GROQ_MODEL": "llama-3.3-70b-versatile",
    "DATABASE_URL": "postgresql+psycopg://u:p@ep-demo-pooler.us-east-2.aws.neon.tech:5432/appdb",
    "DEFAULT_TIMEZONE": "UTC",
}


def _load_alembic_env_module():
    env_path = Path(__file__).resolve().parent.parent / "alembic" / "env.py"
    spec = importlib.util.spec_from_file_location("alembic_env_module", env_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runtime_engine_uses_pooled_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in BASE_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv(
        "DIRECT_DATABASE_URL",
        "postgresql+psycopg://u:p@ep-demo.us-east-2.aws.neon.tech:5432/appdb",
    )
    get_settings.cache_clear()
    get_engine.cache_clear()
    try:
        engine = get_engine()
        assert engine.url.render_as_string(hide_password=False) == BASE_ENV["DATABASE_URL"]
        engine.dispose()
    finally:
        get_engine.cache_clear()
        get_settings.cache_clear()


def test_create_db_engine_accepts_explicit_test_url() -> None:
    test_url = "postgresql+psycopg://u:p@ep-test-pooler.us-east-2.aws.neon.tech:5432/testdb"
    engine = create_db_engine(test_url)
    try:
        assert engine.url.render_as_string(hide_password=False) == test_url
    finally:
        engine.dispose()


def test_alembic_uses_direct_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    direct_url = "postgresql+psycopg://u:p@ep-demo.us-east-2.aws.neon.tech:5432/appdb"
    monkeypatch.setenv("DIRECT_DATABASE_URL", direct_url)
    alembic_env = _load_alembic_env_module()
    monkeypatch.setattr(alembic_env, "load_dotenv", lambda **_: False)
    assert alembic_env.get_direct_database_url() == direct_url


def test_alembic_raises_clear_error_when_direct_url_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DIRECT_DATABASE_URL", raising=False)
    alembic_env = _load_alembic_env_module()
    monkeypatch.setattr(alembic_env, "load_dotenv", lambda **_: False)
    with pytest.raises(RuntimeError, match="DIRECT_DATABASE_URL is not set"):
        alembic_env.get_direct_database_url()


def test_alembic_rejects_non_psycopg_direct_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DIRECT_DATABASE_URL", "postgresql://u:p@host:5432/db")
    alembic_env = _load_alembic_env_module()
    monkeypatch.setattr(alembic_env, "load_dotenv", lambda **_: False)
    with pytest.raises(RuntimeError, match="postgresql\\+psycopg://"):
        alembic_env.get_direct_database_url()
