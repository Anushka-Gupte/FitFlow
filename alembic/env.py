"""Alembic migration environment configured for PostgreSQL."""

from __future__ import annotations

import os
from logging.config import fileConfig

from dotenv import load_dotenv
from sqlalchemy import engine_from_config, pool

from alembic import context
from app.db.models import Base


def get_direct_database_url() -> str:
    """Return DIRECT_DATABASE_URL for Alembic CLI migrations or raise a clear error."""
    load_dotenv(override=False)
    direct_url = os.getenv("DIRECT_DATABASE_URL", "").strip()
    if not direct_url:
        raise RuntimeError(
            "DIRECT_DATABASE_URL is not set. Alembic migrations require the direct "
            "(non-pooled) Neon PostgreSQL connection URL in DIRECT_DATABASE_URL."
        )
    if not direct_url.startswith("postgresql+psycopg://"):
        raise RuntimeError(
            "DIRECT_DATABASE_URL must use the 'postgresql+psycopg://' SQLAlchemy URL format."
        )
    return direct_url


def _resolve_migration_url() -> str:
    configured_url = context.config.attributes.get("database_url")
    if configured_url:
        url = str(configured_url).strip()
        if not url.startswith("postgresql+psycopg://"):
            raise RuntimeError(
                "Alembic database_url must use the 'postgresql+psycopg://' SQLAlchemy URL format."
            )
        return url
    return get_direct_database_url()


target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    url = _resolve_migration_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    config = context.config
    migration_url = _resolve_migration_url()
    config.set_main_option("sqlalchemy.url", migration_url.replace("%", "%%"))

    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)

        with context.begin_transaction():
            context.run_migrations()


try:
    _alembic_config = context.config
except (AttributeError, NameError):
    _alembic_config = None

if _alembic_config is not None:
    if _alembic_config.config_file_name is not None:
        fileConfig(_alembic_config.config_file_name)

    if context.is_offline_mode():
        run_migrations_offline()
    else:
        run_migrations_online()
