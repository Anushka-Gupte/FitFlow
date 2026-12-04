"""SQLAlchemy async and sync engine and session management."""

from functools import lru_cache
from typing import Any

from sqlalchemy import Engine, create_engine
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings


def get_psycopg_connect_args() -> dict[str, Any]:
    """Return psycopg 3 connect_args compatible with Neon's transaction pooler."""
    return {"prepare_threshold": None}


def create_async_db_engine(
    database_url: str | None = None,
    **engine_kwargs: Any,
) -> AsyncEngine:
    """Create an async SQLAlchemy engine using the given URL or runtime DATABASE_URL."""
    url = database_url if database_url is not None else get_settings().DATABASE_URL
    kwargs: dict[str, Any] = {
        "pool_pre_ping": True,
        "connect_args": get_psycopg_connect_args(),
    }
    kwargs.update(engine_kwargs)
    return create_async_engine(url, **kwargs)


@lru_cache(maxsize=1)
def get_async_engine() -> AsyncEngine:
    """Return the cached runtime async SQLAlchemy engine bound to DATABASE_URL."""
    return create_async_db_engine()


def get_async_session_factory(
    engine: AsyncEngine | None = None,
) -> async_sessionmaker[AsyncSession]:
    """Return an async SQLAlchemy sessionmaker bound to the given or runtime engine."""
    bound_engine = engine if engine is not None else get_async_engine()
    return async_sessionmaker(
        bind=bound_engine,
        class_=AsyncSession,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )


def create_db_engine(
    database_url: str | None = None,
    **engine_kwargs: Any,
) -> Engine:
    """Create a sync SQLAlchemy engine using the given URL or runtime DATABASE_URL."""
    url = database_url if database_url is not None else get_settings().DATABASE_URL
    kwargs: dict[str, Any] = {
        "pool_pre_ping": True,
        "connect_args": get_psycopg_connect_args(),
    }
    kwargs.update(engine_kwargs)
    return create_engine(url, **kwargs)


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Return the cached sync SQLAlchemy engine bound to DATABASE_URL."""
    return create_db_engine()


def get_session_factory(engine: Engine | None = None) -> sessionmaker[Session]:
    """Return a sync SQLAlchemy sessionmaker bound to the given or runtime engine."""
    bound_engine = engine if engine is not None else get_engine()
    return sessionmaker(
        bind=bound_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
