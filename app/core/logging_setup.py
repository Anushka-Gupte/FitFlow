"""Structured JSON logging using Python's standard logging module (zero PII/secrets)."""

from __future__ import annotations

import json
import logging
import sys
import traceback
from datetime import UTC, datetime
from typing import Any, Final

from app.core.rules import LOG_LEVEL

ALLOWED_LOG_EVENTS: Final[frozenset[str]] = frozenset(
    {
        "webhook_received",
        "webhook_rejected",
        "update_duplicate",
        "rate_limited",
        "event_created",
        "event_dispatched",
        "event_processed",
        "agent_call",
        "validator_result",
        "plan_version_saved",
        "plan_status_changed",
        "change_log_created",
        "explanation_source",
        "scheduler_job_run",
        "safety_flag",
        "app_error",
    }
)

_ALLOWED_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "chat_id",
        "user_id",
        "update_id",
        "plan_version_id",
        "event_id",
        "change_log_id",
        "update_type",
        "reason",
        "event_type",
        "outcome",
        "agent",
        "attempt",
        "duration_ms",
        "success",
        "error_type",
        "passed",
        "violation_codes",
        "version_number",
        "status",
        "week_start_date",
        "from_status",
        "to_status",
        "classification",
        "decision",
        "source",
        "job_kind",
        "phrase_count",
        "where",
    }
)


class JsonLogFormatter(logging.Formatter):
    """Format log records as single-line JSON with fixed required keys and safe fields."""

    def format(self, record: logging.LogRecord) -> str:
        event = getattr(record, "event", None)
        if event not in ALLOWED_LOG_EVENTS:
            event = "app_error" if record.levelno >= logging.ERROR else "scheduler_job_run"

        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": event,
        }

        extra_fields = getattr(record, "structured_fields", None)
        if isinstance(extra_fields, dict):
            for key, value in extra_fields.items():
                if key in _ALLOWED_FIELDS and value is not None:
                    payload[key] = value

        return json.dumps(payload, default=str, separators=(",", ":"))


def setup_logging(level: str = LOG_LEVEL) -> None:
    """Configure FitFlow's 'app' logger once to emit single-line JSON to stdout."""
    app_logger = logging.getLogger("app")
    resolved_level = getattr(logging, level.upper(), logging.INFO)
    app_logger.setLevel(resolved_level)
    app_logger.disabled = False

    # Re-enable any 'app.*' child loggers that external tools (e.g. Alembic fileConfig) disabled.
    for name, lg in logging.root.manager.loggerDict.items():
        if name.startswith("app.") and isinstance(lg, logging.Logger):
            lg.disabled = False

    if not any(
        isinstance(h, logging.StreamHandler) and isinstance(h.formatter, JsonLogFormatter)
        for h in app_logger.handlers
    ):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonLogFormatter())
        app_logger.addHandler(handler)
    app_logger.propagate = False


def extract_error_location(exc: BaseException) -> str:
    """Return 'module:function:line' of the last traceback frame (no message or traceback text)."""
    tb = exc.__traceback__
    if tb is None:
        return "unknown:unknown:0"
    frames = traceback.extract_tb(tb)
    if not frames:
        return "unknown:unknown:0"
    last = frames[-1]
    filename = last.filename.replace("\\", "/")
    module_part = filename.rsplit("/", 1)[-1]
    if module_part.endswith(".py"):
        module_part = module_part[:-3]
    return f"{module_part}:{last.name}:{last.lineno}"


def log_event(
    logger: logging.Logger,
    event: str,
    *,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    """Emit a structured JSON log event with strictly allowlisted fields."""
    if event not in ALLOWED_LOG_EVENTS:
        raise ValueError(f"Unknown structured log event: {event!r}")
    safe_fields = {
        k: v for k, v in fields.items() if k in _ALLOWED_FIELDS and v is not None
    }
    logger.log(
        level,
        event,
        extra={"event": event, "structured_fields": safe_fields},
    )


def log_app_error(
    logger: logging.Logger,
    exc: BaseException,
    *,
    level: int = logging.ERROR,
    **context: Any,
) -> None:
    """Log an application error with only exception class name and last frame location."""
    log_event(
        logger,
        "app_error",
        level=level,
        error_type=type(exc).__name__,
        where=extract_error_location(exc),
        **context,
    )
