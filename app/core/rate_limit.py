"""In-process per-chat sliding-window rate limiter with lazy idle eviction."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime

from app.core.rules import (
    RATE_LIMIT_IDLE_EVICT_SECONDS,
    RATE_LIMIT_MESSAGES,
    RATE_LIMIT_NOTICE_INTERVAL_SECONDS,
    RATE_LIMIT_WINDOW_SECONDS,
)


def _default_now() -> datetime:
    return datetime.now(UTC)


class RateLimiter:
    """Single-process sliding-window rate limiter keyed by Telegram chat_id."""

    def __init__(
        self,
        *,
        max_messages: int = RATE_LIMIT_MESSAGES,
        window_seconds: int = RATE_LIMIT_WINDOW_SECONDS,
        notice_interval_seconds: int = RATE_LIMIT_NOTICE_INTERVAL_SECONDS,
        idle_evict_seconds: int = RATE_LIMIT_IDLE_EVICT_SECONDS,
        now_fn: Callable[[], datetime] = _default_now,
    ) -> None:
        self.max_messages = max_messages
        self.window_seconds = window_seconds
        self.notice_interval_seconds = notice_interval_seconds
        self.idle_evict_seconds = idle_evict_seconds
        self.now_fn = now_fn
        self._windows: dict[int, deque[datetime]] = {}
        self._last_seen: dict[int, datetime] = {}
        self._last_notice: dict[int, datetime] = {}

    def _evict_idle(self, now: datetime) -> None:
        stale_chats = [
            chat_id
            for chat_id, last_ts in self._last_seen.items()
            if (now - last_ts).total_seconds() > self.idle_evict_seconds
        ]
        for chat_id in stale_chats:
            self._windows.pop(chat_id, None)
            self._last_seen.pop(chat_id, None)
            self._last_notice.pop(chat_id, None)

    def check(self, chat_id: int) -> tuple[bool, bool]:
        """Record an event for chat_id and return (allowed, should_send_notice)."""
        now = self.now_fn()
        self._evict_idle(now)
        self._last_seen[chat_id] = now

        dq = self._windows.setdefault(chat_id, deque())
        while dq and (now - dq[0]).total_seconds() >= self.window_seconds:
            dq.popleft()

        if len(dq) < self.max_messages:
            dq.append(now)
            return True, False

        last_notice = self._last_notice.get(chat_id)
        if (
            last_notice is None
            or (now - last_notice).total_seconds() >= self.notice_interval_seconds
        ):
            self._last_notice[chat_id] = now
            return False, True
        return False, False

    def tracked_chat_count(self) -> int:
        """Return the number of chats currently held in memory."""
        return len(self._last_seen)
