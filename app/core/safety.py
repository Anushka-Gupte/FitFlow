"""Deterministic medical and safety red-flag detection."""

from __future__ import annotations

import re
from typing import Final

RED_FLAG_KEYWORDS: Final[tuple[str, ...]] = (
    "heart",
    "cardiac",
    "chest pain",
    "surgery",
    "fracture",
    "pregnant",
    "stroke",
    "seizure",
    "fainting",
)

_RED_FLAG_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = tuple(
    (
        keyword,
        re.compile(
            r"\b" + r"\s+".join(re.escape(part) for part in keyword.split()) + r"\b",
            re.IGNORECASE,
        ),
    )
    for keyword in RED_FLAG_KEYWORDS
)

CHAT_RED_FLAGS: Final[tuple[str, ...]] = (
    "sharp pain",
    "severe pain",
    "chest pain",
    "can't breathe",
    "cant breathe",
    "cannot breathe",
    "dizzy",
    "dizziness",
    "fainted",
    "numbness",
)

_CHAT_RED_FLAG_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = tuple(
    (
        phrase,
        re.compile(
            r"(?<!\w)" + re.escape(phrase) + r"(?!\w)",
            re.IGNORECASE,
        ),
    )
    for phrase in CHAT_RED_FLAGS
)


def find_red_flags(text: str) -> list[str]:
    """Return all onboarding safety red-flag keywords found as whole words/phrases in text."""
    if not text:
        return []
    return [keyword for keyword, pattern in _RED_FLAG_PATTERNS if pattern.search(text)]


def _normalize_chat_text(text: str) -> str:
    normalized = (
        text.lower()
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u02bc", "'")
    )
    return re.sub(r"\s+", " ", normalized).strip()


def find_chat_red_flags(text: str) -> list[str]:
    """Return all chat safety red-flag phrases found as whole words/phrases in text."""
    if not text:
        return []
    normalized = _normalize_chat_text(text)
    if not normalized:
        return []
    return [phrase for phrase, pattern in _CHAT_RED_FLAG_PATTERNS if pattern.search(normalized)]
