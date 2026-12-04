"""Unit tests for deterministic medical/safety red-flag detection."""

import pytest

from app.core.safety import RED_FLAG_KEYWORDS, find_red_flags


@pytest.mark.parametrize("keyword", list(RED_FLAG_KEYWORDS))
def test_find_red_flags_detects_each_keyword_case_insensitively(keyword: str) -> None:
    assert find_red_flags(f"I had {keyword.upper()} recently.") == [keyword]


def test_find_red_flags_ignores_partial_word_matches() -> None:
    assert find_red_flags("I sit by the hearth after jogging") == []
    assert find_red_flags("No heartburn or disheartened feelings") == []


def test_find_red_flags_returns_multiple_keywords() -> None:
    flags = find_red_flags("History of fainting, chest pain, and knee surgery")
    assert flags == ["chest pain", "surgery", "fainting"]


def test_find_red_flags_empty_and_benign_text() -> None:
    assert find_red_flags("") == []
    assert find_red_flags("Mild tightness in my left calf") == []
