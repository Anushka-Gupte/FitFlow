"""Phase 8 docs tests: Settings fields in .env.example & README, and bot commands in README."""

from __future__ import annotations

from pathlib import Path

from app.config import Settings

ROOT = Path(__file__).resolve().parent.parent


def test_every_settings_field_in_env_example_and_readme() -> None:
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    for field_name in Settings.model_fields:
        assert f"{field_name}=" in env_example, f"{field_name} missing from .env.example"
        assert f"`{field_name}`" in readme, f"{field_name} missing from README.md"


def test_readme_contains_every_bot_command() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    commands = (
        "/start",
        "/plan",
        "/today",
        "/history",
        "/restrictions",
        "/help",
        "/settings",
    )
    for cmd in commands:
        assert cmd in readme, f"Command {cmd} missing from README.md"
