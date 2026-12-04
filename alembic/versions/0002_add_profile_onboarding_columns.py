"""Add onboarding columns to profiles.

Revision ID: 0002_profile_onboarding_cols
Revises: 0001_initial_schema
Create Date: 2026-12-03
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0002_profile_onboarding_cols"
down_revision: str | Sequence[str] | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add nullable onboarding fields to profiles."""
    op.add_column("profiles", sa.Column("days_per_week", sa.Integer(), nullable=True))
    op.add_column("profiles", sa.Column("session_length_min", sa.Integer(), nullable=True))
    op.add_column("profiles", sa.Column("busy_times_text", sa.Text(), nullable=True))
    op.add_column("profiles", sa.Column("medical_clearance", sa.Boolean(), nullable=True))


def downgrade() -> None:
    """Remove onboarding fields from profiles."""
    op.drop_column("profiles", "medical_clearance")
    op.drop_column("profiles", "busy_times_text")
    op.drop_column("profiles", "session_length_min")
    op.drop_column("profiles", "days_per_week")
