"""Add unique constraint on workout_logs (plan_version_id, session_date).

Revision ID: 0003_workout_logs_unique
Revises: 0002_profile_onboarding_cols
Create Date: 2026-12-03
"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003_workout_logs_unique"
down_revision: str | Sequence[str] | None = "0002_profile_onboarding_cols"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add UNIQUE (plan_version_id, session_date) to workout_logs."""
    op.create_unique_constraint(
        "uq_workout_logs_plan_session_date",
        "workout_logs",
        ["plan_version_id", "session_date"],
    )


def downgrade() -> None:
    """Drop UNIQUE (plan_version_id, session_date) from workout_logs."""
    op.drop_constraint(
        "uq_workout_logs_plan_session_date",
        "workout_logs",
        type_="unique",
    )
