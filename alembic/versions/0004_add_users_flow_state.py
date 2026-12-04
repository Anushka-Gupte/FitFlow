"""Add nullable JSONB flow_state column to users.

Revision ID: 0004_add_users_flow_state
Revises: 0003_workout_logs_unique
Create Date: 2026-12-03
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0004_add_users_flow_state"
down_revision: str | Sequence[str] | None = "0003_workout_logs_unique"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add nullable flow_state JSONB column to users."""
    op.add_column(
        "users",
        sa.Column("flow_state", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    )


def downgrade() -> None:
    """Drop flow_state column from users."""
    op.drop_column("users", "flow_state")
