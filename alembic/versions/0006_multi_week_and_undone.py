"""Add partial unique active-per-week index and undone decision enum value.

Revision ID: 0006_multi_week_and_undone
Revises: 0005_safety_and_restrictions
Create Date: 2026-12-04
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0006_multi_week_and_undone"
down_revision: str | Sequence[str] | None = "0005_safety_and_restrictions"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add partial unique index for active plan per week and 'undone' enum value."""
    op.create_index(
        "uq_plan_versions_active_per_week",
        "plan_versions",
        ["user_id", "week_start_date"],
        unique=True,
        postgresql_where=sa.text("status = 'active'"),
    )
    with op.get_context().autocommit_block():
        op.execute("ALTER TYPE user_decision_enum ADD VALUE IF NOT EXISTS 'undone'")


def downgrade() -> None:
    """Drop partial unique index (PostgreSQL enum values cannot be dropped in place)."""
    op.drop_index("uq_plan_versions_active_per_week", table_name="plan_versions")
