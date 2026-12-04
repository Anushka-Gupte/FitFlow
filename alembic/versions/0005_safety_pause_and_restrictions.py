"""Add safety pause columns to users and create user_restrictions table.

Revision ID: 0005_safety_and_restrictions
Revises: 0004_add_users_flow_state
Create Date: 2026-12-04
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0005_safety_and_restrictions"
down_revision: str | Sequence[str] | None = "0004_add_users_flow_state"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add safety_paused/safety_paused_at to users and create user_restrictions."""
    op.add_column(
        "users",
        sa.Column(
            "safety_paused",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
    )
    op.add_column(
        "users",
        sa.Column("safety_paused_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_table(
        "user_restrictions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("terms", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("start_date", sa.Date(), nullable=False),
        sa.Column("end_date", sa.Date(), nullable=True),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("cancelled_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "kind IN ('exercise', 'muscle_group')",
            name="ck_user_restrictions_kind",
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade() -> None:
    """Drop user_restrictions table and safety pause columns from users."""
    op.drop_table("user_restrictions")
    op.drop_column("users", "safety_paused_at")
    op.drop_column("users", "safety_paused")
