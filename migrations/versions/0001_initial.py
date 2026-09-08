"""Initial KMS schema."""

import sqlalchemy as sa
from alembic import op

from app.core.database import Base
from app.models import all_models  # noqa: F401

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    bind = op.get_bind()
    Base.metadata.create_all(bind=bind)

    # Development installations predate Alembic. Bring those existing tables
    # forward while keeping this migration valid for a brand-new database.
    inspector = sa.inspect(bind)
    chunk_columns = {
        column["name"] for column in inspector.get_columns("document_chunks")
    }
    if "page_number" not in chunk_columns:
        op.add_column("document_chunks", sa.Column("page_number", sa.Integer()))
    if "section_title" not in chunk_columns:
        op.add_column("document_chunks", sa.Column("section_title", sa.String()))

    key_columns = {column["name"] for column in inspector.get_columns("agent_keys")}
    if "scopes" not in key_columns:
        op.add_column(
            "agent_keys",
            sa.Column(
                "scopes",
                sa.String(),
                nullable=False,
                server_default="documents:read,chat",
            ),
        )


def downgrade():
    Base.metadata.drop_all(bind=op.get_bind())
