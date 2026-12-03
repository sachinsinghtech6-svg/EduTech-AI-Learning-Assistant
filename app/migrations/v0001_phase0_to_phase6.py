"""Additively bring existing Phase 0–5 databases to the Phase 6 schema."""


def upgrade() -> None:
    # The original application already had safe, idempotent column repairs.
    # Keep that behavior as the first tracked migration so existing records are
    # retained while new tables and missing columns are added.
    from app.database import upgrade_legacy_schema

    upgrade_legacy_schema()
