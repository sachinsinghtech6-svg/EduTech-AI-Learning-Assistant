"""Idempotent database setup that preserves existing student and document data."""

from sqlalchemy import inspect, text

from app.extensions import db


schema_migrations_table = db.Table(
    "schema_migrations",
    db.metadata,
    db.Column("version", db.String(80), primary_key=True),
    db.Column(
        "applied_at",
        db.DateTime(timezone=True),
        nullable=False,
        server_default=db.func.now(),
    ),
)


def initialize_database() -> list[str]:
    """Apply unapplied, versioned schema upgrades without replacing data."""
    db.metadata.create_all(db.engine, tables=[schema_migrations_table])

    from app.migrations import MIGRATIONS

    applied = set(db.session.execute(text("SELECT version FROM schema_migrations")).scalars())
    completed: list[str] = []
    for version, upgrade in MIGRATIONS:
        if version in applied:
            continue
        upgrade()
        with db.engine.begin() as connection:
            connection.execute(
                text("INSERT INTO schema_migrations (version) VALUES (:version)"),
                {"version": version},
            )
        completed.append(version)
    return completed


def upgrade_legacy_schema() -> None:
    """Create missing tables and safely add fields introduced through Phase 6.

    Phase 0 created a users table without full_name and updated_at. SQLite does
    not alter existing tables through create_all(), so add columns in place and
    backfill existing rows without deleting accounts or uploaded-document rows.
    New Phase 6 evaluation tables are created additively from SQLAlchemy metadata.
    """
    db.create_all()

    if db.engine.dialect.name != "sqlite":
        return

    inspector = inspect(db.engine)
    table_names = set(inspector.get_table_names())

    if "users" in table_names:
        user_columns = {column["name"] for column in inspector.get_columns("users")}
        if not {"email", "created_at", "password_hash"}.issubset(user_columns):
            raise RuntimeError(
                "The existing users table does not match the Phase 0 schema; "
                "no automatic database changes were made."
            )

        with db.engine.begin() as connection:
            if "full_name" not in user_columns:
                connection.execute(
                    text(
                        "ALTER TABLE users ADD COLUMN "
                        "full_name VARCHAR(120) NOT NULL DEFAULT ''"
                    )
                )
            if "updated_at" not in user_columns:
                connection.execute(text("ALTER TABLE users ADD COLUMN updated_at DATETIME"))

            connection.execute(
                text(
                    "UPDATE users "
                    "SET full_name = CASE "
                    "WHEN TRIM(full_name) = '' AND INSTR(email, '@') > 1 "
                    "THEN SUBSTR(email, 1, INSTR(email, '@') - 1) "
                    "WHEN TRIM(full_name) = '' THEN email "
                    "ELSE full_name END, "
                    "updated_at = COALESCE(updated_at, created_at)"
                )
            )

    # Phase 1 already has a documents table. Add Phase 2 fields in place so
    # existing ownership and upload metadata are retained.
    if "documents" in table_names:
        document_columns = {
            column["name"] for column in inspect(db.engine).get_columns("documents")
        }
        required = {"id", "user_id", "filename", "original_filename", "upload_date"}
        if not required.issubset(document_columns):
            raise RuntimeError(
                "The existing documents table does not match the Phase 1 schema; "
                "no automatic document changes were made."
            )
        additions = {
            "file_size": "INTEGER",
            "page_count": "INTEGER",
            "document_title": "VARCHAR(500)",
            "document_author": "VARCHAR(255)",
            "text_storage_key": "VARCHAR(255)",
            "processing_error": "TEXT",
            "processed_at": "DATETIME",
            "indexing_status": "VARCHAR(32) NOT NULL DEFAULT 'pending'",
            "indexing_error": "TEXT",
            "indexed_at": "DATETIME",
        }
        with db.engine.begin() as connection:
            for name, sql_type in additions.items():
                if name not in document_columns:
                    connection.execute(
                        text(f"ALTER TABLE documents ADD COLUMN {name} {sql_type}")
                    )
            connection.execute(
                text(
                    "UPDATE documents SET processing_status = 'uploaded' "
                    "WHERE processing_status IN ('pending', 'ready')"
                )
            )

    # Phase 4 adds trusted source metadata and request idempotency to chat
    # messages. Additive changes preserve existing conversation history.
    if "messages" in table_names:
        message_columns = {
            column["name"] for column in inspect(db.engine).get_columns("messages")
        }
        additions = {
            "citations_json": "TEXT",
            "retrieval_json": "TEXT",
            "model_identifier": "VARCHAR(255)",
            "request_user_id": "INTEGER REFERENCES users(id) ON DELETE CASCADE",
            "request_key": "VARCHAR(36)",
            "request_question_hash": "VARCHAR(64)",
        }
        with db.engine.begin() as connection:
            for name, sql_type in additions.items():
                if name not in message_columns:
                    connection.execute(
                        text(f"ALTER TABLE messages ADD COLUMN {name} {sql_type}")
                    )
            connection.execute(
                text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_message_request_user_key "
                    "ON messages (request_user_id, request_key)"
                )
            )
