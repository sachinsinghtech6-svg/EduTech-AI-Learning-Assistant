"""Add durable chat retry reservations and daily request accounting."""

from sqlalchemy import text

from app.extensions import db


def upgrade() -> None:
    # create_all is additive: it creates this new table and leaves all existing
    # accounts, conversations, messages, and document rows untouched.
    db.create_all()
    if db.engine.dialect.name == "sqlite":
        with db.engine.begin() as connection:
            connection.execute(text(
                "INSERT OR IGNORE INTO chat_request_usage "
                "(user_id, request_key, question_hash, status, attempt_count, "
                "created_at, updated_at, last_attempt_at) "
                "SELECT request_user_id, request_key, request_question_hash, 'completed', 1, "
                "created_at, created_at, created_at FROM messages "
                "WHERE role = 'assistant' AND request_user_id IS NOT NULL "
                "AND request_key IS NOT NULL AND request_question_hash IS NOT NULL"
            ))
