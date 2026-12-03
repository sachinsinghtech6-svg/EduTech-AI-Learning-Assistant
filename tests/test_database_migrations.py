"""Versioned migration behavior against a populated legacy SQLite database."""

import uuid

from sqlalchemy import create_engine, text

from app import create_app
from app.database import initialize_database
from app.extensions import db
from app.models import ChatRequestUsage, Conversation, Document, Message, User


def test_legacy_upgrade_preserves_accounts_documents_and_messages(tmp_path):
    database_file = tmp_path / "legacy.sqlite3"
    engine = create_engine(f"sqlite:///{database_file}")
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE users (id INTEGER PRIMARY KEY, email VARCHAR(255) NOT NULL, "
            "password_hash VARCHAR(255) NOT NULL, created_at DATETIME NOT NULL)"
        ))
        connection.execute(text(
            "CREATE TABLE documents (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, "
            "filename VARCHAR(255) NOT NULL, original_filename VARCHAR(255) NOT NULL, "
            "upload_date DATETIME NOT NULL, processing_status VARCHAR(32) NOT NULL, "
            "FOREIGN KEY(user_id) REFERENCES users(id))"
        ))
        connection.execute(text(
            "CREATE TABLE conversations (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, "
            "title VARCHAR(200) NOT NULL, created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL, "
            "FOREIGN KEY(user_id) REFERENCES users(id))"
        ))
        connection.execute(text(
            "CREATE TABLE messages (id INTEGER PRIMARY KEY, conversation_id INTEGER NOT NULL, "
            "role VARCHAR(16) NOT NULL, content TEXT NOT NULL, created_at DATETIME NOT NULL, "
            "FOREIGN KEY(conversation_id) REFERENCES conversations(id))"
        ))
        connection.execute(text(
            "INSERT INTO users (id, email, password_hash, created_at) "
            "VALUES (1, 'legacy@example.edu', 'existing-hash', '2024-01-01 00:00:00')"
        ))
        connection.execute(text(
            "INSERT INTO documents (id, user_id, filename, original_filename, upload_date, processing_status) "
            "VALUES (5, 1, 'private.pdf', 'Course.pdf', '2024-01-02 00:00:00', 'completed')"
        ))
        connection.execute(text(
            "INSERT INTO conversations (id, user_id, title, created_at, updated_at) "
            "VALUES (7, 1, 'Saved chat', '2024-01-03 00:00:00', '2024-01-03 00:00:00')"
        ))
        connection.execute(text(
            "INSERT INTO messages (id, conversation_id, role, content, created_at) "
            "VALUES (9, 7, 'user', 'Existing question', '2024-01-03 00:01:00')"
        ))
    engine.dispose()

    app = create_app({
        "TESTING": True,
        "SECRET_KEY": "migration-test-secret",
        "SQLALCHEMY_DATABASE_URI": f"sqlite:///{database_file}",
    })
    with app.app_context():
        applied = initialize_database()
        assert applied == ["0001_phase0_to_phase6", "0002_chat_request_usage"]
        user = db.session.get(User, 1)
        document = db.session.get(Document, 5)
        conversation = db.session.get(Conversation, 7)
        message = db.session.get(Message, 9)
        assert user.email == "legacy@example.edu"
        assert user.password_hash == "existing-hash"
        assert user.full_name == "legacy"
        assert document.original_filename == "Course.pdf"
        assert document.processing_status == "completed"
        assert conversation.title == "Saved chat"
        assert message.content == "Existing question"
        assert db.session.query(ChatRequestUsage).count() == 0
        assert initialize_database() == []
        versions = db.session.execute(
            text("SELECT version FROM schema_migrations ORDER BY version")
        ).scalars().all()
        assert versions == ["0001_phase0_to_phase6", "0002_chat_request_usage"]
        db.session.remove()


def test_chat_usage_migration_backfills_preexisting_idempotent_assistant_turns(app):
    with app.app_context():
        user = User(
            full_name="Legacy Chat Student",
            email="legacy-chat@example.edu",
            password_hash="existing-hash",
        )
        db.session.add(user)
        db.session.flush()
        conversation = Conversation(user_id=user.id, title="Earlier answer")
        db.session.add(conversation)
        db.session.flush()
        request_key = str(uuid.uuid4())
        message = Message(
            conversation_id=conversation.id,
            role="assistant",
            content="Saved response",
            request_user_id=user.id,
            request_key=request_key,
            request_question_hash="b" * 64,
        )
        db.session.add(message)
        db.session.execute(
            text("DELETE FROM schema_migrations WHERE version = '0002_chat_request_usage'")
        )
        db.session.commit()

        assert initialize_database() == ["0002_chat_request_usage"]
        reservation = db.session.scalar(
            db.select(ChatRequestUsage).where(
                ChatRequestUsage.user_id == user.id,
                ChatRequestUsage.request_key == request_key,
            )
        )
        assert reservation is not None
        assert reservation.question_hash == "b" * 64
        assert reservation.status == "completed"
        assert reservation.attempt_count == 1
