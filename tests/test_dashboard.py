"""Dashboard statistics and user-data isolation tests."""

import re

from app.extensions import db
from app.models import Conversation, Document, Message
from tests.conftest import add_user, post_form


def sign_in(client, email: str):
    return post_form(
        client,
        "/auth/login",
        {"email": email, "password": "secure-password-123"},
    )


def statistic_value(html: str, test_id: str) -> int:
    card = html.split(f'data-testid="{test_id}"', 1)[1].split("</article>", 1)[0]
    match = re.search(r'<strong class="stat-value">(\d+)</strong>', card)
    assert match is not None
    return int(match.group(1))


def test_dashboard_counts_real_user_records(client, app):
    with app.app_context():
        user = add_user("Avery Student", "avery@example.edu")
        document = Document(
            user_id=user.id,
            filename="biology.pdf",
            original_filename="Biology Notes.pdf",
            page_count=8,
            processing_status="completed",
        )
        conversation = Conversation(user_id=user.id, title="Cell structure review")
        conversation.messages.extend(
            [Message(role="user", content="Explain the cell membrane."),
             Message(role="assistant", content="It is a selective barrier.")]
        )
        db.session.add_all([document, conversation])
        db.session.commit()

    sign_in(client, "avery@example.edu")
    response = client.get("/dashboard/")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Welcome, Avery Student." in html
    assert 'data-testid="stat-documents">' in html
    assert 'data-testid="stat-conversations">' in html
    assert 'data-testid="stat-messages">' in html
    assert "Biology Notes.pdf" in html
    assert "Cell structure review" in html
    assert "Completed" in html
    assert statistic_value(html, "stat-documents") == 1
    assert statistic_value(html, "stat-conversations") == 1
    assert statistic_value(html, "stat-messages") == 2


def test_dashboard_and_chat_do_not_expose_another_users_records(client, app):
    with app.app_context():
        add_user("Avery Student", "avery@example.edu")
        other_user = add_user("Jordan Student", "jordan@example.edu")
        private_document = Document(
            user_id=other_user.id,
            filename="private.pdf",
            original_filename="Jordan private notes.pdf",
            page_count=3,
        )
        private_conversation = Conversation(
            user_id=other_user.id,
            title="Jordan private conversation",
        )
        db.session.add_all([private_document, private_conversation])
        db.session.commit()
        private_conversation_id = private_conversation.id

    assert sign_in(client, "avery@example.edu").status_code == 302
    response = client.get("/dashboard/")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Jordan private notes.pdf" not in html
    assert "Jordan private conversation" not in html
    assert 'data-testid="stat-documents">' in html
    assert statistic_value(html, "stat-documents") == 0
    assert statistic_value(html, "stat-conversations") == 0
    assert "Your document library is empty" in client.get("/documents/").get_data(as_text=True)
    assert client.get(f"/chat/?conversation_id={private_conversation_id}").status_code == 404


def test_unauthenticated_student_cannot_open_dashboard_or_private_placeholders(client):
    for path in ("/dashboard/", "/documents/", "/chat/"):
        response = client.get(path)
        assert response.status_code == 302
        assert "/auth/login" in response.headers["Location"]


def test_message_role_is_validated(app):
    with app.app_context():
        user = add_user("Avery Student", "avery@example.edu")
        conversation = Conversation(user_id=user.id, title="Review")
        db.session.add(conversation)
        db.session.flush()

        message = Message(conversation_id=conversation.id, role="assistant", content="Hello")
        assert message.role == "assistant"
        try:
            Message(conversation_id=conversation.id, role="visitor", content="Hello")
        except ValueError as error:
            assert "role must be" in str(error)
        else:
            raise AssertionError("An unsupported message role was accepted")


def test_database_initialization_upgrades_legacy_users_without_losing_credentials(tmp_path):
    import sqlite3

    from app import create_app
    from app.database import initialize_database

    database_file = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(database_file) as connection:
        connection.execute(
            "CREATE TABLE users ("
            "id INTEGER PRIMARY KEY, email VARCHAR(255) NOT NULL UNIQUE, "
            "password_hash VARCHAR(255) NOT NULL, created_at DATETIME NOT NULL)"
        )
        connection.execute(
            "INSERT INTO users (email, password_hash, created_at) "
            "VALUES (?, ?, ?)",
            ("legacy@example.edu", "retained-password-hash", "2025-01-02 03:04:05"),
        )

    test_app = create_app(
        {
            "TESTING": True,
            "SECRET_KEY": "test-only-secret",
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{database_file}",
        }
    )
    with test_app.app_context():
        initialize_database()
        from app.models import User
        migrated = db.session.get(User, 1)
        assert migrated.email == "legacy@example.edu"
        assert migrated.full_name == "legacy"
        assert migrated.password_hash == "retained-password-hash"
        assert migrated.created_at is not None
        assert migrated.updated_at is not None
