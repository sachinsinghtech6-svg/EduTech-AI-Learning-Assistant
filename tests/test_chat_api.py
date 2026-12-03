"""Authenticated chat API, CSRF, ownership, and persistence tests."""

import uuid
import sqlite3

from app.extensions import db
from app.models import Conversation, Document, Message
from app.rag.retrieval import SearchResult
from tests.conftest import add_user, post_form


def sign_in(client, app, email):
    with app.app_context():
        user = add_user("Chat Student", email)
        user_id = user.id
    response = post_form(
        client,
        "/auth/login",
        {"email": email, "password": "secure-password-123"},
    )
    assert response.status_code == 302
    return user_id


def get_csrf(client):
    response = client.get("/api/chat/csrf-token")
    assert response.status_code == 200
    return response.get_json()["csrf_token"]


def post_question(client, *, question, key=None, path="/api/chat/", body=None, csrf=None):
    return client.post(
        path,
        json=body if body is not None else {"question": question},
        headers={
            "X-CSRFToken": csrf or get_csrf(client),
            "Idempotency-Key": key or str(uuid.uuid4()),
        },
    )


def add_source(app, user_id, *, filename="chemistry.pdf", content="Atoms form molecules through chemical bonds."):
    from app.models import ChunkEmbedding, DocumentChunk
    from app.vectorstore.indexing import content_hash

    with app.app_context():
        document = Document(
            user_id=user_id,
            filename="private-file.pdf",
            original_filename=filename,
            processing_status="completed",
            indexing_status="completed",
        )
        db.session.add(document)
        db.session.flush()
        chunk = DocumentChunk(
            id=str(uuid.uuid4()),
            document_id=document.id,
            chunk_index=0,
            content=content,
            start_page=7,
            end_page=8,
        )
        db.session.add(chunk)
        db.session.flush()
        db.session.add(
            ChunkEmbedding(
                chunk_id=chunk.id,
                document_id=document.id,
                user_id=user_id,
                model_identifier="test-embedding-model",
                embedding_dimension=384,
                content_hash=content_hash(content),
                faiss_vector_id=991,
            )
        )
        db.session.commit()
        return SearchResult(
            chunk_id=chunk.id,
            document_id=document.id,
            document_filename=filename,
            start_page=7,
            end_page=8,
            chunk_text=content,
            cosine_similarity=0.93,
            model_identifier="test-embedding-model",
        )


def test_chat_api_requires_authentication_and_csrf(client):
    unauthenticated = client.get("/api/chat/conversations")
    assert unauthenticated.status_code == 401
    assert unauthenticated.get_json()["error"]["code"] == "authentication_required"

    sign_in(client, client.application, "csrf-chat@example.edu")
    token = get_csrf(client)
    missing = client.post(
        "/api/chat/",
        json={"question": "What is chemistry?"},
        headers={"Idempotency-Key": str(uuid.uuid4())},
    )
    assert missing.status_code == 400
    assert missing.get_json()["error"]["code"] == "csrf_failed"

    wrong_type = client.post(
        "/api/chat/",
        data="question=What+is+chemistry%3F",
        content_type="text/plain",
        headers={"X-CSRFToken": token, "Idempotency-Key": str(uuid.uuid4())},
    )
    assert wrong_type.status_code == 415
    assert wrong_type.get_json()["error"]["code"] == "json_required"


def test_empty_question_invalid_json_and_question_length_are_validated(client, app):
    sign_in(client, app, "validation-chat@example.edu")
    token = get_csrf(client)
    empty = post_question(client, question="  ", csrf=token)
    assert empty.status_code == 400
    assert empty.get_json()["error"]["code"] == "empty_question"

    malformed = client.post(
        "/api/chat/",
        data="{bad json",
        content_type="application/json",
        headers={"X-CSRFToken": token, "Idempotency-Key": str(uuid.uuid4())},
    )
    assert malformed.status_code == 400
    assert malformed.get_json()["error"]["code"] == "invalid_json"

    app.config["RAG_MAX_QUESTION_CHARS"] = 8
    long_question = post_question(client, question="What is photosynthesis?", csrf=token)
    assert long_question.status_code == 413
    assert long_question.get_json()["error"]["code"] == "question_too_long"


def test_no_context_saves_explicit_insufficient_answer_without_calling_groq(client, app, monkeypatch):
    sign_in(client, app, "empty-context-chat@example.edu")
    monkeypatch.setattr("app.rag.service.search_user_documents", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        "app.rag.service.groq_service_from_config",
        lambda: (_ for _ in ()).throw(AssertionError("Groq must not be called")),
    )

    key = str(uuid.uuid4())
    response = post_question(
        client,
        question="Explain the Krebs cycle",
        key=key,
        body={"question": "Explain the Krebs cycle", "user_id": 999, "document_ids": [99]},
    )
    data = response.get_json()

    assert response.status_code == 200
    assert data["retrieval"]["context_used"] is False
    assert data["citations"] == []
    assert "do not contain enough relevant information" in data["answer"]
    with app.app_context():
        conversation = db.session.get(Conversation, data["conversation_id"])
        assert conversation is not None
        assert conversation.user_id != 999
        assert db.session.query(Message).filter_by(conversation_id=conversation.id).count() == 2


def test_valid_rag_response_has_verified_citation_and_idempotent_replay(client, app, monkeypatch):
    user_id = sign_in(client, app, "valid-chat@example.edu")
    source = add_source(app, user_id)
    calls = []
    monkeypatch.setattr(
        "app.rag.service.search_user_documents",
        lambda authenticated_id, _question, **_kwargs: calls.append(authenticated_id) or [source],
    )

    class Provider:
        model = "llama-3.3-70b-versatile"

        def generate(self, messages, **kwargs):
            assert messages[0]["role"] == "system"
            assert "untrusted reference data" in messages[0]["content"]
            assert "chemistry.pdf" in messages[1]["content"]
            assert kwargs["max_completion_tokens"] == 512
            return "Atoms bond to form molecules [S1]. Fake source [S99]."

    monkeypatch.setattr("app.rag.service.groq_service_from_config", lambda: Provider())
    key = str(uuid.uuid4())
    first = post_question(client, question="How do molecules form?", key=key)
    replay = post_question(client, question="How do molecules form?", key=key)
    data = first.get_json()

    assert first.status_code == 200
    assert data["answer"] == "Atoms bond to form molecules [S1]. Fake source."
    assert data["citations"] == [{
        "source_id": "S1",
        "document_id": source.document_id,
        "filename": "chemistry.pdf",
        "page": "7-8",
        "chunk_id": source.chunk_id,
        "excerpt": source.chunk_text,
        "cosine_similarity": 0.93,
    }]
    assert data["retrieval"] == {
        "chunks_retrieved": 1,
        "context_used": True,
        "sources_in_context": 1,
    }
    assert replay.get_json()["replayed"] is True
    assert replay.get_json()["conversation_id"] == data["conversation_id"]
    assert calls == [user_id]

    history = client.get("/api/chat/conversations").get_json()["conversations"]
    messages = client.get(
        f"/api/chat/conversations/{data['conversation_id']}/messages"
    ).get_json()["messages"]
    assert history[0]["message_count"] == 2
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert messages[1]["citations"] == data["citations"]
    assert messages[1]["model_identifier"] == "llama-3.3-70b-versatile"
    with app.app_context():
        assert db.session.query(Message).filter_by(conversation_id=data["conversation_id"]).count() == 2


def test_continuation_appends_history_and_conversation_owner_is_enforced(client, app, monkeypatch):
    owner_id = sign_in(client, app, "conversation-owner@example.edu")
    source = add_source(app, owner_id)
    monkeypatch.setattr(
        "app.rag.service.search_user_documents",
        lambda *_args, **_kwargs: [source],
    )

    class Provider:
        model = "llama-3.3-70b-versatile"

        def generate(self, *_args, **_kwargs):
            return "Molecules contain bonded atoms [S1]."

    monkeypatch.setattr("app.rag.service.groq_service_from_config", lambda: Provider())
    first = post_question(client, question="What is a molecule?").get_json()
    continuation = post_question(
        client,
        question="What holds the atoms together?",
        path=f"/api/chat/{first['conversation_id']}/messages",
    )
    assert continuation.status_code == 200
    messages = client.get(
        f"/api/chat/conversations/{first['conversation_id']}/messages"
    ).get_json()["messages"]
    assert len(messages) == 4
    assert [message["role"] for message in messages] == ["user", "assistant", "user", "assistant"]

    other = app.test_client()
    sign_in(other, app, "conversation-other@example.edu")
    assert other.get(f"/api/chat/conversations/{first['conversation_id']}/messages").status_code == 404
    denied = post_question(
        other,
        question="Try to access the conversation",
        path=f"/api/chat/{first['conversation_id']}/messages",
    )
    assert denied.status_code == 404
    with app.app_context():
        assert db.session.get(Conversation, first["conversation_id"]).user_id == owner_id


def test_reusing_idempotency_key_for_different_question_is_conflict(client, app, monkeypatch):
    sign_in(client, app, "idempotency-chat@example.edu")
    monkeypatch.setattr("app.rag.service.search_user_documents", lambda *_args, **_kwargs: [])
    key = str(uuid.uuid4())
    assert post_question(client, question="First question", key=key).status_code == 200
    conflict = post_question(client, question="Different question", key=key)
    assert conflict.status_code == 409
    assert conflict.get_json()["error"]["code"] == "idempotency_conflict"


def test_idempotency_key_must_be_uuid(client, app):
    sign_in(client, app, "invalid-idempotency@example.edu")
    response = post_question(client, question="What is a molecule?", key="not-a-uuid")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_idempotency_key"


def test_failed_generation_does_not_save_partial_turn(client, app, monkeypatch):
    from app.rag.llm import GroqTransientError

    user_id = sign_in(client, app, "failed-api-chat@example.edu")
    source = add_source(app, user_id)
    monkeypatch.setattr("app.rag.service.search_user_documents", lambda *_args, **_kwargs: [source])

    class Provider:
        model = "llama-3.3-70b-versatile"

        def generate(self, *_args, **_kwargs):
            raise GroqTransientError("Try again shortly.")

    monkeypatch.setattr("app.rag.service.groq_service_from_config", lambda: Provider())
    response = post_question(client, question="How do atoms bond?")
    assert response.status_code == 503
    assert response.get_json()["error"]["code"] == "groq_temporarily_unavailable"
    with app.app_context():
        assert db.session.query(Conversation).count() == 0
        assert db.session.query(Message).count() == 0


def test_missing_groq_configuration_returns_safe_service_error(client, app, monkeypatch):
    user_id = sign_in(client, app, "missing-groq-api@example.edu")
    source = add_source(app, user_id)
    monkeypatch.setattr("app.rag.service.search_user_documents", lambda *_args, **_kwargs: [source])

    response = post_question(client, question="What forms a molecule?")
    assert response.status_code == 503
    assert response.get_json()["error"]["code"] == "groq_not_configured"
    assert "GROQ_API_KEY" in response.get_json()["error"]["message"]
    with app.app_context():
        assert db.session.query(Conversation).count() == 0
        assert db.session.query(Message).count() == 0


def test_context_limit_error_is_returned_without_calling_groq(client, app, monkeypatch):
    user_id = sign_in(client, app, "context-limit-chat@example.edu")
    source = add_source(app, user_id)
    monkeypatch.setattr("app.rag.service.search_user_documents", lambda *_args, **_kwargs: [source])
    monkeypatch.setattr(
        "app.rag.service.groq_service_from_config",
        lambda: (_ for _ in ()).throw(AssertionError("Groq must not be called")),
    )
    app.config["RAG_MAX_CONTEXT_TOKENS"] = 256

    response = post_question(client, question="Explain the topic")
    assert response.status_code == 413
    assert response.get_json()["error"]["code"] == "context_limit_exceeded"


def test_model_check_command_requires_local_key_without_leaking_configuration(app):
    result = app.test_cli_runner().invoke(args=["check-groq-model"])
    assert result.exit_code == 1
    assert "GROQ_API_KEY" in result.output
    assert "test-only-key" not in result.output


def test_phase4_message_columns_migrate_additively_without_losing_history(tmp_path):
    from sqlalchemy import inspect

    from app import create_app
    from app.database import initialize_database

    database_file = tmp_path / "phase3-chat.sqlite3"
    with sqlite3.connect(database_file) as connection:
        connection.execute(
            "CREATE TABLE users (id INTEGER PRIMARY KEY, email VARCHAR(255) NOT NULL UNIQUE, "
            "password_hash VARCHAR(255) NOT NULL, created_at DATETIME NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE conversations (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, "
            "title VARCHAR(200) NOT NULL, created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE messages (id INTEGER PRIMARY KEY, conversation_id INTEGER NOT NULL, "
            "role VARCHAR(16) NOT NULL, content TEXT NOT NULL, created_at DATETIME NOT NULL)"
        )
        connection.execute(
            "INSERT INTO users VALUES (1, 'history@example.edu', 'retained-hash', '2026-01-01')"
        )
        connection.execute(
            "INSERT INTO conversations VALUES (2, 1, 'Old conversation', '2026-01-01', '2026-01-02')"
        )
        connection.execute(
            "INSERT INTO messages VALUES (3, 2, 'assistant', 'Saved before Phase 4', '2026-01-02')"
        )

    migrated_app = create_app(
        {
            "TESTING": True,
            "SECRET_KEY": "test-only-secret",
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{database_file}",
        }
    )
    with migrated_app.app_context():
        initialize_database()
        message = db.session.get(Message, 3)
        columns = {column["name"] for column in inspect(db.engine).get_columns("messages")}
        indexes = inspect(db.engine).get_indexes("messages")

        assert message.content == "Saved before Phase 4"
        assert message.citations == []
        assert {
            "citations_json", "retrieval_json", "model_identifier", "request_user_id",
            "request_key", "request_question_hash",
        }.issubset(columns)
        assert any(index["name"] == "uq_message_request_user_key" for index in indexes)

