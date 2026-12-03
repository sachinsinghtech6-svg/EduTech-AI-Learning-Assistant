"""Shared, isolated fixtures for the EduTech test suite."""

import re

import pytest
from werkzeug.security import generate_password_hash

from app import create_app
from app.database import initialize_database
from app.extensions import db
from app.models import User

CSRF_INPUT = re.compile(r'<input type="hidden" name="csrf_token" value="([^"]+)"')


@pytest.fixture()
def app(tmp_path):
    database_file = tmp_path / "test.sqlite3"
    test_app = create_app(
        {
            "TESTING": True,
            "SECRET_KEY": "test-only-secret",
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{database_file}",
            "PRIVATE_UPLOAD_FOLDER": str(tmp_path / "private_uploads"),
            "PDF_CHUNK_SIZE": 200,
            "PDF_CHUNK_OVERLAP": 30,
            "PDF_PREVIEW_MAX_CHARS": 12000,
            "EMBEDDING_MODEL": "test-embedding-model",
            "EMBEDDING_BATCH_SIZE": 2,
            "FAISS_INDEX_DIR": str(tmp_path / "faiss_indexes"),
            "FAISS_TOP_K": 5,
            "FAISS_RELEVANCE_THRESHOLD": None,
            "FAISS_MAX_QUERY_CHARS": 2000,
            "GROQ_API_KEY": None,
            "GROQ_MODEL": "llama-3.3-70b-versatile",
            "GROQ_TIMEOUT_SECONDS": 1,
            "GROQ_MAX_RETRIES": 1,
            "RAG_TOP_K": 5,
            "RAG_RELEVANCE_THRESHOLD": None,
            "RAG_MAX_CONTEXT_TOKENS": 12000,
            "RAG_MAX_QUESTION_CHARS": 2000,
            "RAG_MAX_COMPLETION_TOKENS": 512,
            "MAX_UPLOAD_SIZE_MB": 15,
            "MAX_UPLOAD_BYTES": 15 * 1024 * 1024,
            "MAX_CONTENT_LENGTH": 16 * 1024 * 1024,
            "SESSION_COOKIE_SECURE": False,
            "WTF_CSRF_ENABLED": True,
        }
    )
    with test_app.app_context():
        initialize_database()

    yield test_app

    with test_app.app_context():
        db.session.remove()
        db.drop_all()


@pytest.fixture()
def client(app):
    return app.test_client()


def csrf_token(client, path: str) -> str:
    response = client.get(path)
    assert response.status_code == 200
    match = CSRF_INPUT.search(response.get_data(as_text=True))
    assert match, f"No CSRF input rendered by {path}"
    return match.group(1)


def post_form(client, path: str, data: dict, *, follow_redirects: bool = False):
    token = csrf_token(client, path)
    return client.post(
        path,
        data={**data, "csrf_token": token},
        follow_redirects=follow_redirects,
    )


def add_user(full_name: str, email: str, password: str = "secure-password-123") -> User:
    user = User(
        full_name=full_name,
        email=email,
        password_hash=generate_password_hash(password),
    )
    db.session.add(user)
    db.session.commit()
    return user
