"""Mocked end-to-end student flow across upload, FAISS, RAG, history, and deletion."""

from io import BytesIO
from uuid import uuid4

import numpy as np
import pymupdf

from app.extensions import db
from app.models import ChunkEmbedding, Conversation, Document, DocumentChunk, Message, User
from app.rag.retrieval import search_user_documents
from app.vectorstore.faiss_index import FaissIndexManager
from tests.conftest import csrf_token, post_form


class LocalTestEmbedder:
    model_name = "edutech-e2e-deterministic"
    dimension = 3
    batch_size = 8

    @staticmethod
    def _vector(text: str) -> np.ndarray:
        normalized = text.casefold()
        if any(token in normalized for token in ("photosynthesis", "chlorophyll", "light energy")):
            return np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
        return np.asarray([0.0, 1.0, 0.0], dtype=np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vectors = np.vstack([self._vector(text) for text in texts]).astype(np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def embed_query(self, query: str) -> np.ndarray:
        vector = self._vector(query)
        return vector / np.linalg.norm(vector)


class MockGroq:
    model = "llama-3.3-70b-versatile"

    def __init__(self):
        self.calls = 0

    def generate(self, messages, **_kwargs):
        self.calls += 1
        assert "Photosynthesis uses light energy" in messages[1]["content"]
        return "Photosynthesis uses light energy to support sugar production [S1]."


def make_pdf() -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_textbox(
        pymupdf.Rect(45, 45, 550, 745),
        "Photosynthesis uses light energy. Chlorophyll absorbs light in plant cells.",
        fontsize=12,
    )
    payload = document.tobytes()
    document.close()
    return payload


def test_student_can_upload_index_ask_reopen_and_delete_without_external_services(
    client, app, monkeypatch
):
    embedder = LocalTestEmbedder()
    manager = FaissIndexManager(
        app.config["FAISS_INDEX_DIR"], embedder.model_name, embedder.dimension
    )
    provider = MockGroq()
    monkeypatch.setattr(
        "app.vectorstore.indexing.embedding_service_from_config", lambda: embedder
    )
    monkeypatch.setattr(
        "app.vectorstore.indexing.index_manager_from_config", lambda _embedder: manager
    )
    monkeypatch.setattr(
        "app.rag.retrieval.embedding_service_from_config", lambda: embedder
    )
    monkeypatch.setattr(
        "app.rag.retrieval.index_manager_from_config", lambda _embedder: manager
    )
    monkeypatch.setattr("app.rag.service.groq_service_from_config", lambda: provider)

    registration = post_form(client, "/auth/register", {
        "full_name": "Integration Student",
        "email": "integration-student@example.edu",
        "password": "secure-password-123",
        "confirm_password": "secure-password-123",
    })
    assert registration.status_code == 302
    assert client.get("/dashboard/").status_code == 200

    logout_token = csrf_token(client, "/dashboard/")
    logout = client.post("/auth/logout", data={"csrf_token": logout_token})
    assert logout.status_code == 302
    login = post_form(client, "/auth/login", {
        "email": "integration-student@example.edu",
        "password": "secure-password-123",
    })
    assert login.status_code == 302

    upload = post_form(client, "/documents/", {
        "pdf_file": (BytesIO(make_pdf()), "photosynthesis.pdf"),
    })
    assert upload.status_code == 302
    with app.app_context():
        user_id = db.session.scalar(
            db.select(User.id).where(User.email == "integration-student@example.edu")
        )
        document = db.session.scalar(
            db.select(Document).where(Document.user_id == user_id)
        )
        document_id = document.id
        assert document.processing_status == "completed"
        assert db.session.scalar(
            db.select(db.func.count(DocumentChunk.id)).where(
                DocumentChunk.document_id == document_id
            )
        ) > 0

    index_token = csrf_token(client, "/documents/")
    indexed = client.post(
        f"/documents/{document_id}/index", data={"csrf_token": index_token}
    )
    assert indexed.status_code == 302
    with app.app_context():
        document = db.session.get(Document, document_id)
        assert document.indexing_status == "completed"
        assert manager.load(user_id).index.ntotal > 0

    restarted_manager = FaissIndexManager(
        app.config["FAISS_INDEX_DIR"], embedder.model_name, embedder.dimension
    )
    assert restarted_manager.load(user_id).index.ntotal > 0

    token = client.get("/api/chat/csrf-token").get_json()["csrf_token"]
    turn = client.post(
        "/api/chat/",
        json={"question": "How does photosynthesis use light energy?"},
        headers={
            "X-CSRFToken": token,
            "Idempotency-Key": str(uuid4()),
        },
    )
    assert turn.status_code == 200
    payload = turn.get_json()
    assert payload["retrieval"]["context_used"] is True
    assert payload["citations"][0]["filename"] == "photosynthesis.pdf"
    assert payload["citations"][0]["page"] == 1
    assert provider.calls == 1

    history = client.get(
        f"/api/chat/conversations/{payload['conversation_id']}/messages"
    )
    assert history.status_code == 200
    assert [item["role"] for item in history.get_json()["messages"]] == ["user", "assistant"]

    delete_token = csrf_token(client, "/documents/")
    deleted = client.post(
        f"/documents/{document_id}/delete", data={"csrf_token": delete_token}
    )
    assert deleted.status_code == 302
    with app.app_context():
        assert db.session.get(Document, document_id) is None
        assert db.session.scalar(db.select(db.func.count(DocumentChunk.id))) == 0
        assert db.session.scalar(db.select(db.func.count(ChunkEmbedding.chunk_id))) == 0
        assert db.session.scalar(db.select(db.func.count(Conversation.id))) == 1
        assert db.session.scalar(db.select(db.func.count(Message.id))) == 2
        assert search_user_documents(user_id, "photosynthesis") == []

    logout_token = csrf_token(client, "/dashboard/")
    client.post("/auth/logout", data={"csrf_token": logout_token})
    assert client.get("/dashboard/").status_code == 302
