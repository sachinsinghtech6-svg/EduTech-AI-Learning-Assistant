"""Authentication, ownership, and CSRF coverage for indexing and search views."""

from app.extensions import db
from app.models import Document, User
from app.rag.retrieval import SearchResult
from app.vectorstore.indexing import IndexingSummary
from tests.conftest import add_user, csrf_token, post_form


def sign_in(client, app, email: str) -> int:
    with app.app_context():
        user = add_user("Student", email)
        user_id = user.id
    response = post_form(
        client,
        "/auth/login",
        {"email": email, "password": "secure-password-123"},
    )
    assert response.status_code == 302
    return user_id


def add_processed_document(app, user_id: int, filename="Course.pdf") -> int:
    with app.app_context():
        document = Document(
            user_id=user_id,
            filename="server-generated.pdf",
            original_filename=filename,
            processing_status="completed",
            indexing_status="pending",
        )
        db.session.add(document)
        db.session.commit()
        return document.id


def test_search_route_requires_login_and_handles_empty_user(client, app):
    user_id = sign_in(client, app, "empty-search@example.edu")
    anonymous = app.test_client()
    assert anonymous.get("/search/").status_code == 302

    response = post_form(client, "/search/", {"query": "biology notes"}, follow_redirects=True)

    assert response.status_code == 200
    assert b"No relevant passages found" in response.data
    with app.app_context():
        assert db.session.get(User, user_id) is not None


def test_search_route_uses_authenticated_user_and_escapes_returned_text(client, app, monkeypatch):
    user_id = sign_in(client, app, "route-search@example.edu")
    called = {}

    def fake_search(authenticated_user_id, query, **kwargs):
        called.update(user_id=authenticated_user_id, query=query, kwargs=kwargs)
        return [
            SearchResult(
                chunk_id="test-chunk",
                document_id=1,
                document_filename="notes.pdf",
                start_page=2,
                end_page=2,
                chunk_text="<script>alert('unsafe')</script> biology",
                cosine_similarity=0.91,
                model_identifier="test-model",
            )
        ]

    monkeypatch.setattr("app.rag.routes.search_user_documents", fake_search)
    response = post_form(
        client,
        "/search/",
        {"query": "biology", "user_id": "99999"},
        follow_redirects=True,
    )
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert called["user_id"] == user_id
    assert called["query"] == "biology"
    assert "99999" not in str(called)
    assert "0.910" in html
    assert "&lt;script&gt;" in html
    assert "<script>alert" not in html


def test_index_route_is_csrf_protected_and_document_owner_scoped(client, app, monkeypatch):
    owner_id = sign_in(client, app, "index-owner@example.edu")
    document_id = add_processed_document(app, owner_id)
    calls = []

    def fake_index(authenticated_user_id, selected_document_id):
        calls.append((authenticated_user_id, selected_document_id))
        return IndexingSummary(1, 3, 0, 0, False)

    monkeypatch.setattr("app.documents.routes.index_document", fake_index)
    missing_csrf = client.post(f"/documents/{document_id}/index")
    response = client.post(
        f"/documents/{document_id}/index",
        data={"csrf_token": csrf_token(client, "/documents/")},
        follow_redirects=True,
    )

    assert missing_csrf.status_code == 400
    assert response.status_code == 200
    assert calls == [(owner_id, document_id)]
    assert b"3 new chunk(s)" in response.data

    other = app.test_client()
    other_id = sign_in(other, app, "index-other@example.edu")
    denied = other.post(
        f"/documents/{document_id}/index",
        data={"csrf_token": csrf_token(other, "/documents/")},
    )
    assert other_id != owner_id
    assert denied.status_code == 404
    assert calls == [(owner_id, document_id)]


def test_index_and_rebuild_commands_are_registered(app):
    runner = app.test_cli_runner()

    index_result = runner.invoke(args=["index-documents", "--help"])
    rebuild_result = runner.invoke(args=["rebuild-faiss-index", "--help"])

    assert index_result.exit_code == 0
    assert "--user-id" in index_result.output
    assert rebuild_result.exit_code == 0
    assert "--user-id" in rebuild_result.output
