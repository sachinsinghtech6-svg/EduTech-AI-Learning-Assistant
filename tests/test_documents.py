"""PDF ingestion, ownership, preview, chunking, and cleanup coverage."""

from __future__ import annotations

from io import BytesIO

import pymupdf
import pytest

from app.documents.text_chunking import chunk_pages
from app.extensions import db
from app.models import Document, DocumentChunk
from tests.conftest import add_user, csrf_token, post_form


def make_pdf(page_texts: list[str], *, title: str = "", author: str = "") -> bytes:
    pdf = pymupdf.open()
    for text in page_texts:
        page = pdf.new_page()
        if text:
            page.insert_textbox(
                pymupdf.Rect(45, 45, 550, 745),
                text,
                fontsize=10,
                lineheight=1.15,
            )
    if title or author:
        pdf.set_metadata({"title": title, "author": author})
    data = pdf.tobytes()
    pdf.close()
    return data


def signed_in_client(client, app, email: str = "student@example.edu") -> None:
    with app.app_context():
        add_user("Avery Student", email)
    response = post_form(
        client,
        "/auth/login",
        {"email": email, "password": "secure-password-123"},
    )
    assert response.status_code == 302


def upload_pdf(client, data: bytes, filename: str = "Study Notes.pdf", *, follow=True):
    return post_form(
        client,
        "/documents/",
        {"pdf_file": (BytesIO(data), filename)},
        follow_redirects=follow,
    )


def test_valid_pdf_is_verified_even_when_browser_mime_is_not_pdf(client, app):
    signed_in_client(client, app)
    pdf_bytes = make_pdf(["Real PDF structure is checked independently of browser MIME."])
    response = post_form(
        client,
        "/documents/",
        {"pdf_file": (BytesIO(pdf_bytes), "mime-mismatch.pdf", "text/plain")},
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"uploaded and processed successfully" in response.data
    assert get_document(app, "mime-mismatch.pdf").processing_status == "completed"


def get_document(app, original_filename: str = "Study Notes.pdf") -> Document:
    with app.app_context():
        document = db.session.scalar(
            db.select(Document).where(Document.original_filename == original_filename)
        )
        assert document is not None
        # Return the primary key only through the detached instance; callers use id.
        db.session.expunge(document)
        return document


def test_successful_pdf_upload_extracts_and_persists_chunks(client, app):
    signed_in_client(client, app)
    pdf_bytes = make_pdf(["Photosynthesis converts light energy into chemical energy in plants."])

    response = upload_pdf(client, pdf_bytes)

    assert response.status_code == 200
    assert b"uploaded and processed successfully" in response.data
    with app.app_context():
        document = db.session.scalar(db.select(Document))
        assert document.processing_status == "completed"
        assert document.file_size == len(pdf_bytes)
        assert document.page_count == 1
        assert document.stored_filename != document.original_filename
        assert document.stored_filename.endswith(".pdf")
        assert document.text_storage_key.endswith(".pages.json.gz")
        assert db.session.scalar(db.select(db.func.count(DocumentChunk.id))) >= 1
        root = app.config["PRIVATE_UPLOAD_FOLDER"]
        assert (app.config["PRIVATE_UPLOAD_FOLDER"] + "/" + document.stored_filename)
        assert __import__("pathlib").Path(root, document.stored_filename).is_file()
        assert not __import__("pathlib").Path(app.static_folder, document.stored_filename).exists()


@pytest.mark.parametrize(
    ("filename", "payload", "message"),
    [
        ("notes.txt", b"plain text, not a PDF", b"Only PDF files are supported"),
        ("notes.pdf", b"not really a PDF", b"PDF signature"),
    ],
)
def test_non_pdf_uploads_are_rejected(client, app, filename, payload, message):
    signed_in_client(client, app)

    response = upload_pdf(client, payload, filename)

    assert response.status_code == 200
    assert message in response.data
    with app.app_context():
        assert db.session.scalar(db.select(db.func.count(Document.id))) == 0


def test_empty_file_is_rejected(client, app):
    signed_in_client(client, app)

    response = upload_pdf(client, b"", "empty.pdf")

    assert response.status_code == 200
    assert b"selected PDF is empty" in response.data
    with app.app_context():
        assert db.session.scalar(db.select(db.func.count(Document.id))) == 0


def test_oversized_file_is_rejected_before_pdf_parsing(client, app):
    signed_in_client(client, app)
    app.config.update(MAX_UPLOAD_BYTES=100, MAX_UPLOAD_SIZE_MB=1, MAX_CONTENT_LENGTH=4096)

    response = upload_pdf(client, b"%PDF-" + b"x" * 200, "large.pdf")

    assert response.status_code == 200
    assert b"larger than the 1 MB upload limit" in response.data
    with app.app_context():
        assert db.session.scalar(db.select(db.func.count(Document.id))) == 0


def test_corrupt_pdf_is_failed_and_private_files_are_cleaned(client, app):
    signed_in_client(client, app)

    response = upload_pdf(client, b"%PDF-1.7\nnot a real PDF structure", "corrupt.pdf")

    assert response.status_code == 200
    assert b"could not be opened" in response.data or b"contains no pages" in response.data
    document = get_document(app, "corrupt.pdf")
    assert document.processing_status == "failed"
    assert document.processing_error
    from pathlib import Path

    root = Path(app.config["PRIVATE_UPLOAD_FOLDER"])
    assert list(root.iterdir()) == []


def test_pdf_without_extractable_text_is_marked_ocr_required(client, app):
    signed_in_client(client, app)

    response = upload_pdf(client, make_pdf([""]), "scanned.pdf")

    assert response.status_code == 200
    assert b"OCR is required" in response.data
    document = get_document(app, "scanned.pdf")
    assert document.processing_status == "failed"
    assert "OCR is required" in document.processing_error


def test_pdf_page_limit_is_checked_before_chunking(client, app):
    signed_in_client(client, app)
    app.config["MAX_PDF_PAGES"] = 1

    response = upload_pdf(
        client,
        make_pdf(["Page one text.", "Page two text."]),
        "too-many-pages.pdf",
    )

    assert response.status_code == 200
    assert b"the limit is 1" in response.data
    document = get_document(app, "too-many-pages.pdf")
    assert document.processing_status == "failed"
    assert document.page_count is None


def test_encrypted_pdf_is_rejected_with_password_message(client, app):
    signed_in_client(client, app)
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((50, 50), "Password-protected course material.")
    encrypted_pdf = pdf.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner-password",
        user_pw="student-password",
    )
    pdf.close()

    response = upload_pdf(client, encrypted_pdf, "encrypted.pdf")

    assert response.status_code == 200
    assert b"password-protected" in response.data
    assert get_document(app, "encrypted.pdf").processing_status == "failed"


def test_page_count_title_author_and_page_text_are_saved(client, app):
    signed_in_client(client, app)
    pdf_bytes = make_pdf(
        [
            "First page discusses Newton's laws of motion and force.",
            "Second page explains momentum and conservation of energy.",
        ],
        title="Physics Foundations",
        author="A. Student",
    )

    upload_pdf(client, pdf_bytes, "physics.pdf")

    document = get_document(app, "physics.pdf")
    assert document.page_count == 2
    assert document.document_title == "Physics Foundations"
    assert document.document_author == "A. Student"
    with app.app_context():
        chunks = db.session.scalars(
            db.select(DocumentChunk)
            .where(DocumentChunk.document_id == document.id)
            .order_by(DocumentChunk.chunk_index)
        ).all()
        assert chunks
        assert {chunk.start_page for chunk in chunks} == {1, 2}
        assert all(chunk.start_page == chunk.end_page for chunk in chunks)


def test_chunks_are_ordered_page_aware_and_have_stable_identifiers():
    page_text = " ".join(f"biology concept {index}" for index in range(90))
    pages = [
        {"page_number": 1, "text": page_text},
        {"page_number": 2, "text": f"Second page. {page_text}"},
    ]

    chunks = chunk_pages(55, pages, chunk_size=150, chunk_overlap=20)
    repeated = chunk_pages(55, pages, chunk_size=150, chunk_overlap=20)

    assert len(chunks) > 2
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert [chunk.id for chunk in chunks] == [chunk.id for chunk in repeated]
    assert all(chunk.content.strip() for chunk in chunks)
    assert {chunk.start_page for chunk in chunks} == {1, 2}
    assert all(chunk.start_page == chunk.end_page for chunk in chunks)


def test_preview_requires_authentication_and_pages_are_paginated(client, app):
    signed_in_client(client, app)
    upload_pdf(
        client,
        make_pdf(["This page contains a readable explanation of cellular respiration.",
                  "This second page describes the stages of the process."]),
        "cells.pdf",
    )
    document = get_document(app, "cells.pdf")

    page_one = client.get(f"/documents/{document.id}/preview")
    page_two = client.get(f"/documents/{document.id}/preview?page=2")
    logged_out = app.test_client().get(f"/documents/{document.id}/preview")

    assert page_one.status_code == 200
    assert b"Page 1 of 2" in page_one.data
    assert b"cellular respiration" in page_one.data
    assert page_two.status_code == 200
    assert b"Page 2 of 2" in page_two.data
    assert b"stages of the process" in page_two.data
    assert logged_out.status_code == 302


def test_preview_escapes_extracted_html(client, app):
    signed_in_client(client, app)
    upload_pdf(client, make_pdf(["<script>alert('unsafe')</script> biology notes"]), "safe.pdf")
    document = get_document(app, "safe.pdf")

    response = client.get(f"/documents/{document.id}/preview")

    assert response.status_code == 200
    assert b"&lt;script&gt;" in response.data
    assert b"<script>alert" not in response.data


def test_other_student_cannot_preview_or_delete_document(client, app):
    signed_in_client(client, app, "owner@example.edu")
    upload_pdf(client, make_pdf(["Owner private course notes remain private."]), "owner.pdf")
    document = get_document(app, "owner.pdf")
    owner_storage_key = document.stored_filename

    other_client = app.test_client()
    with app.app_context():
        add_user("Jordan Student", "other@example.edu")
    post_form(
        other_client,
        "/auth/login",
        {"email": "other@example.edu", "password": "secure-password-123"},
    )

    preview_response = other_client.get(f"/documents/{document.id}/preview")
    delete_response = other_client.post(
        f"/documents/{document.id}/delete",
        data={"csrf_token": csrf_token(other_client, "/documents/")},
    )

    assert preview_response.status_code == 404
    assert delete_response.status_code == 404
    with app.app_context():
        assert db.session.get(Document, document.id) is not None
    from pathlib import Path

    assert Path(app.config["PRIVATE_UPLOAD_FOLDER"], owner_storage_key).is_file()


def test_document_delete_removes_database_chunks_and_private_files(client, app):
    signed_in_client(client, app)
    upload_pdf(client, make_pdf(["Delete safely after reviewing these study notes."]), "delete.pdf")
    document = get_document(app, "delete.pdf")
    storage_keys = [document.stored_filename, document.text_storage_key]
    from pathlib import Path

    root = Path(app.config["PRIVATE_UPLOAD_FOLDER"])
    assert all((root / key).is_file() for key in storage_keys)

    response = client.post(
        f"/documents/{document.id}/delete",
        data={"csrf_token": csrf_token(client, "/documents/")},
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"document and its extracted chunks were deleted" in response.data
    with app.app_context():
        assert db.session.get(Document, document.id) is None
        assert db.session.scalar(db.select(db.func.count(DocumentChunk.id))) == 0
    assert all(not (root / key).exists() for key in storage_keys)


def test_document_delete_invalidates_its_users_faiss_bundle(client, app):
    from app.vectorstore.faiss_index import FaissIndexManager, VectorRecord
    from app.vectorstore.indexing import content_hash
    import numpy as np

    signed_in_client(client, app)
    upload_pdf(client, make_pdf(["Delete this indexed biology course document."]), "indexed.pdf")
    document = get_document(app, "indexed.pdf")
    manager = FaissIndexManager(app.config["FAISS_INDEX_DIR"], "test-model", 3)
    snapshot = manager.empty_snapshot()
    snapshot.index.add_with_ids(
        np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
        np.asarray([123], dtype=np.int64),
    )
    snapshot.vectors = {
        123: VectorRecord(123, "test-chunk", document.id, content_hash("biology"))
    }
    manager.save(document.user_id, snapshot)

    response = client.post(
        f"/documents/{document.id}/delete",
        data={"csrf_token": csrf_token(client, "/documents/")},
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"search index will be rebuilt" in response.data
    assert not manager.bundle_path(document.user_id).exists()


def test_failed_database_delete_restores_private_files_and_records(client, app, monkeypatch):
    signed_in_client(client, app)
    upload_pdf(client, make_pdf(["Files should be restored when deletion cannot commit."]), "rollback.pdf")
    document = get_document(app, "rollback.pdf")
    from pathlib import Path

    root = Path(app.config["PRIVATE_UPLOAD_FOLDER"])
    storage_keys = [document.stored_filename, document.text_storage_key]

    def fail_commit():
        raise RuntimeError("simulated database commit failure")

    monkeypatch.setattr(db.session, "commit", fail_commit)
    response = client.post(
        f"/documents/{document.id}/delete",
        data={"csrf_token": csrf_token(client, "/documents/")},
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"library was left unchanged" in response.data
    with app.app_context():
        assert db.session.get(Document, document.id) is not None
    assert all((root / key).is_file() for key in storage_keys)


def test_private_storage_rejects_traversal_keys(app):
    from app.documents.storage import PrivateStorageError, private_file_path

    with app.app_context(), pytest.raises(PrivateStorageError):
        private_file_path("../outside.pdf")


def test_upload_and_delete_forms_require_csrf(client, app):
    signed_in_client(client, app)

    upload_response = client.post(
        "/documents/",
        data={"pdf_file": (BytesIO(make_pdf(["Some valid text for a CSRF test."])), "notes.pdf")},
    )

    assert upload_response.status_code == 400
    assert b"form has expired or could not be verified" in upload_response.data


def test_dashboard_and_documents_page_display_actual_upload_data(client, app):
    signed_in_client(client, app)
    upload_pdf(client, make_pdf(["Dashboard should show a real uploaded study document."]), "dashboard.pdf")

    dashboard = client.get("/dashboard/")
    library = client.get("/documents/")

    assert dashboard.status_code == 200
    assert b"dashboard.pdf" in dashboard.data
    assert b"1 pages" in dashboard.data
    assert library.status_code == 200
    assert b"Completed" in library.data
    assert b"1 chunks" in library.data


def test_failed_processing_records_status_without_leaving_chunks(client, app):
    signed_in_client(client, app)

    response = upload_pdf(client, make_pdf([""]), "image-only.pdf")

    assert response.status_code == 200
    document = get_document(app, "image-only.pdf")
    with app.app_context():
        assert db.session.scalar(
            db.select(db.func.count(DocumentChunk.id)).where(
                DocumentChunk.document_id == document.id
            )
        ) == 0
    assert document.processing_status == "failed"


def test_upload_and_preview_route_ownership_isolated_across_users(client, app):
    signed_in_client(client, app, "one@example.edu")
    upload_pdf(client, make_pdf(["First student's unique lesson material."]), "first.pdf")
    first_doc = get_document(app, "first.pdf")

    other = app.test_client()
    with app.app_context():
        add_user("Second Student", "two@example.edu")
    post_form(other, "/auth/login", {"email": "two@example.edu", "password": "secure-password-123"})

    library = other.get("/documents/")
    dashboard = other.get("/dashboard/")

    assert b"first.pdf" not in library.data
    assert b"First student's unique lesson material" not in dashboard.data
    assert other.get(f"/documents/{first_doc.id}/preview").status_code == 404


def test_phase1_document_row_survives_in_place_schema_upgrade(tmp_path):
    import sqlite3

    from app import create_app
    from app.database import initialize_database

    database_file = tmp_path / "phase1.sqlite3"
    with sqlite3.connect(database_file) as connection:
        connection.execute(
            "CREATE TABLE users ("
            "id INTEGER PRIMARY KEY, full_name VARCHAR(120) NOT NULL, "
            "email VARCHAR(255) NOT NULL UNIQUE, password_hash VARCHAR(255) NOT NULL, "
            "created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE documents ("
            "id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, filename VARCHAR(255) NOT NULL, "
            "original_filename VARCHAR(255) NOT NULL, upload_date DATETIME NOT NULL, "
            "page_count INTEGER, processing_status VARCHAR(32) NOT NULL, "
            "FOREIGN KEY(user_id) REFERENCES users(id))"
        )
        connection.execute(
            "INSERT INTO users VALUES (?, ?, ?, ?, ?, ?)",
            (7, "Avery Student", "avery@example.edu", "existing-hash", "2025-01-01", "2025-01-01"),
        )
        connection.execute(
            "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?)",
            (12, 7, "old-server-key.pdf", "Old Notes.pdf", "2025-01-02", 3, "pending"),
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
        document = db.session.get(Document, 12)
        assert document.user_id == 7
        assert document.filename == "old-server-key.pdf"
        assert document.original_filename == "Old Notes.pdf"
        assert document.processing_status == "uploaded"
        assert document.file_size is None
        assert document.document_title is None
        assert document.indexing_status == "pending"
        assert db.session.scalar(db.select(db.func.count(DocumentChunk.id))) == 0

