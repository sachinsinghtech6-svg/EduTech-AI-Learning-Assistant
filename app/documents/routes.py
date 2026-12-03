"""Authenticated PDF upload, library, preview, and deletion routes."""

from __future__ import annotations

import logging
import unicodedata
from datetime import datetime, timezone
from uuid import uuid4

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    url_for,
)
from flask_login import current_user, login_required
from sqlalchemy import func, select
from werkzeug.exceptions import RequestEntityTooLarge

from app.documents.pdf_processing import PDFProcessingError, extract_pdf_pages, has_pdf_signature
from app.documents.storage import (
    PrivateStorageError,
    discard_quarantined,
    load_extracted_pages,
    quarantine_files,
    remove_private_files,
    restore_quarantined,
    save_extracted_pages,
    save_pdf,
)
from app.documents.text_chunking import chunk_pages
from app.extensions import db
from app.models import Document, DocumentChunk
from app.vectorstore.faiss_index import VectorIndexError, invalidate_user_index
from app.vectorstore.indexing import IndexingError, index_document
from app.vectorstore.runtime import index_directory_from_config

logger = logging.getLogger(__name__)
documents_bp = Blueprint("documents", __name__, url_prefix="/documents")


def _safe_display_filename(raw_filename: str) -> str:
    normalized = raw_filename.replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = "".join(
        character for character in normalized if unicodedata.category(character) != "Cc"
    ).strip()
    return (cleaned or "uploaded-document.pdf")[:255]


def _mark_processing_failed(document_id: int, message: str, storage_keys: list[str]) -> None:
    db.session.rollback()
    try:
        remove_private_files(storage_keys)
    except OSError:
        logger.error("Private-file cleanup failed for document id %s", document_id)

    document = db.session.get(Document, document_id)
    if document is None:
        return
    document.processing_status = "failed"
    document.processing_error = message[:1000]
    document.text_storage_key = None
    document.processed_at = None
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        logger.error("Could not persist failed status for document id %s", document_id)


def _upload_pdf():
    upload = request.files.get("pdf_file")
    if upload is None or not upload.filename:
        flash("Choose a PDF file to upload.", "warning")
        return redirect(url_for("documents.index"))

    original_filename = _safe_display_filename(upload.filename)
    if not original_filename.lower().endswith(".pdf"):
        flash("Only PDF files are supported.", "error")
        return redirect(url_for("documents.index"))

    max_upload_bytes = int(current_app.config.get("MAX_UPLOAD_BYTES", 15 * 1024 * 1024))
    pdf_bytes = upload.stream.read(max_upload_bytes + 1)
    if len(pdf_bytes) > max_upload_bytes:
        flash(
            f"The file is larger than the {current_app.config.get('MAX_UPLOAD_SIZE_MB', 15)} MB upload limit.",
            "error",
        )
        return redirect(url_for("documents.index"))
    if not pdf_bytes:
        flash("The selected PDF is empty.", "error")
        return redirect(url_for("documents.index"))
    if not has_pdf_signature(pdf_bytes):
        flash("The file does not contain a PDF signature. Choose a valid PDF.", "error")
        return redirect(url_for("documents.index"))

    server_filename = f"{uuid4().hex}.pdf"
    page_text_key = f"{uuid4().hex}.pages.json.gz"
    document = Document(
        user_id=current_user.id,
        stored_filename=server_filename,
        original_filename=original_filename,
        file_size=len(pdf_bytes),
        processing_status="processing",
    )
    db.session.add(document)
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        flash("The upload could not be started. Please try again.", "error")
        return redirect(url_for("documents.index"))

    document_id = document.id
    storage_keys = [server_filename, page_text_key]
    try:
        save_pdf(server_filename, pdf_bytes)
        extraction = extract_pdf_pages(
            pdf_bytes,
            max_pages=int(current_app.config.get("MAX_PDF_PAGES", 500)),
        )
        chunks = chunk_pages(
            document_id,
            extraction.pages,
            chunk_size=int(current_app.config.get("PDF_CHUNK_SIZE", 3000)),
            chunk_overlap=int(current_app.config.get("PDF_CHUNK_OVERLAP", 300)),
        )
        if not chunks:
            raise PDFProcessingError(
                "No selectable text was found. This PDF may be scanned; OCR is required "
                "before it can be used."
            )
        save_extracted_pages(page_text_key, extraction.pages)

        document.page_count = extraction.page_count
        document.document_title = extraction.title
        document.document_author = extraction.author
        document.text_storage_key = page_text_key
        document.processing_error = None
        document.processed_at = datetime.now(timezone.utc)
        document.processing_status = "completed"
        db.session.add_all(
            DocumentChunk(
                id=chunk.id,
                document_id=document_id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                start_page=chunk.start_page,
                end_page=chunk.end_page,
            )
            for chunk in chunks
        )
        db.session.commit()
    except PDFProcessingError as exc:
        message = str(exc)
        _mark_processing_failed(document_id, message, storage_keys)
        flash(message, "error")
        return redirect(url_for("documents.index"))
    except (PrivateStorageError, ValueError) as exc:
        message = str(exc) if isinstance(exc, PrivateStorageError) else (
            "The PDF could not be processed with the current chunking settings."
        )
        _mark_processing_failed(document_id, message, storage_keys)
        flash(message, "error")
        return redirect(url_for("documents.index"))
    except Exception:
        _mark_processing_failed(
            document_id,
            "Document processing failed. Try another PDF and upload again.",
            storage_keys,
        )
        flash("Document processing failed. Try another PDF and upload again.", "error")
        return redirect(url_for("documents.index"))

    flash(f"{original_filename} was uploaded and processed successfully.", "success")
    return redirect(url_for("documents.index"))


@documents_bp.route("/", methods=["GET", "POST"])
@login_required
def index():
    """Upload PDFs and show only the current student's document library."""
    if request.method == "POST":
        return _upload_pdf()

    documents = db.session.scalars(
        select(Document)
        .where(Document.user_id == current_user.id)
        .order_by(Document.upload_date.desc(), Document.id.desc())
    ).all()
    chunk_counts: dict[int, int] = {}
    if documents:
        rows = db.session.execute(
            select(DocumentChunk.document_id, func.count(DocumentChunk.id))
            .where(DocumentChunk.document_id.in_([document.id for document in documents]))
            .group_by(DocumentChunk.document_id)
        )
        chunk_counts = {document_id: count for document_id, count in rows}

    return render_template(
        "documents/index.html",
        documents=documents,
        chunk_counts=chunk_counts,
        max_upload_mb=current_app.config.get("MAX_UPLOAD_SIZE_MB", 15),
    )


@documents_bp.get("/<int:document_id>/preview")
@login_required
def preview(document_id: int):
    """Show one bounded page of extracted text after checking document ownership."""
    document = db.session.scalar(
        select(Document).where(
            Document.id == document_id,
            Document.user_id == current_user.id,
        )
    )
    if document is None:
        abort(404)
    if document.processing_status != "completed" or not document.text_storage_key:
        flash("Text preview is available after a document has been processed.", "warning")
        return redirect(url_for("documents.index"))

    try:
        pages = load_extracted_pages(document.text_storage_key)
    except PrivateStorageError:
        flash("The saved text preview is currently unavailable.", "error")
        return redirect(url_for("documents.index"))
    if not pages:
        flash("This document does not have any extracted pages to preview.", "warning")
        return redirect(url_for("documents.index"))

    page_number = request.args.get("page", 1, type=int)
    page_number = min(max(page_number or 1, 1), len(pages))
    page = pages[page_number - 1]
    page_text = str(page["text"])
    preview_limit = max(1, int(current_app.config.get("PDF_PREVIEW_MAX_CHARS", 12000)))
    truncated = len(page_text) > preview_limit
    if truncated:
        page_text = page_text[:preview_limit]

    return render_template(
        "documents/preview.html",
        document=document,
        page_number=page_number,
        page_count=len(pages),
        page_text=page_text,
        truncated=truncated,
    )


@documents_bp.post("/<int:document_id>/index")
@login_required
def index_for_search(document_id: int):
    """Index a processed, owned document without exposing index management."""
    document = db.session.scalar(
        select(Document).where(
            Document.id == document_id,
            Document.user_id == current_user.id,
        )
    )
    if document is None:
        abort(404)
    if document.processing_status != "completed":
        flash("Only successfully processed PDFs can be indexed.", "warning")
        return redirect(url_for("documents.index"))

    try:
        summary = index_document(current_user.id, document.id)
    except IndexingError as exc:
        flash(str(exc), "error")
    else:
        flash(
            f"Search index updated: {summary.indexed_chunks} new chunk(s), "
            f"{summary.unchanged_chunks} unchanged.",
            "success",
        )
    return redirect(url_for("documents.index"))


@documents_bp.post("/<int:document_id>/delete")
@login_required
def delete(document_id: int):
    """Delete an owned document and its private files with rollback recovery."""
    document = db.session.scalar(
        select(Document).where(
            Document.id == document_id,
            Document.user_id == current_user.id,
        )
    )
    if document is None:
        abort(404)

    storage_keys = [document.stored_filename, document.text_storage_key]
    try:
        moves = quarantine_files(storage_keys)
    except PrivateStorageError as exc:
        flash(str(exc), "error")
        return redirect(url_for("documents.index"))

    try:
        db.session.delete(document)
        remaining_documents = db.session.scalars(
            select(Document).where(
                Document.user_id == current_user.id,
                Document.id != document_id,
                Document.processing_status == "completed",
            )
        ).all()
        for remaining in remaining_documents:
            remaining.indexing_status = "pending"
            remaining.indexing_error = None
            remaining.indexed_at = None
        db.session.commit()
    except Exception:
        db.session.rollback()
        if restore_quarantined(moves):
            flash("The document could not be deleted. Your library was left unchanged.", "error")
        else:
            flash(
                "The document record was kept, but private file restoration is incomplete. "
                "Please contact support for recovery.",
                "error",
            )
        return redirect(url_for("documents.index"))

    files_removed = discard_quarantined(moves)
    index_invalidated = _invalidate_deleted_document_index(current_user.id)
    if not files_removed:
        flash(
            "The document was removed from your library, but private file cleanup is still pending.",
            "warning",
        )
    elif index_invalidated:
        flash(
            "The document and its extracted chunks were deleted. The search index will be rebuilt "
            "from your remaining documents the next time you search.",
            "success",
        )
    else:
        flash("The document and its extracted chunks were deleted.", "success")
    return redirect(url_for("documents.index"))


def _invalidate_deleted_document_index(user_id: int) -> bool:
    try:
        invalidate_user_index(index_directory_from_config(), user_id)
        return True
    except (OSError, ValueError, VectorIndexError):
        logger.error("FAISS index invalidation failed for user id %s", user_id)
        return False


@documents_bp.app_errorhandler(RequestEntityTooLarge)
def upload_too_large(_error):
    flash(
        f"The upload exceeds the {current_app.config.get('MAX_UPLOAD_SIZE_MB', 15)} MB request limit.",
        "error",
    )
    return redirect(url_for("documents.index"))
