"""Private uploaded document metadata and processing state."""

from datetime import datetime, timezone

from sqlalchemy.orm import synonym, validates

from app.extensions import db


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Document(db.Model):
    """An uploaded document owned by one student."""

    __tablename__ = "documents"
    PROCESSING_STATES = frozenset({"uploaded", "processing", "completed", "failed"})
    INDEXING_STATES = frozenset({"pending", "processing", "completed", "failed"})

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    filename = db.Column(db.String(255), nullable=False)
    original_filename = db.Column(db.String(255), nullable=False)
    upload_date = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow, index=True)
    file_size = db.Column(db.Integer, nullable=True)
    page_count = db.Column(db.Integer, nullable=True)
    document_title = db.Column(db.String(500), nullable=True)
    document_author = db.Column(db.String(255), nullable=True)
    text_storage_key = db.Column(db.String(255), nullable=True)
    processing_status = db.Column(db.String(32), nullable=False, default="uploaded")
    processing_error = db.Column(db.Text, nullable=True)
    processed_at = db.Column(db.DateTime(timezone=True), nullable=True)
    indexing_status = db.Column(db.String(32), nullable=False, default="pending")
    indexing_error = db.Column(db.Text, nullable=True)
    indexed_at = db.Column(db.DateTime(timezone=True), nullable=True)

    # Keep Phase 1 column names working while exposing the Phase 2 terminology.
    stored_filename = synonym("filename")
    uploaded_at = synonym("upload_date")

    user = db.relationship("User", back_populates="documents")
    chunks = db.relationship(
        "DocumentChunk",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="DocumentChunk.chunk_index",
    )

    @validates("processing_status")
    def validate_processing_status(self, _key: str, value: str) -> str:
        if value not in self.PROCESSING_STATES:
            raise ValueError("processing_status must be uploaded, processing, completed, or failed")
        return value

    @validates("indexing_status")
    def validate_indexing_status(self, _key: str, value: str) -> str:
        if value not in self.INDEXING_STATES:
            raise ValueError("indexing_status must be pending, processing, completed, or failed")
        return value
