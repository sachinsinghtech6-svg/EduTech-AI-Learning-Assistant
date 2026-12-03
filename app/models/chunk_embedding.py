"""Compact relational metadata linking a chunk to its per-user FAISS vector."""

from datetime import datetime

from app.extensions import db
from app.models.document import utcnow


class ChunkEmbedding(db.Model):
    """Index bookkeeping; embedding arrays themselves remain in FAISS files."""

    __tablename__ = "chunk_embeddings"
    __table_args__ = (
        db.UniqueConstraint("user_id", "faiss_vector_id", name="uq_user_faiss_vector"),
    )

    chunk_id = db.Column(
        db.String(36),
        db.ForeignKey("document_chunks.id", ondelete="CASCADE"),
        primary_key=True,
    )
    document_id = db.Column(
        db.Integer,
        db.ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    model_identifier = db.Column(db.String(255), nullable=False)
    embedding_dimension = db.Column(db.Integer, nullable=False)
    content_hash = db.Column(db.String(64), nullable=False)
    faiss_vector_id = db.Column(db.BigInteger, nullable=False)
    indexed_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)

    chunk = db.relationship("DocumentChunk", back_populates="embedding")
