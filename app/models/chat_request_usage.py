"""Durable request reservations for idempotency and per-user spend limits."""

from datetime import datetime, timezone

from sqlalchemy import CheckConstraint, UniqueConstraint

from app.extensions import db


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ChatRequestUsage(db.Model):
    """One logical chat request and its bounded retry attempts."""

    __tablename__ = "chat_request_usage"
    __table_args__ = (
        UniqueConstraint("user_id", "request_key", name="uq_chat_usage_user_request"),
        CheckConstraint(
            "status IN ('in_progress', 'failed', 'completed')",
            name="ck_chat_usage_status",
        ),
        CheckConstraint("attempt_count BETWEEN 1 AND 3", name="ck_chat_usage_attempt_count"),
    )

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    request_key = db.Column(db.String(36), nullable=False)
    question_hash = db.Column(db.String(64), nullable=False)
    status = db.Column(db.String(16), nullable=False, default="in_progress", index=True)
    attempt_count = db.Column(db.Integer, nullable=False, default=1)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)
    last_attempt_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow, index=True)

    user = db.relationship("User")
