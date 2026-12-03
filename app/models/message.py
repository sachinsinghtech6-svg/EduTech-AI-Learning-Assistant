"""Message record for future conversation history."""

from datetime import datetime, timezone
import json

from sqlalchemy import CheckConstraint
from sqlalchemy.orm import validates

from app.extensions import db


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Message(db.Model):
    """A user, assistant, or system message within a conversation."""

    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint(
            "role IN ('user', 'assistant', 'system')", name="ck_messages_valid_role"
        ),
        db.UniqueConstraint(
            "request_user_id", "request_key", name="uq_message_request_user_key"
        ),
    )

    id = db.Column(db.Integer, primary_key=True)
    conversation_id = db.Column(
        db.Integer,
        db.ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role = db.Column(db.String(16), nullable=False)
    content = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow, index=True)
    citations_json = db.Column(db.Text, nullable=True)
    retrieval_json = db.Column(db.Text, nullable=True)
    model_identifier = db.Column(db.String(255), nullable=True)
    request_user_id = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=True
    )
    request_key = db.Column(db.String(36), nullable=True)
    request_question_hash = db.Column(db.String(64), nullable=True)

    conversation = db.relationship("Conversation", back_populates="messages")

    @validates("role")
    def validate_role(self, _key: str, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"user", "assistant", "system"}:
            raise ValueError("Message role must be user, assistant, or system.")
        return normalized

    @property
    def citations(self) -> list[dict]:
        """Return persisted citations as safe JSON data."""
        if not self.citations_json:
            return []
        try:
            value = json.loads(self.citations_json)
        except (TypeError, json.JSONDecodeError):
            return []
        return value if isinstance(value, list) else []

    @property
    def retrieval(self) -> dict:
        """Return persisted retrieval metadata as safe JSON data."""
        if not self.retrieval_json:
            return {"chunks_retrieved": 0, "context_used": False}
        try:
            value = json.loads(self.retrieval_json)
        except (TypeError, json.JSONDecodeError):
            return {"chunks_retrieved": 0, "context_used": False}
        if isinstance(value, dict):
            return value
        return {"chunks_retrieved": 0, "context_used": False}
