"""Owner-scoped conversation-history queries."""

from datetime import datetime, timezone

from sqlalchemy import select

from app.extensions import db
from app.models import Conversation, Message


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def list_user_conversations(user_id: int, *, limit: int = 100) -> list[Conversation]:
    return db.session.scalars(
        select(Conversation)
        .where(Conversation.user_id == user_id)
        .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
        .limit(limit)
    ).all()


def load_user_conversation(user_id: int, conversation_id: int) -> Conversation | None:
    return db.session.scalar(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        )
    )


def list_conversation_messages(conversation_id: int) -> list[Message]:
    return db.session.scalars(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at, Message.id)
    ).all()
