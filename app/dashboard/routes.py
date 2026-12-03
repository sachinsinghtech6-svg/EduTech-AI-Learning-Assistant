"""Authenticated student dashboard."""

from flask import Blueprint, render_template
from flask_login import current_user, login_required
from sqlalchemy import func, select

from app.extensions import db
from app.models import Conversation, Document, Message

dashboard_bp = Blueprint("dashboard", __name__, url_prefix="/dashboard")


@dashboard_bp.get("/")
@login_required
def index():
    """Show only the signed-in student's data and aggregate statistics."""
    user_id = current_user.id

    document_count = db.session.scalar(
        select(func.count(Document.id)).where(Document.user_id == user_id)
    ) or 0
    conversation_count = db.session.scalar(
        select(func.count(Conversation.id)).where(Conversation.user_id == user_id)
    ) or 0
    message_count = db.session.scalar(
        select(func.count(Message.id))
        .join(Conversation, Message.conversation_id == Conversation.id)
        .where(Conversation.user_id == user_id)
    ) or 0

    recent_documents = db.session.scalars(
        select(Document)
        .where(Document.user_id == user_id)
        .order_by(Document.upload_date.desc(), Document.id.desc())
        .limit(5)
    ).all()
    recent_conversations = db.session.scalars(
        select(Conversation)
        .where(Conversation.user_id == user_id)
        .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
        .limit(5)
    ).all()

    return render_template(
        "dashboard.html",
        document_count=document_count,
        conversation_count=conversation_count,
        message_count=message_count,
        recent_documents=recent_documents,
        recent_conversations=recent_conversations,
    )
