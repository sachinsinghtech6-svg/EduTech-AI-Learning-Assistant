"""Authenticated chat workspace page."""

from flask import Blueprint, abort, current_app, render_template, request, url_for
from flask_login import current_user, login_required
from sqlalchemy import func, select

from app.extensions import db
from app.models import Conversation, Document

chat_bp = Blueprint("chat", __name__, url_prefix="/chat")


@chat_bp.get("/")
@login_required
def index():
    """Render the chat workspace after validating an optional conversation owner."""
    conversation_id = request.args.get("conversation_id", type=int)
    conversation = None
    if conversation_id is not None:
        conversation = db.session.execute(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.user_id == current_user.id,
            )
        ).scalar_one_or_none()
        if conversation is None:
            abort(404)

    return render_template(
        "chat/index.html",
        active_conversation_id=conversation.id if conversation else None,
        max_question_chars=min(
            int(current_app.config.get("RAG_MAX_QUESTION_CHARS", 2000)),
            int(current_app.config.get("FAISS_MAX_QUERY_CHARS", 2000)),
        ),
        processed_document_count=db.session.scalar(
            select(func.count(Document.id)).where(
                Document.user_id == current_user.id,
                Document.processing_status == "completed",
            )
        ) or 0,
        documents_url=url_for("documents.index"),
        login_url=url_for("auth.login", next=url_for("chat.index")),
    )
