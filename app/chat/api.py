"""Authenticated JSON API for RAG questions and saved conversation history."""

from __future__ import annotations

import logging

from flask import Blueprint, jsonify, request
from flask_login import current_user
from flask_wtf.csrf import CSRFError, generate_csrf
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from werkzeug.exceptions import BadRequest

from app.extensions import db
from app.models import Conversation, Message
from app.chat.history import (
    list_conversation_messages,
    list_user_conversations,
    load_user_conversation,
)
from app.rag.service import RAGWorkflowError, submit_question


chat_api_bp = Blueprint("chat_api", __name__, url_prefix="/api/chat")
logger = logging.getLogger(__name__)


@chat_api_bp.before_request
def require_authenticated_student():
    if not current_user.is_authenticated:
        return jsonify({"success": False, "error": {
            "code": "authentication_required",
            "message": "Sign in to use the study assistant.",
        }}), 401
    return None


@chat_api_bp.after_request
def disable_private_response_caching(response):
    response.headers["Cache-Control"] = "no-store"
    return response


@chat_api_bp.errorhandler(CSRFError)
def handle_api_csrf_error(_error):
    return jsonify({"success": False, "error": {
        "code": "csrf_failed",
        "message": "Refresh the CSRF token and try again.",
    }}), 400


@chat_api_bp.errorhandler(SQLAlchemyError)
def handle_api_database_error(error):
    db.session.rollback()
    logger.error("Chat API database operation failed (%s).", type(error).__name__)
    return jsonify({"success": False, "error": {
        "code": "database_unavailable",
        "message": "Conversation data is temporarily unavailable. Please try again.",
    }}), 503


def _error(message: str, code: str, status: int):
    return jsonify({"success": False, "error": {"code": code, "message": message}}), status


def _message_payload(message: Message) -> dict[str, object]:
    return {
        "id": message.id,
        "role": message.role,
        "content": message.content,
        "created_at": message.created_at.isoformat(),
        "citations": message.citations,
        "retrieval": message.retrieval,
        "model_identifier": message.model_identifier,
    }


def _conversation_payload(conversation: Conversation) -> dict[str, object]:
    count = db.session.scalar(
        select(func.count(Message.id)).where(Message.conversation_id == conversation.id)
    ) or 0
    return {
        "id": conversation.id,
        "title": conversation.title,
        "created_at": conversation.created_at.isoformat(),
        "updated_at": conversation.updated_at.isoformat(),
        "message_count": count,
    }


@chat_api_bp.get("/csrf-token")
def csrf_token():
    response = jsonify({"csrf_token": generate_csrf()})
    response.headers["Cache-Control"] = "no-store"
    return response


@chat_api_bp.post("/")
def create_conversation_turn():
    if not request.is_json:
        return _error(
            "Send the request as application/json.", "json_required", 415
        )
    try:
        body = request.get_json()
    except BadRequest:
        return _error("The JSON request body is invalid.", "invalid_json", 400)
    if not isinstance(body, dict):
        return _error("The JSON body must be an object.", "invalid_json_body", 400)
    return _submit(body, conversation_id=None)


@chat_api_bp.post("/<int:conversation_id>/messages")
def add_conversation_turn(conversation_id: int):
    if not request.is_json:
        return _error(
            "Send the request as application/json.", "json_required", 415
        )
    try:
        body = request.get_json()
    except BadRequest:
        return _error("The JSON request body is invalid.", "invalid_json", 400)
    if not isinstance(body, dict):
        return _error("The JSON body must be an object.", "invalid_json_body", 400)
    return _submit(body, conversation_id=conversation_id)


def _submit(body: dict, *, conversation_id: int | None):
    try:
        result = submit_question(
            current_user.id,
            body.get("question"),
            request_key=request.headers.get("Idempotency-Key"),
            conversation_id=conversation_id,
        )
    except RAGWorkflowError as exc:
        return _error(str(exc), exc.code, exc.status_code)
    return jsonify(result.as_dict()), 200


@chat_api_bp.get("/conversations")
def list_conversations():
    conversations = list_user_conversations(current_user.id)
    return jsonify({
        "success": True,
        "conversations": [_conversation_payload(conversation) for conversation in conversations],
    })


@chat_api_bp.get("/conversations/<int:conversation_id>/messages")
def conversation_messages(conversation_id: int):
    conversation = load_user_conversation(current_user.id, conversation_id)
    if conversation is None:
        return _error("Conversation not found.", "conversation_not_found", 404)
    messages = list_conversation_messages(conversation.id)
    return jsonify({
        "success": True,
        "conversation": _conversation_payload(conversation),
        "messages": [_message_payload(message) for message in messages],
    })
