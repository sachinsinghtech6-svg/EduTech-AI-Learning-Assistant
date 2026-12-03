"""RAG orchestration, ownership verification, citations, and chat persistence."""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from dataclasses import dataclass
from datetime import timedelta

from flask import current_app
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from app.chat.history import utcnow
from app.extensions import db
from app.models import (
    ChatRequestUsage,
    ChunkEmbedding,
    Conversation,
    Document,
    DocumentChunk,
    Message,
)
from app.rag.citations import map_verified_citations
from app.rag.llm import GroqServiceError, groq_service_from_config
from app.rag.prompts import BuiltPrompt, PromptContextError, build_prompt
from app.rag.retrieval import SearchError, SearchResult, search_user_documents
from app.vectorstore.indexing import content_hash


logger = logging.getLogger(__name__)


class RAGWorkflowError(RuntimeError):
    """A safe workflow error that can be returned by the authenticated API."""

    def __init__(self, message: str, *, code: str, status_code: int):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True)
class TurnResult:
    conversation_id: int
    answer: str
    citations: list[dict[str, object]]
    retrieval: dict[str, object]
    model_identifier: str | None
    replayed: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "success": True,
            "conversation_id": self.conversation_id,
            "answer": self.answer,
            "citations": self.citations,
            "retrieval": self.retrieval,
            "model_identifier": self.model_identifier,
            "replayed": self.replayed,
        }


INSUFFICIENT_CONTEXT_ANSWER = (
    "Your uploaded documents do not contain enough relevant information to answer this question. "
    "Try a more specific question, or upload and index a suitable PDF."
)


def validate_question(question: object) -> str:
    if not isinstance(question, str) or not question.strip():
        raise RAGWorkflowError(
            "Enter a question before requesting an answer.",
            code="empty_question",
            status_code=400,
        )
    cleaned = question.strip()
    max_chars = min(
        int(current_app.config.get("RAG_MAX_QUESTION_CHARS", 2000)),
        int(current_app.config.get("FAISS_MAX_QUERY_CHARS", 2000)),
    )
    if len(cleaned) > max_chars:
        raise RAGWorkflowError(
            f"Questions must be {max_chars} characters or fewer.",
            code="question_too_long",
            status_code=413,
        )
    return cleaned


def validate_idempotency_key(value: object) -> str:
    if not isinstance(value, str):
        raise RAGWorkflowError(
            "Send a UUID in the Idempotency-Key header so retries do not create duplicate turns.",
            code="invalid_idempotency_key",
            status_code=400,
        )
    try:
        return str(uuid.UUID(value.strip()))
    except (ValueError, AttributeError, TypeError) as exc:
        raise RAGWorkflowError(
            "Send a UUID in the Idempotency-Key header so retries do not create duplicate turns.",
            code="invalid_idempotency_key",
            status_code=400,
        ) from exc


def _question_hash(question: str) -> str:
    return hashlib.sha256(question.encode("utf-8")).hexdigest()


def _daily_attempt_count(user_id: int, *, now) -> int:
    cutoff = now - timedelta(days=1)
    return int(db.session.scalar(
        select(func.coalesce(func.sum(ChatRequestUsage.attempt_count), 0))
        .where(
            ChatRequestUsage.user_id == user_id,
            ChatRequestUsage.last_attempt_at >= cutoff,
        )
    ) or 0)


def _reserve_request(user_id: int, request_key: str, question: str) -> int:
    """Persist an attempt before model work to bound cost and avoid duplicate calls."""
    now = utcnow()
    question_digest = _question_hash(question)
    limit = max(1, int(current_app.config.get("CHAT_MAX_QUESTIONS_PER_DAY", 100)))
    reservation = db.session.scalar(
        select(ChatRequestUsage).where(
            ChatRequestUsage.user_id == user_id,
            ChatRequestUsage.request_key == request_key,
        )
    )
    if reservation is not None:
        if reservation.question_hash != question_digest:
            raise RAGWorkflowError(
                "This Idempotency-Key was already used for a different question.",
                code="idempotency_conflict",
                status_code=409,
            )
        if reservation.status == "completed":
            raise RAGWorkflowError(
                "This request already completed. Refresh conversation history or use a new key.",
                code="idempotency_result_missing",
                status_code=409,
            )
        updated_at = reservation.updated_at
        if updated_at.tzinfo is None:
            updated_at = updated_at.replace(tzinfo=now.tzinfo)
        if reservation.status == "in_progress" and now - updated_at < timedelta(minutes=10):
            raise RAGWorkflowError(
                "This request is already being processed. Retry after it finishes.",
                code="request_in_progress",
                status_code=409,
            )
        if reservation.attempt_count >= 3:
            raise RAGWorkflowError(
                "This request has used its retry limit. Start a new question later.",
                code="request_retry_limit",
                status_code=429,
            )
        if _daily_attempt_count(user_id, now=now) >= limit:
            raise _daily_limit_error()
        reservation.status = "in_progress"
        reservation.attempt_count += 1
        reservation.updated_at = now
        reservation.last_attempt_at = now
        db.session.commit()
        return reservation.id

    if _daily_attempt_count(user_id, now=now) >= limit:
        raise _daily_limit_error()
    reservation = ChatRequestUsage(
        user_id=user_id,
        request_key=request_key,
        question_hash=question_digest,
        status="in_progress",
        attempt_count=1,
        created_at=now,
        updated_at=now,
        last_attempt_at=now,
    )
    db.session.add(reservation)
    try:
        db.session.commit()
    except IntegrityError as exc:
        db.session.rollback()
        existing = db.session.scalar(
            select(ChatRequestUsage).where(
                ChatRequestUsage.user_id == user_id,
                ChatRequestUsage.request_key == request_key,
            )
        )
        if existing is not None and existing.question_hash == question_digest:
            raise RAGWorkflowError(
                "This request is already being processed. Retry after it finishes.",
                code="request_in_progress",
                status_code=409,
            ) from exc
        raise
    return reservation.id


def _daily_limit_error() -> RAGWorkflowError:
    return RAGWorkflowError(
        "You have reached the daily study-assistant request limit. Try again later.",
        code="daily_request_limit",
        status_code=429,
    )


def _set_request_status(request_id: int, status: str) -> None:
    try:
        reservation = db.session.get(ChatRequestUsage, request_id)
        if reservation is None:
            return
        reservation.status = status
        reservation.updated_at = utcnow()
        db.session.commit()
    except SQLAlchemyError as exc:
        db.session.rollback()
        logger.error("Chat request state could not be saved (%s).", type(exc).__name__)


def _run_reserved_question(
    user_id: int,
    cleaned_question: str,
    normalized_key: str,
    conversation: Conversation | None,
    conversation_id: int | None,
) -> TurnResult:
    try:
        retrieved = search_user_documents(
            user_id,
            cleaned_question,
            top_k=int(current_app.config.get("RAG_TOP_K", 5)),
            relevance_threshold=current_app.config.get("RAG_RELEVANCE_THRESHOLD"),
        )
    except SearchError as exc:
        logger.warning("RAG retrieval unavailable for an authenticated request.")
        raise RAGWorkflowError(
            "Document search is temporarily unavailable. Check that your PDFs are indexed and try again.",
            code="retrieval_unavailable",
            status_code=503,
        ) from exc
    except SQLAlchemyError as exc:
        db.session.rollback()
        logger.error("RAG retrieval query failed (%s).", type(exc).__name__)
        raise RAGWorkflowError(
            "Document search is temporarily unavailable. Please try again.",
            code="retrieval_unavailable",
            status_code=503,
        ) from exc

    verified = verify_retrieved_sources(user_id, retrieved)
    if not verified:
        answer = INSUFFICIENT_CONTEXT_ANSWER
        citations: list[dict[str, object]] = []
        retrieval: dict[str, object] = {
            "chunks_retrieved": 0,
            "context_used": False,
            "sources_in_context": 0,
        }
        model_identifier = None
    else:
        try:
            prompt = build_prompt(
                cleaned_question,
                verified,
                max_input_tokens=int(current_app.config.get("RAG_MAX_CONTEXT_TOKENS", 12000)),
            )
        except PromptContextError as exc:
            raise RAGWorkflowError(
                str(exc), code="context_limit_exceeded", status_code=413
            ) from exc
        answer_text, model_identifier = _generate(prompt)
        answer, citations = map_verified_citations(answer_text, prompt.sources)
        if not answer:
            raise RAGWorkflowError(
                "The model returned no usable answer. Please try again.",
                code="empty_answer",
                status_code=502,
            )
        retrieval = {
            "chunks_retrieved": len(verified),
            "context_used": True,
            "sources_in_context": len(prompt.sources),
        }

    saved_conversation_id, replayed = _persist_turn(
        user_id=user_id,
        conversation=conversation,
        question=cleaned_question,
        answer=answer,
        citations=citations,
        retrieval=retrieval,
        model_identifier=model_identifier,
        request_key=normalized_key,
    )
    if replayed:
        row = _load_replay(user_id, normalized_key)
        if row is not None:
            return _turn_from_replay(
                row[0], row[1], cleaned_question,
                requested_conversation_id=conversation_id,
            )
    return TurnResult(
        conversation_id=saved_conversation_id,
        answer=answer,
        citations=citations,
        retrieval=retrieval,
        model_identifier=model_identifier,
    )


def _load_replay(user_id: int, request_key: str) -> tuple[Message, Conversation] | None:
    row = db.session.execute(
        select(Message, Conversation)
        .join(Conversation, Conversation.id == Message.conversation_id)
        .where(
            Message.request_user_id == user_id,
            Message.request_key == request_key,
            Message.role == "assistant",
            Conversation.user_id == user_id,
        )
    ).first()
    return (row[0], row[1]) if row else None


def _turn_from_replay(
    message: Message,
    conversation: Conversation,
    question: str,
    *,
    requested_conversation_id: int | None,
) -> TurnResult:
    if message.request_question_hash != _question_hash(question):
        raise RAGWorkflowError(
            "This Idempotency-Key was already used for a different question.",
            code="idempotency_conflict",
            status_code=409,
        )
    if (
        requested_conversation_id is not None
        and conversation.id != requested_conversation_id
    ):
        raise RAGWorkflowError(
            "This Idempotency-Key belongs to a different conversation.",
            code="idempotency_conflict",
            status_code=409,
        )
    return TurnResult(
        conversation_id=conversation.id,
        answer=message.content,
        citations=message.citations,
        retrieval=message.retrieval,
        model_identifier=message.model_identifier,
        replayed=True,
    )


def verify_retrieved_sources(user_id: int, results: list[SearchResult]) -> list[SearchResult]:
    """Re-check every retrieved hit against current trusted SQL ownership data."""
    if not results:
        return []
    chunk_ids = {result.chunk_id for result in results if isinstance(result.chunk_id, str)}
    if not chunk_ids:
        return []
    try:
        records = db.session.execute(
            select(DocumentChunk, Document, ChunkEmbedding)
            .join(Document, Document.id == DocumentChunk.document_id)
            .join(ChunkEmbedding, ChunkEmbedding.chunk_id == DocumentChunk.id)
            .where(
                Document.user_id == user_id,
                Document.processing_status == "completed",
                Document.indexing_status == "completed",
                DocumentChunk.id.in_(chunk_ids),
                ChunkEmbedding.user_id == user_id,
            )
        ).all()
    except SQLAlchemyError as exc:
        db.session.rollback()
        logger.error("Retrieved-source ownership verification failed (%s).", type(exc).__name__)
        raise RAGWorkflowError(
            "Document search is temporarily unavailable. Please try again.",
            code="retrieval_unavailable",
            status_code=503,
        ) from exc
    safe_by_id: dict[str, SearchResult] = {}
    result_by_id = {result.chunk_id: result for result in results}
    for chunk, document, embedding in records:
        candidate = result_by_id.get(chunk.id)
        if candidate is None:
            continue
        if (
            document.id != candidate.document_id
            or document.original_filename != candidate.document_filename
            or chunk.start_page != candidate.start_page
            or chunk.end_page != candidate.end_page
            or chunk.content != candidate.chunk_text
            or embedding.document_id != document.id
            or embedding.model_identifier != candidate.model_identifier
            or embedding.content_hash != content_hash(chunk.content)
        ):
            continue
        safe_by_id[chunk.id] = SearchResult(
            chunk_id=chunk.id,
            document_id=document.id,
            document_filename=document.original_filename,
            start_page=chunk.start_page,
            end_page=chunk.end_page,
            chunk_text=chunk.content,
            cosine_similarity=candidate.cosine_similarity,
            model_identifier=embedding.model_identifier,
        )
    return [safe_by_id[result.chunk_id] for result in results if result.chunk_id in safe_by_id]


def _generate(prompt: BuiltPrompt) -> tuple[str, str]:
    try:
        provider = groq_service_from_config()
        answer = provider.generate(
            prompt.messages,
            max_completion_tokens=int(
                current_app.config.get("RAG_MAX_COMPLETION_TOKENS", 2048)
            ),
            estimated_input_tokens=prompt.estimated_input_tokens,
        )
        model_identifier = provider.model
    except GroqServiceError as exc:
        status_code = 502 if exc.code == "groq_invalid_response" else 503
        raise RAGWorkflowError(
            str(exc), code=exc.code, status_code=status_code
        ) from exc
    return answer, model_identifier


def _persist_turn(
    *,
    user_id: int,
    conversation: Conversation | None,
    question: str,
    answer: str,
    citations: list[dict[str, object]],
    retrieval: dict[str, object],
    model_identifier: str | None,
    request_key: str,
) -> tuple[int, bool]:
    question_digest = _question_hash(question)
    try:
        if conversation is None:
            title = question[:197].rstrip()
            if len(question) > 197:
                title += "..."
            conversation = Conversation(user_id=user_id, title=title or "New conversation")
            db.session.add(conversation)
            db.session.flush()
        else:
            conversation.updated_at = utcnow()

        db.session.add(
            Message(conversation_id=conversation.id, role="user", content=question)
        )
        db.session.add(
            Message(
                conversation_id=conversation.id,
                role="assistant",
                content=answer,
                citations_json=json.dumps(citations, ensure_ascii=False),
                retrieval_json=json.dumps(retrieval, ensure_ascii=False),
                model_identifier=model_identifier,
                request_user_id=user_id,
                request_key=request_key,
                request_question_hash=question_digest,
            )
        )
        db.session.commit()
        return conversation.id, False
    except IntegrityError as exc:
        db.session.rollback()
        replay = _load_replay(user_id, request_key)
        if replay is not None:
            result = _turn_from_replay(
                replay[0], replay[1], question, requested_conversation_id=None
            )
            return result.conversation_id, True
        raise RAGWorkflowError(
            "This turn could not be saved. Please retry with a new Idempotency-Key.",
            code="persistence_conflict",
            status_code=409,
        ) from exc
    except SQLAlchemyError as exc:
        db.session.rollback()
        logger.error("Chat turn persistence failed (%s).", type(exc).__name__)
        raise RAGWorkflowError(
            "Your answer could not be saved. Please try again.",
            code="persistence_failed",
            status_code=503,
        ) from exc


def submit_question(
    user_id: int,
    question: object,
    *,
    request_key: object,
    conversation_id: int | None = None,
) -> TurnResult:
    """Run retrieval and generation for one authenticated student's turn."""
    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
        raise RAGWorkflowError(
            "Sign in to submit a study question.",
            code="authentication_required",
            status_code=401,
        )
    cleaned_question = validate_question(question)
    normalized_key = validate_idempotency_key(request_key)

    conversation: Conversation | None = None
    if conversation_id is not None:
        conversation = db.session.scalar(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.user_id == user_id,
            )
        )
        if conversation is None:
            raise RAGWorkflowError(
                "Conversation not found.", code="conversation_not_found", status_code=404
            )

    replay = _load_replay(user_id, normalized_key)
    if replay is not None:
        reservation = db.session.scalar(
            select(ChatRequestUsage).where(
                ChatRequestUsage.user_id == user_id,
                ChatRequestUsage.request_key == normalized_key,
            )
        )
        if reservation is not None and reservation.status != "completed":
            _set_request_status(reservation.id, "completed")
        return _turn_from_replay(
            replay[0], replay[1], cleaned_question,
            requested_conversation_id=conversation_id,
        )

    request_id = _reserve_request(user_id, normalized_key, cleaned_question)
    try:
        result = _run_reserved_question(
            user_id,
            cleaned_question,
            normalized_key,
            conversation,
            conversation_id,
        )
        _set_request_status(request_id, "completed")
        return result
    except Exception:
        # Failed attempts remain accounted for; a student may retry the same
        # idempotency key up to the bounded retry limit.
        _set_request_status(request_id, "failed")
        raise
