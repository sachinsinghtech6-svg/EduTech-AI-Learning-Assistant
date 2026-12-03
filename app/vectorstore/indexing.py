"""Incremental, per-user embedding generation and FAISS synchronization."""

from __future__ import annotations

import hashlib
import logging
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
from sqlalchemy import delete, func, select

from app.extensions import db
from app.models import ChunkEmbedding, Document, DocumentChunk
from app.vectorstore.embeddings import EmbeddingError, EmbeddingService
from app.vectorstore.faiss_index import (
    CorruptVectorIndexError,
    FaissIndexManager,
    IndexSnapshot,
    VectorIndexError,
    VectorRecord,
    invalidate_user_index,
)
from app.vectorstore.runtime import (
    embedding_service_from_config,
    index_directory_from_config,
    index_manager_from_config,
)

logger = logging.getLogger(__name__)


class IndexingError(RuntimeError):
    """A user's processed chunks could not be synchronized with FAISS."""


@dataclass(frozen=True)
class IndexingSummary:
    document_count: int
    indexed_chunks: int
    unchanged_chunks: int
    removed_vectors: int
    rebuilt: bool


@dataclass(frozen=True)
class ChunkSource:
    id: str
    document_id: int
    content: str


def content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def stable_faiss_id(chunk_id: str) -> int:
    """Map a stable chunk UUID to a non-negative signed 64-bit FAISS id."""
    digest = hashlib.sha256(chunk_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) & (2**63 - 1)


def index_document(
    user_id: int,
    document_id: int,
    *,
    embedder: EmbeddingService | None = None,
    manager: FaissIndexManager | None = None,
) -> IndexingSummary:
    """Synchronize one owned document and the rest of its user's searchable index."""
    return index_user_documents(
        user_id,
        document_id=document_id,
        embedder=embedder,
        manager=manager,
    )


def rebuild_user_index(
    user_id: int,
    *,
    embedder: EmbeddingService | None = None,
    manager: FaissIndexManager | None = None,
) -> IndexingSummary:
    """Re-embed trusted database chunks and replace this user's entire index."""
    return index_user_documents(
        user_id,
        rebuild=True,
        embedder=embedder,
        manager=manager,
    )


def index_user_documents(
    user_id: int,
    *,
    document_id: int | None = None,
    rebuild: bool = False,
    embedder: EmbeddingService | None = None,
    manager: FaissIndexManager | None = None,
) -> IndexingSummary:
    """Index all current processed chunks for one internal, authenticated user id.

    The database is the trusted source of document ownership and chunk text. The
    per-user FAISS bundle is synchronized from those records on every indexing
    operation; hashes prevent re-embedding unchanged chunks.
    """
    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
        raise ValueError("A positive internal user identifier is required.")
    if document_id is not None and (isinstance(document_id, bool) or document_id <= 0):
        raise ValueError("A positive document identifier is required.")

    documents = db.session.scalars(
        select(Document)
        .where(Document.user_id == user_id, Document.processing_status == "completed")
        .order_by(Document.id)
    ).all()
    if document_id is not None:
        selected = next((document for document in documents if document.id == document_id), None)
        if selected is None:
            raise IndexingError("This processed document is not available to the current student.")

    if not documents:
        if document_id is not None:
            raise IndexingError("This document must finish PDF processing before indexing.")
        previous_vectors = 0
        if manager is not None:
            try:
                previous_vectors = len(manager.load(user_id).vectors)
            except VectorIndexError:
                pass
        try:
            removed = _clear_user_index_state(user_id, manager)
            db.session.commit()
        except Exception as exc:
            db.session.rollback()
            raise IndexingError("The empty user's stale index could not be cleared.") from exc
        return IndexingSummary(0, 0, 0, max(previous_vectors, int(removed)), rebuild)

    document_ids = [document.id for document in documents]
    chunk_rows = db.session.scalars(
        select(DocumentChunk)
        .where(DocumentChunk.document_id.in_(document_ids))
        .order_by(DocumentChunk.document_id, DocumentChunk.chunk_index)
    ).all()
    chunk_sources = [
        ChunkSource(id=chunk.id, document_id=chunk.document_id, content=chunk.content)
        for chunk in chunk_rows
    ]
    if not chunk_sources:
        message = "No processed text chunks are available to index."
        for document in documents:
            document.indexing_status = "failed"
            document.indexing_error = message
        try:
            _clear_user_index_state(user_id, manager)
            db.session.commit()
        except Exception as exc:
            db.session.rollback()
            raise IndexingError("Stale vectors could not be cleared for this document collection.") from exc
        raise IndexingError(message)
    if any(not isinstance(chunk.content, str) or not chunk.content.strip() for chunk in chunk_sources):
        message = "A processed document contains an empty text chunk and cannot be indexed."
        for document in documents:
            document.indexing_status = "failed"
            document.indexing_error = message
        try:
            _clear_user_index_state(user_id, manager)
            db.session.commit()
        except Exception as exc:
            db.session.rollback()
            raise IndexingError("Stale vectors could not be cleared for this document collection.") from exc
        raise IndexingError(message)

    for document in documents:
        document.indexing_status = "processing"
        document.indexing_error = None
    try:
        db.session.commit()
    except Exception as exc:
        db.session.rollback()
        raise IndexingError("Indexing could not be started. Please try again.") from exc

    try:
        configured_embedder = embedder or embedding_service_from_config()
        dimension = configured_embedder.dimension
        configured_manager = manager or index_manager_from_config(configured_embedder)
    except Exception as exc:
        _set_indexing_error(document_ids, "The embedding model could not be loaded.")
        if isinstance(exc, EmbeddingError):
            raise IndexingError(str(exc)) from exc
        raise IndexingError("The embedding model or FAISS index is unavailable.") from exc

    chunks_by_id = {chunk.id: chunk for chunk in chunk_sources}
    hashes = {chunk.id: content_hash(chunk.content) for chunk in chunk_sources}
    indexed_now = 0
    unchanged = 0
    removed_count = 0
    rebuilt = bool(rebuild)

    with configured_manager.locked_user(user_id):
        try:
            try:
                snapshot = configured_manager.load(user_id)
            except CorruptVectorIndexError:
                snapshot = configured_manager.empty_snapshot()
                rebuilt = True

            metadata_rows = db.session.scalars(
                select(ChunkEmbedding).where(ChunkEmbedding.user_id == user_id)
            ).all()
            db_metadata = {row.chunk_id: row for row in metadata_rows}
            existing_by_chunk = {record.chunk_id: record for record in snapshot.vectors.values()}

            if rebuild:
                removed_count = len(snapshot.vectors)
                snapshot = configured_manager.empty_snapshot()
                existing_by_chunk = {}
                db_metadata = {}

            chunks_to_embed: list[ChunkSource] = []
            remove_ids: list[int] = []
            for vector_id, record in list(snapshot.vectors.items()):
                chunk = chunks_by_id.get(record.chunk_id)
                metadata = db_metadata.get(record.chunk_id)
                if chunk is None:
                    remove_ids.append(vector_id)
                    removed_count += 1
                    continue
                current_hash = hashes[chunk.id]
                metadata_matches = (
                    metadata is not None
                    and metadata.document_id == chunk.document_id
                    and metadata.user_id == user_id
                    and metadata.model_identifier == configured_embedder.model_name
                    and metadata.embedding_dimension == dimension
                    and metadata.content_hash == current_hash
                    and metadata.faiss_vector_id == vector_id
                )
                record_matches = (
                    record.document_id == chunk.document_id
                    and record.content_hash == current_hash
                    and vector_id == stable_faiss_id(chunk.id)
                )
                if not metadata_matches or not record_matches:
                    remove_ids.append(vector_id)

            if remove_ids:
                snapshot.index.remove_ids(np.asarray(remove_ids, dtype=np.int64))
                for vector_id in remove_ids:
                    record = snapshot.vectors.pop(vector_id, None)
                    if record:
                        existing_by_chunk.pop(record.chunk_id, None)

            for chunk in chunk_sources:
                vector_id = stable_faiss_id(chunk.id)
                other = snapshot.vectors.get(vector_id)
                if other is not None and other.chunk_id != chunk.id:
                    raise IndexingError("A stable vector identifier collision was detected.")
                record = existing_by_chunk.get(chunk.id)
                metadata = db_metadata.get(chunk.id)
                is_unchanged = (
                    record is not None
                    and record.vector_id == vector_id
                    and record.document_id == chunk.document_id
                    and record.content_hash == hashes[chunk.id]
                    and metadata is not None
                    and metadata.faiss_vector_id == vector_id
                    and metadata.content_hash == hashes[chunk.id]
                    and metadata.model_identifier == configured_embedder.model_name
                    and metadata.embedding_dimension == dimension
                )
                if is_unchanged and not rebuild:
                    unchanged += 1
                else:
                    chunks_to_embed.append(chunk)

            ids_seen: dict[int, str] = {}
            for chunk in chunks_to_embed:
                vector_id = stable_faiss_id(chunk.id)
                collision = ids_seen.get(vector_id)
                if collision is not None and collision != chunk.id:
                    raise IndexingError("A stable vector identifier collision was detected.")
                ids_seen[vector_id] = chunk.id

            for offset in range(0, len(chunks_to_embed), configured_embedder.batch_size):
                batch = chunks_to_embed[offset : offset + configured_embedder.batch_size]
                vectors = configured_embedder.embed_texts([chunk.content for chunk in batch])
                ids = np.asarray([stable_faiss_id(chunk.id) for chunk in batch], dtype=np.int64)
                snapshot.index.add_with_ids(vectors, ids)
                for chunk in batch:
                    vector_id = stable_faiss_id(chunk.id)
                    snapshot.vectors[vector_id] = VectorRecord(
                        vector_id=vector_id,
                        chunk_id=chunk.id,
                        document_id=chunk.document_id,
                        content_hash=hashes[chunk.id],
                    )
                indexed_now += len(batch)

            changed = rebuilt or bool(remove_ids) or bool(chunks_to_embed)
            if changed:
                configured_manager.save(user_id, snapshot)
            _sync_database_metadata(
                user_id,
                documents,
                chunks_by_id,
                hashes,
                snapshot,
                configured_embedder.model_name,
                dimension,
            )
        except Exception as exc:
            configured_manager.invalidate(user_id)
            db.session.rollback()
            safe_message = _safe_index_error(exc)
            _set_indexing_error(document_ids, safe_message)
            if isinstance(exc, IndexingError):
                raise
            raise IndexingError(safe_message) from exc

    return IndexingSummary(
        document_count=len(documents),
        indexed_chunks=indexed_now,
        unchanged_chunks=unchanged,
        removed_vectors=removed_count,
        rebuilt=rebuilt,
    )


def _sync_database_metadata(
    user_id: int,
    documents: list[Document],
    chunks_by_id: dict[str, ChunkSource],
    hashes: dict[str, str],
    snapshot: IndexSnapshot,
    model_name: str,
    dimension: int,
) -> None:
    records_by_chunk = {record.chunk_id: record for record in snapshot.vectors.values()}
    existing = {
        row.chunk_id: row
        for row in db.session.scalars(
            select(ChunkEmbedding).where(ChunkEmbedding.user_id == user_id)
        ).all()
    }
    now = datetime.now(timezone.utc)
    for chunk_id, row in existing.items():
        record = records_by_chunk.get(chunk_id)
        if record is None:
            db.session.delete(row)

    indexed_counts: Counter[int] = Counter()
    chunk_counts = Counter(chunk.document_id for chunk in chunks_by_id.values())
    for chunk_id, record in records_by_chunk.items():
        chunk = chunks_by_id.get(chunk_id)
        if chunk is None or record.content_hash != hashes[chunk_id]:
            raise IndexingError("Index reconciliation found a chunk that is no longer current.")
        row = existing.get(chunk_id)
        metadata_changed = (
            row is None
            or row.document_id != record.document_id
            or row.user_id != user_id
            or row.model_identifier != model_name
            or row.embedding_dimension != dimension
            or row.content_hash != record.content_hash
            or row.faiss_vector_id != record.vector_id
        )
        if row is None:
            row = ChunkEmbedding(chunk_id=chunk_id, user_id=user_id)
            db.session.add(row)
        row.document_id = record.document_id
        row.user_id = user_id
        row.model_identifier = model_name
        row.embedding_dimension = dimension
        row.content_hash = record.content_hash
        row.faiss_vector_id = record.vector_id
        if metadata_changed:
            row.indexed_at = now
        indexed_counts[record.document_id] += 1

    for document in documents:
        if chunk_counts.get(document.id, 0) == 0:
            document.indexing_status = "failed"
            document.indexing_error = "No processed text chunks are available to index."
            document.indexed_at = None
        elif indexed_counts.get(document.id, 0) == chunk_counts[document.id]:
            document.indexing_status = "completed"
            document.indexing_error = None
            document.indexed_at = now
        else:
            document.indexing_status = "failed"
            document.indexing_error = "Not all document chunks were added to the vector index."
            document.indexed_at = None
    db.session.commit()


def _safe_index_error(exc: Exception) -> str:
    if isinstance(exc, (EmbeddingError, VectorIndexError, IndexingError)):
        return str(exc)[:1000]
    logger.error("Vector indexing failed with an unexpected error type: %s", type(exc).__name__)
    return "Indexing failed unexpectedly. Try rebuilding this student's index."


def _set_indexing_error(document_ids: list[int], message: str) -> None:
    db.session.rollback()
    if not document_ids:
        return
    for document in db.session.scalars(
        select(Document).where(Document.id.in_(document_ids))
    ).all():
        document.indexing_status = "failed"
        document.indexing_error = message[:1000]
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        logger.error("Could not save indexing failure state for one or more documents")


def _clear_user_index_state(
    user_id: int,
    manager: FaissIndexManager | None,
) -> int:
    directory = manager.index_dir if manager is not None else index_directory_from_config()
    invalidate_user_index(directory, user_id)
    removed = db.session.scalar(
        select(func.count(ChunkEmbedding.chunk_id)).where(ChunkEmbedding.user_id == user_id)
    ) or 0
    db.session.execute(delete(ChunkEmbedding).where(ChunkEmbedding.user_id == user_id))
    if manager is not None:
        manager.invalidate(user_id)
    return int(removed)


def remove_document_vectors(
    user_id: int,
    vector_ids: list[int],
    *,
    manager: FaissIndexManager,
) -> None:
    """Best-effort physical cleanup; retrieval also filters through the database."""
    manager.remove_vectors(user_id, vector_ids)
