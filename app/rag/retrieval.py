"""Authenticated-user semantic retrieval over indexed course-document chunks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from flask import current_app
from sqlalchemy import select

from app.extensions import db
from app.models import ChunkEmbedding, Document, DocumentChunk
from app.vectorstore.embeddings import EmbeddingError, EmbeddingService
from app.vectorstore.faiss_index import FaissIndexManager, VectorIndexError
from app.vectorstore.indexing import IndexingError, content_hash, index_user_documents
from app.vectorstore.runtime import embedding_service_from_config, index_manager_from_config


class SearchError(ValueError):
    """A semantic search query could not be validated or completed."""


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    document_id: int
    document_filename: str
    start_page: int
    end_page: int
    chunk_text: str
    cosine_similarity: float
    model_identifier: str


def search_user_documents(
    user_id: int,
    query: str,
    *,
    top_k: int | None = None,
    relevance_threshold: float | None = None,
    embedder: EmbeddingService | None = None,
    manager: FaissIndexManager | None = None,
) -> list[SearchResult]:
    """Search only completed chunks owned by ``user_id`` and verify each hit in SQL.

    The per-user bundle provides an isolation boundary, and the returned text is
    fetched only after a second ownership, status, model, and content-hash check
    against trusted relational records.
    """
    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
        raise SearchError("A signed-in student is required to search documents.")
    if not isinstance(query, str) or not query.strip():
        raise SearchError("Enter a question or topic to search.")

    cleaned_query = query.strip()
    max_query_chars = int(current_app.config.get("FAISS_MAX_QUERY_CHARS", 2000))
    if len(cleaned_query) > max_query_chars:
        raise SearchError(f"Search text must be {max_query_chars} characters or fewer.")

    limit = top_k if top_k is not None else int(current_app.config.get("FAISS_TOP_K", 5))
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 50:
        raise SearchError("Search result count must be between 1 and 50.")

    threshold = (
        relevance_threshold
        if relevance_threshold is not None
        else current_app.config.get("FAISS_RELEVANCE_THRESHOLD")
    )
    if threshold is not None and not -1.0 <= float(threshold) <= 1.0:
        raise SearchError("Cosine similarity threshold must be between -1 and 1.")

    indexed_chunk_exists = db.session.scalar(
        select(DocumentChunk.id)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(
            Document.user_id == user_id,
            Document.processing_status == "completed",
            DocumentChunk.content != "",
        )
        .limit(1)
    )
    if indexed_chunk_exists is None:
        return []

    configured_embedder = embedder or embedding_service_from_config()
    try:
        configured_manager = manager or index_manager_from_config(configured_embedder)
        index_user_documents(
            user_id,
            embedder=configured_embedder,
            manager=configured_manager,
        )
        query_vector = configured_embedder.embed_query(cleaned_query)
    except (EmbeddingError, VectorIndexError, IndexingError) as exc:
        raise SearchError(str(exc)) from exc
    except Exception as exc:
        raise SearchError("Semantic search is temporarily unavailable.") from exc

    dimension = configured_embedder.dimension
    result_by_chunk: dict[str, SearchResult] = {}
    seen_candidate_ids: set[int] = set()
    with configured_manager.locked_user(user_id):
        snapshot = configured_manager.load(user_id)
        total_vectors = len(snapshot.vectors)
        candidate_limit = min(total_vectors, max(limit * 4, limit))
        while candidate_limit:
            candidate_ids, candidate_scores = configured_manager.search(
                user_id, query_vector, candidate_limit
            )
            new_ids = [vector_id for vector_id in candidate_ids if vector_id not in seen_candidate_ids]
            seen_candidate_ids.update(new_ids)
            if new_ids:
                score_by_id = dict(zip(candidate_ids, candidate_scores))
                records = [snapshot.vectors[vector_id] for vector_id in new_ids if vector_id in snapshot.vectors]
                if records:
                    chunk_ids = [record.chunk_id for record in records]
                    rows = db.session.execute(
                        select(DocumentChunk, Document, ChunkEmbedding)
                        .join(Document, Document.id == DocumentChunk.document_id)
                        .join(ChunkEmbedding, ChunkEmbedding.chunk_id == DocumentChunk.id)
                        .where(
                            Document.user_id == user_id,
                            Document.processing_status == "completed",
                            Document.indexing_status == "completed",
                            DocumentChunk.id.in_(chunk_ids),
                            ChunkEmbedding.user_id == user_id,
                            ChunkEmbedding.model_identifier == configured_embedder.model_name,
                            ChunkEmbedding.embedding_dimension == dimension,
                        )
                    ).all()
                    rows_by_chunk = {chunk.id: (chunk, document, embedding) for chunk, document, embedding in rows}
                    for record in records:
                        row = rows_by_chunk.get(record.chunk_id)
                        if row is None:
                            continue
                        chunk, document, embedding = row
                        if (
                            embedding.document_id != record.document_id
                            or document.id != record.document_id
                            or embedding.faiss_vector_id != record.vector_id
                            or embedding.content_hash != record.content_hash
                            or content_hash(chunk.content) != record.content_hash
                        ):
                            continue
                        similarity = score_by_id.get(record.vector_id)
                        if similarity is None or (
                            threshold is not None and similarity < float(threshold)
                        ):
                            continue
                        result_by_chunk[chunk.id] = SearchResult(
                            chunk_id=chunk.id,
                            document_id=document.id,
                            document_filename=document.original_filename,
                            start_page=chunk.start_page,
                            end_page=chunk.end_page,
                            chunk_text=chunk.content,
                            cosine_similarity=float(np.clip(similarity, -1.0, 1.0)),
                            model_identifier=embedding.model_identifier,
                        )
            if len(result_by_chunk) >= limit or candidate_limit >= total_vectors:
                break
            candidate_limit = min(total_vectors, max(candidate_limit * 2, limit))

    # Recreate the candidate ranking after ownership checks, retaining FAISS order.
    return sorted(
        result_by_chunk.values(),
        key=lambda result: result.cosine_similarity,
        reverse=True,
    )[:limit]
