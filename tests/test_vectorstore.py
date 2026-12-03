"""FAISS persistence, indexing lifecycle, and user-isolated search tests."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pytest

from app.extensions import db
from app.models import ChunkEmbedding, Document, DocumentChunk
from app.rag.retrieval import search_user_documents
from app.vectorstore.embeddings import EmptyEmbeddingTextError
from app.vectorstore.faiss_index import (
    CorruptVectorIndexError,
    FaissIndexManager,
    VectorRecord,
)
from app.vectorstore.indexing import (
    IndexingError,
    content_hash,
    index_document,
    index_user_documents,
    rebuild_user_index,
    stable_faiss_id,
)
from tests.conftest import add_user


class TinyEmbedder:
    """A deterministic semantic test double with three orthogonal topics."""

    model_name = "tiny-semantic-test-v1"
    dimension = 3

    def __init__(self, batch_size=2):
        self.batch_size = batch_size
        self.encoded_batches = 0
        self.encoded_texts = 0

    @staticmethod
    def _vector(text: str) -> np.ndarray:
        lowered = text.lower()
        if "biology" in lowered or "photosynthesis" in lowered:
            vector = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        elif "history" in lowered or "empire" in lowered:
            vector = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        elif "chemistry" in lowered or "molecule" in lowered:
            vector = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        else:
            vector = np.array([0.5, 0.5, 0.0], dtype=np.float32)
        return vector / np.linalg.norm(vector)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if any(not text.strip() for text in texts):
            raise EmptyEmbeddingTextError("Embedding text cannot be empty.")
        self.encoded_batches += 1
        self.encoded_texts += len(texts)
        return np.vstack([self._vector(text) for text in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        if not query.strip():
            raise EmptyEmbeddingTextError("Search query cannot be empty.")
        return self._vector(query)


def add_document(app, user_id: int, filename: str, chunk_texts: list[str], pages=None):
    with app.app_context():
        document = Document(
            user_id=user_id,
            filename=f"{uuid4().hex}.pdf",
            original_filename=filename,
            processing_status="completed",
            indexing_status="pending",
            page_count=max(pages or [max(1, len(chunk_texts))]),
        )
        db.session.add(document)
        db.session.flush()
        chunks = []
        for index, text in enumerate(chunk_texts):
            page = pages[index] if pages else index + 1
            chunk = DocumentChunk(
                id=str(uuid4()),
                document_id=document.id,
                chunk_index=index,
                content=text,
                start_page=page,
                end_page=page,
            )
            db.session.add(chunk)
            chunks.append(chunk.id)
        db.session.commit()
        return document.id, chunks


def add_student(app, name: str, email: str) -> int:
    with app.app_context():
        return add_user(name, email).id


def manager_for(app, embedder):
    return FaissIndexManager(
        app.config["FAISS_INDEX_DIR"],
        embedder.model_name,
        embedder.dimension,
    )


def test_faiss_flat_ip_searches_normalized_vectors_and_reloads_bundle(tmp_path):
    manager = FaissIndexManager(tmp_path / "indexes", "test-model", 3)
    snapshot = manager.empty_snapshot()
    vectors = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    ids = [101, 202]
    snapshot.index.add_with_ids(vectors, np.asarray(ids, dtype=np.int64))
    snapshot.vectors = {
        101: VectorRecord(101, "chunk-biology", 1, content_hash("biology")),
        202: VectorRecord(202, "chunk-history", 2, content_hash("history")),
    }
    manager.save(7, snapshot)

    reloaded = FaissIndexManager(tmp_path / "indexes", "test-model", 3)
    query = np.asarray([0.9, 0.1, 0.0], dtype=np.float32)
    query /= np.linalg.norm(query)
    found, scores = reloaded.search(7, query, 2)

    assert found == [101, 202]
    assert scores[0] > scores[1]
    assert scores[0] == pytest.approx(0.9 / np.linalg.norm([0.9, 0.1, 0.0]))
    assert reloaded.load(7).vectors[101].chunk_id == "chunk-biology"
    assert reloaded.bundle_path(7).is_file()
    assert reloaded.bundle_path(7).parent.name == "user-7"


def test_stable_faiss_ids_are_deterministic_and_nonnegative():
    chunk_id = "432ada48-2c2b-4cac-9c9e-c15f0048d2b0"

    assert stable_faiss_id(chunk_id) == stable_faiss_id(chunk_id)
    assert stable_faiss_id(chunk_id) >= 0
    assert stable_faiss_id(chunk_id) < 2**63


def test_indexing_skips_unchanged_chunks_and_prevents_duplicate_vectors(app):
    embedder = TinyEmbedder()
    user_id = add_student(app, "Avery", "avery-index@example.edu")
    document_id, chunk_ids = add_document(
        app,
        user_id,
        "Biology.pdf",
        ["Biology: photosynthesis uses light energy.", "Biology: plants store chemical energy."],
        pages=[2, 4],
    )
    manager = manager_for(app, embedder)

    with app.app_context():
        first = index_document(user_id, document_id, embedder=embedder, manager=manager)
        encoded_after_first = embedder.encoded_texts
        second = index_document(user_id, document_id, embedder=embedder, manager=manager)
        metadata = db.session.scalars(
            db.select(ChunkEmbedding).where(ChunkEmbedding.user_id == user_id)
        ).all()
        document = db.session.get(Document, document_id)

    assert first.indexed_chunks == 2
    assert second.indexed_chunks == 0
    assert second.unchanged_chunks == 2
    assert embedder.encoded_texts == encoded_after_first == 2
    assert manager.load(user_id).index.ntotal == 2
    assert {row.chunk_id for row in metadata} == set(chunk_ids)
    assert all(row.model_identifier == embedder.model_name for row in metadata)
    assert all(row.embedding_dimension == 3 for row in metadata)
    assert document.indexing_status == "completed"


def test_modified_chunk_is_reembedded_and_rebuild_replaces_index(app):
    embedder = TinyEmbedder()
    user_id = add_student(app, "Avery", "avery-change@example.edu")
    document_id, chunk_ids = add_document(
        app, user_id, "Course.pdf", ["Biology photosynthesis notes."]
    )
    manager = manager_for(app, embedder)

    with app.app_context():
        initial = index_document(user_id, document_id, embedder=embedder, manager=manager)
        chunk = db.session.get(DocumentChunk, chunk_ids[0])
        old_hash = content_hash(chunk.content)
        chunk.content = "History of an empire and its archives."
        db.session.commit()
        changed = index_document(user_id, document_id, embedder=embedder, manager=manager)
        row = db.session.get(ChunkEmbedding, chunk_ids[0])
        new_hash = row.content_hash
        rebuild = rebuild_user_index(user_id, embedder=embedder, manager=manager)

    assert initial.indexed_chunks == 1
    assert changed.indexed_chunks == 1
    assert new_hash != old_hash
    assert manager.load(user_id).index.ntotal == 1
    assert rebuild.rebuilt is True
    assert rebuild.indexed_chunks == 1
    assert manager.load(user_id).index.ntotal == 1


def test_search_returns_nearest_owned_chunk_with_source_page_metadata(app):
    embedder = TinyEmbedder()
    user_id = add_student(app, "Avery", "avery-search@example.edu")
    add_document(
        app,
        user_id,
        "Biology workbook.pdf",
        ["Biology photosynthesis converts light into chemical energy."],
        pages=[6],
    )
    add_document(app, user_id, "History.pdf", ["History of the ancient empire."])
    manager = manager_for(app, embedder)

    with app.app_context():
        results = search_user_documents(
            user_id,
            "biology and photosynthesis",
            top_k=5,
            relevance_threshold=0.8,
            embedder=embedder,
            manager=manager,
        )

    assert len(results) == 1
    assert results[0].document_filename == "Biology workbook.pdf"
    assert results[0].start_page == results[0].end_page == 6
    assert results[0].cosine_similarity == pytest.approx(1.0)
    assert results[0].model_identifier == embedder.model_name


def test_separate_user_indexes_and_sql_ownership_prevent_cross_user_search(app):
    embedder = TinyEmbedder()
    owner_id = add_student(app, "Owner", "owner-search@example.edu")
    other_id = add_student(app, "Other", "other-search@example.edu")
    add_document(app, owner_id, "Owner biology.pdf", ["Biology owner-only photosynthesis notes."])
    add_document(app, other_id, "Private biology.pdf", ["Biology private student material."])

    with app.app_context():
        owner_results = search_user_documents(
            owner_id, "biology", embedder=embedder, manager=manager_for(app, embedder)
        )
        other_results = search_user_documents(
            other_id, "biology", embedder=embedder, manager=manager_for(app, embedder)
        )

    assert [result.document_filename for result in owner_results] == ["Owner biology.pdf"]
    assert [result.document_filename for result in other_results] == ["Private biology.pdf"]
    assert not set(result.chunk_id for result in owner_results) & set(
        result.chunk_id for result in other_results
    )
    assert manager_for(app, embedder).bundle_path(owner_id) != manager_for(app, embedder).bundle_path(other_id)


def test_deleted_documents_are_pruned_before_search_results_are_returned(app):
    embedder = TinyEmbedder()
    user_id = add_student(app, "Avery", "avery-delete-search@example.edu")
    deleted_doc_id, deleted_chunks = add_document(
        app, user_id, "Deleted biology.pdf", ["Biology deleted private text."]
    )
    keep_doc_id, _ = add_document(app, user_id, "Kept history.pdf", ["History retained course text."])
    manager = manager_for(app, embedder)

    with app.app_context():
        index_user_documents(user_id, embedder=embedder, manager=manager)
        deleted = db.session.get(Document, deleted_doc_id)
        db.session.delete(deleted)
        db.session.commit()
        results = search_user_documents(
            user_id, "biology", embedder=embedder, manager=manager
        )
        remaining = manager.load(user_id)
        assert db.session.get(Document, keep_doc_id) is not None

    assert all(result.document_id != deleted_doc_id for result in results)
    assert all(result.chunk_id not in deleted_chunks for result in results)
    assert len(remaining.vectors) == 1
    assert all(record.document_id == keep_doc_id for record in remaining.vectors.values())


def test_missing_index_is_recreated_and_corrupt_index_is_rebuilt(app):
    embedder = TinyEmbedder()
    user_id = add_student(app, "Avery", "avery-recovery@example.edu")
    document_id, _ = add_document(app, user_id, "Recovery.pdf", ["Chemistry molecules form bonds."])
    manager = manager_for(app, embedder)

    with app.app_context():
        index_document(user_id, document_id, embedder=embedder, manager=manager)
        manager.bundle_path(user_id).unlink()
        manager.invalidate(user_id)
        missing = index_document(user_id, document_id, embedder=embedder, manager=manager)
        assert missing.indexed_chunks == 1
        assert manager.load(user_id).index.ntotal == 1
        manager.bundle_path(user_id).write_bytes(b"corrupt index bundle")
        manager.invalidate(user_id)
        rebuilt = index_document(user_id, document_id, embedder=embedder, manager=manager)

    assert rebuilt.rebuilt is True
    assert rebuilt.indexed_chunks == 1
    assert manager.load(user_id).index.ntotal == 1


def test_corrupt_bundle_load_raises_a_recoverable_error(tmp_path):
    manager = FaissIndexManager(tmp_path, "test-model", 3)
    path = manager.bundle_path(1)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not an NPZ")

    with pytest.raises(CorruptVectorIndexError):
        manager.load(1)


def test_student_without_processed_documents_gets_empty_search(app):
    user_id = add_student(app, "Avery", "avery-empty@example.edu")
    embedder = TinyEmbedder()
    manager = manager_for(app, embedder)

    with app.app_context():
        results = search_user_documents(
            user_id, "biology", embedder=embedder, manager=manager
        )

    assert results == []
    assert embedder.encoded_texts == 0


def test_index_command_clears_a_stale_bundle_for_a_student_with_no_processed_docs(app):
    user_id = add_student(app, "Avery", "avery-stale-empty@example.edu")
    embedder = TinyEmbedder()
    manager = manager_for(app, embedder)
    snapshot = manager.empty_snapshot()
    snapshot.index.add_with_ids(
        np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
        np.asarray([73], dtype=np.int64),
    )
    snapshot.vectors = {
        73: VectorRecord(73, "stale-chunk", 42, content_hash("old biology"))
    }
    manager.save(user_id, snapshot)

    with app.app_context():
        summary = index_user_documents(user_id, embedder=embedder, manager=manager)

    assert summary.document_count == 0
    assert summary.removed_vectors == 1
    assert not manager.bundle_path(user_id).exists()


def test_search_rejects_blank_or_overlong_queries(app):
    user_id = add_student(app, "Avery", "avery-query@example.edu")
    with app.app_context(), pytest.raises(ValueError, match="Enter a question"):
        search_user_documents(user_id, "  ")
    with app.app_context(), pytest.raises(ValueError, match="characters or fewer"):
        search_user_documents(user_id, "q" * 2001)


def test_indexing_rejects_unowned_or_unprocessed_documents(app):
    embedder = TinyEmbedder()
    first_user = add_student(app, "Avery", "avery-owner-index@example.edu")
    second_user = add_student(app, "Jordan", "jordan-owner-index@example.edu")
    document_id, _ = add_document(app, second_user, "Private.pdf", ["Chemistry molecules."])
    manager = manager_for(app, embedder)

    with app.app_context(), pytest.raises(IndexingError, match="not available"):
        index_document(first_user, document_id, embedder=embedder, manager=manager)
