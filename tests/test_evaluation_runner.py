"""Mocked baseline/RAG experiment, persistence, and resume tests."""

import json

import pytest

from app.evaluation.dataset import DEFAULT_DATASET_PATH, load_dataset
from app.evaluation.runner import EvaluationRunError, run_experiment
from app.extensions import db
from app.models import Conversation, Document, EvaluationResult, EvaluationRun
from app.rag.llm import GenerationResult, GroqModelUnavailableError, GroqRateLimitError
from app.rag.retrieval import SearchResult
from tests.conftest import add_user


def valid_dataset(tmp_path):
    payload = {
        "dataset_version": "biology-run-test-v1",
        "title": "Verified biology runner set",
        "status": "validated",
        "preparation_method": "Verified test fixture, not a research claim.",
        "questions": [{
            "question_id": "BIO-R01",
            "question": "What role does chlorophyll play?",
            "topic": "photosynthesis",
            "category": "factual",
            "answerability": "answerable",
            "reference_answer": "It absorbs light energy.",
            "expected_sources": [{"document_filename": "Biology.pdf", "page_start": 1, "page_end": 1}],
            "validation_status": "verified",
            "is_example": False,
        }],
    }
    path = tmp_path / "verified_dataset.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return load_dataset(path)


def prepare_corpus(app):
    with app.app_context():
        owner = add_user("Evaluation Corpus Owner", "evaluation-corpus@example.edu")
        document = Document(
            user_id=owner.id,
            filename="private-evaluation.pdf",
            original_filename="Biology.pdf",
            page_count=4,
            processing_status="completed",
            indexing_status="completed",
        )
        db.session.add(document)
        db.session.commit()
        app.config.update(
            EVALUATION_CORPUS_USER_ID=owner.id,
            GROQ_API_KEY="test-key",
            GROQ_MODEL="llama-3.3-70b-versatile",
            EVALUATION_DELAY_SECONDS=0.0,
            EVALUATION_BASELINE_TEMPERATURE=0.2,
            EVALUATION_GENERATION_TOKENS=512,
            RAG_MAX_COMPLETION_TOKENS=512,
            RAG_MAX_CONTEXT_TOKENS=12000,
            RAG_TOP_K=5,
            RAG_RELEVANCE_THRESHOLD=None,
            EMBEDDING_MODEL="test-embedding-model",
        )
        return owner.id, document.id


def source_result(document_id):
    return SearchResult(
        chunk_id="biology-test-chunk",
        document_id=document_id,
        document_filename="Biology.pdf",
        start_page=1,
        end_page=1,
        chunk_text="Chlorophyll absorbs light energy and helps drive the photosynthetic process in plant cells.",
        cosine_similarity=0.91,
        model_identifier="test-embedding-model",
    )


class FakeProvider:
    model = "llama-3.3-70b-versatile"

    def __init__(self, *, fail_rag_once=False):
        self.fail_rag_once = fail_rag_once
        self.calls = []

    def generate_result(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        is_baseline = "No reference documents" in messages[0]["content"]
        if not is_baseline and self.fail_rag_once:
            self.fail_rag_once = False
            raise GroqRateLimitError("The mock provider is rate limiting this request.")
        answer = "Chlorophyll absorbs light energy." if is_baseline else (
            "The retrieved passage supports this answer [S1]. Unsupported marker [S99]."
        )
        return GenerationResult(
            text=answer,
            model_identifier=self.model,
            input_tokens=120,
            output_tokens=18,
        )


def patch_retrieval(monkeypatch, result):
    monkeypatch.setattr("app.evaluation.runner.search_user_documents", lambda *_args, **_kwargs: [result])
    monkeypatch.setattr("app.evaluation.runner.verify_retrieved_sources", lambda _user_id, hits: hits)


def test_runner_compares_identical_questions_and_persists_real_condition_records(app, tmp_path, monkeypatch):
    dataset = valid_dataset(tmp_path)
    owner_id, document_id = prepare_corpus(app)
    provider = FakeProvider()
    patch_retrieval(monkeypatch, source_result(document_id))
    monkeypatch.setattr("app.evaluation.runner.groq_service_from_config", lambda: provider)

    with app.app_context():
        run = run_experiment(dataset, delay_seconds=0)
        results = db.session.scalars(
            db.select(EvaluationResult).where(EvaluationResult.evaluation_run_id == run.id)
        ).all()
        saved_run_id = run.id

        assert run.status == "completed"
        assert run.completed_questions == 1
        assert len(results) == 2
        assert {result.condition for result in results} == {"baseline", "rag"}
        assert {result.question_id for result in results} == {"BIO-R01"}
        assert {result.question for result in results} == {dataset.questions[0].question}
        baseline = next(result for result in results if result.condition == "baseline")
        rag = next(result for result in results if result.condition == "rag")
        assert baseline.retrieved_sources == []
        assert baseline.citations == []
        assert baseline.input_tokens == 120
        assert baseline.estimated_cost is None
        assert rag.retrieval_metadata["context_used"] is True
        assert rag.retrieved_sources[0]["document_id"] == document_id
        assert rag.citations[0]["source_id"] == "S1"
        assert "S99" not in rag.generated_answer
        assert rag.citation_identifier_valid is False
        assert rag.correctness_score is None and rag.score_source == "unreviewed"
        assert db.session.scalar(db.select(db.func.count(Conversation.id))) == 0
        assert run.corpus_user_id == owner_id
        assert len(provider.calls) == 2
        assert "No reference documents" in provider.calls[0][0][0]["content"]
        assert "<verified_evidence_json>" in provider.calls[1][0][1]["content"]
        assert provider.calls[0][1]["temperature"] == provider.calls[1][1]["temperature"]

    with app.app_context():
        assert db.session.get(EvaluationRun, saved_run_id).status == "completed"


def test_resume_skips_success_and_retries_failed_pair_without_duplicates(app, tmp_path, monkeypatch):
    dataset = valid_dataset(tmp_path)
    _owner_id, document_id = prepare_corpus(app)
    patch_retrieval(monkeypatch, source_result(document_id))
    first_provider = FakeProvider(fail_rag_once=True)
    monkeypatch.setattr("app.evaluation.runner.groq_service_from_config", lambda: first_provider)

    with app.app_context():
        first = run_experiment(dataset, delay_seconds=0)
        run_id = first.id
        assert first.status == "partial"
        assert first.completed_questions == 0
        baseline = db.session.scalar(
            db.select(EvaluationResult).where(
                EvaluationResult.evaluation_run_id == run_id,
                EvaluationResult.condition == "baseline",
            )
        )
        failed_rag = db.session.scalar(
            db.select(EvaluationResult).where(
                EvaluationResult.evaluation_run_id == run_id,
                EvaluationResult.condition == "rag",
            )
        )
        assert baseline.status == "completed"
        assert failed_rag.status == "failed"
        assert failed_rag.error_code == "groq_rate_limited"
        assert failed_rag.generated_answer is None
        assert len(first_provider.calls) == 2

    second_provider = FakeProvider()
    monkeypatch.setattr("app.evaluation.runner.groq_service_from_config", lambda: second_provider)
    with app.app_context():
        resumed = run_experiment(dataset, delay_seconds=0, resume_run_id=run_id)
        count = db.session.scalar(
            db.select(db.func.count(EvaluationResult.id)).where(
                EvaluationResult.evaluation_run_id == run_id
            )
        )
        assert resumed.id == run_id
        assert resumed.status == "completed"
        assert resumed.completed_questions == 1
        assert count == 2
        assert len(second_provider.calls) == 1
        assert "No reference documents" not in second_provider.calls[0][0][0]["content"]


def test_runner_requires_validated_dataset_and_designated_corpus(app, tmp_path):
    app.config.update(EVALUATION_CORPUS_USER_ID=1, GROQ_API_KEY="test-key")
    with app.app_context():
        with pytest.raises(EvaluationRunError, match="verified dataset"):
            run_experiment(load_dataset(DEFAULT_DATASET_PATH, require_validated=False))


def test_runner_rejects_ambiguous_duplicate_pdf_filenames(app, tmp_path):
    dataset = valid_dataset(tmp_path)
    owner_id, _document_id = prepare_corpus(app)
    with app.app_context():
        db.session.add(Document(
            user_id=owner_id,
            filename="second-private-copy.pdf",
            original_filename="Biology.pdf",
            page_count=4,
            processing_status="completed",
            indexing_status="completed",
        ))
        db.session.commit()
        with pytest.raises(EvaluationRunError, match="duplicate original PDF filenames"):
            run_experiment(dataset, delay_seconds=0)


def test_model_access_failure_is_persisted_without_generation(app, tmp_path, monkeypatch):
    dataset = valid_dataset(tmp_path)
    prepare_corpus(app)

    class UnavailableProvider:
        def verify_model(self):
            raise GroqModelUnavailableError("Configured model is unavailable.")

        def generate_result(self, *_args, **_kwargs):
            raise AssertionError("Generation must not run after model verification fails.")

    monkeypatch.setattr(
        "app.evaluation.runner.groq_service_from_config", lambda: UnavailableProvider()
    )
    with app.app_context():
        run = run_experiment(dataset, delay_seconds=0)
        rows = db.session.scalars(
            db.select(EvaluationResult).where(EvaluationResult.evaluation_run_id == run.id)
        ).all()
        assert run.status == "failed"
        assert run.model_verification_latency_ms is not None
        assert len(rows) == 2
        assert {row.status for row in rows} == {"failed"}
        assert {row.error_code for row in rows} == {"groq_model_unavailable"}
        assert all(row.generated_answer is None for row in rows)
