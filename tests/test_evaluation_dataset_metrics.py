"""Dataset validation, scoring rules, and paired summary tests."""

import json
from types import SimpleNamespace

import pytest

from app.evaluation.dataset import (
    DEFAULT_DATASET_PATH,
    DatasetValidationError,
    load_dataset,
)
from app.evaluation.metrics import (
    ReviewValidationError,
    build_chart_data,
    build_summary,
    unsupported_claim_rate,
    validate_review,
)


def write_dataset(tmp_path, *, rows=None, status="validated"):
    payload = {
        "dataset_version": "biology-test-v1",
        "title": "Biology test set",
        "status": status,
        "preparation_method": "Pages checked by the project reviewer against the named corpus PDF.",
        "questions": rows or [
            {
                "question_id": "BIO-T01",
                "question": "What does chlorophyll do?",
                "topic": "photosynthesis",
                "category": "factual",
                "answerability": "answerable",
                "reference_answer": "It absorbs light energy.",
                "expected_sources": [{"document_filename": "Biology.pdf", "page_start": 4, "page_end": 4}],
                "validation_status": "verified",
                "is_example": False,
            },
            {
                "question_id": "BIO-T02",
                "question": "Does the corpus describe protein Zeta-19?",
                "topic": "out-of-corpus",
                "category": "evidence-check",
                "answerability": "unanswerable",
                "reference_answer": "The checked corpus does not contain enough evidence to answer.",
                "expected_sources": [],
                "validation_status": "verified",
                "is_example": False,
            },
        ],
    }
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path, payload


def result(**overrides):
    values = {
        "condition": "baseline",
        "question_id": "BIO-001",
        "status": "completed",
        "score_source": "human",
        "correctness_score": 4,
        "relevance_score": 5,
        "completeness_score": 3,
        "groundedness_score": None,
        "citation_support_score": None,
        "citation_identifier_valid": None,
        "unsupported_claim_count": 1,
        "total_claim_count": 4,
        "response_latency_ms": 100.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_template_is_loadable_for_review_but_cannot_be_run():
    draft = load_dataset(DEFAULT_DATASET_PATH, require_validated=False)
    assert draft.status == "draft"
    assert len(draft.questions) == 25
    assert all(question.is_example for question in draft.questions)

    with pytest.raises(DatasetValidationError, match="is a draft"):
        load_dataset(DEFAULT_DATASET_PATH)


def test_dataset_validates_stable_ids_reference_sources_and_answerability(tmp_path):
    path, _payload = write_dataset(tmp_path)

    dataset = load_dataset(path)

    assert dataset.version == "biology-test-v1"
    assert [question.question_id for question in dataset.questions] == ["BIO-T01", "BIO-T02"]
    assert dataset.questions[0].expected_sources[0]["page_start"] == 4
    assert dataset.questions[1].answerability == "unanswerable"
    assert len(dataset.sha256) == 64


@pytest.mark.parametrize("invalid", [
    "duplicate_id", "duplicate_question", "missing_reference", "missing_pages", "unknown_category", "unverified"
])
def test_dataset_rejects_invalid_or_unverified_rows(tmp_path, invalid):
    path, payload = write_dataset(tmp_path)
    rows = payload["questions"]
    if invalid == "duplicate_id":
        rows[1]["question_id"] = rows[0]["question_id"]
    elif invalid == "duplicate_question":
        rows[1]["question"] = rows[0]["question"]
    elif invalid == "missing_reference":
        rows[0]["reference_answer"] = None
    elif invalid == "missing_pages":
        rows[0]["expected_sources"] = []
    elif invalid == "unknown_category":
        rows[0]["category"] = {"unexpected": "object"}
    elif invalid == "unverified":
        rows[0]["validation_status"] = "needs_validation"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(DatasetValidationError):
        load_dataset(path)


def test_question_limit_and_hash_are_enforced(tmp_path):
    path, payload = write_dataset(tmp_path)
    with pytest.raises(DatasetValidationError, match="configured limit"):
        load_dataset(path, max_questions=1)
    first_hash = load_dataset(path).sha256
    payload["preparation_method"] += " Updated notes."
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_dataset(path).sha256 != first_hash


def test_manual_review_scores_and_claim_counts_use_documented_bounds():
    validate_review(
        condition="rag",
        correctness_score=5,
        relevance_score=4,
        completeness_score=3,
        groundedness_score=4,
        citation_support_score=3,
        unsupported_claim_count=2,
        total_claim_count=7,
        citation_identifier_valid=True,
    )
    with pytest.raises(ReviewValidationError, match="from 1 to 5"):
        validate_review(
            condition="baseline",
            correctness_score=6,
            relevance_score=None,
            completeness_score=None,
            groundedness_score=None,
            citation_support_score=None,
            unsupported_claim_count=None,
            total_claim_count=None,
            citation_identifier_valid=None,
        )
    with pytest.raises(ReviewValidationError, match="cannot exceed"):
        validate_review(
            condition="rag",
            correctness_score=None,
            relevance_score=None,
            completeness_score=None,
            groundedness_score=None,
            citation_support_score=None,
            unsupported_claim_count=3,
            total_claim_count=2,
            citation_identifier_valid=None,
        )
    with pytest.raises(ReviewValidationError, match="not applicable"):
        validate_review(
            condition="baseline",
            correctness_score=None,
            relevance_score=None,
            completeness_score=None,
            groundedness_score=2,
            citation_support_score=None,
            unsupported_claim_count=None,
            total_claim_count=None,
            citation_identifier_valid=None,
        )


def test_summary_uses_human_scores_paired_questions_and_known_claim_denominator():
    rows = [
        result(condition="baseline", question_id="Q1", correctness_score=3),
        result(condition="rag", question_id="Q1", correctness_score=5, groundedness_score=4,
               citation_support_score=3, citation_identifier_valid=True,
               unsupported_claim_count=0, total_claim_count=4),
        result(condition="baseline", question_id="Q2", correctness_score=4,
               unsupported_claim_count=1, total_claim_count=2),
        result(condition="rag", question_id="Q2", correctness_score=4, groundedness_score=5,
               citation_support_score=None, citation_identifier_valid=False,
               unsupported_claim_count=2, total_claim_count=6),
        result(condition="rag", question_id="Q3", score_source="unreviewed", correctness_score=1),
        result(condition="baseline", question_id="Q4", status="failed", correctness_score=None,
               response_latency_ms=None),
    ]

    summary = build_summary(rows)
    baseline = summary["conditions"]["baseline"]
    rag = summary["conditions"]["rag"]

    assert baseline["attempted"] == 3
    assert baseline["successful"] == 2
    assert baseline["failed"] == 1
    assert baseline["metrics"]["correctness_score"] == {"n": 2, "mean": 3.5, "median": 3.5, "p95": None}
    assert rag["metrics"]["correctness_score"]["n"] == 2  # Unreviewed score excluded.
    assert summary["paired_comparisons"]["correctness_score"]["n"] == 2
    assert summary["paired_comparisons"]["correctness_score"]["mean_rag_minus_baseline"] == 1.0
    assert baseline["unsupported_claims"] == {
        "unsupported_claims": 2, "total_claims": 6, "reviewed_answers": 2, "rate": 1 / 3,
    }
    assert baseline["metrics"]["groundedness_score"]["n"] == 0
    charts = build_chart_data(summary)
    assert charts["groundedness"]["values"] == [None, 4.5]
    assert charts["unsupported_claim_rate"]["denominators"] == [6, 10]
    assert charts["citation_identifier_validity"]["values"] == [None, 50.0]


def test_unsupported_rate_is_unavailable_without_a_manual_denominator():
    summary = unsupported_claim_rate([
        result(score_source="unreviewed", unsupported_claim_count=4, total_claim_count=5),
        result(score_source="human", unsupported_claim_count=None, total_claim_count=None),
    ])
    assert summary["rate"] is None
    assert summary["total_claims"] == 0


def test_p95_is_withheld_below_twenty_successful_samples():
    rows = [result(question_id=f"Q{i:02d}", response_latency_ms=float(i)) for i in range(19)]
    assert build_summary(rows)["conditions"]["baseline"]["latency_ms"]["p95"] is None
    rows.append(result(question_id="Q19", response_latency_ms=19.0))
    assert build_summary(rows)["conditions"]["baseline"]["latency_ms"]["p95"] is not None
