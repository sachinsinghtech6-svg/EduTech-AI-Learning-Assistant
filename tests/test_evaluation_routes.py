"""Research access control, dashboard, manual review, and export tests."""

import json

from app.extensions import db
from app.models import EvaluationResult, EvaluationRun
from tests.conftest import add_user, csrf_token, post_form


def sign_in(client, app, email, *, allowlisted=False):
    with app.app_context():
        add_user("Research Reviewer", email)
    if allowlisted:
        app.config["EVALUATION_ADMIN_EMAILS"] = (email,)
    return post_form(
        client,
        "/auth/login",
        {"email": email, "password": "secure-password-123"},
    )


def add_run(app, admin_email="research-admin@example.edu"):
    with app.app_context():
        # Reuse the signed-in account; create a separate owner for the designated corpus.
        from app.models import User
        admin = db.session.scalar(db.select(User).where(User.email == admin_email))
        corpus_owner = add_user("Corpus Owner", "research-corpus@example.edu")
        run = EvaluationRun(
            dataset_version="biology-reviewed-v1",
            dataset_sha256="a" * 64,
            model_identifier="llama-3.3-70b-versatile",
            embedding_model_identifier="test-embedding-model",
            retrieval_configuration_json=json.dumps({"top_k": 5}),
            generation_configuration_json=json.dumps({"temperature": 0.2}),
            status="completed",
            total_questions=1,
            completed_questions=1,
            created_by_user_id=admin.id,
            corpus_user_id=corpus_owner.id,
        )
        db.session.add(run)
        db.session.flush()
        baseline = EvaluationResult(
            evaluation_run_id=run.id,
            question_id="BIO-101",
            condition="baseline",
            question="What role does chlorophyll play?",
            topic="photosynthesis",
            category="factual",
            answerability="answerable",
            reference_answer="It absorbs light energy.",
            reference_sources_json=json.dumps([{"document_filename": "Biology.pdf", "page_start": 4, "page_end": 4}]),
            generated_answer="=HYPERLINK(\"https://example.invalid\",\"unsafe spreadsheet formula\")",
            status="completed",
            score_source="unreviewed",
            response_latency_ms=100,
            retrieval_latency_ms=0,
            generation_latency_ms=100,
        )
        rag = EvaluationResult(
            evaluation_run_id=run.id,
            question_id="BIO-101",
            condition="rag",
            question=baseline.question,
            topic=baseline.topic,
            category=baseline.category,
            answerability=baseline.answerability,
            reference_answer=baseline.reference_answer,
            reference_sources_json=baseline.reference_sources_json,
            generated_answer="Chlorophyll absorbs light energy [S1].",
            retrieved_sources_json=json.dumps([{
                "source_id": "S1", "document_id": 9, "filename": "Biology.pdf",
                "page_start": 4, "page_end": 4, "passage": "Verified test passage.",
                "cosine_similarity": 0.9,
            }]),
            citations_json=json.dumps([{
                "source_id": "S1", "document_id": 9, "filename": "Biology.pdf",
                "page": 4, "excerpt": "Verified test passage.",
            }]),
            retrieval_metadata_json=json.dumps({"context_used": True}),
            generation_metadata_json=json.dumps({"context_included": True}),
            status="completed",
            citation_identifier_valid=True,
            score_source="unreviewed",
            model_identifier="llama-3.3-70b-versatile",
            response_latency_ms=170,
            retrieval_latency_ms=40,
            generation_latency_ms=130,
            input_tokens=120,
            output_tokens=15,
        )
        db.session.add_all([baseline, rag])
        db.session.commit()
        return run.id, baseline.id, rag.id


def test_research_pages_are_login_and_allowlist_protected(client, app):
    assert client.get("/research/").status_code == 302
    sign_in(client, app, "student@example.edu")
    forbidden = client.get("/research/")
    assert forbidden.status_code == 403
    html = client.get("/dashboard/").get_data(as_text=True)
    assert ">Research</a>" not in html


def test_admin_dashboard_shows_empty_template_warning_without_fake_charts(client, app):
    sign_in(client, app, "research-admin@example.edu", allowlisted=True)

    response = client.get("/research/")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "No evaluation runs saved" in html
    assert "25 illustrative questions" in html
    assert "No result or chart is generated from them" in html
    assert "id=\"qualityChart\"" not in html
    assert "href=\"/research/\"" in client.get("/dashboard/").get_data(as_text=True)


def test_saved_run_dashboard_question_inspection_review_and_exports(client, app):
    sign_in(client, app, "research-admin@example.edu", allowlisted=True)
    run_id, baseline_id, rag_id = add_run(app)

    dashboard = client.get(f"/research/?run_id={run_id}")
    html = dashboard.get_data(as_text=True)
    assert dashboard.status_code == 200
    assert "biology-reviewed-v1" in html
    assert "100.00" in html or "100.0" in html
    assert "id=\"qualityChart\"" in html
    assert "human review" in html.lower()

    detail = client.get(f"/research/{run_id}")
    detail_html = detail.get_data(as_text=True)
    assert detail.status_code == 200
    assert "What role does chlorophyll play?" in detail_html
    assert "Verified test passage." in detail_html
    assert "Not yet human reviewed" in detail_html

    invalid_token = csrf_token(client, "/research/")
    invalid = client.post(
        f"/research/results/{baseline_id}/review",
        data={"unsupported_claim_count": "3", "total_claim_count": "2", "csrf_token": invalid_token},
    )
    assert invalid.status_code == 400

    reviewed_token = csrf_token(client, "/research/")
    reviewed = client.post(
        f"/research/results/{baseline_id}/review",
        data={"correctness_score": "4", "relevance_score": "5", "completeness_score": "3",
              "unsupported_claim_count": "1", "total_claim_count": "4",
              "review_notes": "Reviewed against the verified reference.", "csrf_token": reviewed_token},
    )
    assert reviewed.status_code == 302
    with app.app_context():
        baseline = db.session.get(EvaluationResult, baseline_id)
        assert baseline.score_source == "human"
        assert baseline.reviewer.email == "research-admin@example.edu"
        assert baseline.correctness_score == 4

    reviewed_rag_token = csrf_token(client, "/research/")
    reviewed_rag = client.post(
        f"/research/results/{rag_id}/review",
        data={"correctness_score": "5", "relevance_score": "5", "completeness_score": "4",
              "groundedness_score": "4", "citation_support_score": "5",
              "unsupported_claim_count": "0", "total_claim_count": "3",
              "csrf_token": reviewed_rag_token},
    )
    assert reviewed_rag.status_code == 302

    export = client.get(f"/research/{run_id}/export.csv")
    csv_text = export.get_data(as_text=True)
    assert export.status_code == 200
    assert "dataset_version" in csv_text
    assert "' =HYPERLINK" not in csv_text
    assert "'=HYPERLINK" in csv_text
    assert "llama-3.3-70b-versatile" in csv_text
    summary = client.get(f"/research/{run_id}/summary.md")
    assert summary.status_code == 200
    assert "Paired score differences" in summary.get_data(as_text=True)
    assert "No significance test is performed" in summary.get_data(as_text=True)


def test_research_run_and_result_routes_do_not_leak_between_admins(client, app):
    sign_in(client, app, "research-admin@example.edu", allowlisted=True)
    run_id, _baseline_id, _rag_id = add_run(app)
    app.config["EVALUATION_ADMIN_EMAILS"] = ("another-admin@example.edu",)

    assert client.get(f"/research/{run_id}").status_code == 403
    assert client.get(f"/research/{run_id}/export.csv").status_code == 403
