"""Allowlisted research dashboard, question review, and export routes."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone

from flask import Blueprint, abort, current_app, make_response, redirect, render_template, request, url_for
from flask_login import current_user, login_required
from sqlalchemy import select

from app.evaluation.access import evaluation_admin_required
from app.evaluation.dataset import DEFAULT_DATASET_PATH, load_dataset
from app.evaluation.metrics import ReviewValidationError, build_chart_data, build_summary, validate_review
from app.evaluation.research import format_summary_markdown
from app.extensions import db
from app.models import EvaluationResult, EvaluationRun


research_bp = Blueprint("research", __name__, url_prefix="/research")


@research_bp.get("/")
@login_required
@evaluation_admin_required
def dashboard():
    runs = db.session.scalars(
        select(EvaluationRun).order_by(EvaluationRun.started_at.desc(), EvaluationRun.id.desc())
    ).all()
    requested_id = request.args.get("run_id", type=int)
    selected = next((run for run in runs if run.id == requested_id), None) if requested_id else None
    if requested_id and selected is None:
        abort(404)
    if selected is None and runs:
        selected = runs[0]
    summary = build_summary(selected.results) if selected else None
    try:
        draft_dataset = load_dataset(
            DEFAULT_DATASET_PATH,
            max_questions=int(current_app.config.get("EVALUATION_MAX_QUESTIONS", 30)),
            require_validated=False,
        )
    except ValueError:
        draft_dataset = None
    return render_template(
        "evaluation/index.html",
        runs=runs,
        selected_run=selected,
        summary=summary,
        chart_data=build_chart_data(summary) if summary else None,
        dataset_template=draft_dataset,
    )


@research_bp.get("/<int:run_id>")
@login_required
@evaluation_admin_required
def detail(run_id: int):
    run = db.session.get(EvaluationRun, run_id)
    if run is None:
        abort(404)
    results = db.session.scalars(
        select(EvaluationResult)
        .where(EvaluationResult.evaluation_run_id == run.id)
        .order_by(EvaluationResult.question_id, EvaluationResult.condition)
    ).all()
    grouped: dict[str, dict[str, EvaluationResult]] = {}
    for result in results:
        grouped.setdefault(result.question_id, {})[result.condition] = result
    questions = [
        {"question_id": question_id, "baseline": pair.get("baseline"), "rag": pair.get("rag")}
        for question_id, pair in grouped.items()
    ]
    return render_template("evaluation/detail.html", run=run, questions=questions)


@research_bp.post("/results/<int:result_id>/review")
@login_required
@evaluation_admin_required
def review_result(result_id: int):
    result = db.session.get(EvaluationResult, result_id)
    if result is None:
        abort(404)
    if result.status != "completed":
        abort(400, description="Failed generations cannot be scored as answers.")

    try:
        correctness = _parse_score("correctness_score")
        relevance = _parse_score("relevance_score")
        completeness = _parse_score("completeness_score")
        groundedness = _parse_score("groundedness_score")
        citation_support = _parse_score("citation_support_score")
        unsupported_count = _parse_optional_int("unsupported_claim_count")
        total_count = _parse_optional_int("total_claim_count")
        validate_review(
            condition=result.condition,
            correctness_score=correctness,
            relevance_score=relevance,
            completeness_score=completeness,
            groundedness_score=groundedness,
            citation_support_score=citation_support,
            unsupported_claim_count=unsupported_count,
            total_claim_count=total_count,
            citation_identifier_valid=result.citation_identifier_valid,
        )
    except (ValueError, ReviewValidationError) as exc:
        abort(400, description=str(exc))

    result.correctness_score = correctness
    result.relevance_score = relevance
    result.completeness_score = completeness
    result.groundedness_score = groundedness
    result.citation_support_score = citation_support
    result.unsupported_claim_count = unsupported_count
    result.total_claim_count = total_count
    result.review_notes = request.form.get("review_notes", "").strip()[:3000] or None
    has_review = any(
        value is not None
        for value in (correctness, relevance, completeness, groundedness, citation_support,
                      unsupported_count, total_count)
    ) or bool(result.review_notes)
    result.score_source = "human" if has_review else "unreviewed"
    result.reviewer_user_id = current_user.id if has_review else None
    result.reviewed_at = datetime.now(timezone.utc) if has_review else None
    db.session.commit()
    return redirect(url_for("research.detail", run_id=result.evaluation_run_id) + f"#question-{result.question_id}")


@research_bp.get("/<int:run_id>/export.csv")
@login_required
@evaluation_admin_required
def export_csv(run_id: int):
    run = db.session.get(EvaluationRun, run_id)
    if run is None:
        abort(404)
    results = db.session.scalars(
        select(EvaluationResult)
        .where(EvaluationResult.evaluation_run_id == run.id)
        .order_by(EvaluationResult.question_id, EvaluationResult.condition)
    ).all()
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow([
        "dataset_version", "run_id", "question_id", "question", "topic", "category",
        "answerability", "condition", "status", "generated_answer", "reference_answer",
        "reference_sources", "retrieved_sources", "citations", "correctness_score",
        "relevance_score", "completeness_score", "groundedness_score",
        "citation_identifier_valid", "citation_support_score", "unsupported_claim_count",
        "total_claim_count", "score_source", "reviewer_email", "review_notes",
        "response_latency_ms", "retrieval_latency_ms", "generation_latency_ms",
        "input_tokens", "output_tokens", "estimated_cost", "model_identifier",
        "error_code", "error_message",
    ])
    for result in results:
        writer.writerow([
            _csv_safe(run.dataset_version), run.id, result.question_id, _csv_safe(result.question),
            _csv_safe(result.topic), result.category, result.answerability, result.condition,
            result.status, _csv_safe(result.generated_answer), _csv_safe(result.reference_answer),
            _csv_json(result.reference_sources_json), _csv_json(result.retrieved_sources_json),
            _csv_json(result.citations_json), result.correctness_score, result.relevance_score,
            result.completeness_score, result.groundedness_score,
            _bool_csv(result.citation_identifier_valid), result.citation_support_score,
            result.unsupported_claim_count, result.total_claim_count, result.score_source,
            _csv_safe(result.reviewer.email) if result.reviewer else "", _csv_safe(result.review_notes),
            result.response_latency_ms, result.retrieval_latency_ms, result.generation_latency_ms,
            result.input_tokens, result.output_tokens, result.estimated_cost,
            result.model_identifier, result.error_code, _csv_safe(result.error_message),
        ])
    response = make_response("\ufeff" + output.getvalue())
    response.headers["Content-Type"] = "text/csv; charset=utf-8"
    response.headers["Content-Disposition"] = f'attachment; filename="edutech-evaluation-run-{run.id}.csv"'
    response.headers["Cache-Control"] = "no-store"
    return response


@research_bp.get("/<int:run_id>/summary.md")
@login_required
@evaluation_admin_required
def export_summary(run_id: int):
    run = db.session.get(EvaluationRun, run_id)
    if run is None:
        abort(404)
    results = db.session.scalars(
        select(EvaluationResult).where(EvaluationResult.evaluation_run_id == run.id)
    ).all()
    response = make_response(format_summary_markdown(run, results))
    response.headers["Content-Type"] = "text/markdown; charset=utf-8"
    response.headers["Content-Disposition"] = f'attachment; filename="edutech-evaluation-run-{run.id}-summary.md"'
    response.headers["Cache-Control"] = "no-store"
    return response


def _parse_score(name: str) -> int | None:
    raw = request.form.get(name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name.replace('_', ' ').title()} must be from 1 to 5.") from exc


def _parse_optional_int(name: str) -> int | None:
    raw = request.form.get(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name.replace('_', ' ').title()} must be a whole number.") from exc
    if value < 0:
        raise ValueError(f"{name.replace('_', ' ').title()} cannot be negative.")
    return value


def _csv_safe(value) -> str:
    if value is None:
        return ""
    text = str(value)
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")) else text


def _csv_json(value: str | None) -> str:
    try:
        return json.dumps(json.loads(value or "[]"), ensure_ascii=False, separators=(",", ":"))
    except (TypeError, json.JSONDecodeError):
        return "[]"


def _bool_csv(value: bool | None) -> str:
    return "" if value is None else ("true" if value else "false")
