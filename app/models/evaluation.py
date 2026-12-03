"""Research evaluation run and question-condition result records."""

from datetime import datetime, timezone

from sqlalchemy import CheckConstraint, UniqueConstraint

from app.extensions import db


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class EvaluationRun(db.Model):
    """One reproducible pass over a versioned, verified evaluation dataset."""

    __tablename__ = "evaluation_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'partial', 'failed')",
            name="ck_evaluation_runs_status",
        ),
    )

    id = db.Column(db.Integer, primary_key=True)
    dataset_version = db.Column(db.String(120), nullable=False, index=True)
    dataset_sha256 = db.Column(db.String(64), nullable=False)
    model_identifier = db.Column(db.String(255), nullable=False)
    embedding_model_identifier = db.Column(db.String(255), nullable=True)
    retrieval_configuration_json = db.Column(db.Text, nullable=False, default="{}")
    generation_configuration_json = db.Column(db.Text, nullable=False, default="{}")
    started_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    completed_at = db.Column(db.DateTime(timezone=True), nullable=True)
    status = db.Column(db.String(16), nullable=False, default="pending", index=True)
    total_questions = db.Column(db.Integer, nullable=False, default=0)
    completed_questions = db.Column(db.Integer, nullable=False, default=0)
    error_summary = db.Column(db.Text, nullable=True)
    model_verification_latency_ms = db.Column(db.Float, nullable=True)
    created_by_user_id = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    corpus_user_id = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )

    results = db.relationship(
        "EvaluationResult",
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="EvaluationResult.question_id, EvaluationResult.condition",
    )
    created_by = db.relationship("User", foreign_keys=[created_by_user_id])
    corpus_owner = db.relationship("User", foreign_keys=[corpus_user_id])


class EvaluationResult(db.Model):
    """Persisted answer and human review for one question and condition."""

    __tablename__ = "evaluation_results"
    __table_args__ = (
        UniqueConstraint(
            "evaluation_run_id", "question_id", "condition",
            name="uq_evaluation_result_run_question_condition",
        ),
        CheckConstraint("condition IN ('baseline', 'rag')", name="ck_evaluation_results_condition"),
        CheckConstraint("status IN ('completed', 'failed')", name="ck_evaluation_results_status"),
        CheckConstraint("score_source IN ('unreviewed', 'human')", name="ck_evaluation_results_score_source"),
        CheckConstraint(
            "(correctness_score IS NULL OR correctness_score BETWEEN 1 AND 5) AND "
            "(relevance_score IS NULL OR relevance_score BETWEEN 1 AND 5) AND "
            "(completeness_score IS NULL OR completeness_score BETWEEN 1 AND 5) AND "
            "(groundedness_score IS NULL OR groundedness_score BETWEEN 1 AND 5) AND "
            "(citation_support_score IS NULL OR citation_support_score BETWEEN 1 AND 5)",
            name="ck_evaluation_results_scores_range",
        ),
        CheckConstraint(
            "(unsupported_claim_count IS NULL OR unsupported_claim_count >= 0) AND "
            "(total_claim_count IS NULL OR total_claim_count >= 0) AND "
            "(unsupported_claim_count IS NULL OR total_claim_count IS NULL OR "
            "total_claim_count >= unsupported_claim_count)",
            name="ck_evaluation_results_claim_counts",
        ),
    )

    id = db.Column(db.Integer, primary_key=True)
    evaluation_run_id = db.Column(
        db.Integer,
        db.ForeignKey("evaluation_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    question_id = db.Column(db.String(64), nullable=False)
    condition = db.Column(db.String(16), nullable=False)
    question = db.Column(db.Text, nullable=False)
    topic = db.Column(db.String(160), nullable=False, default="")
    category = db.Column(db.String(32), nullable=False, default="")
    answerability = db.Column(db.String(20), nullable=False, default="unknown")
    reference_answer = db.Column(db.Text, nullable=False)
    reference_sources_json = db.Column(db.Text, nullable=False, default="[]")
    generated_answer = db.Column(db.Text, nullable=True)
    retrieved_sources_json = db.Column(db.Text, nullable=False, default="[]")
    citations_json = db.Column(db.Text, nullable=False, default="[]")
    retrieval_metadata_json = db.Column(db.Text, nullable=False, default="{}")
    generation_metadata_json = db.Column(db.Text, nullable=False, default="{}")
    status = db.Column(db.String(16), nullable=False, default="completed")
    error_code = db.Column(db.String(80), nullable=True)
    error_message = db.Column(db.Text, nullable=True)
    correctness_score = db.Column(db.Integer, nullable=True)
    relevance_score = db.Column(db.Integer, nullable=True)
    completeness_score = db.Column(db.Integer, nullable=True)
    # RAG context faithfulness only. Baseline results intentionally leave this NULL.
    groundedness_score = db.Column(db.Integer, nullable=True)
    # N/A when the baseline condition has no retrieval-based citations.
    citation_identifier_valid = db.Column(db.Boolean, nullable=True)
    citation_support_score = db.Column(db.Integer, nullable=True)
    unsupported_claim_count = db.Column(db.Integer, nullable=True)
    total_claim_count = db.Column(db.Integer, nullable=True)
    score_source = db.Column(db.String(16), nullable=False, default="unreviewed")
    reviewer_user_id = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    reviewed_at = db.Column(db.DateTime(timezone=True), nullable=True)
    review_notes = db.Column(db.Text, nullable=True)
    model_identifier = db.Column(db.String(255), nullable=True)
    response_latency_ms = db.Column(db.Float, nullable=True)
    retrieval_latency_ms = db.Column(db.Float, nullable=True)
    generation_latency_ms = db.Column(db.Float, nullable=True)
    input_tokens = db.Column(db.Integer, nullable=True)
    output_tokens = db.Column(db.Integer, nullable=True)
    estimated_cost = db.Column(db.Float, nullable=True)
    evaluated_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)

    run = db.relationship("EvaluationRun", back_populates="results")
    reviewer = db.relationship("User", foreign_keys=[reviewer_user_id])

    @property
    def reference_sources(self) -> list[dict]:
        return _read_json_list(self.reference_sources_json)

    @property
    def retrieved_sources(self) -> list[dict]:
        return _read_json_list(self.retrieved_sources_json)

    @property
    def citations(self) -> list[dict]:
        return _read_json_list(self.citations_json)

    @property
    def retrieval_metadata(self) -> dict:
        return _read_json_dict(self.retrieval_metadata_json)

    @property
    def generation_metadata(self) -> dict:
        return _read_json_dict(self.generation_metadata_json)


def _read_json_list(value: str | None) -> list[dict]:
    import json

    try:
        parsed = json.loads(value or "[]")
    except (TypeError, json.JSONDecodeError):
        return []
    return parsed if isinstance(parsed, list) else []


def _read_json_dict(value: str | None) -> dict:
    import json

    try:
        parsed = json.loads(value or "{}")
    except (TypeError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}
