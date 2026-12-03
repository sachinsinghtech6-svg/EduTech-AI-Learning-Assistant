"""Sequential, resumable paired baseline/RAG experiment orchestration."""

from __future__ import annotations

import json
import logging
import math
import re
import time
from datetime import datetime, timezone
from time import perf_counter

from flask import current_app
from sqlalchemy import select

from app.evaluation.dataset import EvaluationDataset, EvaluationQuestion
from app.extensions import db
from app.models import Document, EvaluationResult, EvaluationRun, User
from app.rag.citations import map_verified_citations
from app.rag.llm import GroqServiceError, groq_service_from_config
from app.rag.prompts import PromptContextError, build_prompt
from app.rag.retrieval import SearchError, SearchResult, search_user_documents
from app.rag.service import INSUFFICIENT_CONTEXT_ANSWER, verify_retrieved_sources


logger = logging.getLogger(__name__)
BASELINE_PROMPT_VERSION = "edutech-baseline-v1"
BASELINE_SYSTEM_PROMPT = """You are a careful academic learning assistant. Answer the question
clearly and accurately using your model knowledge. No reference documents or
retrieved passages are available in this condition. Do not invent citations or
claim that a document supports your answer. If uncertain, say so explicitly.""".strip()


class EvaluationRunError(RuntimeError):
    """A run cannot be safely started or resumed with the requested inputs."""


def verify_dataset_corpus(dataset: EvaluationDataset, corpus_user_id: int) -> None:
    """Require a designated, indexed owner corpus and validate referenced pages."""
    owner = db.session.get(User, corpus_user_id)
    if owner is None:
        raise EvaluationRunError("EVALUATION_CORPUS_USER_ID does not identify an account.")
    documents = db.session.scalars(
        select(Document).where(
            Document.user_id == corpus_user_id,
            Document.processing_status == "completed",
            Document.indexing_status == "completed",
        )
    ).all()
    by_filename: dict[str, Document] = {}
    ambiguous_filenames: set[str] = set()
    for document in documents:
        filename = document.original_filename
        if filename in by_filename:
            ambiguous_filenames.add(filename)
        else:
            by_filename[filename] = document
    if not by_filename:
        raise EvaluationRunError(
            "The designated evaluation corpus has no processed and indexed PDFs."
        )
    if ambiguous_filenames:
        names = ", ".join(sorted(ambiguous_filenames))
        raise EvaluationRunError(
            "The designated corpus contains duplicate original PDF filenames, so page "
            f"references are ambiguous: {names}. Keep only one PDF with each filename."
        )
    for question in dataset.questions:
        for source in question.expected_sources:
            document = by_filename.get(source["document_filename"])
            if document is None:
                raise EvaluationRunError(
                    f"Verified source {source['document_filename']!r} for "
                    f"{question.question_id} is not in the designated corpus."
                )
            if document.page_count is not None and source["page_end"] > document.page_count:
                raise EvaluationRunError(
                    f"Verified page reference for {question.question_id} exceeds "
                    f"{source['document_filename']!r} page count."
                )


def run_experiment(
    dataset: EvaluationDataset,
    *,
    corpus_user_id: int | None = None,
    created_by_user_id: int | None = None,
    delay_seconds: float | None = None,
    resume_run_id: int | None = None,
) -> EvaluationRun:
    """Run missing pairs sequentially and commit each condition result at once."""
    corpus_id = corpus_user_id or current_app.config.get("EVALUATION_CORPUS_USER_ID")
    if not corpus_id:
        raise EvaluationRunError(
            "Set EVALUATION_CORPUS_USER_ID to a dedicated account that owns the evaluation PDFs."
        )
    if not current_app.config.get("GROQ_API_KEY"):
        raise EvaluationRunError("Set GROQ_API_KEY before starting a paid model evaluation.")
    if not dataset.questions:
        raise EvaluationRunError("The validated dataset has no questions.")
    if dataset.status != "validated" or any(
        question.validation_status != "verified"
        or question.is_example
        or not question.reference_answer
        for question in dataset.questions
    ):
        raise EvaluationRunError(
            "Only a fully verified dataset with reference answers can be evaluated."
        )
    if len(dataset.questions) > int(current_app.config.get("EVALUATION_MAX_QUESTIONS", 30)):
        raise EvaluationRunError("The dataset exceeds EVALUATION_MAX_QUESTIONS.")
    verify_dataset_corpus(dataset, int(corpus_id))

    model = str(current_app.config.get("GROQ_MODEL", "llama-3.3-70b-versatile"))
    embedding_model = str(current_app.config.get("EMBEDDING_MODEL", ""))
    retrieval_configuration = {
        "corpus_user_id": int(corpus_id),
        "top_k": int(current_app.config.get("RAG_TOP_K", 5)),
        "relevance_threshold": current_app.config.get("RAG_RELEVANCE_THRESHOLD"),
        "max_context_tokens": int(current_app.config.get("RAG_MAX_CONTEXT_TOKENS", 12000)),
        "embedding_model": embedding_model,
        "retrieval_implementation": "app.rag.retrieval.search_user_documents",
    }
    generation_configuration = {
        "temperature": float(current_app.config.get("EVALUATION_BASELINE_TEMPERATURE", 0.2)),
        "max_completion_tokens": min(
            int(current_app.config.get("EVALUATION_GENERATION_TOKENS", 512)),
            int(current_app.config.get("RAG_MAX_COMPLETION_TOKENS", 2048)),
        ),
        "baseline_prompt_version": BASELINE_PROMPT_VERSION,
        "rag_prompt_version": "app.rag.prompts.SYSTEM_PROMPT-v1",
        "paired_question_wording": "identical",
        "concurrency": 1,
        "delay_seconds": (
            float(current_app.config.get("EVALUATION_DELAY_SECONDS", 1.0))
            if delay_seconds is None else max(0.0, min(60.0, float(delay_seconds)))
        ),
        "cost": "unavailable unless provider reports price metadata",
    }
    delay = generation_configuration["delay_seconds"]

    if resume_run_id is not None:
        run = db.session.get(EvaluationRun, resume_run_id)
        if run is None:
            raise EvaluationRunError(f"Evaluation run {resume_run_id} was not found.")
        if run.dataset_version != dataset.version or run.dataset_sha256 != dataset.sha256:
            raise EvaluationRunError("Resume dataset version and content must match the saved run.")
        if run.model_identifier != model or run.corpus_user_id != int(corpus_id):
            raise EvaluationRunError("Resume model and designated corpus must match the saved run.")
        if run.retrieval_configuration_json != _json(retrieval_configuration):
            raise EvaluationRunError("Resume retrieval and embedding configuration must match the saved run.")
        if run.generation_configuration_json != _json(generation_configuration):
            raise EvaluationRunError("Resume generation settings must match the saved run.")
        if run.status == "completed":
            raise EvaluationRunError("This evaluation run is already complete.")
        run.status = "running"
        run.completed_at = None
        db.session.commit()
    else:
        run = EvaluationRun(
            dataset_version=dataset.version,
            dataset_sha256=dataset.sha256,
            model_identifier=model,
            embedding_model_identifier=embedding_model,
            retrieval_configuration_json=_json(retrieval_configuration),
            generation_configuration_json=_json(generation_configuration),
            status="running",
            total_questions=len(dataset.questions),
            created_by_user_id=created_by_user_id,
            corpus_user_id=int(corpus_id),
        )
        db.session.add(run)
        db.session.commit()

    try:
        provider = groq_service_from_config()
        verifier = getattr(provider, "verify_model", None)
        if callable(verifier):
            verification_start = perf_counter()
            try:
                verifier()
            except GroqServiceError as exc:
                run.model_verification_latency_ms = _elapsed_ms(verification_start)
                db.session.commit()
                for question in dataset.questions:
                    for condition in ("baseline", "rag"):
                        row = _condition_result(run, question, condition)
                        if row.status == "completed":
                            continue
                        _clear_failed_answer(row)
                        _record_failure(row, exc, code=getattr(exc, "code", "model_verification_failed"))
                        row.generation_metadata_json = _json({"model_verification": "failed"})
                        db.session.commit()
                _finish_run(run)
                db.session.commit()
                return run
            run.model_verification_latency_ms = _elapsed_ms(verification_start)
            db.session.commit()
        for question in dataset.questions:
            for condition in ("baseline", "rag"):
                row = _condition_result(run, question, condition)
                if row is not None and row.status == "completed":
                    continue
                _clear_failed_answer(row)

                if condition == "baseline":
                    _run_baseline(row, question, provider, generation_configuration)
                else:
                    _run_rag(row, question, int(corpus_id), provider, generation_configuration)
                db.session.commit()
                if delay:
                    time.sleep(delay)

        _finish_run(run)
        db.session.commit()
        return run
    except Exception:
        db.session.rollback()
        run = db.session.get(EvaluationRun, run.id)
        if run is not None:
            _finish_run(run)
            db.session.commit()
        raise


def _condition_result(run: EvaluationRun, question: EvaluationQuestion, condition: str) -> EvaluationResult:
    row = db.session.scalar(
        select(EvaluationResult).where(
            EvaluationResult.evaluation_run_id == run.id,
            EvaluationResult.question_id == question.question_id,
            EvaluationResult.condition == condition,
        )
    )
    if row is None:
        row = EvaluationResult(
            evaluation_run_id=run.id,
            question_id=question.question_id,
            condition=condition,
            question=question.question,
            topic=question.topic,
            category=question.category,
            answerability=question.answerability,
            reference_answer=question.reference_answer or "",
            reference_sources_json=_json(list(question.expected_sources)),
            status="failed",
        )
        db.session.add(row)
        db.session.flush()
    return row


def _run_baseline(row, question: EvaluationQuestion, provider, generation: dict) -> None:
    start = perf_counter()
    generation_start = perf_counter()
    user_prompt = f"Academic question:\n{question.question}"
    messages = (
        {"role": "system", "content": BASELINE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    )
    estimated_tokens = max(
        1,
        math.ceil(
            (len(BASELINE_SYSTEM_PROMPT.encode("utf-8")) + len(user_prompt.encode("utf-8")))
            / 3
        ),
    )
    try:
        output = provider.generate_result(
            messages,
            max_completion_tokens=generation["max_completion_tokens"],
            estimated_input_tokens=estimated_tokens,
            temperature=generation["temperature"],
        )
        row.generated_answer = output.text
        row.status = "completed"
        row.error_code = None
        row.error_message = None
        row.model_identifier = output.model_identifier
        row.citation_identifier_valid = None
        row.input_tokens = output.input_tokens
        row.output_tokens = output.output_tokens
        row.estimated_cost = None
        row.generation_metadata_json = _json(
            {"prompt_version": BASELINE_PROMPT_VERSION, "context_included": False,
             "temperature": generation["temperature"],
             "max_completion_tokens": generation["max_completion_tokens"]}
        )
        row.retrieved_sources_json = "[]"
        row.citations_json = "[]"
        row.retrieval_metadata_json = _json({"context_used": False, "retrieval_performed": False})
    except Exception as exc:
        _record_failure(row, exc, code="baseline_generation_failed")
    finally:
        row.generation_latency_ms = _elapsed_ms(generation_start)
        row.response_latency_ms = _elapsed_ms(start)
        row.retrieval_latency_ms = 0.0


def _run_rag(row, question: EvaluationQuestion, corpus_user_id: int, provider, generation: dict) -> None:
    start = perf_counter()
    retrieval_start = perf_counter()
    verified: list[SearchResult] = []
    try:
        hits = search_user_documents(
            corpus_user_id,
            question.question,
            top_k=int(current_app.config.get("RAG_TOP_K", 5)),
            relevance_threshold=current_app.config.get("RAG_RELEVANCE_THRESHOLD"),
        )
        verified = verify_retrieved_sources(corpus_user_id, hits)
        row.retrieval_latency_ms = _elapsed_ms(retrieval_start)
        row.retrieval_metadata_json = _json(
            {"retrieval_performed": True, "retrieved_hits": len(verified),
             "context_used": bool(verified), "top_k": int(current_app.config.get("RAG_TOP_K", 5))}
        )
        if not verified:
            row.generated_answer = INSUFFICIENT_CONTEXT_ANSWER
            row.status = "completed"
            row.model_identifier = None
            row.citation_identifier_valid = None
            row.generation_latency_ms = 0.0
            row.response_latency_ms = _elapsed_ms(start)
            row.generation_metadata_json = _json(
                {"prompt_version": "app.rag.prompts.SYSTEM_PROMPT-v1",
                 "generation_skipped": "no verified context"}
            )
            row.retrieved_sources_json = "[]"
            row.citations_json = "[]"
            return

        row.retrieved_sources_json = _json(
            [
                {"document_id": result.document_id, "filename": result.document_filename,
                 "page_start": result.start_page, "page_end": result.end_page,
                 "chunk_id": result.chunk_id, "passage": result.chunk_text,
                 "cosine_similarity": result.cosine_similarity}
                for result in verified
            ]
        )
        prompt = build_prompt(
            question.question,
            verified,
            max_input_tokens=int(current_app.config.get("RAG_MAX_CONTEXT_TOKENS", 12000)),
        )
        generation_start = perf_counter()
        output = provider.generate_result(
            list(prompt.messages),
            max_completion_tokens=generation["max_completion_tokens"],
            estimated_input_tokens=prompt.estimated_input_tokens,
            temperature=generation["temperature"],
        )
        row.generation_latency_ms = _elapsed_ms(generation_start)
        answer, citations = map_verified_citations(output.text, prompt.sources)
        if not answer:
            raise RuntimeError("The model returned no usable answer.")
        row.generated_answer = answer
        row.status = "completed"
        row.model_identifier = output.model_identifier
        row.input_tokens = output.input_tokens
        row.output_tokens = output.output_tokens
        row.estimated_cost = None
        row.citations_json = _json(citations)
        emitted_sources = re.findall(r"\[(S\d+)\]", output.text)
        allowed_sources = {source.source_id for source in prompt.sources}
        row.citation_identifier_valid = (
            all(source_id in allowed_sources for source_id in emitted_sources)
            if emitted_sources else None
        )
        row.retrieved_sources_json = _json(
            [
                {"source_id": source.source_id, "document_id": source.document_id,
                 "filename": source.filename, "page_start": source.page_start,
                 "page_end": source.page_end, "chunk_id": source.chunk_id,
                 "passage": source.text, "cosine_similarity": source.similarity}
                for source in prompt.sources
            ]
        )
        row.generation_metadata_json = _json(
            {"prompt_version": "app.rag.prompts.SYSTEM_PROMPT-v1",
             "context_included": True, "temperature": generation["temperature"],
             "max_completion_tokens": generation["max_completion_tokens"],
             "sources_in_context": len(prompt.sources)}
        )
        row.retrieval_metadata_json = _json(
            {"retrieval_performed": True, "retrieved_hits": len(verified),
             "context_used": True, "sources_in_context": len(prompt.sources),
             "top_k": int(current_app.config.get("RAG_TOP_K", 5))}
        )
    except (SearchError, PromptContextError, GroqServiceError) as exc:
        _record_failure(row, exc, code=getattr(exc, "code", "rag_evaluation_failed"))
        row.retrieval_latency_ms = row.retrieval_latency_ms or _elapsed_ms(retrieval_start)
    except Exception as exc:
        _record_failure(row, exc, code="rag_evaluation_failed")
        row.retrieval_latency_ms = row.retrieval_latency_ms or _elapsed_ms(retrieval_start)
    finally:
        row.response_latency_ms = _elapsed_ms(start)


def _record_failure(row, error: Exception, *, code: str) -> None:
    if isinstance(error, (GroqServiceError, SearchError, PromptContextError)):
        safe_message = str(error)
    else:
        logger.error("Evaluation condition failed (%s).", type(error).__name__)
        safe_message = "The evaluation request failed unexpectedly; inspect server logs for the exception type."
    row.generated_answer = None
    row.status = "failed"
    row.error_code = str(code)[:80]
    row.error_message = safe_message[:2000]
    row.estimated_cost = None
    row.citation_identifier_valid = None


def _clear_failed_answer(row) -> None:
    row.generated_answer = None
    row.status = "failed"
    row.error_code = None
    row.error_message = None
    row.model_identifier = None
    row.response_latency_ms = None
    row.retrieval_latency_ms = None
    row.generation_latency_ms = None
    row.input_tokens = None
    row.output_tokens = None
    row.estimated_cost = None
    row.citation_identifier_valid = None
    row.retrieved_sources_json = "[]"
    row.citations_json = "[]"
    row.retrieval_metadata_json = "{}"
    row.generation_metadata_json = "{}"


def _finish_run(run: EvaluationRun) -> None:
    rows = db.session.scalars(
        select(EvaluationResult).where(EvaluationResult.evaluation_run_id == run.id)
    ).all()
    grouped: dict[str, dict[str, EvaluationResult]] = {}
    for row in rows:
        grouped.setdefault(row.question_id, {})[row.condition] = row
    run.completed_questions = sum(
        1
        for pair in grouped.values()
        if pair.get("baseline") is not None
        and pair["baseline"].status == "completed"
        and pair.get("rag") is not None
        and pair["rag"].status == "completed"
    )
    failed = [row for row in rows if row.status == "failed"]
    completed_pairs = run.completed_questions
    if len(rows) == run.total_questions * 2 and not failed:
        run.status = "completed"
    elif any(row.status == "completed" for row in rows):
        run.status = "partial"
    else:
        run.status = "failed"
    run.completed_at = datetime.now(timezone.utc)
    run.error_summary = (
        _json({"failed_conditions": len(failed),
               "failed_question_ids": sorted({row.question_id for row in failed}),
               "completed_paired_questions": completed_pairs})
        if failed else None
    )


def _elapsed_ms(start: float) -> float:
    return round((perf_counter() - start) * 1000, 3)


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
