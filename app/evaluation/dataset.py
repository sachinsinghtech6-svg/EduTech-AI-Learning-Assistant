"""Versioned JSON dataset loading and research-readiness validation."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_DATASET_PATH = Path(__file__).parent / "datasets" / "biology-v1-template.json"
_QUESTION_ID = re.compile(r"[A-Z0-9][A-Z0-9_-]{1,63}\Z")
_DATASET_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}\Z")
_CATEGORIES = {"factual", "conceptual", "explanatory", "evidence-check"}
_ANSWERABILITY = {"answerable", "unanswerable", "unknown"}


class DatasetValidationError(ValueError):
    """The evaluation dataset is malformed or not yet research-ready."""


@dataclass(frozen=True)
class EvaluationQuestion:
    question_id: str
    question: str
    topic: str
    category: str
    answerability: str
    reference_answer: str | None
    expected_sources: tuple[dict[str, Any], ...]
    validation_status: str
    is_example: bool


@dataclass(frozen=True)
class EvaluationDataset:
    version: str
    title: str
    status: str
    preparation_method: str
    questions: tuple[EvaluationQuestion, ...]
    sha256: str
    path: Path


def load_dataset(
    path: str | Path = DEFAULT_DATASET_PATH,
    *,
    max_questions: int = 30,
    require_validated: bool = True,
) -> EvaluationDataset:
    """Load and validate a JSON dataset without trusting file contents."""
    dataset_path = Path(path).expanduser().resolve()
    try:
        raw = dataset_path.read_bytes()
        payload = json.loads(raw.decode("utf-8"))
    except OSError as exc:
        raise DatasetValidationError(f"Dataset file could not be read: {dataset_path}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DatasetValidationError("Dataset must be valid UTF-8 JSON.") from exc
    if not isinstance(payload, dict):
        raise DatasetValidationError("Dataset root must be a JSON object.")

    version = _required_text(payload, "dataset_version", "Dataset version is required.")
    if not _DATASET_VERSION.fullmatch(version):
        raise DatasetValidationError(
            "Dataset version must use only letters, numbers, dots, underscores, or hyphens."
        )
    title = _required_text(payload, "title", "Dataset title is required.")
    prep_method = _required_text(
        payload, "preparation_method", "Dataset preparation_method is required."
    )
    status = payload.get("status")
    if not isinstance(status, str) or status not in {"draft", "validated"}:
        raise DatasetValidationError("Dataset status must be 'draft' or 'validated'.")

    rows = payload.get("questions")
    if not isinstance(rows, list) or not rows:
        raise DatasetValidationError("Dataset must contain at least one question.")
    if isinstance(max_questions, bool) or not isinstance(max_questions, int) or max_questions < 1:
        raise DatasetValidationError("The configured question limit is invalid.")
    if len(rows) > max_questions:
        raise DatasetValidationError(
            f"Dataset has {len(rows)} questions; the configured limit is {max_questions}."
        )
    if require_validated and status != "validated":
        raise DatasetValidationError(
            "This dataset is a draft. Verify each answer and source reference against the "
            "designated PDF corpus, then set status to 'validated' before running research."
        )

    questions: list[EvaluationQuestion] = []
    ids: set[str] = set()
    normalized_questions: set[str] = set()
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise DatasetValidationError(f"Question row {index} must be a JSON object.")
        question_id = row.get("question_id")
        question_text = row.get("question")
        if not isinstance(question_id, str) or not _QUESTION_ID.fullmatch(question_id):
            raise DatasetValidationError(
                f"Question row {index} needs a stable uppercase question_id."
            )
        if question_id in ids:
            raise DatasetValidationError(f"Duplicate question_id: {question_id}.")
        ids.add(question_id)
        if not isinstance(question_text, str) or not question_text.strip():
            raise DatasetValidationError(f"Question {question_id} must have question text.")
        normalized_question = " ".join(question_text.split()).casefold()
        if normalized_question in normalized_questions:
            raise DatasetValidationError(f"Duplicate question wording at {question_id}.")
        normalized_questions.add(normalized_question)

        topic = _required_text(row, "topic", f"Question {question_id} needs a topic.")
        category = row.get("category")
        if not isinstance(category, str) or category not in _CATEGORIES:
            raise DatasetValidationError(
                f"Question {question_id} category must be one of {sorted(_CATEGORIES)}."
            )
        answerability = row.get("answerability")
        if not isinstance(answerability, str) or answerability not in _ANSWERABILITY:
            raise DatasetValidationError(
                f"Question {question_id} has an invalid answerability value."
            )
        validation_status = row.get("validation_status")
        if not isinstance(validation_status, str) or validation_status not in {"needs_validation", "verified"}:
            raise DatasetValidationError(
                f"Question {question_id} validation_status must be needs_validation or verified."
            )
        is_example = row.get("is_example", False)
        if not isinstance(is_example, bool):
            raise DatasetValidationError(f"Question {question_id} is_example must be boolean.")
        reference_answer = row.get("reference_answer")
        if reference_answer is not None and (
            not isinstance(reference_answer, str) or not reference_answer.strip()
        ):
            raise DatasetValidationError(
                f"Question {question_id} reference_answer must be text or null."
            )

        expected_sources = row.get("expected_sources")
        if not isinstance(expected_sources, list):
            raise DatasetValidationError(
                f"Question {question_id} expected_sources must be a list."
            )
        cleaned_sources: list[dict[str, Any]] = []
        for source in expected_sources:
            if not isinstance(source, dict):
                raise DatasetValidationError(
                    f"Question {question_id} source references must be JSON objects."
                )
            filename = source.get("document_filename")
            start_page = source.get("page_start")
            end_page = source.get("page_end", start_page)
            if (
                not isinstance(filename, str)
                or not filename.strip()
                or "/" in filename
                or "\\" in filename
                or isinstance(start_page, bool)
                or not isinstance(start_page, int)
                or start_page < 1
                or isinstance(end_page, bool)
                or not isinstance(end_page, int)
                or end_page < start_page
            ):
                raise DatasetValidationError(
                    f"Question {question_id} sources need a filename and valid page range."
                )
            cleaned_sources.append({
                "document_filename": filename.strip(),
                "page_start": start_page,
                "page_end": end_page,
            })

        if require_validated:
            if validation_status != "verified" or is_example:
                raise DatasetValidationError(
                    f"Question {question_id} has not been verified against the corpus."
                )
            if not reference_answer:
                raise DatasetValidationError(
                    f"Question {question_id} needs a verified reference answer before evaluation."
                )
            if answerability == "unknown":
                raise DatasetValidationError(
                    f"Question {question_id} answerability must be verified."
                )
            if answerability == "answerable" and not cleaned_sources:
                raise DatasetValidationError(
                    f"Answerable question {question_id} needs verified source pages."
                )
            if answerability == "unanswerable" and cleaned_sources:
                raise DatasetValidationError(
                    f"Unanswerable question {question_id} must not list supporting pages."
                )

        questions.append(
            EvaluationQuestion(
                question_id=question_id,
                question=question_text.strip(),
                topic=topic,
                category=category,
                answerability=answerability,
                reference_answer=reference_answer.strip() if reference_answer else None,
                expected_sources=tuple(cleaned_sources),
                validation_status=validation_status,
                is_example=is_example,
            )
        )

    if require_validated and any(q.validation_status != "verified" for q in questions):
        raise DatasetValidationError("Every question in a runnable dataset must be verified.")
    return EvaluationDataset(
        version=version,
        title=title,
        status=status,
        preparation_method=prep_method,
        questions=tuple(questions),
        sha256=hashlib.sha256(raw).hexdigest(),
        path=dataset_path,
    )


def _required_text(payload: dict, key: str, message: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DatasetValidationError(message)
    return value.strip()
