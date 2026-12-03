"""Human-scored quality metrics and honest descriptive comparisons."""

from __future__ import annotations

import random
from statistics import mean, median
from typing import Iterable


CONDITIONS = ("baseline", "rag")
SCORE_FIELDS = (
    "correctness_score",
    "relevance_score",
    "completeness_score",
    "groundedness_score",
    "citation_support_score",
)


class ReviewValidationError(ValueError):
    """A human score or claim-count review is outside the documented rubric."""


def validate_review(
    *,
    condition: str,
    correctness_score: int | None,
    relevance_score: int | None,
    completeness_score: int | None,
    groundedness_score: int | None,
    citation_support_score: int | None,
    unsupported_claim_count: int | None,
    total_claim_count: int | None,
    citation_identifier_valid: bool | None,
) -> None:
    """Validate a 1–5 human rubric and ensure condition-specific scores fit."""
    if condition not in CONDITIONS:
        raise ReviewValidationError("Unknown evaluation condition.")
    for field, score in (
        ("correctness", correctness_score),
        ("relevance", relevance_score),
        ("completeness", completeness_score),
        ("groundedness", groundedness_score),
        ("citation support", citation_support_score),
    ):
        if score is not None and (
            isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5
        ):
            raise ReviewValidationError(f"{field.title()} score must be from 1 to 5 or blank.")
    if condition == "baseline" and (
        groundedness_score is not None
        or citation_support_score is not None
        or citation_identifier_valid is not None
    ):
        raise ReviewValidationError(
            "Retrieved-context groundedness and citations are not applicable to baseline answers."
        )
    if condition == "rag" and citation_identifier_valid is not None and not isinstance(
        citation_identifier_valid, bool
    ):
        raise ReviewValidationError("Citation identifier validity must be yes, no, or not applicable.")
    if (unsupported_claim_count is None) != (total_claim_count is None):
        raise ReviewValidationError("Enter both unsupported claim count and total claim count.")
    if unsupported_claim_count is not None and (
        isinstance(unsupported_claim_count, bool)
        or not isinstance(unsupported_claim_count, int)
        or isinstance(total_claim_count, bool)
        or not isinstance(total_claim_count, int)
        or unsupported_claim_count < 0
        or total_claim_count < unsupported_claim_count
    ):
        raise ReviewValidationError(
            "Claim counts must be non-negative and unsupported claims cannot exceed evaluated claims."
        )


def unsupported_claim_rate(results: Iterable[object]) -> dict[str, int | float | None]:
    """Pool reviewed claim counts; return a rate only when its denominator is known."""
    unsupported = 0
    total = 0
    reviewed = 0
    for result in results:
        if getattr(result, "score_source", None) != "human":
            continue
        bad = getattr(result, "unsupported_claim_count", None)
        count = getattr(result, "total_claim_count", None)
        if bad is None or count is None:
            continue
        unsupported += int(bad)
        total += int(count)
        reviewed += 1
    return {
        "unsupported_claims": unsupported,
        "total_claims": total,
        "reviewed_answers": reviewed,
        "rate": unsupported / total if total else None,
    }


def build_summary(results: Iterable[object]) -> dict:
    """Summarize persisted results, separating failures and unavailable scores."""
    rows = list(results)
    conditions: dict[str, dict] = {}
    for condition in CONDITIONS:
        selected = [row for row in rows if getattr(row, "condition", None) == condition]
        completed = [row for row in selected if getattr(row, "status", None) == "completed"]
        reviewed = [row for row in completed if getattr(row, "score_source", None) == "human"]
        metric_summaries: dict[str, dict] = {}
        for field in SCORE_FIELDS:
            values = [
                int(value)
                for row in reviewed
                if (value := getattr(row, field, None)) is not None
            ]
            metric_summaries[field] = _numeric_summary(values, p95=False)
        latency_values = [
            float(row.response_latency_ms)
            for row in completed
            if getattr(row, "response_latency_ms", None) is not None
        ]
        identifier_rows = [
            row for row in completed
            if getattr(row, "citation_identifier_valid", None) is not None
        ]
        identifier_valid = sum(
            1 for row in identifier_rows if row.citation_identifier_valid is True
        )
        conditions[condition] = {
            "attempted": len(selected),
            "successful": len(completed),
            "failed": sum(1 for row in selected if getattr(row, "status", None) == "failed"),
            "reviewed": len(reviewed),
            "metrics": metric_summaries,
            "latency_ms": _numeric_summary(latency_values, p95=True),
            "unsupported_claims": unsupported_claim_rate(completed),
            "citation_identifier_validity": {
                "valid": identifier_valid,
                "applicable": len(identifier_rows),
                "rate": identifier_valid / len(identifier_rows) if identifier_rows else None,
            },
        }

    paired: dict[str, dict] = {}
    for field in ("correctness_score", "relevance_score", "completeness_score"):
        by_question: dict[str, dict[str, object]] = {}
        for row in rows:
            if getattr(row, "status", None) != "completed" or getattr(row, "score_source", None) != "human":
                continue
            value = getattr(row, field, None)
            if value is not None:
                by_question.setdefault(str(row.question_id), {})[str(row.condition)] = int(value)
        differences = [
            pair["rag"] - pair["baseline"]
            for pair in by_question.values()
            if "rag" in pair and "baseline" in pair
        ]
        paired[field] = _paired_mean_summary(differences, seed=field)

    return {"conditions": conditions, "paired_comparisons": paired}


def build_chart_data(summary: dict) -> dict:
    """Build Chart.js values exclusively from the saved-result summary."""
    conditions = summary["conditions"]
    labels = ["Baseline LLM", "RAG-enhanced LLM"]

    def score_values(metric: str) -> tuple[list[int | None], list[int]]:
        return (
            [conditions[key]["metrics"][metric]["mean"] for key in CONDITIONS],
            [conditions[key]["metrics"][metric]["n"] for key in CONDITIONS],
        )

    quality = {}
    for metric in ("correctness_score", "relevance_score", "completeness_score"):
        values, counts = score_values(metric)
        quality[metric] = {"values": values, "counts": counts}
    groundedness, groundedness_n = score_values("groundedness_score")
    citation_support, citation_support_n = score_values("citation_support_score")
    return {
        "labels": labels,
        "quality": quality,
        "groundedness": {"values": groundedness, "counts": groundedness_n},
        "citation_support": {"values": citation_support, "counts": citation_support_n},
        "unsupported_claim_rate": {
            "values": [
                _percent(conditions[key]["unsupported_claims"]["rate"])
                for key in CONDITIONS
            ],
            "denominators": [
                conditions[key]["unsupported_claims"]["total_claims"]
                for key in CONDITIONS
            ],
        },
        "citation_identifier_validity": {
            "values": [
                _percent(conditions[key]["citation_identifier_validity"]["rate"])
                for key in CONDITIONS
            ],
            "sample_counts": [
                conditions[key]["citation_identifier_validity"]["applicable"]
                for key in CONDITIONS
            ],
        },
        "latency_ms": {
            "mean": [conditions[key]["latency_ms"]["mean"] for key in CONDITIONS],
            "median": [conditions[key]["latency_ms"]["median"] for key in CONDITIONS],
            "p95": [conditions[key]["latency_ms"]["p95"] for key in CONDITIONS],
            "sample_counts": [conditions[key]["latency_ms"]["n"] for key in CONDITIONS],
        },
    }


def _numeric_summary(values: list[float] | list[int], *, p95: bool) -> dict:
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "mean": mean(ordered) if ordered else None,
        "median": median(ordered) if ordered else None,
        "p95": _percentile(ordered, 0.95) if p95 and len(ordered) >= 20 else None,
    }


def _paired_mean_summary(differences: list[int], *, seed: str) -> dict:
    count = len(differences)
    if not differences:
        return {"n": 0, "mean_rag_minus_baseline": None, "ci95": None}
    observed = mean(differences)
    if count < 2:
        return {"n": count, "mean_rag_minus_baseline": observed, "ci95": None}
    rng = random.Random(f"{seed}:{count}:{','.join(map(str, differences))}")
    bootstrap = sorted(
        mean([differences[rng.randrange(count)] for _ in range(count)])
        for _ in range(2000)
    )
    return {
        "n": count,
        "mean_rag_minus_baseline": observed,
        "ci95": [_percentile(bootstrap, 0.025), _percentile(bootstrap, 0.975)],
    }


def _percentile(values: list[float] | list[int], quantile: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return float(values[0])
    position = (len(values) - 1) * quantile
    low = int(position)
    high = min(low + 1, len(values) - 1)
    fraction = position - low
    return float(values[low]) + (float(values[high]) - float(values[low])) * fraction


def _percent(value: float | None) -> float | None:
    return round(value * 100, 2) if value is not None else None
