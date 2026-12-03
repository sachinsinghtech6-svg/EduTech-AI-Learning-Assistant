"""Research summary reporting built only from persisted experiment results."""

from __future__ import annotations

import json

from app.evaluation.metrics import CONDITIONS, build_summary


def format_summary_markdown(run, results: list[object]) -> str:
    """Render a concise report whose numbers come directly from this run."""
    summary = build_summary(results)
    generation = _json_object(run.generation_configuration_json)
    retrieval = _json_object(run.retrieval_configuration_json)
    lines = [
        f"# EduTech evaluation run {run.id}",
        "",
        "## Method",
        "",
        f"- Dataset version: `{run.dataset_version}` (SHA-256 `{run.dataset_sha256}`)",
        f"- Model configured: `{run.model_identifier}`",
        f"- Embedding model: `{run.embedding_model_identifier or 'unavailable'}`",
        f"- Status: **{run.status}**; {run.completed_questions}/{run.total_questions} paired questions completed.",
        f"- One-time model access check: {_fmt(run.model_verification_latency_ms)} ms; excluded from per-response latency.",
        f"- Generation settings: temperature {generation.get('temperature', 'unknown')}; "
        f"maximum completion {generation.get('max_completion_tokens', 'unknown')} tokens.",
        f"- RAG retrieval: top-k {retrieval.get('top_k', 'unknown')}; "
        f"relevance threshold {retrieval.get('relevance_threshold', 'none')}.",
        "- Baseline uses the versioned no-context prompt. RAG uses the existing verified-retrieval prompt.",
        "- Generation is sequential (concurrency 1); measured latency uses a monotonic timer.",
        "- Token totals are provider-reported when available. Exact API cost is unavailable unless the provider supplies price metadata.",
        "",
        "## Results",
        "",
        "Only successful generations contribute to latency summaries. Quality and unsupported-claim metrics use human-reviewed results only.",
        "",
        "| Condition | Attempted | Successful | Failed | Reviewed | Mean response ms | Median response ms | p95 response ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for condition in CONDITIONS:
        row = summary["conditions"][condition]
        latency = row["latency_ms"]
        lines.append(
            f"| {condition} | {row['attempted']} | {row['successful']} | {row['failed']} | "
            f"{row['reviewed']} | {_fmt(latency['mean'])} | {_fmt(latency['median'])} | {_fmt(latency['p95'])} |"
        )
    lines.extend(["", "### Human-reviewed quality (1–5)", "", "| Metric | Baseline mean (n) | RAG mean (n) |", "| --- | ---: | ---: |"])
    metric_labels = {
        "correctness_score": "Correctness",
        "relevance_score": "Answer relevance",
        "completeness_score": "Completeness",
        "groundedness_score": "RAG context groundedness",
        "citation_support_score": "Citation support",
    }
    for field, label in metric_labels.items():
        baseline = summary["conditions"]["baseline"]["metrics"][field]
        rag = summary["conditions"]["rag"]["metrics"][field]
        if field in {"groundedness_score", "citation_support_score"}:
            lines.append(f"| {label} | N/A | {_fmt(rag['mean'])} ({rag['n']}) |")
        else:
            lines.append(f"| {label} | {_fmt(baseline['mean'])} ({baseline['n']}) | {_fmt(rag['mean'])} ({rag['n']}) |")

    lines.extend(["", "### Paired score differences", "", "Difference is RAG minus baseline; intervals use a deterministic paired bootstrap. No significance test is performed.", "", "| Metric | Paired n | Mean difference | 95% bootstrap interval |", "| --- | ---: | ---: | ---: |"])
    for field, label in metric_labels.items():
        if field not in {"correctness_score", "relevance_score", "completeness_score"}:
            continue
        paired = summary["paired_comparisons"][field]
        interval = paired["ci95"]
        interval_text = f"[{_fmt(interval[0])}, {_fmt(interval[1])}]" if interval else "Unavailable"
        lines.append(
            f"| {label} | {paired['n']} | {_fmt(paired['mean_rag_minus_baseline'])} | {interval_text} |"
        )

    lines.extend(["", "### Claims and citations", "", "Unsupported-claim rate is pooled unsupported claims divided by all manually evaluated factual claims; only human-reviewed answers count.", ""])
    for condition in CONDITIONS:
        claim = summary["conditions"][condition]["unsupported_claims"]
        rate = f"{claim['rate'] * 100:.1f}%" if claim["rate"] is not None else "Unavailable"
        citation = summary["conditions"][condition]["citation_identifier_validity"]
        citation_rate = f"{citation['rate'] * 100:.1f}%" if citation["rate"] is not None else "N/A"
        lines.append(
            f"- {condition}: unsupported claims {claim['unsupported_claims']}/{claim['total_claims']} "
            f"({rate}); valid cited identifiers {citation['valid']}/{citation['applicable']} ({citation_rate})."
        )
    lines.extend([
        "",
        "For the baseline, retrieved-context groundedness and citation support are not applicable; they are not scored as zero.",
        "RAG citation identifier validity confirms source metadata maps to retrieved records; semantic citation support requires human review.",
        "",
        "## Limitations",
        "",
        "- The dataset is small and corpus-specific; results do not establish performance on other courses or future questions.",
        "- Model outputs may vary even with low temperature. RAG retrieval depends on the designated corpus and embedding configuration.",
        "- Manual rubrics require trained reviewers. Scores are subjective and should be interpreted alongside answers and references.",
        "- Bootstrap intervals describe uncertainty in the paired sample and are not proof of causal benefit or statistical significance.",
        "- Failed requests are reported separately; missing review scores are not imputed.",
    ])
    if run.error_summary:
        lines.extend(["", "## Run errors", "", f"```json\n{run.error_summary}\n```"])
    return "\n".join(lines) + "\n"


def _json_object(raw: str | None) -> dict:
    try:
        value = json.loads(raw or "{}")
    except (TypeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _fmt(value: float | int | None) -> str:
    return f"{value:.2f}" if isinstance(value, (int, float)) else "Unavailable"
