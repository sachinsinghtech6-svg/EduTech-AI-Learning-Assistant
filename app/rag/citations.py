"""Map model-emitted source labels back to verified retrieval metadata."""

from __future__ import annotations

import re

from app.rag.prompts import PromptSource


_SOURCE_MARKER = re.compile(r"\[S[^\]\r\n]{0,16}\]", re.IGNORECASE)
_VALID_SOURCE_ID = re.compile(r"S[1-9][0-9]*\Z")
_EXCERPT_CHARS = 600


def map_verified_citations(
    answer: str,
    sources: tuple[PromptSource, ...],
) -> tuple[str, list[dict[str, object]]]:
    """Remove invented source labels and expose only labels present in context."""
    permitted = {source.source_id: source for source in sources}
    cited: list[dict[str, object]] = []
    cited_ids: set[str] = set()

    def replace(match: re.Match[str]) -> str:
        marker = match.group(0)
        source_id = marker[1:-1]
        if not _VALID_SOURCE_ID.fullmatch(source_id) or source_id not in permitted:
            return ""
        if source_id not in cited_ids:
            source = permitted[source_id]
            page: int | str = (
                source.page_start
                if source.page_start == source.page_end
                else f"{source.page_start}-{source.page_end}"
            )
            excerpt = source.text.strip()
            if len(excerpt) > _EXCERPT_CHARS:
                excerpt = excerpt[:_EXCERPT_CHARS].rstrip() + "…"
            cited.append(
                {
                    "source_id": source_id,
                    "document_id": source.document_id,
                    "filename": source.filename,
                    "page": page,
                    "chunk_id": source.chunk_id,
                    "excerpt": excerpt,
                    "cosine_similarity": round(source.similarity, 6),
                }
            )
            cited_ids.add(source_id)
        return marker

    cleaned = _SOURCE_MARKER.sub(replace, answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
    cleaned = re.sub(r" *\n[ \t]*", "\n", cleaned).strip()
    return cleaned, cited
