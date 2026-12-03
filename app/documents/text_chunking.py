"""Page-preserving recursive text chunking for future embedding ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import NAMESPACE_URL, uuid5

from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass(frozen=True)
class ChunkPayload:
    id: str
    chunk_index: int
    content: str
    start_page: int
    end_page: int


def chunk_pages(
    document_id: int,
    pages: list[dict[str, str | int]],
    *,
    chunk_size: int = 3000,
    chunk_overlap: int = 300,
) -> list[ChunkPayload]:
    """Split each page independently so every chunk has an exact page reference.

    The splitter measures characters, not model tokens. A 3,000-character target
    is therefore an approximation of the requested 500–1,000-token range.
    Page boundaries are retained; no chunk falsely claims to span a page break.
    """
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be non-negative and smaller than chunk size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
        strip_whitespace=True,
    )

    results: list[ChunkPayload] = []
    for page in pages:
        page_number = int(page["page_number"])
        page_text = str(page.get("text", "")).strip()
        if not page_text:
            continue
        for content in splitter.split_text(page_text):
            content = content.strip()
            if not content:
                continue
            chunk_index = len(results)
            stable_name = (
                f"edutech:document:{document_id}:chunk:{chunk_index}:"
                f"page:{page_number}:{content}"
            )
            results.append(
                ChunkPayload(
                    id=str(uuid5(NAMESPACE_URL, stable_name)),
                    chunk_index=chunk_index,
                    content=content,
                    start_page=page_number,
                    end_page=page_number,
                )
            )
    return results
