"""Page-by-page PDF text extraction with safe, user-facing failures."""

from __future__ import annotations

import re
from dataclasses import dataclass

try:  # PyMuPDF 1.24+ exposes both names; prefer its canonical package name.
    import pymupdf as fitz
except ImportError:  # pragma: no cover - compatibility with older PyMuPDF releases
    import fitz


class PDFProcessingError(ValueError):
    """A PDF could not be safely opened or did not contain usable text."""


@dataclass(frozen=True)
class PDFExtraction:
    pages: list[dict[str, str | int]]
    page_count: int
    title: str | None
    author: str | None


def has_pdf_signature(data: bytes) -> bool:
    """Accept a PDF header near the beginning, as permitted by the PDF format."""
    return b"%PDF-" in data[:1024]


def normalize_page_text(text: str) -> str:
    """Tidy spacing while retaining line and paragraph breaks from the source."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[\t\f\v ]+", " ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", normalized)
    return normalized.strip()


def _metadata_value(metadata: dict | None, key: str, limit: int) -> str | None:
    value = (metadata or {}).get(key)
    if not isinstance(value, str):
        return None
    value = " ".join(value.split()).strip()
    return value[:limit] or None


def extract_pdf_pages(data: bytes, *, max_pages: int | None = None) -> PDFExtraction:
    """Open a PDF from memory and return normalized text with one-based pages."""
    if not data:
        raise PDFProcessingError("The PDF file is empty.")
    if not has_pdf_signature(data):
        raise PDFProcessingError("The selected file is not a valid PDF.")

    try:
        document = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise PDFProcessingError(
            "This PDF could not be opened. It may be damaged or use an unsupported format."
        ) from exc

    try:
        if document.needs_pass or document.is_encrypted:
            raise PDFProcessingError(
                "This PDF is password-protected. Upload an unencrypted copy to continue."
            )

        page_count = document.page_count
        if page_count <= 0:
            raise PDFProcessingError("This PDF contains no pages.")
        if max_pages is not None and page_count > max_pages:
            raise PDFProcessingError(
                f"This PDF has {page_count} pages; the limit is {max_pages}."
            )

        pages: list[dict[str, str | int]] = []
        for page_number, page in enumerate(document, start=1):
            text = normalize_page_text(page.get_text("text", sort=True))
            pages.append({"page_number": page_number, "text": text})

        meaningful_chars = sum(
            1 for page in pages for character in str(page["text"]) if character.isalnum()
        )
        if meaningful_chars == 0:
            raise PDFProcessingError(
                "No selectable text was found. This PDF may be scanned; OCR is required "
                "before it can be used."
            )

        metadata = document.metadata
        return PDFExtraction(
            pages=pages,
            page_count=page_count,
            title=_metadata_value(metadata, "title", 500),
            author=_metadata_value(metadata, "author", 255),
        )
    except PDFProcessingError:
        raise
    except Exception as exc:
        raise PDFProcessingError(
            "Text could not be extracted from this PDF. Try exporting it again and re-uploading."
        ) from exc
    finally:
        document.close()
