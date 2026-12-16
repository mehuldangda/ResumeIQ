"""PyMuPDF-based PDF text extraction with layout ordering and quality validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

import pymupdf

from src.preprocessing import clean_raw_text
from src.utils import get_logger, validate_pdf_bytes

logger = get_logger(__name__)

MIN_EXTRACTED_CHARS = 80
MIN_EXTRACTED_WORDS = 15


@dataclass
class PDFExtractionResult:
    """Result returned by PDF text extraction."""

    text: str = ""
    pages: List[str] = field(default_factory=list)
    page_count: int = 0
    char_count: int = 0
    word_count: int = 0
    is_valid: bool = False
    quality_warning: Optional[str] = None
    error: Optional[str] = None


def _extract_page_layout_aware(page: pymupdf.Page) -> str:
    """Order text blocks cleanly for single-column and two-column resume PDFs."""
    blocks = page.get_text("blocks")
    text_blocks = [b for b in blocks if len(b) >= 7 and b[6] == 0 and str(b[4]).strip()]
    if not text_blocks:
        return page.get_text("text") or ""

    page_width = float(page.rect.width) if page.rect else 612.0
    midpoint = page_width * 0.5
    left = [b for b in text_blocks if b[2] <= midpoint + 20]
    right = [b for b in text_blocks if b[0] >= midpoint - 20]
    spanning = [b for b in text_blocks if b[0] < midpoint - 20 and b[2] > midpoint + 20]

    if len(left) >= 2 and len(right) >= 2 and len(spanning) <= max(2, len(text_blocks) // 4):
        top_y = min(b[1] for b in left + right)
        header = sorted([b for b in spanning if b[1] <= top_y + 10], key=lambda b: (round(b[1], 1), b[0]))
        footer = sorted([b for b in spanning if b[1] > top_y + 10], key=lambda b: (round(b[1], 1), b[0]))
        ordered = (
            header
            + sorted(left, key=lambda b: (round(b[1], 1), b[0]))
            + sorted(right, key=lambda b: (round(b[1], 1), b[0]))
            + footer
        )
    else:
        ordered = sorted(text_blocks, key=lambda b: (round(b[1], 1), b[0]))

    return "\n".join(str(b[4]).strip() for b in ordered if str(b[4]).strip())


def extract_text_from_pdf_bytes(file_bytes: bytes, filename: str = "resume.pdf") -> PDFExtractionResult:
    """Extract and validate text from an uploaded resume PDF in memory."""
    valid, err = validate_pdf_bytes(file_bytes, filename=filename)
    if not valid:
        return PDFExtractionResult(is_valid=False, error=err)

    doc = None
    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        if doc.is_encrypted:
            return PDFExtractionResult(
                is_valid=False,
                error="The uploaded PDF is encrypted or password-protected. Please upload an unlocked PDF.",
            )

        pages_text: List[str] = []
        for page in doc:
            cleaned_page = clean_raw_text(_extract_page_layout_aware(page))
            if cleaned_page:
                pages_text.append(cleaned_page)

        full_text = clean_raw_text("\n\n".join(pages_text))
        char_count = len(full_text)
        word_count = len(full_text.split())
        page_count = len(doc)

        if char_count == 0 or word_count == 0:
            return PDFExtractionResult(
                page_count=page_count,
                is_valid=False,
                error=(
                    "No selectable text was found in this PDF. It appears to be scanned or image-only. "
                    "Please upload a text-based PDF resume."
                ),
            )

        warning: Optional[str] = None
        if char_count < MIN_EXTRACTED_CHARS or word_count < MIN_EXTRACTED_WORDS:
            warning = (
                f"Low text density detected ({word_count} words across {page_count} page(s)). "
                "Some sections may be embedded as images and omitted from extraction."
            )

        logger.info("Parsed PDF successfully: pages=%d words=%d", page_count, word_count)
        return PDFExtractionResult(
            text=full_text,
            pages=pages_text,
            page_count=page_count,
            char_count=char_count,
            word_count=word_count,
            is_valid=True,
            quality_warning=warning,
        )
    except Exception as exc:
        logger.warning("PDF extraction error (%s)", type(exc).__name__)
        return PDFExtractionResult(
            is_valid=False,
            error="Could not read the uploaded PDF. The file may be corrupted or unsupported.",
        )
    finally:
        if doc is not None:
            doc.close()


def extract_text_from_pdf_path(pdf_path: Union[str, Path]) -> PDFExtractionResult:
    """Read a PDF file from disk and extract text."""
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        return PDFExtractionResult(is_valid=False, error=f"PDF file not found: {path.name}")
    return extract_text_from_pdf_bytes(path.read_bytes(), filename=path.name)
