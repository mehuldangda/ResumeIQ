"""Shared path helpers, input validation, and privacy-safe logging for ResumeIQ."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

MAX_PDF_BYTES = 10 * 1024 * 1024  # 10 MB upload cap
MIN_JD_CHARS = 30
MAX_JD_CHARS = 50_000


def get_logger(name: str) -> logging.Logger:
    """Return a module logger configured without exposing private resume content."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def get_project_root() -> Path:
    """Return the root directory of the ResumeIQ repository."""
    return Path(__file__).resolve().parent.parent


def get_data_dir(subdir: str = "") -> Path:
    """Return path inside data/ using relative project root resolution."""
    base = get_project_root() / "data"
    return base / subdir if subdir else base


def get_models_dir() -> Path:
    """Return path to persisted trained model artifacts."""
    return get_project_root() / "models"


def get_reports_dir() -> Path:
    """Return path to generated audit and evaluation reports."""
    return get_project_root() / "reports"


def validate_pdf_bytes(file_bytes: bytes, filename: str = "resume.pdf") -> Tuple[bool, str]:
    """Validate uploaded PDF bytes for extension, size, and PDF magic header."""
    if not filename.lower().endswith(".pdf"):
        return False, "Unsupported file type. Please upload a PDF file (.pdf)."
    if not file_bytes:
        return False, "The uploaded PDF file is empty."
    if len(file_bytes) > MAX_PDF_BYTES:
        limit_mb = MAX_PDF_BYTES // (1024 * 1024)
        return False, f"File exceeds the maximum allowed size of {limit_mb} MB."
    if not file_bytes.lstrip()[:5].startswith(b"%PDF-"):
        return False, "The uploaded file is not a valid PDF document."
    return True, ""


def validate_jd_text(jd_text: str) -> Tuple[bool, str]:
    """Validate pasted job description text."""
    if not isinstance(jd_text, str) or not jd_text.strip():
        return False, "Please paste a job description before running the analysis."
    cleaned = jd_text.strip()
    if len(cleaned) < MIN_JD_CHARS:
        return (
            False,
            f"Job description is too short ({len(cleaned)} characters). "
            f"Please provide at least {MIN_JD_CHARS} characters.",
        )
    if len(cleaned) > MAX_JD_CHARS:
        return (
            False,
            f"Job description exceeds the maximum limit of {MAX_JD_CHARS:,} characters.",
        )
    return True, ""
