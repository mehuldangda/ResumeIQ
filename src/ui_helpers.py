"""Cached model loaders and session analysis runner for ResumeIQ."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import streamlit as st

from src.job_recommender import DatasetRoleRecommendation, JobRecommender
from src.match_classifier import MatchClassifier
from src.match_score_predictor import MatchScorePredictor
from src.pdf_extractor import PDFExtractionResult, extract_text_from_pdf_bytes
from src.resume_matcher import ResumeMatchReport, evaluate_resume_against_jd


@dataclass
class AnalysisSessionData:
    """Complete analysis output stored in Streamlit session state."""

    filename: str
    pdf_result: PDFExtractionResult
    match_report: ResumeMatchReport
    recommendations: List[DatasetRoleRecommendation]


@st.cache_resource(max_entries=1, show_spinner=False)
def get_classifier() -> MatchClassifier:
    """Load and cache the trained supervised match classifier bundle."""
    return MatchClassifier()


@st.cache_resource(max_entries=1, show_spinner=False)
def get_regressor() -> MatchScorePredictor:
    """Load and cache the trained match-score regression bundle."""
    return MatchScorePredictor()


@st.cache_resource(max_entries=1, show_spinner=False)
def get_recommender() -> JobRecommender:
    """Load and cache the dataset-driven job role recommender."""
    return JobRecommender()


def run_full_analysis(pdf_bytes: bytes, filename: str, jd_text: str) -> AnalysisSessionData:
    """Run PDF extraction, matching, classification, regression, gap analysis, and role ranking."""
    pdf_res = extract_text_from_pdf_bytes(pdf_bytes, filename=filename)
    if not pdf_res.is_valid:
        raise ValueError(pdf_res.error or "Unable to extract text from uploaded PDF.")

    clf = get_classifier()
    reg = get_regressor()
    rec = get_recommender()

    report = evaluate_resume_against_jd(
        resume_text=pdf_res.text,
        jd_text=jd_text,
        classifier=clf,
        regressor=reg,
    )
    recommendations = rec.recommend(pdf_res.text, top_n=3)

    return AnalysisSessionData(
        filename=filename,
        pdf_result=pdf_res,
        match_report=report,
        recommendations=recommendations,
    )
