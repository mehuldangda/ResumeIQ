"""Pair-level feature engineering for supervised Resume-JD matching."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.jd_analyzer import JDAnalysisResult, analyze_job_description
from src.preprocessing import normalize_for_tfidf
from src.resume_parser import CandidateProfile, parse_resume_text

FEATURE_NAMES: tuple[str, ...] = (
    "corpus_tfidf_cosine",
    "pairwise_tfidf_cosine",
    "skills_tfidf_cosine",
    "required_skill_coverage",
    "required_skill_precision",
    "preferred_skill_coverage",
    "all_skill_jaccard",
    "matched_skill_count_norm",
    "domain_alignment",
    "experience_alignment",
    "education_alignment",
)


def _compute_skills_cosine(resume_skills: Sequence[str], jd_skills: Sequence[str]) -> float:
    if not resume_skills or not jd_skills:
        return 0.0
    r_doc = " ".join(s.lower().replace(" ", "_") for s in resume_skills)
    j_doc = " ".join(s.lower().replace(" ", "_") for s in jd_skills)
    vec = TfidfVectorizer(token_pattern=r"(?u)\b\S+\b")
    mat = vec.fit_transform([r_doc, j_doc])
    return float(cosine_similarity(mat[0:1], mat[1:2])[0][0])


def _compute_pairwise_cosine(norm_resume: str, norm_jd: str) -> float:
    if not norm_resume or not norm_jd:
        return 0.0
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    mat = vec.fit_transform([norm_resume, norm_jd])
    return float(cosine_similarity(mat[0:1], mat[1:2])[0][0])


def extract_pair_features(
    resume_text: str,
    jd_text: str,
    corpus_vectorizer: Optional[TfidfVectorizer] = None,
    profile: Optional[CandidateProfile] = None,
    jd_info: Optional[JDAnalysisResult] = None,
) -> Dict[str, float]:
    """Compute leakage-free pair features for a (resume, job description) pair."""
    prof = profile or parse_resume_text(resume_text)
    jd = jd_info or analyze_job_description(jd_text)

    norm_r = normalize_for_tfidf(resume_text)
    norm_j = normalize_for_tfidf(jd_text)

    if corpus_vectorizer is not None and norm_r and norm_j:
        vecs = corpus_vectorizer.transform([norm_r, norm_j])
        corpus_cos = float(cosine_similarity(vecs[0:1], vecs[1:2])[0][0])
    else:
        corpus_cos = _compute_pairwise_cosine(norm_r, norm_j)

    pairwise_cos = _compute_pairwise_cosine(norm_r, norm_j)

    r_skills = set(prof.skills)
    jd_req = set(jd.required_skills)
    jd_pref = set(jd.preferred_skills)
    jd_all = set(jd.all_skills)

    skills_cos = _compute_skills_cosine(prof.skills, jd.all_skills)

    req_cov = (len(r_skills & jd_req) / len(jd_req)) if jd_req else 0.0
    req_prec = (len(r_skills & jd_req) / len(r_skills)) if (r_skills and jd_req) else 0.0
    pref_cov = (len(r_skills & jd_pref) / len(jd_pref)) if jd_pref else 0.0
    all_jaccard = (len(r_skills & jd_all) / len(r_skills | jd_all)) if (r_skills or jd_all) else 0.0
    matched_norm = min(1.0, len(r_skills & jd_all) / 8.0)

    if prof.inferred_domain and jd.domain:
        domain_align = 1.0 if prof.inferred_domain.lower() == jd.domain.lower() else 0.0
    else:
        domain_align = 0.5

    if prof.stated_experience_years is not None and jd.required_experience_years is not None and jd.required_experience_years > 0:
        ratio = prof.stated_experience_years / jd.required_experience_years
        exp_align = min(1.2, max(0.0, ratio))
    else:
        exp_align = 0.5

    if prof.education_level > 0 and jd.required_education_level > 0:
        edu_align = 1.0 if prof.education_level >= jd.required_education_level else 0.3
    else:
        edu_align = 0.5

    return {
        "corpus_tfidf_cosine": round(max(0.0, min(1.0, corpus_cos)), 6),
        "pairwise_tfidf_cosine": round(max(0.0, min(1.0, pairwise_cos)), 6),
        "skills_tfidf_cosine": round(max(0.0, min(1.0, skills_cos)), 6),
        "required_skill_coverage": round(req_cov, 6),
        "required_skill_precision": round(req_prec, 6),
        "preferred_skill_coverage": round(pref_cov, 6),
        "all_skill_jaccard": round(all_jaccard, 6),
        "matched_skill_count_norm": round(matched_norm, 6),
        "domain_alignment": round(domain_align, 6),
        "experience_alignment": round(exp_align, 6),
        "education_alignment": round(edu_align, 6),
    }


def build_feature_matrix(
    resumes: Sequence[str],
    jds: Sequence[str],
    corpus_vectorizer: Optional[TfidfVectorizer] = None,
) -> pd.DataFrame:
    """Build ordered feature matrix DataFrame for a batch of resume-JD pairs."""
    rows: List[Dict[str, float]] = [
        extract_pair_features(r, j, corpus_vectorizer=corpus_vectorizer)
        for r, j in zip(resumes, jds)
    ]
    df = pd.DataFrame(rows, columns=list(FEATURE_NAMES))
    return df.astype(np.float64)
