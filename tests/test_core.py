"""Unit and integration tests for ResumeIQ NLP, parsing, skill extraction, ML, and recommendations."""

from __future__ import annotations

import pymupdf

from src.feature_engineering import FEATURE_NAMES, extract_pair_features
from src.jd_analyzer import analyze_job_description
from src.job_recommender import JobRecommender
from src.match_classifier import MatchClassifier
from src.match_score_predictor import MatchScorePredictor
from src.pdf_extractor import extract_text_from_pdf_bytes
from src.preprocessing import clean_raw_text, normalize_for_tfidf, strip_pii_and_noise
from src.resume_matcher import evaluate_resume_against_jd
from src.resume_parser import parse_resume_text
from src.similarity_engine import SimilarityEngine
from src.skill_extractor import (
    compute_skill_coverage,
    extract_extra_technical_terms,
    extract_skills,
    find_partial_skill_matches,
)
from src.utils import validate_jd_text, validate_pdf_bytes


def _make_pdf_bytes(pages_text: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((60, 72), text, fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_preprocessing_and_pii_removal() -> None:
    raw = "Name: Alex Ray || Email: alex@example.com | Phone: +91-9876543210 || Skills: C++, C#, .NET, Node.js, CI/CD, Power BI, Scikit-learn, SQL"
    cleaned = clean_raw_text(raw)
    assert "||" not in cleaned
    stripped = strip_pii_and_noise(cleaned)
    assert "alex@example.com" not in stripped
    norm = normalize_for_tfidf(raw)
    for token in ("cpp", "csharp", "dotnet", "nodejs", "cicd", "powerbi", "scikitlearn", "sql"):
        assert token in norm


def test_pdf_extraction_and_error_handling() -> None:
    valid_pdf = _make_pdf_bytes(
        [
            "Samira Khan\nsamira.khan@example.com | +91 98111 22334\n"
            "Skills: Python, SQL, Pandas, Scikit-learn, Docker\n"
            "Education: B.Tech in Computer Science\n"
            "Experience: 3 years building ML models\n"
        ]
    )
    res = extract_text_from_pdf_bytes(valid_pdf, "samira_resume.pdf")
    assert res.is_valid
    assert res.page_count == 1
    assert "Samira Khan" in res.text

    ok_ext, _ = validate_pdf_bytes(valid_pdf, "resume.txt")
    assert not ok_ext

    bad_res = extract_text_from_pdf_bytes(b"corrupted pdf bytes", "broken.pdf")
    assert not bad_res.is_valid and bad_res.error

    blank_res = extract_text_from_pdf_bytes(_make_pdf_bytes([""]), "scanned.pdf")
    assert not blank_res.is_valid and "scanned" in (blank_res.error or "").lower()


def test_resume_parser_and_jd_analyzer() -> None:
    minimal = "Built REST APIs with Python, FastAPI, and PostgreSQL."
    prof_min = parse_resume_text(minimal)
    assert prof_min.name is None
    assert prof_min.email is None
    assert {"Python", "FastAPI", "PostgreSQL", "REST APIs"} <= set(prof_min.skills)

    jd = (
        "Job Title: Data Scientist\n"
        "Domain: Data Science\n"
        "Experience: 2+ years\n"
        "REQUIRED SKILLS: Python, SQL, Pandas, Scikit-learn, Statistics\n"
        "NICE TO HAVE: PyTorch, Docker\n"
    )
    jd_res = analyze_job_description(jd)
    assert jd_res.job_title == "Data Scientist"
    assert jd_res.domain == "Data Science"
    assert jd_res.required_experience_years == 2.0
    assert {"Python", "SQL", "Pandas", "Scikit-learn", "Statistics"} <= set(jd_res.required_skills)
    assert {"PyTorch", "Docker"} <= set(jd_res.preferred_skills)

    range_jd = (
        "Job Title: Junior ML Engineer\n"
        "Required: 0-2 years experience, B.Tech in CS/IT.\n"
        "Requirements: Python, Machine Learning\n"
    )
    range_res = analyze_job_description(range_jd)
    assert range_res.required_experience_years == 0.0
    assert range_res.required_education_level == 1


def test_skill_extraction_synonyms_and_boundary_guards() -> None:
    text = "Worked with ML, JS, sklearn, NodeJS, React.js, HTML5, NoSQL, MongoDB, TF-IDF, k8s, and WCAG."
    detected = set(extract_skills(text))
    assert {
        "Machine Learning",
        "JavaScript",
        "Scikit-learn",
        "Node.js",
        "React",
        "HTML/CSS",
        "MongoDB",
        "Kubernetes",
        "Accessibility (WCAG)",
    } <= detected
    assert "Java" not in detected
    assert "SQL" not in detected
    assert "TensorFlow" not in detected
    assert "R" not in detected


def test_extra_nlp_skill_discovery_excludes_job_titles() -> None:
    jd_text = (
        "Job Title: Forward Deployment Engineer (FDE)\n"
        "Required Skills: Python, LangChain, ChromaDB, Next.js, RAG, Forward Deployment Engineer, FDE\n"
    )
    known = extract_skills(jd_text)
    assert "Next.js" in known
    extra = extract_extra_technical_terms(jd_text, known_skills=known)
    extra_low = {t.lower() for t in extra}
    assert {"langchain", "chromadb", "rag"} <= extra_low
    assert "forward deployment engineer" not in extra_low
    assert "fde" not in extra_low


def test_partial_skill_matching_and_coverage() -> None:
    empty_req = compute_skill_coverage(["Python", "SQL"], [])
    assert empty_req["coverage_percentage"] is None
    assert empty_req["total_required_skills"] == 0

    full = compute_skill_coverage(["Python", "SQL", "Docker"], ["Python", "SQL", "Docker"])
    partial_cov = compute_skill_coverage(["Python", "SQL"], ["Python", "SQL", "Docker"])
    assert full["coverage_percentage"] == 100.0
    assert partial_cov["coverage_percentage"] < full["coverage_percentage"]

    partials = find_partial_skill_matches(["TensorFlow", "PostgreSQL"], ["PyTorch", "MySQL", "Docker"])
    paired = {(p.resume_skill, p.jd_skill) for p in partials}
    assert ("TensorFlow", "PyTorch") in paired
    assert ("PostgreSQL", "MySQL") in paired
    assert all(p.jd_skill != "Docker" for p in partials)


def test_similarity_classifier_regressor_and_matcher() -> None:
    ds_resume = (
        "Professional Summary: Data Scientist with 4 years in Python, SQL, Pandas, NumPy, "
        "sklearn, ML, Statistics, Feature Engineering, NLP, TensorFlow, and A/B Testing."
    )
    ds_jd = (
        "Job Title: Data Scientist\nDomain: Data Science\nExperience: 3+ years\n"
        "REQUIRED SKILLS: Python, SQL, Pandas, NumPy, Scikit-learn, Machine Learning, Statistics, Feature Engineering, NLP\n"
        "NICE TO HAVE: PyTorch, MLflow"
    )
    unrelated_jd = (
        "Job Title: Brand Manager\nDomain: Marketing\nExperience: 5+ years\n"
        "REQUIRED SKILLS: SEO, SEM, Google Ads, Copywriting, Brand Strategy, Meta Ads"
    )

    sim = SimilarityEngine()
    assert sim.compute_similarity_pct(ds_resume, ds_jd) > sim.compute_similarity_pct(ds_resume, unrelated_jd)

    feats = extract_pair_features(ds_resume, ds_jd)
    assert set(feats.keys()) == set(FEATURE_NAMES)

    clf = MatchClassifier()
    reg = MatchScorePredictor()
    rep_good = evaluate_resume_against_jd(ds_resume, ds_jd, classifier=clf, regressor=reg)
    rep_bad = evaluate_resume_against_jd(ds_resume, unrelated_jd, classifier=clf, regressor=reg)

    assert rep_good.classification is not None
    assert rep_good.classification.predicted_label in {"Match", "Partial Match", "No Match"}
    assert rep_good.score_prediction is not None
    assert rep_good.score_prediction.is_validated
    assert (rep_good.score_prediction.estimated_score or 0.0) > (rep_bad.score_prediction.estimated_score or 0.0)
    assert (rep_good.skill_coverage_pct or 0.0) > (rep_bad.skill_coverage_pct or 0.0)
    assert rep_good.overall_match_score_pct >= 70.0 and rep_good.match_interpretation == "Match"
    assert rep_bad.overall_match_score_pct < 5.0 and rep_bad.match_interpretation == "Low Match"
    assert len(rep_good.suggestions) <= 3


def test_job_recommender_and_input_validation() -> None:
    rec = JobRecommender()
    recs = rec.recommend(
        "DevOps Engineer skilled in AWS, Docker, Kubernetes, Terraform, CI/CD, Linux, Prometheus, and Grafana.",
        top_n=3,
    )
    assert len(recs) == 3
    assert any(r.domain == "DevOps" for r in recs)

    da_recs = rec.recommend(
        "B.Tech IT fresher skilled in SQL, Excel, Power BI, Python, Pandas, Data Visualization, and Statistics.",
        top_n=3,
    )
    assert da_recs[0].role_title == "Data Analyst"

    fs_recs = rec.recommend(
        "Full Stack Developer with React, Node.js, JavaScript, HTML/CSS, SQL, MongoDB, Express.js, Git.",
        top_n=3,
    )
    assert fs_recs[0].role_title == "Full Stack Developer"

    ok_jd, _ = validate_jd_text("   ")
    assert not ok_jd
