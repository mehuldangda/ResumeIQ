"""Dataset-driven job role recommendation engine backed solely by resumeJD2_pairs.csv roles."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import normalize_for_tfidf
from src.skill_extractor import extract_skills
from src.utils import get_models_dir

DEFAULT_RECOMMENDER_BUNDLE = get_models_dir() / "job_recommender_bundle.joblib"


@dataclass
class DatasetRoleRecommendation:
    """Dataset-backed role recommendation (not a live vacancy)."""

    role_title: str
    domain: str
    relevance_score_pct: float
    tfidf_similarity_pct: float
    skill_overlap_pct: float
    matched_skills: List[str] = field(default_factory=list)
    missing_skills: List[str] = field(default_factory=list)
    dataset_postings_count: int = 0
    explanation: str = ""


class JobRecommender:
    """Ranks unique job roles from the Kaggle Resume-JD dataset independently of user JD input."""

    def __init__(self, bundle_path: Optional[Path] = None) -> None:
        self.bundle_path = Path(bundle_path or DEFAULT_RECOMMENDER_BUNDLE)
        if not self.bundle_path.exists():
            raise FileNotFoundError(
                "Job recommender bundle not found. Run scripts/train_models.py first."
            )
        bundle = joblib.load(self.bundle_path)
        self.vectorizer = bundle["vectorizer"]
        self.jd_matrix = bundle["jd_matrix"]
        self.titles: np.ndarray = np.asarray(bundle["titles"])
        self.domains: np.ndarray = np.asarray(bundle["domains"])
        self.req_skills: List[List[str]] = bundle["req_skills"]
        self.role_profiles: Dict[str, dict] = bundle.get("role_profiles", {})
        self.unique_roles: List[str] = sorted(set(self.titles.tolist()))

    def recommend(self, resume_text: str, top_n: int = 3) -> List[DatasetRoleRecommendation]:
        """Rank unique dataset job roles for the given resume text."""
        norm_resume = normalize_for_tfidf(resume_text)
        if not norm_resume:
            return []

        resume_skills = set(extract_skills(resume_text))
        res_vec = self.vectorizer.transform([norm_resume])
        sims = cosine_similarity(res_vec, self.jd_matrix).ravel()

        recommendations: List[DatasetRoleRecommendation] = []
        for role_title in self.unique_roles:
            mask = self.titles == role_title
            role_sims = sims[mask]
            if role_sims.size == 0:
                continue

            # Aggregate top-3 closest postings for this unique role title
            k = min(3, role_sims.size)
            top_local = np.argpartition(role_sims, -k)[-k:]
            mean_sim = float(np.mean(role_sims[top_local]))

            role_indices = np.flatnonzero(mask)
            role_domain = str(self.domains[role_indices[0]])

            # Role-level required skills derived from dataset postings for this title
            profile = self.role_profiles.get(role_title, {})
            top_req = [entry["skill"] for entry in profile.get("top_required_skills", [])[:10]]
            if not top_req:
                # Fallback to best-matching posting's required skills
                best_global = role_indices[int(np.argmax(role_sims))]
                top_req = list(self.req_skills[best_global])

            matched = [s for s in top_req if s in resume_skills]
            missing = [s for s in top_req if s not in resume_skills]
            skill_overlap = (len(matched) / len(top_req)) if top_req else 0.0

            if len(resume_skills) >= 2 and skill_overlap == 0.0:
                relevance = mean_sim * 0.55
            else:
                relevance = (0.50 * mean_sim) + (0.50 * skill_overlap)

            explanation = (
                f"Matches {len(matched)} of {len(top_req)} core required skills "
                f"({', '.join(matched[:4]) if matched else 'none directly'}) with "
                f"{mean_sim * 100.0:.1f}% TF-IDF similarity across {int(role_sims.size)} "
                f"dataset postings in {role_domain}."
            )

            recommendations.append(
                DatasetRoleRecommendation(
                    role_title=role_title,
                    domain=role_domain,
                    relevance_score_pct=round(relevance * 100.0, 1),
                    tfidf_similarity_pct=round(mean_sim * 100.0, 1),
                    skill_overlap_pct=round(skill_overlap * 100.0, 1),
                    matched_skills=matched,
                    missing_skills=missing[:6],
                    dataset_postings_count=int(role_sims.size),
                    explanation=explanation,
                )
            )

        recommendations.sort(key=lambda r: r.relevance_score_pct, reverse=True)
        return recommendations[:top_n]
