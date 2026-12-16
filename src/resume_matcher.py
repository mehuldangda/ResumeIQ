"""End-to-end Resume-JD matching orchestrator with mathematically consistent scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Dict, List, Optional

from src.jd_analyzer import JDAnalysisResult, analyze_job_description
from src.match_classifier import MatchClassificationResult, MatchClassifier
from src.match_score_predictor import MatchScorePrediction, MatchScorePredictor
from src.resume_parser import CandidateProfile, parse_resume_text
from src.similarity_engine import SimilarityEngine
from src.skill_extractor import (
    PartialSkillMatch,
    compute_skill_coverage,
    extract_extra_technical_terms,
    find_partial_skill_matches,
    get_skill_category,
)
from src.utils import get_data_dir

DEFAULT_DOMAIN_PROFILES = get_data_dir("processed") / "domain_skill_profiles.json"


@dataclass
class PrioritizedSkillGap:
    """Missing skill prioritized with category and dataset prevalence evidence."""

    skill: str
    category: str
    priority: str  # "High", "Medium", "Standard"
    domain_prevalence_pct: Optional[float] = None
    reason: str = ""


@dataclass
class ResumeMatchReport:
    """Unified output of ResumeIQ's matching, classification, regression, and gap modules."""

    candidate_profile: CandidateProfile
    jd_analysis: JDAnalysisResult
    overall_match_score_pct: float
    match_interpretation: str  # "Match", "Partial Match", "Low Match"
    textual_similarity_pct: float
    skill_coverage_pct: Optional[float]
    experience_alignment_note: Optional[str] = None
    education_alignment_note: Optional[str] = None
    matched_required_skills: List[str] = field(default_factory=list)
    missing_required_skills: List[str] = field(default_factory=list)
    matched_preferred_skills: List[str] = field(default_factory=list)
    missing_preferred_skills: List[str] = field(default_factory=list)
    partially_matching_skills: List[PartialSkillMatch] = field(default_factory=list)
    extra_resume_terms: List[str] = field(default_factory=list)
    classification: Optional[MatchClassificationResult] = None
    score_prediction: Optional[MatchScorePrediction] = None
    prioritized_gaps: List[PrioritizedSkillGap] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)


def _load_domain_profiles(path: Optional[Path] = None) -> Dict[str, dict]:
    p = Path(path or DEFAULT_DOMAIN_PROFILES)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def _assess_experience_and_education(
    profile: CandidateProfile, jd_info: JDAnalysisResult
) -> tuple[Optional[float], Optional[str], Optional[str]]:
    """Compare candidate experience/education against JD expectations conservatively."""
    signals: List[float] = []
    exp_note: Optional[str] = None
    edu_note: Optional[str] = None

    if jd_info.required_experience_years is not None:
        req_yrs = jd_info.required_experience_years
        if profile.stated_experience_years is not None:
            cand_yrs = profile.stated_experience_years
            if cand_yrs >= req_yrs:
                signals.append(1.0)
                exp_note = f"Meets experience target ({cand_yrs:g} yrs vs {req_yrs:g}+ yrs requested)."
            else:
                ratio = max(0.2, cand_yrs / max(0.5, req_yrs))
                signals.append(min(1.0, ratio))
                exp_note = f"Below target years ({cand_yrs:g} yrs detected vs {req_yrs:g}+ yrs requested)."
        else:
            signals.append(0.35)
            exp_note = f"JD mentions {req_yrs:g}+ yrs experience; resume years not explicitly stated."

    if jd_info.required_education_level > 0:
        if profile.education_level >= jd_info.required_education_level:
            signals.append(1.0)
            edu_note = "Education level aligns with JD qualification."
        elif profile.education_level > 0:
            signals.append(0.5)
            edu_note = "Degree detected; verify specialization alignment with JD requirements."
        else:
            signals.append(0.25)
            edu_note = "JD specifies a degree; education level not clearly detected in resume."

    if not signals:
        return None, exp_note, edu_note
    return sum(signals) / len(signals), exp_note, edu_note


def _compute_consistent_match_score(
    matched_req_n: int,
    total_req_n: int,
    partial_matches_n: int,
    matched_pref_n: int,
    total_pref_n: int,
    textual_similarity_pct: float,
    exp_edu_score: Optional[float],
) -> tuple[float, str]:
    """Compute transparent overall score directly consistent with displayed skill/text evidence."""
    tfidf_norm = max(0.0, min(1.0, textual_similarity_pct / 100.0))

    if total_req_n == 0:
        if exp_edu_score is not None:
            raw = (0.80 * tfidf_norm) + (0.20 * exp_edu_score)
        else:
            raw = tfidf_norm
    else:
        effective_req = min(1.0, (matched_req_n + 0.5 * partial_matches_n) / total_req_n)
        w_req = 0.65
        w_tfidf = 0.25
        w_pref = 0.05 if total_pref_n > 0 else 0.0
        w_exp = 0.05 if exp_edu_score is not None else 0.0

        # Redistribute unused optional weights proportionally to required skills & TF-IDF
        unused = 1.0 - (w_req + w_tfidf + w_pref + w_exp)
        w_req += unused * 0.72
        w_tfidf += unused * 0.28

        pref_norm = (matched_pref_n / total_pref_n) if total_pref_n > 0 else 0.0
        exp_norm = exp_edu_score if exp_edu_score is not None else 0.0

        # Guard against artificial score inflation when zero required/partial skills match
        if matched_req_n == 0 and partial_matches_n == 0:
            exp_norm = min(exp_norm, tfidf_norm)

        raw = (w_req * effective_req) + (w_tfidf * tfidf_norm) + (w_pref * pref_norm) + (w_exp * exp_norm)

    score_pct = round(max(0.0, min(100.0, raw * 100.0)), 1)
    if score_pct >= 70.0:
        interp = "Match"
    elif score_pct >= 40.0:
        interp = "Partial Match"
    else:
        interp = "Low Match"
    return score_pct, interp


def evaluate_resume_against_jd(
    resume_text: str,
    jd_text: str,
    classifier: Optional[MatchClassifier] = None,
    regressor: Optional[MatchScorePredictor] = None,
    domain_profiles_path: Optional[Path] = None,
) -> ResumeMatchReport:
    """Run parsing, TF-IDF baseline, ML diagnostics, and consistent skill-gap matching."""
    profile = parse_resume_text(resume_text)
    jd_info = analyze_job_description(jd_text)

    clf = classifier or MatchClassifier()
    reg = regressor or MatchScorePredictor()

    sim_engine = SimilarityEngine(vectorizer=clf.corpus_vectorizer)
    textual_similarity_pct = sim_engine.compute_similarity_pct(resume_text, jd_text)

    cls_result = clf.predict(resume_text, jd_text, profile=profile, jd_info=jd_info)
    score_result = reg.predict(
        resume_text,
        jd_text,
        profile=profile,
        jd_info=jd_info,
        precomputed_features=cls_result.features,
    )

    extra_resume = extract_extra_technical_terms(resume_text, known_skills=profile.skills)

    cov = compute_skill_coverage(profile.skills, jd_info.required_skills)
    matched_req: List[str] = list(cov["matched_skills"])  # type: ignore[arg-type]
    missing_req: List[str] = list(cov["missing_skills"])  # type: ignore[arg-type]

    extra_res_map = {t.lower(): t for t in extra_resume}
    for extra_jd in jd_info.extra_required_terms:
        if extra_jd.lower() in extra_res_map:
            if extra_jd not in matched_req:
                matched_req.append(extra_jd)
        elif extra_jd not in missing_req:
            missing_req.append(extra_jd)

    total_req_count = len(matched_req) + len(missing_req)
    coverage_pct: Optional[float] = (
        round((len(matched_req) / total_req_count) * 100.0, 2) if total_req_count > 0 else None
    )

    resume_set = set(profile.skills)
    matched_pref = [s for s in jd_info.preferred_skills if s in resume_set]
    missing_pref = [s for s in jd_info.preferred_skills if s not in resume_set]
    for extra_p in jd_info.extra_preferred_terms:
        if extra_p.lower() in extra_res_map and extra_p not in matched_pref:
            matched_pref.append(extra_p)
        elif extra_p.lower() not in extra_res_map and extra_p not in missing_pref:
            missing_pref.append(extra_p)

    partial_matches = find_partial_skill_matches(
        resume_skills=profile.skills,
        missing_required_skills=missing_req,
        extra_resume_terms=extra_resume,
        extra_jd_terms=jd_info.extra_required_terms,
    )

    exp_edu_score, exp_note, edu_note = _assess_experience_and_education(profile, jd_info)
    overall_score_pct, interpretation = _compute_consistent_match_score(
        matched_req_n=len(matched_req),
        total_req_n=total_req_count,
        partial_matches_n=len(partial_matches),
        matched_pref_n=len(matched_pref),
        total_pref_n=len(matched_pref) + len(missing_pref),
        textual_similarity_pct=textual_similarity_pct,
        exp_edu_score=exp_edu_score,
    )

    domain_profiles = _load_domain_profiles(domain_profiles_path)
    jd_domain = jd_info.domain
    prevalence_map: Dict[str, float] = {}
    if jd_domain and jd_domain in domain_profiles:
        prevalence_map = {
            item["skill"]: float(item["prevalence_pct"])
            for item in domain_profiles[jd_domain].get("top_required_skills", [])
        }

    prioritized_gaps: List[PrioritizedSkillGap] = []
    for skill in missing_req:
        prev = prevalence_map.get(skill)
        if prev is not None and prev >= 30.0:
            prio = "High"
            reason = f"Required in this JD and common across {prev:.1f}% of reference postings."
        elif prev is not None and prev >= 15.0:
            prio = "Medium"
            reason = f"Required in this JD and appears in {prev:.1f}% of reference postings."
        else:
            prio = "High" if len(missing_req) <= 4 else "Standard"
            reason = "Explicitly listed as a required skill in the job description."
        prioritized_gaps.append(
            PrioritizedSkillGap(
                skill=skill,
                category=get_skill_category(skill),
                priority=prio,
                domain_prevalence_pct=prev,
                reason=reason,
            )
        )

    prio_order = {"High": 0, "Medium": 1, "Standard": 2}
    prioritized_gaps.sort(
        key=lambda g: (prio_order.get(g.priority, 3), -(g.domain_prevalence_pct or 0.0), g.skill.lower())
    )

    suggestions = _build_practical_suggestions(
        textual_similarity_pct=textual_similarity_pct,
        matched_req=matched_req,
        missing_req=missing_req,
        missing_pref=missing_pref,
        partial_matches=partial_matches,
        prioritized_gaps=prioritized_gaps,
    )

    return ResumeMatchReport(
        candidate_profile=profile,
        jd_analysis=jd_info,
        overall_match_score_pct=overall_score_pct,
        match_interpretation=interpretation,
        textual_similarity_pct=textual_similarity_pct,
        skill_coverage_pct=coverage_pct,
        experience_alignment_note=exp_note,
        education_alignment_note=edu_note,
        matched_required_skills=matched_req,
        missing_required_skills=missing_req,
        matched_preferred_skills=matched_pref,
        missing_preferred_skills=missing_pref,
        partially_matching_skills=partial_matches,
        extra_resume_terms=extra_resume,
        classification=cls_result,
        score_prediction=score_result,
        prioritized_gaps=prioritized_gaps,
        suggestions=suggestions,
    )


def _build_practical_suggestions(
    textual_similarity_pct: float,
    matched_req: List[str],
    missing_req: List[str],
    missing_pref: List[str],
    partial_matches: List[PartialSkillMatch],
    prioritized_gaps: List[PrioritizedSkillGap],
) -> List[str]:
    """Generate up to 3 honest, practical suggestions distinguishing learn / improve / highlight."""
    tips: List[str] = []

    if partial_matches:
        sample = partial_matches[0]
        tips.append(
            f"**Improve an existing skill:** You already use **{sample.resume_skill}** "
            f"({sample.relationship} for **{sample.jd_skill}**). Highlight that transferable experience clearly "
            f"and practice **{sample.jd_skill}** directly if targeting this role."
        )
    elif matched_req and textual_similarity_pct < 30.0:
        tips.append(
            f"**Highlight existing experience more clearly:** Your resume matches {len(matched_req)} required "
            "skills, yet wording alignment is modest. Describe projects you genuinely built using clearer bullets "
            "showing how you applied those skills."
        )

    partial_jd_set = {p.jd_skill for p in partial_matches}
    truly_missing = [g.skill for g in prioritized_gaps if g.skill not in partial_jd_set]
    if truly_missing:
        shown = truly_missing[:4]
        verb_obj = ("is not in your resume", "using it") if len(shown) == 1 else ("were not found in your resume", "using them")
        tips.append(
            f"**Learn missing required skills:** {', '.join(shown)} "
            f"{verb_obj[0]}. Build a small practical project or coursework artifact {verb_obj[1]} before applying."
        )
    elif not missing_req and matched_req:
        tips.append(
            f"**Highlight existing strengths:** Your resume covers all {len(matched_req)} detected required skills. "
            "Place your strongest project outcomes using these skills near the top of your resume."
        )

    if len(tips) < 3 and missing_pref:
        tips.append(
            f"**Optional nice-to-have skills to learn:** Consider exploring {', '.join(missing_pref[:3])} "
            "once core requirements are covered."
        )
    elif len(tips) < 3 and not matched_req and not missing_req:
        tips.append(
            "**Review JD phrasing:** Few standardized technical keywords were detected in this job description. "
            "Review the responsibilities carefully and make sure relevant experience you already have is stated clearly."
        )

    return tips[:3]
