"""Job Description (JD) parsing and requirement extraction module."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional

from src.preprocessing import clean_raw_text
from src.skill_extractor import (
    extract_extra_technical_terms,
    extract_skills,
    extract_skills_by_category,
    infer_domain_from_skills,
)

_TITLE_PREFIX_RE = re.compile(r"^(?:job\s*title|role|position|designation)\s*[:\-]\s*(.+)$", re.IGNORECASE)
_DOMAIN_PREFIX_RE = re.compile(r"^Domain\s*[:\-]\s*(.+)$", re.IGNORECASE)
_DOMAIN_TEAM_RE = re.compile(r"join\s+our\s+([A-Za-z0-9/& ]+?)\s+team\b", re.IGNORECASE)
_EXP_REQ_RE = re.compile(
    r"(?:\b(\d+(?:\.\d+)?)\s*(?:\+|to|\-|–)\s*\d+(?:\.\d+)?\s*(?:years?|yrs?)\b|\b(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\b)",
    re.IGNORECASE,
)
_EDU_REQ_RE = re.compile(
    r"\b(?:b\.?tech|b\.?e\.?|b\.?sc|b\.?com|bachelor(?:'s)?|m\.?tech|m\.?sc|mba|master(?:'s)?|phd|ph\.d\.?|mca|bca|computer science|engineering|statistics|mathematics|finance|marketing)\b",
    re.IGNORECASE,
)

_NICE_PREFIX_RE = re.compile(
    r"^(?:nice\s+to\s+have|preferred|good\s+to\s+have|bonus|optional|desirable|preferred\s+qualifications|preferred\s+skills)\s*:?",
    re.IGNORECASE,
)
_REQ_PREFIX_RE = re.compile(
    r"^(?:required\s+skills|required|requirements|must\s+have|qualifications|minimum\s+qualifications|technical\s+skills)\s*:?",
    re.IGNORECASE,
)
_RESP_PREFIX_RE = re.compile(r"^(?:responsibilities|key\s+responsibilities|what\s+you\s+will\s+do)\s*:?$", re.IGNORECASE)


@dataclass
class JDAnalysisResult:
    """Structured fields extracted from a job description."""

    cleaned_text: str = ""
    job_title: Optional[str] = None
    domain: Optional[str] = None
    required_skills: List[str] = field(default_factory=list)
    preferred_skills: List[str] = field(default_factory=list)
    all_skills: List[str] = field(default_factory=list)
    skills_by_category: Dict[str, List[str]] = field(default_factory=dict)
    responsibilities: List[str] = field(default_factory=list)
    qualifications: List[str] = field(default_factory=list)
    experience_requirements: List[str] = field(default_factory=list)
    required_experience_years: Optional[float] = None
    required_education_level: int = 0
    technical_requirements: List[str] = field(default_factory=list)
    extra_required_terms: List[str] = field(default_factory=list)
    extra_preferred_terms: List[str] = field(default_factory=list)
    word_count: int = 0


def _extract_title(lines: List[str]) -> Optional[str]:
    for line in lines[:8]:
        m = _TITLE_PREFIX_RE.match(line)
        if m:
            val = m.group(1).strip()
            if 2 <= len(val) <= 80:
                return val
    if lines:
        first = lines[0].strip()
        if (
            3 <= len(first) <= 70
            and not first.endswith(".")
            and len(first.split()) <= 8
            and not first.lower().startswith(("we are looking", "about the role", "overview", "description"))
        ):
            return first
    return None


def _extract_domain(cleaned_text: str, all_skills: List[str]) -> Optional[str]:
    for line in cleaned_text.split("\n"):
        m = _DOMAIN_PREFIX_RE.match(line.strip())
        if m:
            return m.group(1).strip()
    m_team = _DOMAIN_TEAM_RE.search(cleaned_text)
    if m_team:
        return m_team.group(1).strip()
    return infer_domain_from_skills(all_skills)


def analyze_job_description(jd_text: str) -> JDAnalysisResult:
    """Parse plain job description text into structured requirements and skills."""
    cleaned = clean_raw_text(jd_text)
    if not cleaned:
        return JDAnalysisResult()

    lines = [ln.strip() for ln in cleaned.split("\n") if ln.strip()]
    job_title = _extract_title(lines)

    req_chunks: List[str] = []
    nice_chunks: List[str] = []
    responsibilities: List[str] = []
    qualifications: List[str] = []
    tech_reqs: List[str] = []
    exp_phrases: List[str] = []
    exp_years_vals: List[float] = []

    mode = "general"
    for line in lines:
        if _NICE_PREFIX_RE.match(line):
            mode = "preferred"
            nice_chunks.append(line)
        elif _REQ_PREFIX_RE.match(line):
            mode = "required"
            req_chunks.append(line)
        elif _RESP_PREFIX_RE.match(line):
            mode = "responsibilities"
        elif mode == "preferred":
            nice_chunks.append(line)
        else:
            req_chunks.append(line)
            if mode == "responsibilities" and len(responsibilities) < 8:
                clean_r = line.strip("•- \t")
                if len(clean_r) >= 12 and not clean_r.startswith(("PERKS:", "Domain:")):
                    responsibilities.append(clean_r)

        clean_ln = line.strip("•- \t")
        if _EDU_REQ_RE.search(clean_ln) and len(clean_ln) <= 220 and clean_ln not in qualifications:
            qualifications.append(clean_ln)

        for em in _EXP_REQ_RE.finditer(clean_ln):
            phrase = em.group(0).strip()
            if phrase.lower() not in {p.lower() for p in exp_phrases}:
                exp_phrases.append(phrase)
            val = float(em.group(1) or em.group(2))
            if val <= 30.0:
                exp_years_vals.append(val)

        if (line.startswith("•") or line.startswith("-") or len(extract_skills(clean_ln)) >= 1) and len(clean_ln) >= 15:
            if not clean_ln.startswith(("PERKS:", "Domain:", "Company:", "Salary:")) and len(tech_reqs) < 10:
                tech_reqs.append(clean_ln)

    all_skills = extract_skills(cleaned)
    pref_raw = extract_skills("\n".join(nice_chunks)) if nice_chunks else []
    req_raw = extract_skills("\n".join(req_chunks)) if req_chunks else all_skills

    req_set = set(req_raw)
    preferred_skills = [s for s in pref_raw if s not in req_set]
    required_skills = sorted(req_set, key=str.lower) if req_set else [s for s in all_skills if s not in set(preferred_skills)]

    extra_req = extract_extra_technical_terms("\n".join(req_chunks), known_skills=all_skills) if req_chunks else []
    extra_pref_all = extract_extra_technical_terms("\n".join(nice_chunks), known_skills=all_skills) if nice_chunks else []
    extra_req_lower = {t.lower() for t in extra_req}
    extra_pref = [t for t in extra_pref_all if t.lower() not in extra_req_lower]

    edu_lvl = 0
    if re.search(r"\b(?:Ph\.?D\.?|Doctorate)\b", cleaned, re.IGNORECASE):
        edu_lvl = 3
    elif re.search(r"\b(?:M\.?Tech|M\.?Sc|MBA|Master(?:'s)?)\b", cleaned, re.IGNORECASE):
        edu_lvl = 2
    elif re.search(r"\b(?:B\.?Tech|B\.?E\.?|B\.?Sc|Bachelor(?:'s)?)\b", cleaned, re.IGNORECASE):
        edu_lvl = 1

    return JDAnalysisResult(
        cleaned_text=cleaned,
        job_title=job_title,
        domain=_extract_domain(cleaned, all_skills),
        required_skills=required_skills,
        preferred_skills=preferred_skills,
        all_skills=all_skills,
        skills_by_category=extract_skills_by_category(cleaned),
        responsibilities=responsibilities,
        qualifications=qualifications[:6],
        experience_requirements=exp_phrases[:6],
        required_experience_years=min(exp_years_vals) if exp_years_vals else None,
        required_education_level=edu_lvl,
        technical_requirements=tech_reqs,
        extra_required_terms=extra_req,
        extra_preferred_terms=extra_pref,
        word_count=len(cleaned.split()),
    )
