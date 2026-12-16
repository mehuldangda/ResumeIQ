"""Candidate resume parsing for both PDF-extracted text and dataset records."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional

from src.preprocessing import clean_raw_text
from src.skill_extractor import extract_skills, extract_skills_by_category, infer_domain_from_skills

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?:(?:\+|00)\d{1,3}[\s.-]?)?(?:\(?\d{2,5}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{3,5}(?:[\s.-]?\d{2,4})?"
)
_LINKEDIN_RE = re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_-]+/?", re.IGNORECASE)
_GITHUB_RE = re.compile(r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9_-]+/?", re.IGNORECASE)
_NAME_PREFIX_RE = re.compile(r"^Name:\s*(.+)$", re.IGNORECASE)
_EXP_YEARS_RE = re.compile(
    r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\s*(?:of\s+experience|\s+in\s+|\s+applying|\s+building)?",
    re.IGNORECASE,
)
_EXP_MONTHS_RE = re.compile(r"(\d+)\+?\s*(?:months?|mos?)\b", re.IGNORECASE)
_DEGREE_RE = re.compile(
    r"\b(?:Ph\.?D\.?|Doctorate|M\.?Tech|M\.?E\.?|M\.?Sc\.?|M\.?S\.?|MBA|MCA|B\.?Tech|B\.?E\.?|B\.?Sc\.?|B\.?S\.?|B\.?Com|BBA|BCA|Bachelor(?:'s)?|Master(?:'s)?|Diploma)\b",
    re.IGNORECASE,
)

_SECTION_HEADERS: Dict[str, re.Pattern[str]] = {
    "summary": re.compile(r"^(?:professional\s+summary|career\s+summary|summary|profile|objective)\s*:?$", re.IGNORECASE),
    "skills": re.compile(r"^(?:technical\s+skills|core\s+skills|skills|competencies|technologies)\s*:?$", re.IGNORECASE),
    "experience": re.compile(r"^(?:work\s+experience|professional\s+experience|experience|employment\s+history|internships?)\s*:?$", re.IGNORECASE),
    "education": re.compile(r"^(?:education|academic\s+background|qualifications)\s*:?$", re.IGNORECASE),
    "projects": re.compile(r"^(?:projects|key\s+projects|academic\s+projects|personal\s+projects)\s*:?$", re.IGNORECASE),
    "certifications": re.compile(r"^(?:certifications?|licenses?\s*&?\s*certifications?|achievements)\s*:?$", re.IGNORECASE),
}

_NON_NAME_WORDS = {"resume", "curriculum", "vitae", "cv", "summary", "profile", "skills", "experience", "education"}


@dataclass
class CandidateProfile:
    """Structured candidate attributes extracted conservatively from resume text."""

    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    linkedin: Optional[str] = None
    github: Optional[str] = None
    skills: List[str] = field(default_factory=list)
    skills_by_category: Dict[str, List[str]] = field(default_factory=dict)
    education: List[str] = field(default_factory=list)
    experience: List[str] = field(default_factory=list)
    projects: List[str] = field(default_factory=list)
    certifications: List[str] = field(default_factory=list)
    stated_experience_years: Optional[float] = None
    education_level: int = 0  # 0=Unknown, 1=Bachelor/Diploma, 2=Master/MBA/CA, 3=PhD
    inferred_domain: Optional[str] = None
    word_count: int = 0


def _split_sections(cleaned_text: str) -> Dict[str, List[str]]:
    sections: Dict[str, List[str]] = {"header": []}
    current = "header"
    for raw_line in cleaned_text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        matched = None
        if len(line) <= 45:
            clean_h = re.sub(r"[^A-Za-z\s&/]", "", line).strip()
            for sec, pat in _SECTION_HEADERS.items():
                if pat.match(line) or (clean_h and pat.match(clean_h)):
                    matched = sec
                    break
        if matched:
            current = matched
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)
    return sections


def _extract_name(header_lines: List[str]) -> Optional[str]:
    for line in header_lines[:6]:
        m = _NAME_PREFIX_RE.match(line)
        if m:
            cand = m.group(1).strip()
            if 2 <= len(cand) <= 50:
                return cand
        cand = line.split("|")[0].strip() if "|" in line else line.strip()
        low = cand.lower()
        if not cand or len(cand) < 3 or len(cand) > 45:
            continue
        if any(w in low for w in _NON_NAME_WORDS) or "@" in cand or "http" in low or re.search(r"\d", cand):
            continue
        words = cand.split()
        if 2 <= len(words) <= 4 and all(re.match(r"^[A-Za-z][A-Za-z'.-]*$", w) and w[0].isupper() for w in words):
            return cand
    return None


def _extract_phone(text: str) -> Optional[str]:
    top_lines = "\n".join(text.split("\n")[:20])
    for source in (top_lines, text):
        for m in _PHONE_RE.finditer(source):
            cand = m.group(0).strip()
            digits = re.sub(r"\D", "", cand)
            if 10 <= len(digits) <= 15 and not re.match(r"^(?:19|20)\d{2}.*(?:19|20)\d{2}$", cand):
                return cand
    return None


def _infer_education_level(text: str) -> int:
    if re.search(r"\b(?:Ph\.?D\.?|Doctorate)\b", text, re.IGNORECASE):
        return 3
    if re.search(r"\b(?:M\.?Tech|M\.?E\.?|M\.?Sc\.?|M\.?S\.?|MBA|MCA|Master(?:'s)?|CA)\b", text, re.IGNORECASE):
        return 2
    if re.search(r"\b(?:B\.?Tech|B\.?E\.?|B\.?Sc\.?|B\.?S\.?|B\.?Com|BBA|BCA|Bachelor(?:'s)?|Diploma)\b", text, re.IGNORECASE):
        return 1
    return 0


def parse_resume_text(text: str) -> CandidateProfile:
    """Parse cleaned resume text into structured candidate profile fields."""
    cleaned = clean_raw_text(text)
    if not cleaned:
        return CandidateProfile()

    sections = _split_sections(cleaned)
    email_m = _EMAIL_RE.search(cleaned)
    linkedin_m = _LINKEDIN_RE.search(cleaned)
    github_m = _GITHUB_RE.search(cleaned)

    years_candidates = [float(m.group(1)) for m in _EXP_YEARS_RE.finditer(cleaned) if float(m.group(1)) <= 45.0]
    month_candidates = [round(int(m.group(1)) / 12.0, 2) for m in _EXP_MONTHS_RE.finditer(cleaned) if int(m.group(1)) <= 60]
    all_exp = years_candidates + month_candidates
    if not all_exp and re.search(r"\bintern(?:ship)?\b", cleaned, re.IGNORECASE):
        all_exp.append(0.25)
    stated_years = max(all_exp) if all_exp else None

    edu_lines = sections.get("education", []) or [ln for ln in cleaned.split("\n") if _DEGREE_RE.search(ln)]
    exp_lines = sections.get("experience", [])
    proj_lines = sections.get("projects", [])
    cert_lines = sections.get("certifications", [])

    skills = extract_skills(cleaned)
    skills_by_cat = extract_skills_by_category(cleaned)

    return CandidateProfile(
        name=_extract_name(sections.get("header", [])),
        email=email_m.group(0) if email_m else None,
        phone=_extract_phone(cleaned),
        linkedin=linkedin_m.group(0) if linkedin_m else None,
        github=github_m.group(0) if github_m else None,
        skills=skills,
        skills_by_category=skills_by_cat,
        education=[ln.strip("•- \t") for ln in edu_lines if len(ln.strip("•- \t")) >= 4][:6],
        experience=[ln.strip("•- \t") for ln in exp_lines if len(ln.strip("•- \t")) >= 4][:10],
        projects=[ln.strip("•- \t") for ln in proj_lines if len(ln.strip("•- \t")) >= 4][:8],
        certifications=[ln.strip("•- \t") for ln in cert_lines if len(ln.strip("•- \t")) >= 3][:6],
        stated_experience_years=stated_years,
        education_level=_infer_education_level(cleaned),
        inferred_domain=infer_domain_from_skills(skills),
        word_count=len(cleaned.split()),
    )
