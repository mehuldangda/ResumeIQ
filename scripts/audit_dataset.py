"""Comprehensive exploratory audit of resumeJD2_pairs.csv."""

from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "resume_job_description_matching_dataset"
RAW_CSV = RAW_DIR / "resumeJD2_pairs.csv"
MANIFEST_JSON = RAW_DIR / "dataset_manifest.json"
REPORTS_DIR = PROJECT_ROOT / "reports"


def _near_duplicate_pairs(texts: pd.Series, threshold: float = 0.90) -> int:
    vec = TfidfVectorizer(max_features=5000, stop_words="english")
    mat = vec.fit_transform(texts.fillna("").astype(str))
    sim = cosine_similarity(mat)
    np.fill_diagonal(sim, 0.0)
    rows, cols = np.where(sim >= threshold)
    return int(sum(1 for r, c in zip(rows, cols) if r < c))


def main() -> None:
    df = pd.read_csv(RAW_CSV)
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8")) if MANIFEST_JSON.exists() else {}

    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print("\nFull sample Row 0 resume_text:\n", df.loc[0, "resume_text"])
    print("\nFull sample Row 0 job_description:\n", df.loc[0, "job_description"])

    audit_details: dict = {
        "manifest": manifest,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "null_counts": {c: int(df[c].isna().sum()) for c in df.columns},
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "unique_counts": {c: int(df[c].nunique(dropna=True)) for c in df.columns},
    }

    # Label distribution
    label_vc = df["match_label"].value_counts(dropna=False).to_dict()
    print("\nmatch_label distribution:", label_vc)
    audit_details["match_label_distribution"] = {str(k): int(v) for k, v in label_vc.items()}

    # Score summary & score by label
    score_desc = {k: round(float(v), 4) for k, v in df["match_score"].describe().to_dict().items()}
    print("\nmatch_score summary:", score_desc)
    audit_details["match_score_summary"] = score_desc

    grp = df.groupby("match_label")["match_score"].agg(["count", "min", "median", "mean", "max", "std"]).round(4)
    print("\nmatch_score by match_label:\n", grp)
    audit_details["score_by_label"] = {
        str(idx): {col: float(val) for col, val in row.items()} for idx, row in grp.iterrows()
    }

    # Extract embedded metadata fields (Target Role, Team/Domain, Job Title, Company, Skills, etc.)
    def _extract_jd_domain(jd: str) -> str:
        m = re.search(r"join our\s+(.+?)\s+team\s+at", str(jd), re.IGNORECASE)
        return m.group(1).strip() if m else "Unknown"

    def _extract_jd_title(jd: str) -> str:
        m = re.search(r"Job Title:\s*([^|]+)", str(jd), re.IGNORECASE)
        return m.group(1).strip() if m else "Unknown"

    def _extract_resume_name(res: str) -> str:
        m = re.search(r"Name:\s*([^|]+)", str(res), re.IGNORECASE)
        return m.group(1).strip() if m else "Unknown"

    def _extract_resume_skills_section(res: str) -> str:
        m = re.search(r"TECHNICAL SKILLS\s*\|\|\s*(.+?)(?:\|\||$)", str(res), re.IGNORECASE)
        if not m:
            m = re.search(r"SKILLS\s*\|\|\s*(.+?)(?:\|\||$)", str(res), re.IGNORECASE)
        return m.group(1).strip() if m else ""

    jd_domains = df["job_description"].apply(_extract_jd_domain)
    jd_titles = df["job_description"].apply(_extract_jd_title)
    res_names = df["resume_text"].apply(_extract_resume_name)

    print("\nJD domains:", jd_domains.value_counts().to_dict())
    print("\nUnique JD titles:", jd_titles.nunique(), "Top 15:", jd_titles.value_counts().head(15).to_dict())
    print("Unique resume names:", res_names.nunique())

    audit_details["jd_domain_distribution"] = {str(k): int(v) for k, v in jd_domains.value_counts().to_dict().items()}
    audit_details["unique_jd_titles"] = int(jd_titles.nunique())
    audit_details["unique_resume_names"] = int(res_names.nunique())

    # Check exact and near duplicates
    res_norm = df["resume_text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    jd_norm = df["job_description"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    # Strip header Name/Email/Phone/LinkedIn to check if underlying resume bodies repeat
    res_body = df["resume_text"].str.replace(r"^Name:.*?--- \|\|", "", regex=True).str.lower().str.strip()
    jd_body = df["job_description"].str.replace(r"^Job Title:.*?--- \|\|", "", regex=True).str.lower().str.strip()

    audit_details["duplicate_checks"] = {
        "exact_resume_duplicates": int(res_norm.duplicated().sum()),
        "exact_jd_duplicates": int(jd_norm.duplicated().sum()),
        "exact_resume_body_duplicates": int(res_body.duplicated().sum()),
        "exact_jd_body_duplicates": int(jd_body.duplicated().sum()),
        "near_duplicate_resumes_cos90": _near_duplicate_pairs(res_norm, 0.90),
        "near_duplicate_resumes_cos95": _near_duplicate_pairs(res_norm, 0.95),
        "near_duplicate_jds_cos90": _near_duplicate_pairs(jd_norm, 0.90),
        "near_duplicate_jds_cos95": _near_duplicate_pairs(jd_norm, 0.95),
        "near_duplicate_resume_bodies_cos95": _near_duplicate_pairs(res_body, 0.95),
        "near_duplicate_jd_bodies_cos95": _near_duplicate_pairs(jd_body, 0.95),
    }
    print("\nDuplicate checks:", json.dumps(audit_details["duplicate_checks"], indent=2))

    # Inspect resume section headers present
    headers = set()
    for text in df["resume_text"]:
        for part in str(text).split("||"):
            p = part.strip()
            if p.isupper() and 3 <= len(p) <= 40:
                headers.add(p)
    print("\nResume uppercase section headers:", sorted(headers))

    jd_headers = set()
    for text in df["job_description"]:
        for part in str(text).split("||"):
            p = part.strip()
            if p.isupper() and 3 <= len(p) <= 40:
                jd_headers.add(p)
    print("JD uppercase section headers:", sorted(jd_headers))

    audit_details["resume_section_headers"] = sorted(headers)
    audit_details["jd_section_headers"] = sorted(jd_headers)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "raw_audit_details.json").write_text(json.dumps(audit_details, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
