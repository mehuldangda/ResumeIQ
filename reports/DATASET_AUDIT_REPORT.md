# ResumeIQ Dataset Audit Report

## 1. Dataset Provenance & Integrity
- **Dataset**: Resume Job Description Matching Dataset (`jainishkumar/resume-job-description-matching-dataset`)
- **Source URL**: https://www.kaggle.com/datasets/jainishkumar/resume-job-description-matching-dataset
- **Download Date (UTC)**: 2026-12-16T08:26:14Z
- **Raw File**: `data/raw/resume_job_description_matching_dataset/resumeJD2_pairs.csv`
- **License**: Unspecified / Verify on Kaggle dataset page before public redistribution
- **Nature of Data**: Synthetic / programmatically generated resume–job description pairs.

### Preserved Archive Checksums
| Filename | Size (bytes) | SHA-256 |
|---|---:|---|
| `resume-job-description-matching-dataset.zip` | 249,832 | `77f646672ce8ce22583984c721bebc5e3be17dfbbacd7fb1ffa8e11f97649803` |
| `resumeJD2_pairs.csv` | 1,261,502 | `917285aba7db95c732890a44011015282dda76096bb43b711888a37de33602c8` |

## 2. Schema, Completeness & Duplicate Audit
- **Total pairs**: 500 rows × 4 columns (`resume_text`, `job_description`, `match_score`, `match_label`)
- **Missing / Null values**: 0 across all 4 columns
- **Exact duplicate rows / resumes / JDs**: 0 resumes, 0 JDs
- **Near-duplicate resumes (TF-IDF cosine >= 0.90)**: 0 (max pairwise similarity: 0.6397)
- **Near-duplicate JDs (TF-IDF cosine >= 0.90 / >= 0.95)**: 0 / 0 (max pairwise similarity: 0.8323 due to shared role-template phrasing within domains)
- **Unique JD titles**: 76 across 10 domains
- **Unique resume candidate names**: 431

## 3. Match Label & Match Score Distributions
- **Overall `match_score` range**: 0.05 to 0.98 (mean: 0.5297, std: 0.2839)

| Match Label | Count | Share (%) | Min Score | Median Score | Mean Score | Max Score |
|---|---:|---:|---:|---:|---:|---:|
| `Match` | 158 | 31.6% | 0.75 | 0.860 | 0.8606 | 0.98 |
| `Partial Match` | 152 | 30.4% | 0.40 | 0.580 | 0.5730 | 0.74 |
| `No Match` | 190 | 38.0% | 0.05 | 0.215 | 0.2200 | 0.39 |

> **Critical Leakage / Target Structure Finding**: `match_label` is an exact non-overlapping discretization of `match_score` (`No Match`: `0.05–0.39`, `Partial Match`: `0.40–0.74`, `Match`: `0.75–0.98`). Therefore, `match_score` must **never** be used as an input feature to predict `match_label` (and vice versa). Conversely, `match_score` itself is a genuine continuous alignment score suitable for regression benchmarking alongside 3-class classification.

## 4. Domain Distribution (Extracted from JDs)
| Domain | JD Count |
|---|---:|
| Finance | 62 |
| Marketing | 59 |
| Product Management | 52 |
| Human Resources | 50 |
| Software Engineering | 50 |
| DevOps | 50 |
| Cybersecurity | 47 |
| Data Science | 47 |
| UI/UX Design | 42 |
| Sales | 41 |

## 5. Key Audit Observations & Limitations
1. **Synthetic Template Structure**: Resumes and JDs follow structured `||`-delimited templates with synthetic Indian names, salaries, and company names. All PII (`Name`, `Email`, `Phone`, `LinkedIn`, `Location`) and non-predictive JD boilerplate (`Company`, `Salary`, `Team Size`, `Interview Rounds`, `PERKS`) are stripped before NLP modeling.
2. **Domain-Skill Signal**: While JDs carry an explicit `Domain:` tag, resumes do not carry an explicit domain label (`0 / 500`). Some mismatched resumes contain intentionally mixed cross-domain terms (e.g., a Finance or Data profile mixed with Sales phrases). Therefore, no standalone resume-domain classifier was trained on unverified labels; instead, domain alignment is estimated conservatively from detected skill affinities.
3. **Dataset Size & Real-World Scope**: 500 synthetic pairs cannot validate real-world recruiter decisions or ATS acceptance rates.
4. **Redistribution Note**: Because the Kaggle dataset license is unspecified on the dataset page, the raw CSV/ZIP should remain local/gitignored unless licensing is verified.

## 6. Clean Curated Role Catalog & Unseen-Role Synthetic Benchmark (`data/processed/`)
To address noisy `resumeJD2_pairs.csv` labeling (e.g., `Match` examples averaging low required-skill overlap and seniority-heavy role titles for entry-level candidates), `scripts/build_curated_roles_and_benchmark.py` generated two supplemental processed artifacts while keeping `data/raw/` untouched:
- **`data/processed/curated_role_profiles.csv`** (`14` roles across IT/tech, analytics, cloud/DevOps, security, product, design, finance, and marketing): Used by `JobRecommender` to match fresher/entry-level resumes against clean role skill profiles rather than noisy senior-only postings.
- **`data/processed/resume_jd_benchmark.csv`** (`600` synthetic pairs: `200` `Match`, `200` `Partial Match`, `200` `Low Match`): Incorporates common technical abbreviations (`ML`/`Machine Learning`, `JS`/`JavaScript`, `sklearn`/`Scikit-learn`, `NodeJS`/`Node.js`, `DSA`, etc.), realistic overlapping stacks, independent candidate project snippets (no verbatim JD text copied into resumes), and `GroupShuffleSplit` partitioning by `role_title` (`343` train / `129` val / `128` test). Synthetic benchmark data is strictly separated from real candidate data and documented as an academic evaluation dataset.
