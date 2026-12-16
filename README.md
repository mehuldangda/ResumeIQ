# ResumeIQ — NLP-Based Resume Analysis, Screening & Job Matching System

ResumeIQ is a Python and Streamlit application built with classical Natural Language Processing (NLP) and Machine Learning to help students, freshers, and early-career job seekers evaluate their PDF resumes against job descriptions, identify prioritized skill gaps, and discover relevant technical role profiles.

> **Disclaimer:** ResumeIQ outputs skill-coverage and text-alignment estimates based on rule-based NLP and supervised Scikit-learn models trained on synthetic datasets. It does **not** measure live Applicant Tracking System (ATS) pass rates or guarantee hiring outcomes.

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Key Features](#3-key-features)
4. [How ResumeIQ Works](#4-how-resumeiq-works)
5. [Application Workflow](#5-application-workflow)
6. [Technical Architecture](#6-technical-architecture)
7. [NLP & Machine Learning Methodology](#7-nlp--machine-learning-methodology)
8. [Technology Stack](#8-technology-stack)
9. [Datasets & Provenance](#9-datasets--provenance)
10. [Model Evaluation & Benchmark Results](#10-model-evaluation--benchmark-results)
11. [Application Screenshots](#11-application-screenshots)
12. [Project Structure](#12-project-structure)
13. [Local Installation & Running](#13-local-installation--running)
14. [Streamlit Community Cloud & GitHub Actions](#14-streamlit-community-cloud--github-actions)
15. [Limitations](#15-limitations)
16. [Future Improvements](#16-future-improvements)
17. [Author](#17-author)

---

## 1. Project Overview

ResumeIQ parses uploaded text-based PDF resumes in memory using **PyMuPDF**, normalizes technical terms and abbreviations using **NLTK** and boundary-safe regex rules, separates **required** vs. **nice-to-have** requirements in any pasted job description, computes mathematically consistent skill coverage alongside **TF-IDF + Cosine Similarity** and **Logistic Regression / Ridge Regression** signals, and ranks top-fitting reference roles across **14 curated job profiles**.

---

## 2. Problem Statement

Entry-level candidates often receive opaque rejections or confusing "match scores" from generic keyword checkers because naive string matching:
- Penalizes standard abbreviations (`ML` vs. `Machine Learning`, `JS` vs. `JavaScript`, `sklearn` vs. `Scikit-learn`, `NodeJS` vs. `Node.js`, `DSA` vs. `Data Structures and Algorithms`).
- Mixes optional "nice-to-have" skills with mandatory requirements in the skill coverage denominator.
- Triggers false positives on substrings (`JavaScript` matching `Java`, `NoSQL` matching `SQL`, job designations like `Forward Deployment Engineer (FDE)` counted as skills).
- Fails to highlight transferable/related skills or give honest next steps without encouraging resume fabrication.

---

## 3. Key Features

- **Layout-Aware In-Memory PDF Parsing**: Extracts single- and two-column resume PDFs via PyMuPDF with file-header, encryption, and image-only/low-density checks.
- **Hybrid Skill Extraction (`288` Canonical Skills + POS Discovery)**: Combines curated regex patterns, synonym normalization, and NLTK Part-of-Speech validation to detect both standard and emerging technical terms while keeping job designations separate from skills.
- **Required vs. Preferred Separation**: Parses JD headers (`Required Skills`, `Must Have`, `Nice to Have`, `Preferred`) along with experience ranges (`0-2 years`) and education criteria.
- **Consistent Overall Match Score & Partial Equivalents**: Computes transparent matching tiers (`Match`, `Partial Match`, `Low Match`), explicitly separates missing required skills from missing nice-to-have skills, and highlights related technologies (e.g., `TensorFlow` ↔ `PyTorch`, `SQL` ↔ `PostgreSQL`).
- **Actionable Next Steps**: Generates up to 3 grounded suggestions distinguishing *improving an existing transferable skill*, *learning a missing required skill*, or *clarifying existing project bullets*—never suggesting invented experience.
- **Reference Role Recommendations**: Independently ranks top 3 suitable job roles across 14 curated profiles using TF-IDF cosine similarity and core skill overlap.

---

## 4. How ResumeIQ Works

1. **Extract & Validate**: Uploaded PDF bytes are verified (`%PDF-`, `<= 10 MB`, unlocked, text-selectable) and cleaned while stripping PII (`Name`, `Email`, `Phone`, `LinkedIn`) before ML vectorization.
2. **Parse & Normalize**: Resume skills, education, experience duration, and JD requirements are extracted with tech-token protection (`C++` → `cpp`, `C#` → `csharp`, `.NET` → `dotnet`, `CI/CD` → `cicd`).
3. **Evaluate & Score**: Deterministic matching rules compute required coverage, partial-match credit, TF-IDF similarity, and experience/qualification alignment (`Match >= 70%`, `Partial Match 40–69.9%`, `Low Match < 40%`), supported by persisted Scikit-learn bundles (`LogisticRegression`, `Ridge`).
4. **Recommend Roles**: Compares the normalized resume against 14 curated reference role profiles independently of the user-supplied JD.

---

## 5. Application Workflow

| Step | Page | Purpose |
|---|---|---|
| Landing | **Home** | Concise overview of the 3-step workflow and entry CTA (`Start Analyzing`) |
| Step 01 | **Analyze Resume** | Side-by-side PDF upload (`max 10 MB`) and plain-text JD input (with Sample JD preset) |
| Step 02 | **Results** | Match score bar, matched skills, missing required vs. nice-to-have gaps, partial matches, next steps, plus collapsed *What we read from your resume* & *Technical details* |
| Step 03 | **Job Recommendations** | Top 3 reference roles ranked by TF-IDF and core skill overlap |

---

## 6. Technical Architecture

```text
  Resume PDF (Bytes)                       Job Description (Plain Text)
          │                                             │
          ▼                                             ▼
  [src/pdf_extractor.py]                       [src/jd_analyzer.py]
  - Magic header / 10 MB check                 - Job title & exp ranges
  - Column-aware PyMuPDF parse                 - Required vs. preferred split
          │                                             │
          ▼                                             │
  [src/resume_parser.py]                                │
          │                                             │
          ├──────────────────┬──────────────────────────┤
          ▼                  ▼                          ▼
  [src/skill_extractor.py]  [src/preprocessing.py]     [src/job_recommender.py]
  - 288 regex specs         - PII & noise stripping    - Ranks 14 curated role
  - Synonym normalization   - Tech-token protection      profiles via TF-IDF
  - NLTK POS term check     - NLTK tokenization/lemma
          │                  │
          └────────┬─────────┘
                   ▼
       [src/feature_engineering.py] ──► [LogisticRegression / Ridge (.joblib)]
                   │                                    │
                   └─────────────────┬──────────────────┘
                                     ▼
                           [src/resume_matcher.py]
                           - Consistent overall score & tier
                           - Gaps, partial equivalents & 3 tips
                                     │
                                     ▼
                     [app.py + app_pages/* + src/ui/*]
```

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for module-level contracts and leakage safeguards.

---

## 7. NLP & Machine Learning Methodology

- **Text Preprocessing (`src/preprocessing.py`)**: Replaces punctuation-heavy skills (`C++`, `C#`, `.NET`, `Node.js`, `Scikit-learn`, `CI/CD`) with safe tokens prior to punctuation stripping, retains short tech words (`c`, `r`, `go`, `ai`, `ml`), tokenizes with `nltk.word_tokenize`, and lemmatizes with `WordNetLemmatizer`.
- **Feature Engineering (`src/feature_engineering.py`)**: Builds 11 leak-free pair features (`corpus_tfidf_cosine`, `pairwise_tfidf_cosine`, `skills_tfidf_cosine`, `required_skill_coverage`, `required_skill_precision`, `preferred_skill_coverage`, `all_skill_jaccard`, `matched_skill_count_norm`, `domain_alignment`, `experience_alignment`, `education_alignment`).
- **Why Classical NLP + Scikit-learn**: Runs in `< 50 ms` on CPU without GPUs or external LLM APIs, keeps model bundles compact (`~58 KB` total across `.joblib` files), and keeps every feature directly explainable.

---

## 8. Technology Stack

| Layer | Technology |
|---|---|
| Core Language | Python (`>= 3.10`, tested on `3.14.7`) |
| PDF Extraction | PyMuPDF (`pymupdf`) |
| NLP | NLTK (`punkt`, `punkt_tab`, `stopwords`, `wordnet`, `averaged_perceptron_tagger_eng`), Regex |
| Data Processing | Pandas, NumPy, SciPy |
| Machine Learning | Scikit-learn (`TfidfVectorizer`, `cosine_similarity`, `LogisticRegression`, `Ridge`) |
| Persistence | Joblib |
| Frontend | Streamlit (`st.navigation`, `st.Page`, custom obsidian-cobalt theme) |
| Testing & CI | Pytest, `streamlit.testing.v1.AppTest`, GitHub Actions |

---

## 9. Datasets & Provenance

1. **Kaggle Reference Dataset** (`data/raw/resume_job_description_matching_dataset/resumeJD2_pairs.csv` — gitignored locally): `500` synthetic pairs across `10` domains and `76` job titles. Audited in [`reports/DATASET_AUDIT_REPORT.md`](reports/DATASET_AUDIT_REPORT.md).
2. **Curated Role Profiles** (`data/processed/curated_role_profiles.csv`): `14` structured technical and entry-level roles used by `JobRecommender` to avoid senior-title skew.
3. **Unseen-Role Synthetic Benchmark** (`data/processed/resume_jd_benchmark.csv`): `600` synthetic pairs (`200` each across `Match`, `Partial Match`, `Low Match`) partitioned via `GroupShuffleSplit` on `role_title` (`343` Train / `129` Validation / `128` Held-Out Test) with independent candidate project text and abbreviation variations.

---

## 10. Model Evaluation & Benchmark Results

All TF-IDF vectorizers and feature scalers were fit strictly inside training splits. Because both evaluation datasets are synthetic, these numbers benchmark consistency on synthetic pairs rather than real-world recruiter decisions.

### 600-Pair Unseen-Role Synthetic Benchmark (`GroupShuffleSplit` by `role_title`)
| Model | Val Accuracy | Val Macro F1 | Test Accuracy | Test Macro F1 |
|---|---:|---:|---:|---:|
| Majority Baseline | 0.3256 | 0.1637 | 0.3281 | 0.1647 |
| TF-IDF Cosine Baseline | 0.6047 | 0.6028 | 0.7109 | 0.7123 |
| **Logistic Regression (`C=1.0`, selected)** | **0.8837** | **0.8848** | **0.8750** | **0.8772** |
| Random Forest (`depth=4`) | 0.8837 | 0.8821 | 0.8359 | 0.8361 |
| Gaussian Naive Bayes | 0.8837 | 0.8832 | 0.8125 | 0.8138 |
| Linear SVM (`C=0.5`) | 0.8450 | 0.8458 | 0.8281 | 0.8300 |

- **Final Production Classifier (`Logistic Regression C=1.0`, Train+Val refit → Held-Out Test `n=128`)**:
  - Accuracy: `0.8516` · Macro Precision: `0.8614` · Macro Recall: `0.8516` · Macro F1: `0.8538`
  - Per-class F1: `Low Match` `0.8434` (`n=43`), `Partial Match` `0.7912` (`n=42`), `Match` `0.9268` (`n=43`)
- **Ridge Regression (`alpha=10.0`) Alignment Estimator**: Held-Out Test `MAE = 0.1328`, `RMSE = 0.1673`, `R² = 0.6389`.
- **Original 500-Pair Kaggle Dataset (`80/20` holdout + 5-Fold Grouped CV)**: `Logistic Regression (C=1.0)` achieved `0.7700` test accuracy (`0.7479` Macro F1) and `Ridge Regression (alpha=10.0)` achieved `0.5958` R².

Full breakdowns and confusion matrices are documented in [`reports/MODEL_EVALUATION_REPORT.md`](reports/MODEL_EVALUATION_REPORT.md) and [`reports/confusion_matrix.png`](reports/confusion_matrix.png).

---

## 11. Application Screenshots

| Home | Analyze Resume |
|---|---|
| ![Home](assets/screenshots/01_home.png) | ![Analyze Resume](assets/screenshots/02_analyze_resume.png) |

| Results Overview | Skill Breakdown & Action Plan |
|---|---|
| ![Results Overview](assets/screenshots/03_results_summary.png) | ![Skill Breakdown](assets/screenshots/04_results_action_plan.png) |

| Job Recommendations |
|---|
| ![Job Recommendations](assets/screenshots/05_job_recommendations.png) |

---

## 12. Project Structure

```text
ResumeIQ/
├── .github/workflows/
│   ├── ci.yml                              # Automated Pytest, import & scoring checks
│   └── keep_alive.yml                      # 6-hour Streamlit Community Cloud ping
├── .streamlit/config.toml                  # Dark obsidian-cobalt theme & upload limits
├── app.py                                  # Multipage Streamlit entrypoint & footer
├── app_pages/
│   ├── home.py                             # Landing hero & 3-step guide
│   ├── analyze.py                          # PDF uploader & JD input workspace
│   ├── results.py                          # Match summary, skill chips, gaps & expanders
│   └── recommendations.py                  # Top-3 curated role recommendations
├── assets/
│   ├── favicon.png                         # Browser tab favicon
│   └── screenshots/                        # Verified UI screenshots
├── data/processed/                         # Prepared pairs, benchmark & 14 role profiles
├── models/                                 # Persisted Joblib ML bundles (~58 KB total)
├── reports/                                # Audit & model evaluation reports + confusion matrix
├── scripts/                                # Dataset acquisition, audit & model training scripts
├── src/                                    # Core NLP, PDF, skill extraction, ML & UI modules
├── tests/                                  # Unit tests & headless Streamlit AppTest suite
├── ARCHITECTURE.md
├── README.md
└── requirements.txt
```

---

## 13. Local Installation & Running

```bash
# 1. Clone the repository
git clone https://github.com/mehuldangda/ResumeIQ.git
cd ResumeIQ

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies & download required NLTK corpora
pip install -r requirements.txt
python -c "import nltk; [nltk.download(p, quiet=True) for p in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'averaged_perceptron_tagger_eng']]"

# 4. Run automated tests
pytest -v

# 5. Launch the Streamlit application
streamlit run app.py
```

---

## 14. Streamlit Community Cloud & GitHub Actions

1. Deploy this repository directly on [Streamlit Community Cloud](https://share.streamlit.io/) with main file path **`app.py`**. All paths resolve cleanly relative to `src/utils.py`, persisted `.joblib` models load in under 100 ms via `@st.cache_resource(max_entries=1)`, and missing NLTK corpora auto-download cleanly on first startup.
2. **Continuous Integration ([`.github/workflows/ci.yml`](.github/workflows/ci.yml))**: Runs on pushes and pull requests to `main` to verify imports, required artifacts, scoring consistency, and `pytest -v`.
3. **Keep-Alive Workflow ([`.github/workflows/keep_alive.yml`](.github/workflows/keep_alive.yml))**: Pings your deployed app every 6 hours (`0 */6 * * *`). After deploying to Streamlit Community Cloud, add your app URL under **Repository Settings → Secrets and variables → Actions → Variables → `STREAMLIT_APP_URL`**.

---

## 15. Limitations

- **Text-Based PDFs Only**: Scanned/image-only PDFs without selectable text are rejected cleanly; OCR is outside the current scope.
- **Synthetic Training & Benchmark Data**: Models are trained and evaluated on synthetic datasets rather than labeled production ATS/recruiter hiring records.
- **Heuristic Section Parsing**: Unusually formatted creative resumes (graphics-heavy PDFs, non-standard section headers) may reduce section recall.

---

## 16. Future Improvements

- Optional OCR fallback (`pytesseract`) for scanned resumes and `.docx` upload support.
- Collecting consented, anonymized real-world resume–JD feedback to calibrate scoring weights.
- Exportable PDF/Markdown candidate gap summary checklist.

---

## 17. Author

**Mehul Dangda** — Final-Year B.Tech Information Technology Student, SKIT Jaipur
- **Portfolio:** [https://mehuldangda.vercel.app/](https://mehuldangda.vercel.app/)
- **GitHub:** [@mehuldangda](https://github.com/mehuldangda)
- **LinkedIn:** [in/mehuldangda](https://linkedin.com/in/mehuldangda)
- **Email:** [mehuldangda@gmail.com](mailto:mehuldangda@gmail.com)
