# ResumeIQ — Placement Interview Questions & Answers

A practical preparation guide covering **ResumeIQ** from project motivation down to code-level NLP, Machine Learning, scoring logic, evaluation trade-offs, and scenario-based follow-up questions. Every answer reflects the actual final implementation.

---

## A. Project Overview

### Q1. What is ResumeIQ, and what problem does it solve?
**Answer:**
ResumeIQ is a Python and Streamlit web application built with classical NLP and Machine Learning that lets candidates upload their resume PDF, paste a job description (JD), and inspect:
1. How well their profile aligns with the JD (`Overall Match Score` + `Match` / `Partial Match` / `Low Match` tier).
2. Exactly **which required skills matched**, which **required vs. nice-to-have skills are missing**, and any **partially matching/equivalent skills** (e.g., having `TensorFlow` when a JD mentions `PyTorch`, or `SQL` vs. `PostgreSQL`).
3. Up to 3 honest, actionable next steps based on those specific gaps.
4. Top-3 suitable technical/entry-level roles from a 14-role reference catalog.

**Why it matters for students:** Basic keyword checkers penalize candidates for normal abbreviations like writing `ML` instead of `Machine Learning` or `sklearn` instead of `Scikit-learn`, mix optional "nice-to-have" skills with mandatory requirements, and rarely explain *what to focus on next*.

### Q2. What are the 4 pages of the application?
**Answer:**
1. **Home (`app_pages/home.py`)**: Explains the workflow in 3 steps (`Upload Resume`, `Paste JD`, `Inspect Match & Gaps`) with a direct CTA.
2. **Analyze Resume (`app_pages/analyze.py`)**: Accepts a text-based PDF resume (up to 10 MB) and plain JD text (plus a Sample JD option for quick testing).
3. **Results (`app_pages/results.py`)**: Displays matched/missing/partial skills, consistent overall score, actionable recommendations, a collapsed **"What we read from your resume"** check, and a collapsed **"Technical details"** expander.
4. **Job Recommendations (`app_pages/recommendations.py`)**: Recommends Top-3 reference roles using TF-IDF + skill overlap from `curated_role_profiles.csv` independently of the entered JD.

**Follow-up: Why keep ML metrics inside a collapsed expander instead of putting charts on the main page?**
Normal job seekers want clarity ("12 of 15 required skills matched; missing Docker and CI/CD"), not raw cosine matrices or logistic regression coefficients. Putting technical model metrics inside the collapsed **Technical details** expander keeps the primary UX intuitive while still letting reviewers/interviewers inspect underlying signals.

---

## B. Python & Application Development

### Q3. Why did you choose Python and Streamlit?
**Answer:**
- **Python**: The standard ecosystem for NLP and ML (`PyMuPDF` for fast PDF text extraction, `NLTK` for tokenization/lemmatization/POS tagging, `Scikit-learn` for TF-IDF/classification/regression, `Joblib` for lightweight serialization).
- **Streamlit (`st.navigation`, `st.Page`)**: Lets us ship a multi-page interactive web application cleanly in pure Python, handle file uploads in memory (`UploadedFile.getvalue()`), persist per-user results safely via `st.session_state`, and cache read-only ML bundles once across sessions with `@st.cache_resource`.

### Q4. How is the project structured so business logic stays separate from UI code?
**Answer:**
- `app.py` + `app_pages/`: Strictly UI rendering, layout, and session navigation.
- `src/ui/`: Centralized design tokens, CSS rules (`styles.py`), and reusable components (`components.py`).
- `src/`: Pure testable Python modules (`pdf_extractor.py`, `preprocessing.py`, `skill_extractor.py`, `resume_parser.py`, `jd_analyzer.py`, `similarity_engine.py`, `feature_engineering.py`, `match_classifier.py`, `match_score_predictor.py`, `resume_matcher.py`, `job_recommender.py`, `ui_helpers.py`).
- `scripts/`: Reproducible offline data auditing (`audit_dataset.py`), model training (`train_models.py`, `build_curated_roles_and_benchmark.py`).
- `tests/`: Automated `pytest` unit tests (`test_core.py`) and headless Streamlit UI flow tests (`test_app.py`).

**Follow-up: How do you ensure one user's uploaded resume doesn't leak to another user on Streamlit Community Cloud?**
`run_full_analysis()` is intentionally **not** decorated with `@st.cache_data` or `@st.cache_resource`—it runs per session and stores `AnalysisSessionData` strictly in that user's private `st.session_state["analysis_data"]`. Only the immutable trained `.joblib` model bundles (`get_classifier()`, `get_regressor()`, `get_recommender()`) are cached globally with `@st.cache_resource(max_entries=1)`.

---

## C. Natural Language Processing (NLP)

### Q5. How does text preprocessing work in `src/preprocessing.py` without destroying technical tokens?
**Answer:**
Standard text cleaning (lowercasing + stripping punctuation) destroys tech names like `C++`, `C#`, `.NET`, `Node.js`, `CI/CD`, and `Scikit-learn` (`C++` becomes `c`, `.net` becomes `net`, `Node.js` splits into `node` and `js`).
In `normalize_for_tfidf()`:
1. `clean_raw_text()` normalizes line breaks, bullet symbols, and `||` delimiters.
2. `strip_pii_and_noise()` strips email addresses, phone numbers, URLs, and JD boilerplate (`Company:`, `Salary:`, `PERKS:`) so models don't learn spurious cues.
3. `_TECH_PROTECT_PATTERNS` protects punctuation-heavy skills *before* stripping punctuation (`C++` -> `cpp`, `C#` -> `csharp`, `.NET` -> `dotnet`, `Node.js` -> `nodejs`, `Scikit-learn` -> `scikitlearn`, `CI/CD` -> `cicd`, `Power BI` -> `powerbi`).
4. Short technical tokens (`c`, `r`, `go`, `ai`, `ml`, `dl`, `bi`, `ui`, `ux`, `qa`, `hr`) are explicitly excluded from stopword removal, then tokenized via `nltk.word_tokenize()` and lemmatized with `WordNetLemmatizer`.

### Q6. How does skill extraction work, and how are synonyms & unknown skills handled?
**Answer:**
ResumeIQ uses a **hybrid 2-stage pipeline** in `src/skill_extractor.py`:
1. **Curated Taxonomy + Boundary-Safe Regex (`288` canonical `SkillSpec` entries)**:
   - Maps abbreviations and variants to a single canonical name: `ML` -> `Machine Learning`, `JS` -> `JavaScript`, `sklearn` -> `Scikit-learn`, `NodeJS` -> `Node.js`, `k8s` -> `Kubernetes`, `DSA` -> `Data Structures and Algorithms`.
   - Uses custom negative lookbehind/lookahead regexes (`_compile_alias`) instead of naive `in text` substring checks—so `JavaScript` never falsely triggers `Java`, `NoSQL` never triggers `SQL`, `TF-IDF` never triggers `TensorFlow`, and single-letter skills like `C` or `R` require strict punctuation/whitespace boundaries.
2. **Lightweight NLP Unknown-Term Discovery (`extract_extra_technical_terms`)**:
   - Scans skill lines, CamelCase/dotted tokens (`ChromaDB`, `FastHTML`), and acronyms (`RAG`, `LLM`).
   - Validates candidates using NLTK Part-of-Speech tagging (`nltk.pos_tag`, requiring `NN*` / `JJ*` tokens) and filters out non-skill nouns and **job designations** (`_DESIGNATION_TOKENS` like `engineer`, `developer`, `intern`, `manager`, `fde`, `forward deployment engineer`). That ensures `Forward Deployment Engineer (FDE)` is recognized as a job title rather than counted as a missing technical skill!

---

## D. Machine Learning

### Q7. Why use TF-IDF, Cosine Similarity, Logistic Regression, and Ridge Regression instead of BERT or LLMs?
**Answer:**
1. **Hardware & Deployment Constraints**: Traditional Scikit-learn models run in `< 50 ms` on CPU, require zero GPU memory, and total ~`58 KB` across all 3 `.joblib` bundles (`models/`), making cold starts on Streamlit Community Cloud fast and reliable.
2. **Explainability**: Every feature in the 11-feature pair vector (`required_skill_coverage`, `all_skill_jaccard`, `corpus_tfidf_cosine`, `skills_tfidf_cosine`, `experience_alignment`, etc.) is transparent and debuggable in interviews.
3. **Dataset Size Fit**: With ~`500–600` training pairs, fine-tuning heavy deep-learning models risks severe overfitting without domain-scale labeled hiring data, whereas regularized linear models generalize cleanly.

### Q8. What is TF-IDF and Cosine Similarity? How do they complement each other?
**Answer:**
- **TF-IDF (Term Frequency–Inverse Document Frequency)** converts text into weighted numeric vectors that boost distinctive terms frequent in a document (`TF`) while down-weighting generic words common across all documents (`IDF`). We use `ngram_range=(1, 2)` and `sublinear_tf=True`.
- **Cosine Similarity** measures the cosine of the angle between two TF-IDF vectors (`0` = no overlap, `1` = identical direction), making comparison independent of resume length.
- **Why TF-IDF alone isn't enough**: A `Low Match` resume might mention `"software development, Python, team collaboration"` and score decent word overlap even if it lacks core required tools (`Kubernetes`, `Terraform`). Combining TF-IDF cosine with explicit required-skill coverage and Jaccard features gives much stronger signal.

### Q9. How did you prevent data leakage during model training and evaluation?
**Answer:**
1. **Unseen-Role Group Splitting**: In `scripts/build_curated_roles_and_benchmark.py`, pairs are grouped by `role_title` using `GroupShuffleSplit` (`343` Train / `129` Validation / `128` Held-Out Test) so no job role or JD template from Test ever appears in Train or Val.
2. **In-Fold Fitting**: `TfidfVectorizer` and `StandardScaler` are fit strictly on training data before transforming validation/test splits.
3. **No Verbatim JD Copy in Resumes**: Candidate resume summaries use independent project descriptions rather than copying JD sentences.
4. **Target Isolation**: On the Kaggle dataset audit (`DATASET_AUDIT_REPORT.md`), we discovered `match_label` was an exact bucketization of `match_score` (`0.05–0.39`, `0.40–0.74`, `0.75–0.98`), so we ensured `match_score` is never an input feature for classification and `match_label` is never a feature for regression.

---

## E. Resume Matching Algorithm

### Q10. How does ResumeIQ calculate the user-facing Overall Match Score, and why not just display Logistic Regression probability?
**Answer:**
**Crucial distinction**: Classification probability (`predict_proba`) tells you how confident the classifier is in a bucket (`Match` vs `Partial Match`), NOT `"% of skills matched"`. Even worse, a model probability can contradict the displayed skill count!
Instead, `src/resume_matcher.py` computes a deterministic, mathematically consistent score (`_compute_consistent_match_score`):
- **When the JD has identifiable required skills (`total_req > 0`)**:
  - `72%` Required Skill Alignment: direct matches (`1.0` credit each) + related/partial matches (`0.35` credit each, e.g., `TensorFlow` when JD asks `PyTorch`, or missing unknown required terms accounted accurately in the denominator).
  - `12%` Normalized TF-IDF Textual Similarity.
  - `8%` Preferred/Nice-to-Have Skill Overlap.
  - `8%` Experience & Qualification Alignment (`required_experience_years`, `required_education_level`).
  - Plus a light `partial_cap` guard: if `direct_matches == 0` and only partial/text matches exist, score stays bounded below `35%` (`Low Match`).
- **When the JD lists 0 required skills**: Never divides by zero (`skill_coverage_pct = None`), cleanly computing compatibility from textual similarity + preferred skill overlap + qualifications (`Low Match` / `Partial Match`).
- Thresholds: `>= 70.0%` -> **Match**, `40.0%–69.9%` -> **Partial Match**, `< 40.0%` -> **Low Match**.

### Q11. How are Required vs. Preferred skills separated from a JD?
**Answer:**
`src/jd_analyzer.py` scans cleaned lines top-to-bottom tracking section state (`general`, `required`, `preferred`, `responsibilities`) via `_REQ_PREFIX_RE` (`Required Skills:`, `Requirements:`, `Must Have:`, `Qualifications:`) and `_NICE_PREFIX_RE` (`Nice to Have:`, `Preferred:`, `Good to Have:`, `Bonus:`). Skills found under `preferred` (that aren't also marked `required`) go into `preferred_skills`; everything required goes into `required_skills`. We also fixed a bug where `continue` statements skipped regex extraction of `0-2 years experience` and degree lines when placed right on a `Required:` header line!

---

## F. Dataset and Evaluation

### Q12. What datasets were used, and what are your actual verified evaluation numbers?
**Answer:**
1. **Primary Kaggle Dataset (`data/raw/.../resumeJD2_pairs.csv`)**: `500` synthetic pairs across `10` domains and `76` job titles. Audited & preserved intact in `data/raw/` (gitignored due to unspecified Kaggle redistribution license). On held-out 20% test (`100` pairs), `Logistic Regression (C=1.0)` achieved `77.0%` accuracy / `0.7479` Macro F1 (`0.6806 ± 0.0177` 5-fold Grouped-CV Macro F1), and `Ridge Regression (alpha=10.0)` achieved `0.5958` R² / `0.1509` MAE.
2. **Why we built the clean benchmark & 14-role catalog (`data/processed/curated_role_profiles.csv` & `resume_jd_benchmark.csv`)**: Auditing the Kaggle dataset showed noisy ground truth (`Match` averaged only `36.9%` required skill coverage) and seniority-heavy role titles (`Principal Engineer`) unsuitable for student resumes. We generated a `600`-pair unseen-role synthetic benchmark (`200` each across `Match`, `Partial Match`, `Low Match`) and evaluated models grouped strictly by `role_title` (`343` train / `129` val / `128` test):
   - **Majority Baseline**: `32.8%` test accuracy (`0.1647` Macro F1)
   - **TF-IDF Cosine Baseline**: `71.1%` test accuracy (`0.7123` Macro F1)
   - **Logistic Regression (`C=1.0`, selected)**: `88.4%` val accuracy (`0.8848` val Macro F1); final refit on Train+Val evaluated on Held-Out Test (`n=128`): **`85.16%` accuracy**, **`0.8614` Macro Precision**, **`0.8516` Macro Recall**, **`0.8538` Macro F1** (`Low Match` `0.8434`, `Partial Match` `0.7912`, `Match` `0.9268`).
   - **Ridge Regression (`alpha=10.0`)**: Held-out Test `MAE = 0.1328`, `RMSE = 0.1673`, `R² = 0.6389`.

**Follow-up: What are the limitations of synthetic data?**
Synthetic data follows cleaner templates than messy real-world PDFs and lacks actual recruiter interview/hire outcomes. Therefore, ResumeIQ presents scores strictly as **text & skill alignment estimates**, never as ATS acceptance rates or hiring guarantees.

---

## G. Practical & Scenario-Based Questions

### Q13. What happens if a candidate uploads a scanned (image-only) PDF or a corrupted file?
**Answer:**
`validate_pdf_bytes()` checks the `.pdf` extension, 10 MB size limit, and `%PDF-` magic header. Then `extract_text_from_pdf_bytes()` opens it in memory via `pymupdf`, checks `doc.is_encrypted`, extracts layout-ordered text blocks (handling 2-column resumes via `_extract_page_layout_aware`), and checks `char_count == 0` / `word_count == 0`. Scanned PDFs trigger a clear error asking for a text-based PDF (OCR is intentionally outside scope to keep deployment lightweight). Low word counts (`< 15` words) display a non-blocking quality warning.

### Q14. What if the JD lists an emerging library not in your 288-skill dictionary (e.g., `LangGraph` or `Qdrant`)?
**Answer:**
`extract_extra_technical_terms()` extracts candidate technical tokens from skill lines, CamelCase tokens, and uppercase acronyms, validates them with NLTK POS tagging (`_has_noun_tag`), filters designations (`FDE`, `Engineer`), and surfaces them cleanly in `extra_required_terms` / `extra_resume_terms`—checking exact normalized spelling matches against the resume!

---

## H. Challenges & Future Improvements

### Q15. What were the biggest bugs or engineering challenges you fixed during development?
**Answer:**
1. **Scoring vs. Skill Count Mismatch**: Earlier regression predictions (`Ridge`) could predict `~24.8%` even when `0` skills overlapped because linear TF-IDF/experience features dominated. Moving user-facing scores to deterministic `_compute_consistent_match_score()` made `Match Score`, `Interpretation`, and `"X of Y required skills"` 100% consistent.
2. **Title vs. Skill Confusion (`Forward Deployment Engineer`)**: Generic phrase extractors treated multi-word job titles on requirement lines as missing technical skills until `_DESIGNATION_TOKENS` + NLTK POS validation filtered role nouns out.
3. **Inline `Required: 0-2 years experience` Skipping**: `continue` inside `_REQ_PREFIX_RE` in `jd_analyzer.py` skipped experience/education regexes when placed on the same line as `Required:`. Removing the early `continue` fixed range parsing (`0.0` years).
4. **Role Seniority Skew in Recommendations**: Recommending `Computer Vision Engineer` or `Principal Engineer` from noisy raw rows to a student `Data Analyst` resume was fixed by curating 14 balanced entry-level role profiles in `curated_role_profiles.csv`.

### Q16. What would you improve next in ResumeIQ?
**Answer:**
1. Optional **OCR fallback** (e.g., `pytesseract`) behind an opt-in flag for image-scanned PDFs, plus `.docx` resume parsing.
2. Collecting anonymized real-world recruiter compatibility labels to recalibrate weights beyond synthetic pairs.
3. Support for multi-page batch resume comparison for campus placement cells.
