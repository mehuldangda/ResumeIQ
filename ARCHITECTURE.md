# ResumeIQ — Technical Architecture & Data Flow

## 1. System Overview
ResumeIQ is a modular classical NLP and Machine Learning system built around **PyMuPDF**, **NLTK**, **Scikit-learn (TF-IDF, Logistic Regression, Ridge Regression, Cosine Similarity)**, and **Streamlit**. The codebase cleanly separates PDF text extraction, NLP normalization, skill discovery, feature engineering, ML inference, and UI presentation.

---

## 2. End-to-End Data Flow

```text
  Resume PDF (Bytes)                       Job Description (Plain Text)
          │                                             │
          ▼                                             ▼
  [src/pdf_extractor.py]                       [src/jd_analyzer.py]
  - Magic header / 10 MB validation            - Job Title & Experience Range
  - Column-aware PyMuPDF extraction            - Required vs. Preferred Skills
  - Encryption / scanned-PDF detection         - Qualifications & Responsibilities
          │                                             │
          ▼                                             │
  [src/resume_parser.py]                                │
  - Name, Email, Phone, LinkedIn, GitHub                │
  - Education, Experience Years/Months                  │
  - Projects & Certifications                           │
          │                                             │
          ├──────────────────┬──────────────────────────┤
          │                  │                          │
          ▼                  ▼                          ▼
  [src/skill_extractor.py]  [src/preprocessing.py]     [src/job_recommender.py]
  - 288 canonical skills    - Strip PII & JD noise     - Independent of user JD
    + regex word boundaries - Protect C++, C#, .NET,   - Ranks 14 curated roles
  - Synonym normalization     Node.js, CI/CD, SQL        via TF-IDF + skill fit
  - POS unknown-term check  - NLTK tokenization/lemma
          │                  │                          │
          └────────┬─────────┘                          │
                   ▼                                    │
       [src/feature_engineering.py]                     │
       - 11 leak-free pair features:                    │
         corpus & pairwise TF-IDF cosine,               │
         skill cosine, required/preferred               │
         coverage, Jaccard, domain, exp & edu           │
                   │                                    │
        ┌──────────┴──────────┐                         │
        ▼                     ▼                         │
[src/match_classifier.py]  [src/match_score_predictor.py]
- Logistic Regression      - Ridge Regression           │
- Match / Partial /        - Dataset-alignment          │
  Low Match estimate         estimate (technical tab)   │
        │                     │                         │
        └──────────┬──────────┘                         │
                   ▼                                    ▼
         [src/resume_matcher.py]             Top-3 Role Recommendations
         - Consistent overall score
           & Match/Partial/Low tier
         - Matched, Missing Required/Preferred,
           Partial equivalents & 3 practical tips
                   │
                   ▼
       [app.py + app_pages/* + src/ui/*]
       - 4-page dark SaaS Streamlit interface:
         Home · Analyze Resume · Results · Job Recommendations
```

---

## 3. Module Responsibilities

| Module | Responsibility | Key Inputs & Outputs |
|---|---|---|
| `src/utils.py` | Relative path helpers, PDF/JD validation rules, privacy-safe logger | `(bytes, filename)` / `str` → `(bool, error_msg)` |
| `src/preprocessing.py` | Delimiter cleanup, PII/boilerplate stripping, NLTK tokenization/lemmatization, tech-token preservation | Raw text → clean text / TF-IDF token string |
| `src/pdf_extractor.py` | Layout-aware PyMuPDF PDF extraction in memory with encrypted & scanned-PDF checks | PDF bytes → `PDFExtractionResult` |
| `src/skill_extractor.py` | 288-skill taxonomy, boundary-safe regexes, abbreviation normalization, NLTK POS unknown-term discovery, partial skill mapping | Text → canonical skills, `extra_terms`, `find_partial_skill_matches()` |
| `src/resume_parser.py` | Conservative extraction of candidate contact details, sections, months/years experience, and degree level | Resume text → `CandidateProfile` |
| `src/jd_analyzer.py` | Extraction of job title, experience range, degree level, and separation of required vs. preferred skills | JD text → `JDAnalysisResult` |
| `src/similarity_engine.py` | TF-IDF + Cosine Similarity engine (corpus-fitted or pairwise) | `(resume_text, jd_text)` → similarity `[0, 100]%` |
| `src/feature_engineering.py` | Computes 11 leak-free pair compatibility features | `(resume_text, jd_text)` → ordered feature dict / DataFrame |
| `src/match_classifier.py` | Loads persisted `LogisticRegression` bundle and classifies pair compatibility | Pair features → `MatchClassificationResult` |
| `src/match_score_predictor.py` | Loads persisted `Ridge` regression bundle for technical alignment estimation | Pair features → `MatchScorePrediction` |
| `src/resume_matcher.py` | Orchestrates consistent match scoring, partial matches, prioritized gaps, and honest next steps | `(resume_text, jd_text)` → `ResumeMatchReport` |
| `src/job_recommender.py` | Ranks 14 curated roles (`curated_role_profiles.csv`) independently of entered JD | `resume_text` → Top-3 `DatasetRoleRecommendation` list |
| `src/ui_helpers.py` | Bounded `@st.cache_resource(max_entries=1)` model loaders and session analysis runner | Uploaded PDF + JD → `AnalysisSessionData` |
| `src/ui/styles.py`, `components.py` | Obsidian-cobalt design tokens, Google Fonts (`Bricolage Grotesque`, `Instrument Serif`, `Inter`, `JetBrains Mono`), cards, chips, progress bar | Data models → Styled Streamlit components |

---

## 4. Leakage & Generalization Safeguards
1. **Unseen-Role Group Splitting**: `scripts/build_curated_roles_and_benchmark.py` partitions the `600`-pair benchmark using `GroupShuffleSplit` on `role_title` (`343` Train / `129` Validation / `128` Held-Out Test) so no held-out role template appears in training or TF-IDF vocabulary fitting.
2. **Independent Candidate Text**: Synthetic candidate summaries describe project experience without copying job description sentences verbatim.
3. **Target & PII Isolation**: `match_score` is never used as a feature to predict `match_label` (and vice versa). PII and boilerplate metadata (`Name`, `Email`, `Company`, `Salary`, `PERKS`) are stripped prior to TF-IDF vectorization.
4. **Per-Session Privacy**: Candidate PDFs are processed strictly in memory inside `st.session_state`; `@st.cache_resource` caches only read-only `.joblib` model artifacts.
