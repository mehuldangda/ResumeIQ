# ResumeIQ Model Evaluation & Generalization Report

## 1. Evaluation Design & Leakage Controls
- **Dataset Split**: Stratified 80/20 split (`400` train / `100` held-out test) on `resumeJD2_pairs.csv` (`500` total pairs).
- **Leakage Prevention**: All PII (`Name`, `Email`, `Phone`, `LinkedIn`, `Location`) and non-predictive metadata (`Company`, `Salary`, `Team Size`, `PERKS`) were stripped prior to TF-IDF fitting. TF-IDF vectorizers and feature scalers were fit strictly inside training folds.
- **Target Separation**: `match_score` was never used as a feature to predict `match_label`, and `match_label` was never used to predict `match_score`.
- **Grouped Validation**: In addition to 5-fold Stratified CV, models were evaluated with **StratifiedGroupKFold (5 folds grouped by `jd_title`, 76 groups)** so identical role templates never appeared in both train and validation folds.

## 2. Classification Model Comparison (Baselines vs. Supervised ML)

| Model | 5-Fold CV Macro F1 | Grouped CV Macro F1 | Train Macro F1 | Test Accuracy | Test Balanced Acc | Test Macro F1 | Train–CV Gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority Baseline | 0.1836 ± 0.0021 | 0.1835 ± 0.0039 | 0.1836 | 0.3800 | 0.3333 | 0.1836 | +0.0000 |
| TF-IDF Cosine Baseline | 0.6537 ± 0.0409 | 0.6316 ± 0.0335 | 0.6627 | 0.6900 | 0.6693 | 0.6356 | +0.0050 |
| Logistic Regression (C=0.25) | 0.6796 ± 0.0409 | 0.6551 ± 0.0309 | 0.6905 | 0.7200 | 0.7050 | 0.6886 | +0.0151 |
| Logistic Regression (C=1.0) | 0.6890 ± 0.0454 | 0.6806 ± 0.0177 | 0.7070 | 0.7700 | 0.7575 | 0.7479 | +0.0148 |
| Logistic Regression (C=2.0, balanced) | 0.6928 ± 0.0379 | 0.6761 ± 0.0172 | 0.7151 | 0.7400 | 0.7296 | 0.7221 | +0.0168 |
| Linear SVM (C=0.25, calibrated) | 0.6862 ± 0.0457 | 0.6641 ± 0.0386 | 0.6961 | 0.7300 | 0.7138 | 0.6981 | +0.0063 |
| Linear SVM (C=1.0, calibrated) | 0.6823 ± 0.0405 | 0.6624 ± 0.0335 | 0.7047 | 0.7300 | 0.7138 | 0.6981 | +0.0195 |
| Random Forest (depth=4, leaf=8) | 0.6691 ± 0.0529 | 0.6476 ± 0.0349 | 0.7368 | 0.7100 | 0.6946 | 0.6796 | +0.0696 |

**Selected Production Classifier**: `Logistic Regression (C=1.0)`
- **Held-Out Test Metrics**: Accuracy = `0.7700`, Balanced Accuracy = `0.7575`, Macro Precision = `0.7544`, Macro Recall = `0.7575`, Macro F1 = `0.7479`, Weighted F1 = `0.7565`.

### Per-Class Held-Out Test Metrics
| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| No Match | 0.7857 | 0.8684 | 0.8250 | 38 |
| Partial Match | 0.6667 | 0.4667 | 0.5490 | 30 |
| Match | 0.8108 | 0.9375 | 0.8696 | 32 |

## 3. Continuous Match Score Regression Comparison (`match_score` ∈ [0.05, 0.98])

| Model | 5-Fold CV R² | Grouped CV R² | 5-Fold CV MAE | Test MAE | Test RMSE | Test R² | Test Spearman |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean Baseline | -0.0003 ± 0.0004 | -0.0172 ± 0.0164 | 0.2483 | 0.2618 | 0.2949 | -0.0020 | 0.0000 |
| Ridge Regression (alpha=10.0) | 0.5746 ± 0.0492 | 0.5651 ± 0.0585 | 0.1482 | 0.1509 | 0.1873 | 0.5958 | 0.7700 |
| Ridge Regression (alpha=25.0) | 0.5735 ± 0.0480 | 0.5641 ± 0.0614 | 0.1485 | 0.1516 | 0.1886 | 0.5902 | 0.7677 |
| ElasticNet (alpha=0.05, l1=0.3) | 0.5675 ± 0.0432 | 0.5605 ± 0.0555 | 0.1509 | 0.1533 | 0.1914 | 0.5780 | 0.7773 |
| Linear SVR (C=0.5) | 0.5634 ± 0.0411 | 0.5556 ± 0.0594 | 0.1480 | 0.1461 | 0.1856 | 0.6032 | 0.7828 |
| Gradient Boosting (depth=2, n=60) | 0.5413 ± 0.0504 | 0.5410 ± 0.0707 | 0.1528 | 0.1520 | 0.1897 | 0.5852 | 0.7362 |

**Selected Production Regressor**: `Ridge Regression (alpha=10.0)` (Validated for UI display: `True`)

## 4. Overfitting & Underfitting Diagnostics
- **Baseline vs. Feature-Engineered ML**: Moving from raw TF-IDF Cosine Similarity alone (`TF-IDF Cosine Baseline`) to the 11-feature pair representation (combining corpus TF-IDF similarity, pairwise TF-IDF similarity, skill-token cosine, required/preferred skill coverage, Jaccard overlap, domain alignment, experience ratio, and education alignment) substantially improves both Macro F1 and continuous score R²—confirming that the single-feature baseline **underfits** skill-level compatibility.
- **Train–Validation Gap**: Comparing training Macro F1 against both Stratified 5-Fold CV and Grouped-by-JD-Title 5-Fold CV verifies low variance and minimal overfitting under regularization.
- **Scope Limitation**: Metrics in Sections 1–3 are measured on the 500 Kaggle synthetic resume–JD pairs; they benchmark consistency on that dataset rather than real-world recruiter or ATS performance.

## 5. Production Rebuild Evaluation (600-Pair Unseen-Role Synthetic Benchmark)
Because auditing `resumeJD2_pairs.csv` revealed noisy label/skill alignment (`Match` averaged 36.9% required-skill coverage) and seniority-heavy role titles for student resumes, `scripts/build_curated_roles_and_benchmark.py` built a clean **14-role fresher/entry-level catalog** (`data/processed/curated_role_profiles.csv`) and a **600-pair synthetic benchmark** (`data/processed/resume_jd_benchmark.csv`, 200 each of `Match`, `Partial Match`, `Low Match`).

- **Strict Group Separation (`GroupShuffleSplit` by `role_title`)**: `343` Train / `129` Validation / `128` Held-Out Test pairs, ensuring test roles and JD descriptions were unseen during training and TF-IDF fitting. Candidate summaries never echo JD prose verbatim.

| Model | Val Accuracy | Val Macro F1 | Test Accuracy | Test Macro Precision | Test Macro Recall | Test Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Majority Baseline | 0.3256 | 0.1637 | 0.3281 | 0.1094 | 0.3333 | 0.1647 |
| TF-IDF Cosine Baseline | 0.6047 | 0.6028 | 0.7109 | 0.7215 | 0.7108 | 0.7123 |
| Logistic Regression (C=1.0) | 0.8837 | 0.8848 | 0.8750 | 0.8901 | 0.8754 | 0.8772 |
| Random Forest (depth=4) | 0.8837 | 0.8821 | 0.8359 | 0.8427 | 0.8359 | 0.8361 |
| Gaussian Naive Bayes | 0.8837 | 0.8832 | 0.8125 | 0.8180 | 0.8123 | 0.8138 |
| Linear SVM (C=0.5) | 0.8450 | 0.8458 | 0.8281 | 0.8383 | 0.8283 | 0.8300 |

**Final Production Classifier (`Logistic Regression (C=1.0)` refit on Train+Val -> Held-Out Test, `n=128`)**:
- **Held-Out Test Metrics**: Accuracy = `0.8516`, Macro Precision = `0.8614`, Macro Recall = `0.8516`, Macro F1 = `0.8538`, Weighted F1 = `0.8543`.
- **Per-Class Test F1**: `Low Match` = `0.8434` (n=43), `Partial Match` = `0.7912` (n=42), `Match` = `0.9268` (n=43).
- **Ridge Regression (`alpha=10.0`) Alignment Estimate**: Held-Out Test `MAE = 0.1328`, `RMSE = 0.1673`, `R² = 0.6389`.
- **Scoring Consistency in UI**: Main user-facing overall match scores (`Match` >= 70%, `Partial Match` 40–69.9%, `Low Match` < 40%) are computed deterministically from verified skill coverage, partial/related skill credit, textual similarity, experience, and qualification alignment so displayed skills and scores always agree mathematically. All synthetic benchmarks remain strictly distinct from real-world ATS/hiring validation.
