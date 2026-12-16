"""Build curated role profiles and leak-free synthetic benchmark dataset, then train & evaluate ML models."""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_engineering import FEATURE_NAMES, build_feature_matrix
from src.preprocessing import normalize_for_tfidf

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Clean canonical role profiles (no fake companies, vacancies, or salaries)
CURATED_ROLES: list[dict] = [
    {
        "role_title": "Software Engineer",
        "domain": "Software Engineering",
        "core_skills": ["Python", "Java", "Data Structures and Algorithms", "OOP", "SQL", "Git", "REST APIs", "Software Testing", "System Design", "Linux"],
        "nice_skills": ["Docker", "CI/CD", "AWS", "Microservices"],
        "description": "Design, develop, test, and maintain reliable software applications using strong data structures, algorithms, object-oriented programming, databases, REST APIs, and Git version control.",
    },
    {
        "role_title": "Backend Developer",
        "domain": "Software Engineering",
        "core_skills": ["Python", "FastAPI", "Django", "Node.js", "SQL", "PostgreSQL", "REST APIs", "Docker", "Git", "Redis"],
        "nice_skills": ["Kubernetes", "AWS", "Microservices", "GraphQL", "CI/CD"],
        "description": "Build scalable server-side APIs, microservices, database schemas, authentication, and caching layers using Python, FastAPI, Django, Node.js, PostgreSQL, REST APIs, Redis, and Docker.",
    },
    {
        "role_title": "Frontend Developer",
        "domain": "Software Engineering",
        "core_skills": ["JavaScript", "TypeScript", "React", "Next.js", "HTML/CSS", "Tailwind CSS", "REST APIs", "Git", "Figma", "Accessibility (WCAG)"],
        "nice_skills": ["Angular", "Vue.js", "Bootstrap", "GraphQL"],
        "description": "Build responsive, accessible web interfaces and reusable UI components using React, Next.js, TypeScript, JavaScript, HTML/CSS, Tailwind CSS, REST APIs, and modern frontend tooling.",
    },
    {
        "role_title": "Full Stack Developer",
        "domain": "Software Engineering",
        "core_skills": ["JavaScript", "TypeScript", "React", "Node.js", "Express.js", "Python", "SQL", "MongoDB", "PostgreSQL", "HTML/CSS", "REST APIs", "Git"],
        "nice_skills": ["Next.js", "Docker", "AWS", "Tailwind CSS", "CI/CD"],
        "description": "Develop end-to-end web applications spanning React frontend interfaces, Node.js or Python backend APIs, relational and NoSQL databases such as PostgreSQL and MongoDB, HTML/CSS, and Git.",
    },
    {
        "role_title": "Python Developer",
        "domain": "Software Engineering",
        "core_skills": ["Python", "FastAPI", "Flask", "Django", "SQL", "PostgreSQL", "REST APIs", "Pytest", "Git", "Docker"],
        "nice_skills": ["Pandas", "Linux", "AWS", "CI/CD", "Redis"],
        "description": "Write clean, testable Python applications, backend services, automation scripts, and REST APIs using FastAPI, Flask, Django, Pytest, SQL databases, Docker, and Git.",
    },
    {
        "role_title": "Data Analyst",
        "domain": "Data Science",
        "core_skills": ["SQL", "Excel", "Power BI", "Tableau", "Python", "Pandas", "Data Analysis", "Data Visualization", "Statistics", "A/B Testing"],
        "nice_skills": ["NumPy", "Matplotlib", "Seaborn", "BigQuery", "R"],
        "description": "Analyze structured business and product datasets using SQL, Excel, Power BI, Tableau, Python, Pandas, statistics, exploratory data analysis, and clear data visualizations.",
    },
    {
        "role_title": "Data Scientist",
        "domain": "Data Science",
        "core_skills": ["Python", "SQL", "Pandas", "NumPy", "Scikit-learn", "Machine Learning", "Statistics", "Feature Engineering", "NLP", "Hypothesis Testing"],
        "nice_skills": ["PyTorch", "TensorFlow", "XGBoost", "Matplotlib", "Seaborn", "Docker"],
        "description": "Develop predictive statistical and machine learning models, run hypothesis testing and feature engineering, and build NLP pipelines using Python, Pandas, NumPy, Scikit-learn, and SQL.",
    },
    {
        "role_title": "Machine Learning Engineer",
        "domain": "Data Science",
        "core_skills": ["Python", "Machine Learning", "Deep Learning", "Scikit-learn", "PyTorch", "TensorFlow", "Feature Engineering", "NLP", "Docker", "SQL", "Git"],
        "nice_skills": ["Kubernetes", "MLflow", "FastAPI", "AWS", "XGBoost"],
        "description": "Productionize machine learning and deep learning models, training pipelines, feature stores, and model serving APIs with Python, Scikit-learn, PyTorch, TensorFlow, Docker, and MLflow.",
    },
    {
        "role_title": "DevOps Engineer",
        "domain": "DevOps",
        "core_skills": ["Linux", "Docker", "Kubernetes", "CI/CD", "GitHub Actions", "Jenkins", "Terraform", "AWS", "Bash", "Prometheus", "Grafana", "Git"],
        "nice_skills": ["Ansible", "Helm", "Azure", "GCP", "Nginx"],
        "description": "Automate build, test, and deployment pipelines, container orchestration, infrastructure as code, and observability monitoring using Linux, Docker, Kubernetes, Terraform, CI/CD, and AWS.",
    },
    {
        "role_title": "Cloud Engineer",
        "domain": "DevOps",
        "core_skills": ["AWS", "Azure", "GCP", "Terraform", "Docker", "Kubernetes", "Linux", "IAM", "CI/CD", "CloudFormation"],
        "nice_skills": ["Python", "Bash", "Prometheus", "Network Security"],
        "description": "Architect, provision, and secure scalable cloud infrastructure, identity access policies, networking, and containerized workloads across AWS, Azure, GCP, Terraform, and Linux.",
    },
    {
        "role_title": "Cybersecurity Analyst",
        "domain": "Cybersecurity",
        "core_skills": ["Network Security", "Vulnerability Assessment", "Penetration Testing", "Incident Response", "SIEM", "Splunk", "Wireshark", "OWASP Top 10", "Linux", "Python"],
        "nice_skills": ["Firewalls", "IAM", "ISO 27001", "NIST Framework", "CEH", "Cryptography"],
        "description": "Monitor security events, investigate alerts, conduct vulnerability assessments and penetration tests, and harden networks using SIEM tools, Splunk, Wireshark, OWASP Top 10, and Linux.",
    },
    {
        "role_title": "QA / Test Automation Engineer",
        "domain": "Software Engineering",
        "core_skills": ["Software Testing", "Selenium", "Pytest", "Python", "Java", "SQL", "REST APIs", "CI/CD", "Git", "Agile"],
        "nice_skills": ["Docker", "Jenkins", "GitHub Actions", "JIRA"],
        "description": "Design test plans and build automated UI, API, and regression test suites using Selenium, Pytest, Python or Java, SQL validation, and CI/CD integration.",
    },
    {
        "role_title": "Database Developer",
        "domain": "Data Science",
        "core_skills": ["SQL", "PostgreSQL", "MySQL", "Data Modeling", "DBMS", "Oracle", "SQLite", "Python", "Redshift", "BigQuery"],
        "nice_skills": ["MongoDB", "Redis", "Airflow", "dbt", "Spark"],
        "description": "Design normalized relational schemas, optimize complex SQL queries and indexes, and manage data warehousing workflows across PostgreSQL, MySQL, Oracle, and cloud data warehouses.",
    },
    {
        "role_title": "UI/UX Designer",
        "domain": "UI/UX Design",
        "core_skills": ["Figma", "Wireframing", "Prototyping", "User Research", "Usability Testing", "Design Systems", "Design Thinking", "Information Architecture", "Accessibility (WCAG)", "HTML/CSS"],
        "nice_skills": ["Adobe XD", "Sketch", "Interaction Design", "Visual Design", "User Flows"],
        "description": "Conduct user research and usability testing, create wireframes, interactive prototypes, and accessible design systems using Figma, Design Thinking, and Information Architecture.",
    },
]

# Skill synonyms used during synthetic generation so models see realistic abbreviations too
ABBREV_MAP = {
    "Machine Learning": ["ML", "Machine Learning"],
    "Deep Learning": ["DL", "Deep Learning"],
    "JavaScript": ["JS", "JavaScript"],
    "TypeScript": ["TS", "TypeScript"],
    "Scikit-learn": ["sklearn", "Scikit-learn"],
    "Node.js": ["NodeJS", "Node.js"],
    "Next.js": ["NextJS", "Next.js"],
    "Kubernetes": ["k8s", "Kubernetes"],
    "Data Structures and Algorithms": ["DSA", "Data Structures and Algorithms"],
    "Artificial Intelligence": ["AI", "Artificial Intelligence"],
}

DEGREES = [
    "B.Tech in Information Technology",
    "B.Tech in Computer Science and Engineering",
    "B.E. in Computer Engineering",
    "M.Sc. in Data Science",
    "MCA (Master of Computer Applications)",
]


def _render_skill(skill: str, rng: random.Random) -> str:
    opts = ABBREV_MAP.get(skill)
    return rng.choice(opts) if opts else skill


CANDIDATE_PROJECT_SNIPPETS = [
    "Built and tested software modules during academic coursework and personal capstone projects.",
    "Collaborated in a student team using version control, issue tracking, and modular code structure.",
    "Designed, debugged, and documented practical solutions for coursework and internship assignments.",
    "Completed hands-on lab exercises covering problem solving, testing, and technical documentation.",
    "Implemented real-world workflows, evaluated edge cases, and presented technical project demos.",
    "Worked on backend logic, data preparation, and structured reporting for final-year engineering tasks.",
]


def _build_synthetic_benchmark(n_per_class: int = 200, seed: int = 42) -> pd.DataFrame:
    """Create 600 synthetic pairs grouped by role_title so Train/Val/Test evaluate unseen roles."""
    rng = random.Random(seed)
    rows = []

    pair_id = 0
    for target_label in ("Match", "Partial Match", "Low Match"):
        for idx in range(n_per_class):
            role = CURATED_ROLES[(idx + (0 if target_label == "Match" else 3 if target_label == "Partial Match" else 7)) % len(CURATED_ROLES)]
            same_domain_roles = [r for r in CURATED_ROLES if r["domain"] == role["domain"] and r["role_title"] != role["role_title"]]
            other_roles = [r for r in CURATED_ROLES if r["domain"] != role["domain"]]
            diff_role = rng.choice(same_domain_roles if same_domain_roles and idx % 4 == 0 else other_roles)

            req_pool = list(role["core_skills"])
            rng.shuffle(req_pool)
            jd_req = req_pool[: rng.randint(5, 8)]
            jd_nice = list(role["nice_skills"])[: rng.randint(2, 3)]

            if target_label == "Match":
                # 65% - 100% required skills matched (with occasional alias variations & extra cross-skills)
                frac = rng.uniform(0.65, 1.0)
                keep_n = max(3, int(round(len(jd_req) * frac)))
                res_skills = [_render_skill(s, rng) for s in jd_req[:keep_n]]
                res_skills += [_render_skill(s, rng) for s in jd_nice[: rng.randint(0, len(jd_nice))]]
                if idx % 3 == 0:
                    res_skills += [_render_skill(s, rng) for s in diff_role["core_skills"][: rng.randint(1, 2)]]
                exp_yrs = rng.choice([1, 2, 3, 4])
                jd_exp = rng.choice([0, 1, 2])
                true_score = round(rng.uniform(0.70, 0.95), 3)
            elif target_label == "Partial Match":
                # 32% - 62% required skills matched + adjacent or unrelated skills
                keep_n = max(2, int(round(len(jd_req) * rng.uniform(0.32, 0.62))))
                res_skills = [_render_skill(s, rng) for s in jd_req[:keep_n]]
                res_skills += [_render_skill(s, rng) for s in diff_role["core_skills"][: rng.randint(2, 4)]]
                exp_yrs = rng.choice([0.5, 1, 2])
                jd_exp = rng.choice([1, 2, 3])
                true_score = round(rng.uniform(0.40, 0.66), 3)
            else:
                # 0% - 28% required skills matched; predominantly unrelated stack despite generic overlap
                keep_n = min(len(jd_req), rng.choice([0, 0, 1, 2]))
                res_skills = [_render_skill(s, rng) for s in jd_req[:keep_n]]
                res_skills += [_render_skill(s, rng) for s in diff_role["core_skills"][: rng.randint(4, 7)]]
                exp_yrs = rng.choice([0.5, 1, 2])
                jd_exp = rng.choice([2, 3, 4])
                true_score = round(rng.uniform(0.05, 0.34), 3)

            # Deduplicate while preserving order
            res_skills = list(dict.fromkeys(res_skills))
            summary_phrase = rng.choice(CANDIDATE_PROJECT_SNIPPETS)
            deg = rng.choice(DEGREES)
            template_group = role["role_title"]

            # Vary text templates to avoid brittle phrase memorization
            if idx % 3 == 0:
                resume_txt = (
                    f"Education: {deg}\n"
                    f"Experience: {exp_yrs} years building projects.\n"
                    f"Skills: {', '.join(res_skills)}\n"
                    f"Summary: {summary_phrase}"
                )
                jd_txt = (
                    f"Job Title: {role['role_title']}\n"
                    f"Experience: {jd_exp}+ years\n"
                    f"Required Skills: {', '.join(jd_req)}\n"
                    f"Nice to Have: {', '.join(jd_nice)}\n"
                    f"About: {role['description']}"
                )
            elif idx % 3 == 1:
                resume_txt = (
                    f"Candidate Profile\n{deg}\n"
                    f"{exp_yrs} yrs of experience\n"
                    f"Technical Skills: {', '.join(res_skills)}\n"
                    f"Projects: Applied {', '.join(res_skills[:3])} in real workflows. {summary_phrase}"
                )
                jd_txt = (
                    f"{role['role_title']}\n"
                    f"We are seeking a candidate with {jd_exp}+ years of experience and a Bachelor's degree.\n"
                    f"Requirements: {', '.join(jd_req)}.\n"
                    f"Preferred: {', '.join(jd_nice)}.\n"
                    f"Responsibilities: {role['description']}"
                )
            else:
                resume_txt = (
                    f"Academic & Project Background\n{deg}\n"
                    f"Core Stack: {', '.join(res_skills)}\n"
                    f"Experience ({exp_yrs} years): {summary_phrase}"
                )
                jd_txt = (
                    f"Role: {role['role_title']}\n"
                    f"Must have {', '.join(jd_req)} with at least {jd_exp} years experience.\n"
                    f"Good to have: {', '.join(jd_nice)}.\n"
                    f"{role['description']}"
                )

            rows.append(
                {
                    "pair_id": pair_id,
                    "template_group": template_group,
                    "role_title": role["role_title"],
                    "resume_text": resume_txt,
                    "job_description": jd_txt,
                    "match_score": true_score,
                    "match_label": target_label,
                }
            )
            pair_id += 1

    return pd.DataFrame(rows)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Save curated role catalog & build JobRecommender bundle
    roles_df = pd.DataFrame(
        [
            {
                "job_title": r["role_title"],
                "domain": r["domain"],
                "required_skills": "|".join(r["core_skills"]),
                "preferred_skills": "|".join(r["nice_skills"]),
                "description": r["description"],
                "jd_tfidf": normalize_for_tfidf(
                    f"{r['role_title']} {' '.join(r['core_skills'])} {' '.join(r['nice_skills'])} {r['description']}"
                ),
            }
            for r in CURATED_ROLES
        ]
    )
    roles_df.to_csv(PROCESSED_DIR / "curated_role_profiles.csv", index=False)

    role_profiles_dict = {
        r["role_title"]: {
            "posting_count": 1,
            "top_required_skills": [
                {"skill": sk, "count": 1, "prevalence_pct": 100.0}
                for sk in r["core_skills"]
            ],
        }
        for r in CURATED_ROLES
    }

    rec_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.95, sublinear_tf=True)
    jd_matrix = rec_vec.fit_transform(roles_df["jd_tfidf"])
    joblib.dump(
        {
            "vectorizer": rec_vec,
            "jd_matrix": jd_matrix,
            "titles": roles_df["job_title"].tolist(),
            "domains": roles_df["domain"].tolist(),
            "req_skills": [r["core_skills"] for r in CURATED_ROLES],
            "role_profiles": role_profiles_dict,
        },
        MODELS_DIR / "job_recommender_bundle.joblib",
        compress=3,
    )
    print(f"Built curated JobRecommender bundle across {len(CURATED_ROLES)} roles.")

    # 2. Build 600-pair synthetic benchmark with strict group separation (Train 60% / Val 20% / Test 20%)
    bench_df = _build_synthetic_benchmark(n_per_class=200, seed=42)
    bench_df.to_csv(PROCESSED_DIR / "resume_jd_benchmark.csv", index=False)

    gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_val_idx, test_idx = next(gss_outer.split(bench_df, bench_df["match_label"], bench_df["template_group"]))
    tr_val_df = bench_df.iloc[tr_val_idx].reset_index(drop=True)
    test_df = bench_df.iloc[test_idx].reset_index(drop=True)

    gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr_idx, val_idx = next(gss_inner.split(tr_val_df, tr_val_df["match_label"], tr_val_df["template_group"]))
    train_df = tr_val_df.iloc[tr_idx].reset_index(drop=True)
    val_df = tr_val_df.iloc[val_idx].reset_index(drop=True)

    # Fit TF-IDF corpus vectorizer strictly on training texts
    train_docs = [normalize_for_tfidf(t) for t in pd.concat([train_df["resume_text"], train_df["job_description"]])]
    corpus_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=12000, min_df=2, max_df=0.90, sublinear_tf=True)
    corpus_vec.fit(train_docs)

    X_train = build_feature_matrix(train_df["resume_text"], train_df["job_description"], corpus_vectorizer=corpus_vec)
    X_val = build_feature_matrix(val_df["resume_text"], val_df["job_description"], corpus_vectorizer=corpus_vec)
    X_test = build_feature_matrix(test_df["resume_text"], test_df["job_description"], corpus_vectorizer=corpus_vec)

    y_train = train_df["match_label"].to_numpy()
    y_val = val_df["match_label"].to_numpy()
    y_test = test_df["match_label"].to_numpy()

    classes = ["Low Match", "Partial Match", "Match"]

    models = {
        "Majority Baseline": (DummyClassifier(strategy="most_frequent"), None),
        "TF-IDF Cosine Baseline": (
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42))]),
            ["corpus_tfidf_cosine"],
        ),
        "Logistic Regression (C=1.0)": (
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=1500, random_state=42))]),
            None,
        ),
        "Random Forest (depth=4)": (
            RandomForestClassifier(n_estimators=120, max_depth=4, min_samples_leaf=6, random_state=42),
            None,
        ),
        "Gaussian Naive Bayes": (
            Pipeline([("scaler", StandardScaler()), ("clf", GaussianNB())]),
            None,
        ),
        "Linear SVM (C=0.5)": (
            Pipeline([("scaler", StandardScaler()), ("clf", LinearSVC(C=0.5, max_iter=3000, random_state=42))]),
            None,
        ),
    }

    eval_table = {}
    best_name = ""
    best_val_f1 = -1.0
    for name, (est, cols) in models.items():
        Xtr = X_train[cols] if cols else X_train
        Xva = X_val[cols] if cols else X_val
        Xte = X_test[cols] if cols else X_test
        est.fit(Xtr, y_train)
        va_pred = est.predict(Xva)
        te_pred = est.predict(Xte)

        val_f1 = f1_score(y_val, va_pred, average="macro", zero_division=0)
        eval_table[name] = {
            "val_accuracy": round(float(accuracy_score(y_val, va_pred)), 4),
            "val_macro_f1": round(float(val_f1), 4),
            "test_accuracy": round(float(accuracy_score(y_test, te_pred)), 4),
            "test_precision": round(float(precision_score(y_test, te_pred, average="macro", zero_division=0)), 4),
            "test_recall": round(float(recall_score(y_test, te_pred, average="macro", zero_division=0)), 4),
            "test_macro_f1": round(float(f1_score(y_test, te_pred, average="macro", zero_division=0)), 4),
        }
        if name not in ("Majority Baseline", "TF-IDF Cosine Baseline") and val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_name = name

    # Refit selected model on Train + Val using train+val corpus vec, evaluate once on Held-Out Test
    tr_val_docs = [normalize_for_tfidf(t) for t in pd.concat([tr_val_df["resume_text"], tr_val_df["job_description"]])]
    final_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=12000, min_df=2, max_df=0.90, sublinear_tf=True)
    final_vec.fit(tr_val_docs)
    X_trval = build_feature_matrix(tr_val_df["resume_text"], tr_val_df["job_description"], corpus_vectorizer=final_vec)
    X_test_final = build_feature_matrix(test_df["resume_text"], test_df["job_description"], corpus_vectorizer=final_vec)

    final_clf, final_cols = models[best_name]
    final_clf.fit(X_trval[final_cols] if final_cols else X_trval, tr_val_df["match_label"].to_numpy())
    final_test_preds = final_clf.predict(X_test_final[final_cols] if final_cols else X_test_final)

    cm = confusion_matrix(y_test, final_test_preds, labels=classes)
    per_cls = classification_report(y_test, final_test_preds, labels=classes, output_dict=True, zero_division=0)

    plt.figure(figsize=(6.8, 5.4), facecolor="#0B1020")
    ax = plt.gca()
    ax.set_facecolor("#111827")
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu", xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_title(f"Held-Out Test Confusion Matrix ({best_name})", color="#F8FAFC", fontsize=11.5, pad=12)
    ax.set_xlabel("Predicted", color="#CBD5E1")
    ax.set_ylabel("Actual", color="#CBD5E1")
    ax.tick_params(colors="#CBD5E1")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=160, facecolor="#0B1020")
    plt.close()

    joblib.dump(
        {
            "pipeline": final_clf,
            "corpus_vectorizer": final_vec,
            "model_name": best_name,
            "probabilities_validated": hasattr(final_clf, "predict_proba"),
            "feature_names": list(FEATURE_NAMES),
        },
        MODELS_DIR / "match_classifier_bundle.joblib",
        compress=3,
    )

    # Also fit Ridge Regression on Train+Val -> Test for Technical Details reference
    ridge = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=5.0, random_state=42))])
    ridge.fit(X_trval, tr_val_df["match_score"].to_numpy())
    reg_preds = np.clip(ridge.predict(X_test_final), 0.0, 1.0)
    reg_metrics = {
        "mae": round(float(mean_absolute_error(test_df["match_score"], reg_preds)), 4),
        "rmse": round(float(root_mean_squared_error(test_df["match_score"], reg_preds)), 4),
        "r2": round(float(r2_score(test_df["match_score"], reg_preds)), 4),
    }
    joblib.dump(
        {
            "pipeline": ridge,
            "corpus_vectorizer": final_vec,
            "model_name": "Ridge Regression (alpha=5.0)",
            "is_validated": reg_metrics["r2"] >= 0.50,
            "validation_note": f"Held-out test MAE={reg_metrics['mae']:.4f}, RMSE={reg_metrics['rmse']:.4f}, R2={reg_metrics['r2']:.4f}.",
            "feature_names": list(FEATURE_NAMES),
        },
        MODELS_DIR / "match_regressor_bundle.joblib",
        compress=3,
    )

    summary = {
        "benchmark_splits": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "selected_classifier": best_name,
        "classifier_comparison": eval_table,
        "final_test_metrics": {
            "accuracy": round(float(accuracy_score(y_test, final_test_preds)), 4),
            "macro_precision": round(float(precision_score(y_test, final_test_preds, average="macro", zero_division=0)), 4),
            "macro_recall": round(float(recall_score(y_test, final_test_preds, average="macro", zero_division=0)), 4),
            "macro_f1": round(float(f1_score(y_test, final_test_preds, average="macro", zero_division=0)), 4),
        },
        "per_class_test": {k: {m: round(float(v), 4) for m, v in d.items()} for k, d in per_cls.items() if isinstance(d, dict)},
        "ridge_test_metrics": reg_metrics,
        "curated_roles_count": len(CURATED_ROLES),
    }
    (REPORTS_DIR / "clean_benchmark_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Clean Benchmark Classifier Comparison:")
    print(json.dumps(eval_table, indent=2))
    print("Final Held-Out Test Metrics:", summary["final_test_metrics"])
    print("Final Ridge Test Metrics:", reg_metrics)


if __name__ == "__main__":
    main()
