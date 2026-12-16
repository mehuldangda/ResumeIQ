"""Headless Streamlit AppTest verification across the 4 ResumeIQ pages."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _sample_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (60, 72),
        (
            "Ananya Rao\n"
            "ananya.rao@example.com | +91 98220 11223\n"
            "https://linkedin.com/in/ananyarao\n\n"
            "Professional Summary\n"
            "Data Scientist with 3+ years of experience building ML and NLP pipelines.\n\n"
            "Technical Skills\n"
            "Python, SQL, Pandas, NumPy, sklearn, Feature Engineering, NLP, TensorFlow, Git\n\n"
            "Education\n"
            "M.Sc. in Data Science\n\n"
            "Work Experience\n"
            "Data Scientist (2023 - Present)\n"
        ),
        fontsize=11,
    )
    raw = doc.tobytes()
    doc.close()
    return raw


def test_home_page_renders() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception
    assert len(at.button) == 1
    assert at.button[0].label == "Start Analyzing"
    assert any("ResumeIQ" in str(el.value) for el in at.get("html"))


def test_analyze_missing_pdf_shows_warning() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.switch_page("app_pages/analyze.py").run()
    assert not at.exception
    at.button(key="load_sample_jd_btn").click().run()
    at.button(key="analyze_submit_btn").click().run()
    assert not at.exception
    assert len(at.warning) >= 1


def test_end_to_end_four_pages() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.switch_page("app_pages/analyze.py").run()
    at.button(key="load_sample_jd_btn").click().run()
    at.file_uploader(key="resume_pdf_input").upload("ananya_resume.pdf", _sample_pdf())
    at.button(key="analyze_submit_btn").click().run(timeout=30)

    assert not at.exception
    assert at.session_state["analysis_data"] is not None
    # Results page shows Overall Match Score and Interpretation
    assert len(at.metric) == 2

    # Job Recommendations page renders top 3 simple cards
    at.switch_page("app_pages/recommendations.py").run(timeout=20)
    assert not at.exception
    assert len(at.subheader) == 3
