"""Home page for ResumeIQ."""

from __future__ import annotations

import streamlit as st

st.html(
    """
    <section class="riq-hero">
        <div class="riq-eyebrow-pill">
            <span class="riq-eyebrow-dot"></span>
            <span>ResumeIQ &middot; Career Intelligence</span>
        </div>
        <h1 class="riq-hero-title">
            Match your resume to the role,<br>
            <span class="riq-hero-accent">before you apply.</span>
        </h1>
        <p class="riq-hero-sub">
            Compare your PDF resume against any job description to see exactly which required skills
            match, what gaps to prioritize, and which technical roles fit your profile.
        </p>
    </section>
    """
)

cta_col1, cta_col2 = st.columns([1.4, 2.6], vertical_alignment="center")
with cta_col1:
    if st.button(
        "Start Analyzing",
        type="primary",
        icon=":material/arrow_forward:",
        width="stretch",
        key="home_start_btn",
    ):
        st.switch_page("app_pages/analyze.py")
with cta_col2:
    st.caption("Supports text-based PDFs up to 10 MB · Built with Python, PyMuPDF, NLTK & Scikit-learn")

st.space("small")

cols = st.columns(3, gap="medium")
steps = [
    ("01", "Upload your resume", "Upload a text-based PDF resume. Everything is parsed in memory with PyMuPDF."),
    ("02", "Paste a job description", "Add the target job posting to separate required skills from nice-to-have skills."),
    ("03", "Inspect your match & gaps", "Review your skill coverage, partial matches, next steps, and role recommendations."),
]

for col, (num, title, desc) in zip(cols, steps):
    with col.container(border=True, height="stretch"):
        st.html(
            f"""
            <span class="riq-step-badge">{num}</span>
            <div class="riq-step-title">{title}</div>
            <p class="riq-step-desc">{desc}</p>
            """
        )
