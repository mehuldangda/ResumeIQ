"""Analyze Resume page: streamlined PDF upload and Job Description workspace."""

from __future__ import annotations

from html import escape

import streamlit as st

from src.ui.components import render_page_header
from src.ui_helpers import run_full_analysis
from src.utils import MIN_JD_CHARS, validate_jd_text, validate_pdf_bytes

SAMPLE_JD = """Job Title: Data Scientist
We are looking for a Data Scientist to build machine learning models and analyze product data.

Required Skills: Python, SQL, Pandas, NumPy, Scikit-learn, Statistics, Feature Engineering, NLP
Nice to Have: PyTorch, Docker, Tableau
"""


def _load_sample() -> None:
    st.session_state["jd_text_input"] = SAMPLE_JD


render_page_header(
    kicker="STEP 01 · WORKSPACE",
    title="Analyze your resume",
    description="Upload a text-based PDF resume and paste your target job description below.",
)

left_col, right_col = st.columns([1.0, 1.35], gap="large")

with left_col:
    with st.container(border=True, height="stretch"):
        st.html(
            """
            <span class="riq-step-badge">01 · RESUME PDF</span>
            <div class="riq-step-title">Upload your resume</div>
            <p class="riq-step-desc" style="margin-bottom:0.6rem;">Text-based PDF files only (up to 10 MB).</p>
            """
        )
        uploaded_pdf = st.file_uploader(
            "Upload resume PDF",
            type=["pdf"],
            accept_multiple_files=False,
            key="resume_pdf_input",
            label_visibility="collapsed",
            help="Scanned or image-only PDFs are not supported without selectable text.",
        )
        if uploaded_pdf is not None:
            size_kb = len(uploaded_pdf.getvalue()) / 1024
            st.space("stretch")
            st.html(
                f"""
                <div class="riq-file-ready">
                    <span><strong>{escape(uploaded_pdf.name)}</strong> ({size_kb:.1f} KB)</span>
                    <span>Ready</span>
                </div>
                """
            )
        else:
            st.space("stretch")
            st.caption("No PDF uploaded yet. Your file stays in memory for this session only.")

with right_col:
    with st.container(border=True, height="stretch"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.html(
                """
                <span class="riq-step-badge">02 · JOB DESCRIPTION</span>
                <div class="riq-step-title" style="margin-bottom:0;">Paste target job description</div>
                """
            )
            with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                st.button(
                    "Load Sample JD",
                    type="secondary",
                    on_click=_load_sample,
                    key="load_sample_jd_btn",
                )
        jd_text = st.text_area(
            "Job description",
            key="jd_text_input",
            height=225,
            label_visibility="collapsed",
            placeholder="Paste the complete job description here (job title, responsibilities, required and preferred skills)...",
        )
        char_len = len(jd_text.strip()) if isinstance(jd_text, str) else 0
        st.caption(f"{char_len:,} characters · minimum {MIN_JD_CHARS} required")

st.space("small")

if st.button("Analyze Resume", type="primary", icon=":material/analytics:", width="stretch", key="analyze_submit_btn"):
    if uploaded_pdf is None:
        st.warning("Please upload a resume PDF file before running the analysis.")
    else:
        pdf_bytes = uploaded_pdf.getvalue()
        pdf_ok, pdf_err = validate_pdf_bytes(pdf_bytes, filename=uploaded_pdf.name)
        jd_ok, jd_err = validate_jd_text(jd_text)

        if not pdf_ok:
            st.error(pdf_err)
        elif not jd_ok:
            st.warning(jd_err)
        else:
            with st.status("Running ResumeIQ analysis...", expanded=True) as status:
                try:
                    st.write("Extracting PDF text and normalizing technical skills...")
                    session_data = run_full_analysis(
                        pdf_bytes=pdf_bytes,
                        filename=uploaded_pdf.name,
                        jd_text=jd_text,
                    )
                    status.update(label="Analysis complete", state="complete", expanded=False)
                    st.session_state["analysis_data"] = session_data
                    st.switch_page("app_pages/results.py")
                except ValueError as exc:
                    status.update(label="Could not extract resume text", state="error", expanded=True)
                    st.error(str(exc))
                except Exception as exc:
                    status.update(label="Analysis error", state="error", expanded=True)
                    st.error(f"Could not complete analysis: {exc}")
