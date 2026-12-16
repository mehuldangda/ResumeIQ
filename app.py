"""ResumeIQ — NLP-Based Resume Analysis, Screening & Job Matching System."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.ui.components import render_footer
from src.ui.styles import inject_minimal_styles

_FAVICON_PATH = Path(__file__).resolve().parent / "assets" / "favicon.png"
_PAGE_ICON = str(_FAVICON_PATH) if _FAVICON_PATH.exists() else ":material/description:"

st.set_page_config(
    page_icon=_PAGE_ICON,
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.session_state.setdefault("analysis_data", None)
st.session_state.setdefault("jd_text_input", "")

inject_minimal_styles()

with st.sidebar:
    st.markdown("### ResumeIQ")
    st.caption("NLP-based resume screening, skill gap analysis, and role matching.")
    if st.session_state.analysis_data is not None:
        st.caption(f"Active resume: `{st.session_state.analysis_data.filename}`")
        if st.button("Clear active analysis", width="stretch", key="sb_clear_btn"):
            st.session_state.analysis_data = None
            st.rerun()

pages = [
    st.Page("app_pages/home.py", title="Home", icon=":material/home:", default=True),
    st.Page("app_pages/analyze.py", title="Analyze Resume", icon=":material/upload_file:"),
    st.Page("app_pages/results.py", title="Results", icon=":material/fact_check:"),
    st.Page("app_pages/recommendations.py", title="Job Recommendations", icon=":material/work:"),
]

pg = st.navigation(pages, position="top")
pg.run()
render_footer()
