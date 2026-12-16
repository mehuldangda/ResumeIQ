"""Job Recommendations page: clean dataset-driven role matches."""

from __future__ import annotations

import streamlit as st

from src.ui.components import render_empty_state, render_page_header, render_skill_chips

render_page_header(
    kicker="STEP 03 · ROLE DISCOVERY",
    title="Job Recommendations",
    description="Top reference roles ranked against your resume profile. These are benchmark role profiles, not live job openings or company listings.",
)

data = st.session_state.get("analysis_data")
if data is None:
    render_empty_state(
        title="No resume analyzed yet",
        description="Upload your resume on the Analyze Resume page to view matching roles.",
        cta_label="Analyze Resume",
        target_page="app_pages/analyze.py",
        key="rec_empty_cta",
    )
    st.stop()

recs = data.recommendations
if not recs:
    st.info("Could not generate role recommendations from the extracted resume text.")
    st.stop()

for idx, rec in enumerate(recs, start=1):
    with st.container(border=True):
        st.html(f'<span class="riq-step-badge">ROLE {idx:02d}</span>')
        st.subheader(rec.role_title, anchor=False)
        if rec.matched_skills:
            brief = (
                f"Matches {len(rec.matched_skills)} core skills associated with {rec.role_title} "
                f"profiles in the reference dataset."
            )
        else:
            brief = f"Textually aligned with {rec.role_title} descriptions in the reference dataset."
        st.markdown(brief)
        st.markdown("**Matching skills**")
        render_skill_chips(
            rec.matched_skills,
            tone="green",
            empty_message="No direct overlap with top required skills for this role.",
        )

st.space("small")
with st.container(horizontal=True):
    if st.button("Back to Results", icon=":material/arrow_back:", key="rec_back_btn"):
        st.switch_page("app_pages/results.py")
    if st.button("New Analysis", type="primary", icon=":material/upload_file:", key="rec_new_btn"):
        st.switch_page("app_pages/analyze.py")
