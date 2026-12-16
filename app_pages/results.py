"""Results page: clear match summary, skill breakdown, gaps, and practical guidance."""

from __future__ import annotations

from html import escape

import streamlit as st

from src.ui.components import (
    render_action_list,
    render_empty_state,
    render_match_badge,
    render_page_header,
    render_score_progress,
    render_skill_chips,
)

render_page_header(
    kicker="STEP 02 · MATCH REPORT",
    title="Analysis Results",
    description="Review matched skills, missing required vs. nice-to-have skills, partial equivalents, and practical next steps.",
)

data = st.session_state.get("analysis_data")
if data is None:
    render_empty_state(
        title="No resume analyzed yet",
        description="Upload a resume PDF and paste a job description to generate your match report.",
        cta_label="Go to Analyze Resume",
        target_page="app_pages/analyze.py",
        key="res_empty_cta",
    )
    st.stop()

rep = data.match_report
prof = rep.candidate_profile
jd = rep.jd_analysis
cls_res = rep.classification
reg_res = rep.score_prediction

if data.pdf_result.quality_warning:
    st.warning(data.pdf_result.quality_warning)

# A. Analysis Information
with st.container(border=True):
    badge_html = render_match_badge(rep.match_interpretation)
    st.html(
        f"""
        <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:0.85rem;">
            <div>
                <div class="riq-mono-kicker" style="margin-bottom:0.2rem;">ANALYSIS CONTEXT</div>
                <div style="color:#F8FAFC;font-size:1.02rem;font-weight:600;">
                    {escape(jd.job_title or 'Target Role (not detected in JD)')}
                </div>
                <div style="color:#94A3B8;font-size:0.86rem;margin-top:0.15rem;">
                    Resume: <code style="color:#BFDBFE;">{escape(data.filename)}</code>
                </div>
            </div>
            <div>{badge_html}</div>
        </div>
        """
    )

# B. Skill Match Summary
matched_n = len(rep.matched_required_skills)
missing_n = len(rep.missing_required_skills)
total_req = matched_n + missing_n
overall_score = rep.overall_match_score_pct
interpretation = rep.match_interpretation

with st.container(border=True):
    st.subheader("Skill Match Summary", anchor=False)
    if total_req > 0:
        st.markdown(f"**{matched_n} of {total_req} required skills found in your resume.**")
    else:
        st.markdown("No specific required skills were detected in this job description.")

    render_score_progress(overall_score, interpretation)

    m_col1, m_col2 = st.columns(2, gap="medium")
    m_col1.metric("Overall Match Score", f"{overall_score:.1f}%", border=True, height="stretch")
    m_col2.metric("Interpretation", interpretation, border=True, height="stretch")

# C. Matched Skills
with st.container(border=True):
    st.subheader(f"Matched Skills ({len(rep.matched_required_skills)})", anchor=False)
    render_skill_chips(
        rep.matched_required_skills,
        tone="green",
        empty_message="None of the detected required skills matched directly.",
    )

# D. Missing Skills
with st.container(border=True):
    st.subheader("Missing Skills", anchor=False)
    col_req, col_nice = st.columns(2, gap="medium")
    with col_req:
        st.markdown(f"**Missing Required Skills ({len(rep.missing_required_skills)})**")
        render_skill_chips(
            rep.missing_required_skills,
            tone="red",
            empty_message="No missing required skills.",
        )
    with col_nice:
        st.markdown(f"**Missing Nice-to-Have Skills ({len(rep.missing_preferred_skills)})**")
        render_skill_chips(
            rep.missing_preferred_skills,
            tone="amber",
            empty_message="No missing nice-to-have skills.",
        )

# E. Partially Matching Skills
with st.container(border=True):
    st.subheader(f"Partially Matching Skills ({len(rep.partially_matching_skills)})", anchor=False)
    if rep.partially_matching_skills:
        for pm in rep.partially_matching_skills:
            st.markdown(f"- **{pm.resume_skill}** (in resume) &harr; **{pm.jd_skill}** (in JD) &mdash; *{pm.relationship}*")
    else:
        st.caption("No partial or related skill equivalents found.")

# F. What To Do Next
with st.container(border=True):
    st.subheader("What To Do Next", anchor=False)
    render_action_list(rep.suggestions[:3])

# G. Action Buttons
st.space("small")
with st.container(horizontal=True):
    if st.button("New Analysis", icon=":material/upload_file:", key="res_new_btn"):
        st.switch_page("app_pages/analyze.py")
    if st.button("Role Recommendations", type="primary", icon=":material/work:", key="res_recs_btn"):
        st.switch_page("app_pages/recommendations.py")

st.space("small")

# H. Resume Information (Collapsed by default)
with st.expander("What we read from your resume", expanded=False):
    all_detected_skills = sorted(set(prof.skills) | set(rep.extra_resume_terms), key=str.lower)
    st.markdown(f"**Skills ({len(all_detected_skills)}):** " + (", ".join(all_detected_skills) if all_detected_skills else "None detected"))
    st.markdown("**Education:**")
    if prof.education:
        for edu in prof.education:
            st.markdown(f"- {edu}")
    else:
        st.caption("No education details detected.")
    if rep.education_alignment_note:
        st.caption(f"Qualification check: {rep.education_alignment_note}")
    st.markdown("**Experience:**")
    if prof.experience:
        for exp in prof.experience:
            st.markdown(f"- {exp}")
    else:
        st.caption("No work experience section detected.")
    if rep.experience_alignment_note:
        st.caption(f"Experience check: {rep.experience_alignment_note}")
    st.markdown("**Projects:**")
    if prof.projects:
        for proj in prof.projects:
            st.markdown(f"- {proj}")
    else:
        st.caption("No projects section detected.")

# I. Technical Details (Collapsed by default)
with st.expander("Technical details", expanded=False):
    cov_str = f"{rep.skill_coverage_pct:.1f}%" if rep.skill_coverage_pct is not None else "N/A"
    st.markdown(f"- **TF-IDF Textual Similarity:** {rep.textual_similarity_pct:.1f}%")
    st.markdown(f"- **Required Skill Coverage:** {cov_str}")
    if reg_res and reg_res.is_validated and reg_res.estimated_score_pct is not None:
        st.markdown(f"- **Regression Alignment Estimate ({reg_res.model_name}):** {reg_res.estimated_score_pct:.1f}%")
    if cls_res:
        st.markdown(f"- **Pair Classifier Output ({cls_res.model_name}):** {cls_res.predicted_label}")
        if cls_res.features:
            st.markdown(
                f"- **Pair Signals:** Skill Jaccard `{cls_res.features.get('all_skill_jaccard', 0.0):.2f}`, "
                f"Skills Cosine `{cls_res.features.get('skills_tfidf_cosine', 0.0):.2f}`"
            )

# J. Disclaimer
st.caption("Note: This is an academic skill and text alignment summary, not an official hiring or ATS acceptance score.")
