"""Reusable design-system UI components for ResumeIQ."""

from __future__ import annotations

from html import escape
import re
from typing import Iterable, Sequence

import streamlit as st


def render_page_header(kicker: str, title: str, description: str) -> None:
    """Render a consistent editorial page header across inner workflow pages."""
    st.html(
        f"""
        <div class="riq-page-header">
            <div class="riq-mono-kicker">{escape(kicker)}</div>
            <h1 class="riq-page-title">{escape(title)}</h1>
            <p class="riq-page-desc">{escape(description)}</p>
        </div>
        """
    )


def render_skill_chips(
    skills: Iterable[str],
    tone: str = "neutral",
    empty_message: str = "None detected.",
) -> None:
    """Render clean semantic skill pill tags."""
    items = list(skills)
    if not items:
        st.caption(empty_message)
        return
    tone_cls = f" riq-chip--{tone}" if tone in {"green", "red", "amber", "indigo"} else ""
    chips = "".join(f'<span class="riq-chip{tone_cls}">{escape(s)}</span>' for s in items)
    st.html(f'<div class="riq-chip-wrap">{chips}</div>')


def render_match_badge(interpretation: str) -> str:
    """Return HTML for an accessible text+color interpretation pill."""
    if interpretation == "Match":
        cls = "riq-status--match"
        symbol = "&#10003;"
    elif interpretation == "Partial Match":
        cls = "riq-status--partial"
        symbol = "&#9679;"
    else:
        cls = "riq-status--low"
        symbol = "&#9675;"
    return f'<span class="riq-status-badge {cls}">{symbol} {escape(interpretation)}</span>'


def render_score_progress(score_pct: float, interpretation: str) -> None:
    """Render a sleek horizontal score bar with accessible color + label pairing."""
    clamped = max(0.0, min(100.0, score_pct))
    if interpretation == "Match":
        fill = "linear-gradient(90deg, #10B981, #34D399)"
    elif interpretation == "Partial Match":
        fill = "linear-gradient(90deg, #D97706, #FBBF24)"
    else:
        fill = "linear-gradient(90deg, #DC2626, #F87171)"

    st.html(
        f"""
        <div>
            <div class="riq-progress-track" role="progressbar" aria-valuenow="{clamped:.1f}" aria-valuemin="0" aria-valuemax="100">
                <div class="riq-progress-fill" style="width: {clamped:.1f}%; background: {fill};"></div>
            </div>
        </div>
        """
    )


def _format_tip_html(tip: str) -> str:
    """Safely convert **bold** markdown inside gap tips into crisp HTML <strong> tags."""
    parts = re.split(r"(\*\*.*?\*\*)", tip)
    out: list[str] = []
    for part in parts:
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            out.append(f'<strong style="color:#F8FAFC;">{escape(part[2:-2])}</strong>')
        else:
            out.append(escape(part))
    return "".join(out)


def render_action_list(tips: Sequence[str]) -> None:
    """Render numbered 01/02/03 practical improvement items."""
    rows = []
    for idx, tip in enumerate(tips, start=1):
        rows.append(
            f"""
            <div class="riq-action-item">
                <span class="riq-action-num">{idx:02d}</span>
                <div class="riq-action-body">{_format_tip_html(tip)}</div>
            </div>
            """
        )
    st.html("".join(rows))


def render_empty_state(title: str, description: str, cta_label: str, target_page: str, key: str) -> None:
    """Render a crisp empty state guiding the user back to Analyze Resume."""
    with st.container(border=True):
        st.html(
            f"""
            <div class="riq-mono-kicker">READY WHEN YOU ARE</div>
            <h3 style="margin:0 0 0.35rem 0;color:#F8FAFC;font-family:var(--riq-font-display);">{escape(title)}</h3>
            <p style="margin:0 0 0.75rem 0;color:#94A3B8;font-size:0.93rem;">{escape(description)}</p>
            """
        )
        if st.button(cta_label, type="primary", icon=":material/upload_file:", key=key):
            st.switch_page(target_page)


def render_footer() -> None:
    """Render a subtle portfolio-aligned attribution footer."""
    st.html(
        """
        <div class="riq-footer">
            <span><strong>ResumeIQ</strong> &middot; NLP Resume &amp; Skill Matching System</span>
            <span>Built by <a href="https://mehuldangda.vercel.app/" target="_blank" rel="noopener noreferrer">Mehul Dangda</a> &middot; <a href="https://github.com/mehuldangda/ResumeIQ" target="_blank" rel="noopener noreferrer">GitHub</a></span>
        </div>
        """
    )
