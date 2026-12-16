"""Design system tokens and cohesive dark-SaaS styling for ResumeIQ."""

from __future__ import annotations

import streamlit as st


def inject_minimal_styles() -> None:
    """Inject typography, atmospheric obsidian-cobalt palette, and responsive component styles."""
    st.html(
        """
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;600;700;800&family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
        <style>
        :root {
            --riq-bg: #060B18;
            --riq-surface: rgba(13, 21, 40, 0.78);
            --riq-surface-strong: rgba(15, 24, 46, 0.94);
            --riq-border: rgba(148, 163, 184, 0.16);
            --riq-border-accent: rgba(59, 130, 246, 0.42);
            --riq-text: #F1F5F9;
            --riq-muted: #94A3B8;
            --riq-cobalt: #2563EB;
            --riq-cobalt-light: #60A5FA;
            --riq-indigo-accent: #818CF8;
            --riq-green: #34D399;
            --riq-amber: #FBBF24;
            --riq-red: #F87171;
            --riq-font-display: 'Bricolage Grotesque', 'Inter', system-ui, sans-serif;
            --riq-font-serif: 'Instrument Serif', Georgia, serif;
            --riq-font-sans: 'Inter', system-ui, sans-serif;
            --riq-font-mono: 'JetBrains Mono', monospace;
        }

        [data-testid="stAppViewContainer"] {
            background-color: var(--riq-bg);
            background-image:
                radial-gradient(ellipse 80% 42% at 50% -6%, rgba(37, 99, 235, 0.22), transparent 65%),
                linear-gradient(to right, rgba(148, 163, 184, 0.03) 1px, transparent 1px),
                linear-gradient(to bottom, rgba(148, 163, 184, 0.03) 1px, transparent 1px);
            background-size: 100% 100%, 72px 72px, 72px 72px;
        }

        [data-testid="stHeader"] {
            background: rgba(6, 11, 24, 0.72) !important;
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border-bottom: 1px solid rgba(148, 163, 184, 0.10);
        }

        [data-testid="stAppDeployButton"] {
            display: none !important;
        }

        [data-testid="stMainBlockContainer"] {
            max-width: 1040px;
            margin: 0 auto;
        }

        /* Bordered Streamlit containers */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--riq-surface);
            border-color: var(--riq-border) !important;
            border-radius: 16px !important;
            box-shadow: 0 8px 30px rgba(2, 6, 23, 0.32);
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }

        [data-testid="stVerticalBlockBorderWrapper"]:hover {
            border-color: rgba(148, 163, 184, 0.28) !important;
        }

        /* Primary CTA polish */
        button[kind="primary"], [data-testid="stBaseButton-primary"] {
            background: linear-gradient(135deg, #2563EB 0%, #3B82F6 100%) !important;
            border: 1px solid rgba(147, 197, 253, 0.30) !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            letter-spacing: -0.01em;
            box-shadow: 0 6px 20px rgba(37, 99, 235, 0.30);
            transition: transform 0.16s ease, box-shadow 0.16s ease, filter 0.16s ease;
        }

        button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
            filter: brightness(1.08);
            box-shadow: 0 10px 26px rgba(37, 99, 235, 0.42);
            transform: translateY(-1px);
        }

        /* Secondary & tertiary buttons */
        [data-testid="stBaseButton-secondary"] {
            background: rgba(15, 23, 42, 0.72) !important;
            border: 1px solid rgba(148, 163, 184, 0.24) !important;
            color: #E2E8F0 !important;
            font-weight: 500 !important;
        }

        [data-testid="stBaseButton-secondary"]:hover {
            border-color: rgba(96, 165, 250, 0.55) !important;
            background: rgba(30, 41, 59, 0.85) !important;
        }

        /* File uploader dropzone */
        [data-testid="stFileUploaderDropzone"] {
            background: rgba(10, 17, 36, 0.75) !important;
            border: 1.5px dashed rgba(96, 165, 250, 0.36) !important;
            border-radius: 14px !important;
            padding: 1.25rem !important;
            transition: border-color 0.2s ease, background 0.2s ease;
        }

        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: rgba(96, 165, 250, 0.75) !important;
            background: rgba(15, 26, 54, 0.85) !important;
        }

        /* Text area input */
        [data-testid="stTextArea"] textarea {
            background: rgba(10, 17, 36, 0.82) !important;
            border: 1px solid rgba(148, 163, 184, 0.20) !important;
            border-radius: 12px !important;
            color: #F1F5F9 !important;
            font-family: var(--riq-font-sans) !important;
            line-height: 1.55 !important;
        }

        [data-testid="stTextArea"] textarea:focus {
            border-color: rgba(96, 165, 250, 0.75) !important;
            box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.22) !important;
        }

        /* Metrics */
        [data-testid="stMetric"] {
            background: rgba(10, 17, 36, 0.65) !important;
            border-color: rgba(148, 163, 184, 0.16) !important;
            border-radius: 14px !important;
            padding: 1rem 1.15rem !important;
        }

        [data-testid="stMetricValue"] {
            font-family: var(--riq-font-display) !important;
            font-weight: 700 !important;
            font-variant-numeric: tabular-nums;
            letter-spacing: -0.02em;
        }

        /* Hero Section (Home) */
        .riq-hero {
            position: relative;
            overflow: hidden;
            border-radius: 22px;
            padding: 2.15rem 2.2rem 1.95rem;
            border: 1px solid rgba(96, 165, 250, 0.24);
            background:
                radial-gradient(ellipse 75% 85% at 82% -10%, rgba(37, 99, 235, 0.38), transparent 60%),
                radial-gradient(ellipse 65% 75% at 10% 110%, rgba(99, 102, 241, 0.20), transparent 60%),
                linear-gradient(145deg, #0B132B 0%, #0F1A3C 55%, #13224E 100%);
            box-shadow: 0 22px 55px rgba(2, 6, 23, 0.55);
            margin-bottom: 1.25rem;
        }

        .riq-eyebrow-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.32rem 0.78rem;
            border-radius: 999px;
            font-family: var(--riq-font-mono);
            font-size: 0.72rem;
            font-weight: 500;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: #BFDBFE;
            background: rgba(37, 99, 235, 0.20);
            border: 1px solid rgba(96, 165, 250, 0.35);
            margin-bottom: 1.15rem;
        }

        .riq-eyebrow-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #60A5FA;
            box-shadow: 0 0 8px rgba(96, 165, 250, 0.9);
        }

        .riq-hero-title {
            font-family: var(--riq-font-display);
            font-size: clamp(2.15rem, 4.4vw, 3.35rem);
            font-weight: 700;
            line-height: 1.08;
            letter-spacing: -0.03em;
            color: #F8FAFC;
            margin: 0 0 0.95rem 0;
        }

        .riq-hero-accent {
            background: linear-gradient(90deg, #93C5FD 0%, #818CF8 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-family: var(--riq-font-serif);
            font-style: italic;
            font-weight: 400;
            font-size: 1.06em;
            letter-spacing: -0.01em;
        }

        .riq-hero-sub {
            font-family: var(--riq-font-sans);
            font-size: 1.04rem;
            line-height: 1.6;
            color: #CBD5E1;
            max-width: 660px;
            margin: 0;
        }

        /* Unified inner-page header banner */
        .riq-page-header {
            padding: 0.35rem 0 0.95rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.12);
            margin-bottom: 1.15rem;
        }

        .riq-mono-kicker {
            font-family: var(--riq-font-mono);
            font-size: 0.72rem;
            letter-spacing: 0.2em;
            text-transform: uppercase;
            color: #60A5FA;
            margin-bottom: 0.35rem;
        }

        .riq-page-title {
            font-family: var(--riq-font-display);
            font-size: clamp(1.65rem, 3vw, 2.25rem);
            font-weight: 700;
            letter-spacing: -0.025em;
            color: #F8FAFC;
            margin: 0 0 0.3rem 0;
        }

        .riq-page-desc {
            font-family: var(--riq-font-sans);
            font-size: 0.95rem;
            color: #94A3B8;
            margin: 0;
            line-height: 1.5;
        }

        /* Workflow step cards & editorial index badge */
        .riq-step-badge {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-family: var(--riq-font-mono);
            font-size: 0.75rem;
            font-weight: 600;
            color: #93C5FD;
            background: rgba(37, 99, 235, 0.16);
            border: 1px solid rgba(96, 165, 250, 0.28);
            border-radius: 999px;
            padding: 0.2rem 0.62rem;
            margin-bottom: 0.55rem;
        }

        .riq-step-title {
            font-family: var(--riq-font-display);
            font-size: 1.05rem;
            font-weight: 600;
            color: #F8FAFC;
            margin: 0 0 0.32rem 0;
        }

        .riq-step-desc {
            font-size: 0.89rem;
            color: #94A3B8;
            line-height: 1.5;
            margin: 0;
        }

        /* Status badge & score progress bar */
        .riq-status-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.26rem 0.75rem;
            border-radius: 999px;
            font-family: var(--riq-font-mono);
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.04em;
        }

        .riq-status--match {
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(52, 211, 153, 0.38);
            color: #6EE7B7;
        }

        .riq-status--partial {
            background: rgba(245, 158, 11, 0.14);
            border: 1px solid rgba(251, 191, 36, 0.38);
            color: #FDE68A;
        }

        .riq-status--low {
            background: rgba(239, 68, 68, 0.14);
            border: 1px solid rgba(248, 113, 113, 0.38);
            color: #FCA5A5;
        }

        .riq-progress-track {
            width: 100%;
            height: 8px;
            border-radius: 999px;
            background: rgba(30, 41, 59, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.14);
            overflow: hidden;
            margin: 0.65rem 0 0.35rem;
        }

        .riq-progress-fill {
            height: 100%;
            border-radius: 999px;
            transition: width 0.3s ease;
        }

        /* Skill chips */
        .riq-chip-wrap {
            display: flex;
            flex-wrap: wrap;
            gap: 0.42rem;
            margin-top: 0.4rem;
        }

        .riq-chip {
            display: inline-flex;
            align-items: center;
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            font-family: var(--riq-font-mono);
            font-size: 0.77rem;
            font-weight: 500;
            border: 1px solid #334155;
            background: rgba(30, 41, 59, 0.72);
            color: #E2E8F0;
            line-height: 1.3;
        }

        .riq-chip--green {
            background: rgba(16, 185, 129, 0.13);
            border-color: rgba(52, 211, 153, 0.34);
            color: #86EFAC;
        }

        .riq-chip--red {
            background: rgba(239, 68, 68, 0.13);
            border-color: rgba(248, 113, 113, 0.34);
            color: #FCA5A5;
        }

        .riq-chip--amber {
            background: rgba(245, 158, 11, 0.13);
            border-color: rgba(251, 191, 36, 0.34);
            color: #FCD34D;
        }

        .riq-chip--indigo {
            background: rgba(99, 102, 241, 0.16);
            border-color: rgba(129, 140, 248, 0.36);
            color: #C7D2FE;
        }

        /* Numbered recommendation / action rows */
        .riq-action-item {
            display: flex;
            align-items: flex-start;
            gap: 0.85rem;
            padding: 0.65rem 0;
            border-bottom: 1px solid rgba(148, 163, 184, 0.10);
        }

        .riq-action-item:last-child {
            border-bottom: none;
            padding-bottom: 0;
        }

        .riq-action-num {
            font-family: var(--riq-font-mono);
            font-size: 0.75rem;
            font-weight: 600;
            color: #60A5FA;
            background: rgba(37, 99, 235, 0.14);
            border: 1px solid rgba(96, 165, 250, 0.24);
            border-radius: 6px;
            padding: 0.16rem 0.48rem;
            flex-shrink: 0;
            margin-top: 0.12rem;
        }

        .riq-action-body {
            font-size: 0.92rem;
            line-height: 1.55;
            color: #E2E8F0;
        }

        /* File ready pill on Analyze page */
        .riq-file-ready {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            padding: 0.6rem 0.85rem;
            margin-top: 0.6rem;
            border-radius: 10px;
            background: rgba(16, 185, 129, 0.10);
            border: 1px solid rgba(52, 211, 153, 0.28);
            color: #A7F3D0;
            font-size: 0.84rem;
        }

        /* Clean portfolio-consistent footer */
        .riq-footer {
            margin-top: 1.55rem;
            padding-top: 1.0rem;
            border-top: 1px solid rgba(148, 163, 184, 0.12);
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.65rem;
            font-size: 0.8rem;
            color: #64748B;
        }

        .riq-footer a {
            color: #93C5FD;
            text-decoration: none;
        }

        .riq-footer a:hover {
            text-decoration: underline;
        }

        @media (max-width: 768px) {
            .riq-hero {
                padding: 1.75rem 1.25rem 1.65rem;
                border-radius: 16px;
            }
            .riq-hero-sub {
                font-size: 0.95rem;
            }
        }
        </style>
        """
    )
