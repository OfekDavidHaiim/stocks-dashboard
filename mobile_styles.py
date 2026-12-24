"""
mobile_styles.py — Centralized Mobile-First Responsive CSS for Moatlyx.

Breakpoints (single source of truth):
  - Phone:   <= 640px
  - Tablet:  641px .. 1024px
  - Desktop: > 1024px (untouched — zero desktop regressions)

Strictly layout, typography, touch targets (>= 44x44px), safe-area insets,
contrast, and responsive overflow control. Zero business-logic changes.
"""

from __future__ import annotations

import streamlit as st


MOBILE_CSS = """<style>
/* ============================================================================
   MOATLYX CENTRAL RESPONSIVE LAYER (mobile_styles.py)
   Breakpoints: Phone <= 640px | Tablet 641px-1024px | Desktop > 1024px
   ============================================================================ */

/* --- TABLET (641px - 1024px): touch-friendly spacing & targets --- */
@media (min-width: 641px) and (max-width: 1024px) {
    [data-testid="stMainBlockContainer"] {
        padding-left: max(18px, env(safe-area-inset-left)) !important;
        padding-right: max(18px, env(safe-area-inset-right)) !important;
        padding-bottom: max(28px, env(safe-area-inset-bottom)) !important;
    }
    div.stButton > button,
    button[kind="primaryFormSubmit"],
    button[kind="secondaryFormSubmit"],
    div[data-testid="stRadio"] label,
    div[data-testid="stCheckbox"] label {
        min-height: 44px !important;
    }
}

/* --- PHONE (<= 640px): Mobile-First Foundation (Step 2) --- */
@media (max-width: 640px) {
    /* 1. Zero horizontal page overflow (overflow-x: clip preserves position: sticky!) */
    html,
    body,
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    section.main {
        max-width: 100vw !important;
        overflow-x: clip !important;
    }

    /* 2. Safe-area aware mobile viewport padding (notch & home bar) */
    [data-testid="stMainBlockContainer"],
    .block-container {
        max-width: 100vw !important;
        overflow-x: clip !important;
        padding-top: max(2.85rem, calc(env(safe-area-inset-top) + 2.2rem)) !important;
        padding-left: max(12px, env(safe-area-inset-left)) !important;
        padding-right: max(12px, env(safe-area-inset-right)) !important;
        padding-bottom: max(32px, calc(env(safe-area-inset-bottom) + 20px)) !important;
    }

    /* Ensure all inline badges/pills wrap gracefully inside narrow screens */
    .mlx-freshness-badge {
        white-space: normal !important;
        max-width: 100% !important;
        display: inline-block !important;
        line-height: 1.4 !important;
        font-size: 13px !important;
        box-sizing: border-box !important;
    }

    /* 3. Touch targets >= 44x44px across ALL interactive controls */
    header[data-testid="stHeader"] button,
    [data-testid="stSidebarCollapsedControl"] button,
    [data-testid="collapsedControl"] button,
    [data-testid="stSidebarCollapseButton"] button,
    button[aria-label*="sidebar" i],
    button[aria-label*="menu" i] {
        min-width: 44px !important;
        min-height: 44px !important;
        padding: 8px !important;
        border-radius: 10px !important;
    }

    div.stButton > button,
    button[kind="primaryFormSubmit"],
    button[kind="secondaryFormSubmit"],
    div.stDownloadButton > button {
        min-height: 44px !important;
        padding: 10px 14px !important;
        font-size: 15px !important;
        line-height: 1.25 !important;
    }

    /* >= 16px input font prevents iOS Safari automatic page zoom on focus! */
    input,
    textarea,
    select,
    div[data-baseweb="input"] input,
    div[data-baseweb="select"] input,
    div[data-baseweb="base-input"] input,
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] input {
        font-size: 16px !important;
        min-height: 44px !important;
        line-height: 1.3 !important;
    }

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"],
    div[data-baseweb="base-input"],
    .st-key-mlx_search_bar div[data-baseweb="select"] > div,
    .st-key-mlx_search_bar div[data-baseweb="input"],
    .st-key-mlx_search_bar button[kind="primaryFormSubmit"] {
        min-height: 44px !important;
        height: auto !important;
    }

    /* Radio & Checkbox touch targets >= 44px with breathing room */
    div[data-testid="stRadio"] [role="radiogroup"] {
        gap: 8px !important;
    }
    div[data-testid="stRadio"] label {
        min-height: 44px !important;
        padding: 8px 12px !important;
        border-radius: 10px !important;
        display: inline-flex !important;
        align-items: center !important;
        background: rgba(28, 32, 48, 0.72) !important;
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
        font-size: 14px !important;
        line-height: 1.25 !important;
        box-sizing: border-box !important;
    }
    div[data-testid="stRadio"] label p {
        font-size: 14px !important;
        line-height: 1.25 !important;
        margin: 0 !important;
    }

    div[data-testid="stCheckbox"] label {
        min-height: 44px !important;
        padding: 6px 4px !important;
        display: inline-flex !important;
        align-items: center !important;
        gap: 8px !important;
    }
    div[data-testid="stCheckbox"] label p {
        font-size: 14.5px !important;
        line-height: 1.35 !important;
    }

    /* Expander summary & tooltip hit targets */
    div[data-testid="stExpander"] summary {
        min-height: 46px !important;
        padding-top: 10px !important;
        padding-bottom: 10px !important;
        display: flex !important;
        align-items: center !important;
    }
    div[data-testid="stExpander"] summary p {
        font-size: 14.5px !important;
        line-height: 1.35 !important;
    }

    /* Sliders: comfortable thumb & hit strip */
    div[data-testid="stSlider"] {
        padding-top: 4px !important;
        padding-bottom: 6px !important;
    }
    div[data-testid="stSlider"] [role="slider"] {
        width: 26px !important;
        height: 26px !important;
    }

    /* 4. Readable Mobile Typography & Daylight Dark-Mode Contrast (WCAG AA+) */
    body,
    .stMarkdown p,
    .stMarkdown li,
    div[data-testid="stText"] {
        font-size: 14.5px !important;
        line-height: 1.5 !important;
        color: #e2e8f0 !important;
    }

    div[data-testid="stCaptionContainer"] p,
    .stCaption,
    small {
        font-size: 13.5px !important;
        line-height: 1.45 !important;
        color: #b8c4d4 !important;
    }

    h1 {
        font-size: 1.45rem !important;
        line-height: 1.2 !important;
    }
    h2 {
        font-size: 1.25rem !important;
        line-height: 1.25 !important;
    }
    h3 {
        font-size: 1.1rem !important;
        line-height: 1.3 !important;
    }

    /* Lift metric labels & card subtitles out of tiny 9-11px gray into legible >=13.5-14px high-contrast text */
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] p,
    div[data-testid="metric-container"] [data-testid="stMetricLabel"] p {
        font-size: 13.5px !important;
        color: #cbd5e1 !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="metric-container"] [data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
        color: #ffffff !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricDelta"],
    div[data-testid="metric-container"] [data-testid="stMetricDelta"] {
        font-size: 13.5px !important;
    }

    /* Header CTA link touch target */
    .mlx-company-header a {
        min-height: 44px !important;
        display: inline-flex !important;
        align-items: center !important;
        padding: 10px 18px !important;
        font-size: 14.5px !important;
    }
    .mlx-company-header p,
    .mlx-company-header div {
        font-size: 14px !important;
        line-height: 1.45 !important;
    }
    .mlx-company-header strong {
        color: #cbd5e1 !important;
    }
}
</style>"""


def inject_mobile_css() -> None:
    """Inject Moatlyx's centralized mobile-first CSS layer once per run."""
    st.markdown(MOBILE_CSS, unsafe_allow_html=True)
