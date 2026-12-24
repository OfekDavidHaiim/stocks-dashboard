"""
empty_state.py — Single central empty-state & error-state contract for Moatlyx (Stage 3 P0-6).

Core invariant:
  No section anywhere in the app may silently vanish. Every section renders in one of three explicit states:
    1. DATA  — normal charts / metrics / tables
    2. EMPTY — consistent styled card displaying N/A + explicit reason
    3. ERROR — consistent styled card displaying error message + Retry action
"""

from __future__ import annotations

import html as _html
from enum import Enum
import streamlit as st


class SectionState(Enum):
    DATA = "data"
    EMPTY = "empty"
    ERROR = "error"


def render_empty_state(
    section_title: str,
    reason: str,
    *,
    lang: str = "en",
    hint: str = "",
) -> None:
    """Render a consistent institutional N/A card explaining WHY a section has no data."""
    s_title = _html.escape(str(section_title or ""))
    s_reason = _html.escape(str(reason or ("Data unavailable for this ticker." if lang != "he" else "נתונים אינם זמינים עבור טיקר זה.")))
    s_hint = _html.escape(str(hint)) if hint else ""
    hint_html = f'<div style="color:#64748b;font-size:11.5px;margin-top:6px;">{s_hint}</div>' if s_hint else ""
    st.markdown(
        (
            '<div style="background:#161b2d;border:1px solid #2a2e39;border-left:4px solid #64748b;'
            'border-radius:10px;padding:14px 18px;margin:8px 0 14px 0;">'
            '<div style="display:flex;align-items:center;gap:10px;margin-bottom:4px;">'
            '<span style="background:#1e293b;color:#94a3b8;font-weight:800;font-size:11px;'
            'padding:2px 8px;border-radius:5px;letter-spacing:0.5px;">N/A</span>'
            f'<span style="color:#e2e8f0;font-weight:700;font-size:14px;">{s_title}</span>'
            '</div>'
            f'<div style="color:#94a3b8;font-size:12.5px;line-height:1.45;">{s_reason}</div>'
            f'{hint_html}'
            '</div>'
        ),
        unsafe_allow_html=True,
    )


def render_error_state(
    section_title: str,
    error_msg: str,
    *,
    retry_key: str,
    lang: str = "en",
) -> None:
    """Render a consistent error card with an explicit Retry recovery button."""
    s_title = _html.escape(str(section_title or ""))
    s_err = _html.escape(str(error_msg or ("Temporary data fetch error." if lang != "he" else "שגיאה זמנית בשליפת הנתונים.")))
    st.markdown(
        (
            '<div style="background:#261319;border:1px solid rgba(242,54,69,0.45);border-left:4px solid #f23645;'
            'border-radius:10px;padding:14px 18px;margin:8px 0 10px 0;">'
            '<div style="display:flex;align-items:center;gap:10px;margin-bottom:4px;">'
            '<span style="background:#f23645;color:#ffffff;font-weight:800;font-size:11px;'
            'padding:2px 8px;border-radius:5px;">ERROR</span>'
            f'<span style="color:#fecaca;font-weight:700;font-size:14px;">{s_title}</span>'
            '</div>'
            f'<div style="color:#fca5a5;font-size:12.5px;line-height:1.45;">{s_err}</div>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )
    lbl = "🔄 נסה שוב" if lang == "he" else "🔄 Retry"
    if st.button(lbl, key=retry_key):
        st.rerun()
