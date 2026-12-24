"""
transitions.py — Single central transition mechanism for Moatlyx (Stage 3 P0-1).

Every view, ticker, and section change passes through this module:
  1. Fixed placeholder slots (header_slot / body_slot / section_slot).
  2. Skeleton rendered FIRST whenever view_key changes — clearing old DOM before any new title or data fetch.
  3. Keyed scroll_to_top_once(key) fires once per distinct view/section/ticker transition.
  4. Error boundary replaces skeleton with clean error + Retry button (never mixes old content under new title).
  5. Single-string html.escape()-safe header builder with preloaded CSS & fixed min-height (zero raw HTML flicker).
"""

from __future__ import annotations

import html as _html
import re as _re
from typing import Any, Callable, Optional

import streamlit as st
import streamlit.components.v1 as components


def view_key(page: str, ticker: str = "", section: str = "") -> str:
    """Canonical state key identifying the active view, ticker, and section."""
    p = str(page or "Dashboard").strip()
    t = str(ticker or "").strip().upper()
    s = str(section or "").strip()
    return f"{p}|{t}|{s}"


def slot_container_key(prefix: str, *parts: Any) -> str:
    """
    Deterministic, Streamlit-safe container key (forces React atomic unmount/mount
    whenever page, ticker, section, or year changes — structurally preventing mixed-state DOM).
    """
    raw = "_".join(str(p or "").strip().lower() for p in parts if str(p or "").strip())
    clean = _re.sub(r"[^a-z0-9_]+", "_", raw).strip("_") or "default"
    return f"{prefix}_{clean}"


def slot_container(slot: Any, key: str) -> Any:
    """Open a keyed container inside `slot` (with graceful fallback on older Streamlit builds)."""
    try:
        return slot.container(key=key)
    except TypeError:
        return slot.container()


def inject_transition_css() -> None:
    """Inject early dark background, shared transition, skeleton, header-card, and stale-shimmer CSS."""
    st.markdown(
        (
            "<style>"
            "html,body,.stApp,[data-testid='stAppViewContainer'],[data-testid='stMain'],.main{"
            "background-color:#131722 !important;color:#d1d4dc;}"
            "@keyframes moatlyxPulse{0%{opacity:0.46;}50%{opacity:0.90;}100%{opacity:0.46;}}"
            ".mlx-skel-box{background:linear-gradient(90deg,#1a1f2e 25%,#242b3d 50%,#1a1f2e 75%);"
            "border:1px solid rgba(148,163,184,0.12);border-radius:12px;animation:moatlyxPulse 1.25s ease-in-out infinite;}"
            ".mlx-skel-banner{display:flex;align-items:center;gap:12px;padding:14px 18px;border-radius:12px;"
            "background:rgba(41,98,255,0.10);border:1px solid rgba(41,98,255,0.34);margin-bottom:14px;min-height:54px;}"
            ".mlx-company-header{background-color:#1c2030;border:1px solid #2a2e39;padding:20px;border-radius:10px;"
            "margin-bottom:20px;min-height:126px;box-sizing:border-box;}"
            ".mlx-company-header-row{display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:12px;}"
            ".mlx-price-box{text-align:right;background:#131722;border:1px solid #2a2e39;border-radius:10px;"
            "padding:10px 16px;min-width:165px;min-height:84px;box-sizing:border-box;}"
            ".mlx-logo-box{display:inline-flex;align-items:center;justify-content:center;flex-shrink:0;"
            "background:linear-gradient(135deg,#162233,#1e293b);border-radius:10px;overflow:hidden;"
            "border:1px solid rgba(41,98,255,0.40);box-shadow:0 3px 10px rgba(0,0,0,0.35);}"
            "/* Instant-visible CSS ticker tape (starts populated at translateX(0), never empty like <marquee>) */"
            "@keyframes mlxTapeScroll{0%{transform:translateX(0);}100%{transform:translateX(-50%);}}"
            ".mlx-tape-viewport{flex:1;overflow:hidden;position:relative;mask-image:linear-gradient(90deg,transparent 0%,#000 3%,#000 97%,transparent 100%);}"
            ".mlx-tape-track{display:inline-flex;align-items:center;white-space:nowrap;will-change:transform;"
            "animation:mlxTapeScroll 38s linear infinite;font-family:'Outfit','Rubik',sans-serif;font-size:13px;font-weight:700;}"
            ".mlx-tape-viewport:hover .mlx-tape-track{animation-play-state:paused;}"
            "/* Frame-0 stale protection: hide stale content AND paint an animated skeleton shimmer instead of a blank void */"
            "[data-testid='stMain'] [data-stale='true']:not([class*='st-key-mlx_']){"
            "visibility:hidden !important;pointer-events:none !important;}"
            "/* Global symmetry & equal-height metric cards across all rows */"
            "div[data-testid='stMetric'],div[data-testid='metric-container']{"
            "height:100% !important;min-height:102px !important;box-sizing:border-box !important;"
            "display:flex !important;flex-direction:column !important;justify-content:center !important;}"
            "[data-testid='stHorizontalBlock']:has([data-testid='stMetric']) > [data-testid='stColumn'] > div{"
            "height:100% !important;}"
            ".st-key-mlx_search_bar [data-testid='stForm']{border:none !important;padding:0 !important;margin:0 !important;background:transparent !important;}"
            ".st-key-mlx_search_bar div[data-baseweb='select'] > div,"
            ".st-key-mlx_search_bar div[data-baseweb='input'],"
            ".st-key-mlx_search_bar button[kind='primaryFormSubmit']{"
            "min-height:42px !important;height:42px !important;box-sizing:border-box !important;}"
            "[class*='st-key-mlx_sec_']{min-height:85vh;overflow-anchor:none;}"
            "[class*='st-key-mlx_'][data-stale='true']:not(:has(.mlx-skel-banner)),"
            "[class*='st-key-mlx_']:has(> [data-testid='stVerticalBlock'] > [data-stale='true']):not(:has(.mlx-skel-banner)),"
            "[class*='st-key-mlx_']:has(> [data-testid='stVerticalBlock']:empty){"
            "position:relative !important;min-height:240px !important;}"
            "[class*='st-key-mlx_'][data-stale='true']:not(:has(.mlx-skel-banner)) > *,"
            "[class*='st-key-mlx_']:has(> [data-testid='stVerticalBlock'] > [data-stale='true']):not(:has(.mlx-skel-banner)) > *{"
            "visibility:hidden !important;pointer-events:none !important;}"
            "[class*='st-key-mlx_'][data-stale='true']:not(:has(.mlx-skel-banner))::before,"
            "[class*='st-key-mlx_']:has(> [data-testid='stVerticalBlock'] > [data-stale='true']):not(:has(.mlx-skel-banner))::before,"
            "[class*='st-key-mlx_']:has(> [data-testid='stVerticalBlock']:empty)::before{"
            "content:'⏳ Loading updated view...';position:absolute;top:0;left:0;right:0;height:210px;z-index:60;"
            "visibility:visible !important;opacity:1 !important;display:flex;align-items:flex-start;padding:18px 20px;"
            "color:#93c5fd;font-weight:700;font-size:0.95rem;border-radius:12px;"
            "border:1px solid rgba(41,98,255,0.34);"
            "background:linear-gradient(90deg,#1a1f2e 25%,#242b3d 50%,#1a1f2e 75%);"
            "animation:moatlyxPulse 1.25s ease-in-out infinite;pointer-events:none;}"
            "</style>"
        ),
        unsafe_allow_html=True,
    )


def skeleton_header_html(title: str, subtitle: str = "") -> str:
    """Single-line skeleton header HTML (zero leading whitespace, html.escape-safe)."""
    safe_title = _html.escape(str(title or "Loading..."))
    safe_sub = _html.escape(str(subtitle or "Preparing live market & financial data..."))
    return (
        '<div style="padding:4px 0 8px 0;">'
        '<div class="mlx-skel-banner">'
        '<span style="font-size:1.25rem;">⏳</span>'
        '<div style="font-size:0.95rem;font-weight:600;color:#e2e8f0;line-height:1.35;">'
        f'Loading <span style="color:#60a5fa;font-weight:800;">{safe_title}</span>'
        f' <span style="color:#94a3b8;font-weight:400;">— {safe_sub}</span>'
        '</div></div>'
        '<div class="mlx-skel-box" style="height:112px;"></div>'
        '</div>'
    )


def skeleton_body_html(label: str = "") -> str:
    """Single-line skeleton body HTML (zero leading whitespace, html.escape-safe)."""
    label_strip = ""
    if label:
        safe_lbl = _html.escape(str(label))
        label_strip = (
            '<div style="font-size:0.84rem;color:#94a3b8;margin:4px 0 10px 2px;font-weight:600;">'
            f'⏳ Loading {safe_lbl}...'
            '</div>'
        )
    return (
        '<div style="padding:6px 0 18px 0;min-height:75vh;">'
        f'{label_strip}'
        '<div class="mlx-skel-grid" style="display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:14px;">'
        '<div class="mlx-skel-box" style="height:82px;"></div>'
        '<div class="mlx-skel-box" style="height:82px;"></div>'
        '<div class="mlx-skel-box" style="height:82px;"></div>'
        '<div class="mlx-skel-box" style="height:82px;"></div>'
        '</div>'
        '<div class="mlx-skel-box" style="height:44px;margin-bottom:14px;"></div>'
        '<div class="mlx-skel-box" style="height:320px;"></div>'
        '</div>'
    )


def scroll_to_top_once(key: str, slot: Any = None) -> None:
    """Scroll all Streamlit scroll containers to top ONCE whenever `key` changes."""
    if not key:
        return
    if st.session_state.get("_last_scroll_key") == key:
        return
    st.session_state["_last_scroll_key"] = key
    safe_key_js = _html.escape(key).replace("'", "")
    _js_html = (
        f"<!-- scroll:{safe_key_js} -->"
        "<script>"
        "(function(){"
        "function _stTop(){"
        "try{"
        "window.parent.scrollTo({top:0,left:0,behavior:'instant'});"
        "var sels=['section.main','[data-testid=\"stAppViewContainer\"]','[data-testid=\"stMain\"]','.stMainBlockContainer','.main'];"
        "for(var i=0;i<sels.length;i++){"
        "var els=window.parent.document.querySelectorAll(sels[i]);"
        "for(var j=0;j<els.length;j++){els[j].scrollTop=0;}"
        "}"
        "}catch(e){}"
        "}"
        "_stTop();"
        "requestAnimationFrame(_stTop);"
        "setTimeout(_stTop,60);"
        "setTimeout(_stTop,180);"
        "})();"
        "</script>"
    )
    if slot is not None:
        with slot.container():
            components.html(_js_html, height=0)
    else:
        components.html(_js_html, height=0)


def scroll_to_anchor_once(key: str, anchor_id: str, slot: Any = None, top_offset_px: int = 64) -> None:
    """
    Pin the viewport scroll smoothly to `anchor_id` (e.g. Dashboard section tab bar) ONCE when `key` changes,
    preventing Streamlit's ~196ms rerun scroll-to-top reset from yanking the user back above Economic Moat.
    """
    if not key or not anchor_id:
        return
    if st.session_state.get("_last_scroll_key") == key:
        return
    st.session_state["_last_scroll_key"] = key
    safe_key_js = _html.escape(key).replace("'", "")
    safe_anc_js = _html.escape(anchor_id).replace("'", "")
    _off = int(top_offset_px)
    _js_html = (
        f"<!-- anchor:{safe_key_js} -->"
        "<script>"
        "(function(){"
        "function _pinAnchor(){"
        "try{"
        "var doc=window.parent.document;"
        f"var el=doc.getElementById('{safe_anc_js}');"
        "if(!el)return;"
        "var cands=[doc.querySelector('[data-testid=\"stMain\"]'),doc.querySelector('[data-testid=\"stAppViewContainer\"]'),doc.querySelector('section.main'),doc.documentElement];"
        "var sc=null;"
        "for(var i=0;i<cands.length;i++){"
        "if(cands[i] && cands[i].scrollHeight > cands[i].clientHeight + 20){sc=cands[i];break;}"
        "}"
        "if(sc){"
        "var er=el.getBoundingClientRect();"
        "var sr=(sc===doc.documentElement)?{top:0}:sc.getBoundingClientRect();"
        f"var off={_off};"
        "if(window.parent.innerWidth<=640){"
        "var sb=doc.querySelector('.st-key-mlx_search_bar');"
        "var sbH=sb?Math.ceil(sb.getBoundingClientRect().height):108;"
        "off=Math.max(168,Math.min(215,52+sbH+10));"
        "}"
        "var tgt=sc.scrollTop+(er.top-sr.top)-off;"
        "if(tgt<0)tgt=0;"
        "if(Math.abs(sc.scrollTop-tgt)>10){sc.scrollTo({top:tgt,left:0,behavior:'instant'});}"
        "}else{"
        "el.scrollIntoView({behavior:'instant',block:'start'});"
        "}"
        "var activeChip=doc.querySelector('.st-key-mlx_dash_tabs label:has(input:checked)');"
        "if(activeChip && activeChip.scrollIntoView){activeChip.scrollIntoView({behavior:'instant',inline:'center',block:'nearest'});}"
        "}catch(e){}"
        "}"
        "_pinAnchor();"
        "requestAnimationFrame(_pinAnchor);"
        "setTimeout(_pinAnchor,80);"
        "setTimeout(_pinAnchor,220);"
        "setTimeout(_pinAnchor,420);"
        "})();"
        "</script>"
    )
    if slot is not None:
        with slot.container():
            components.html(_js_html, height=0)
    else:
        components.html(_js_html, height=0)


def build_company_header_html(
    *,
    long_name: str,
    ticker: str,
    sector_label: str,
    sector: str,
    industry_label: str,
    industry: str,
    employees_label: str,
    employees_str: str,
    meta_bits: list[str],
    price_label: str,
    trade_curr: str,
    price_str: str,
    day_chg_pct: Optional[float] = None,
    website: str = "",
    visit_website_label: str = "Visit Website",
) -> str:
    """
    Build the complete Company Profile Header card in memory as a single flush HTML string.
    All external API strings are escaped with html.escape() so special characters (&, <, >) never break layout.
    """
    s_name = _html.escape(str(long_name or ticker or ""))
    s_tkr = _html.escape(str(ticker or "").upper())
    s_sec_lbl = _html.escape(str(sector_label))
    s_sec = _html.escape(str(sector or "N/A"))
    s_ind_lbl = _html.escape(str(industry_label))
    s_ind = _html.escape(str(industry or "N/A"))
    s_emp_lbl = _html.escape(str(employees_label))
    s_emp = _html.escape(str(employees_str or "N/A"))
    s_price_lbl = _html.escape(str(price_label))
    s_curr = _html.escape(str(trade_curr or "USD"))
    s_price = _html.escape(str(price_str or "N/A"))

    chg_html = ""
    if day_chg_pct is not None:
        try:
            d = float(day_chg_pct)
            chg_col = "#089981" if d >= 0 else "#f23645"
            chg_arrow = "▲" if d >= 0 else "▼"
            chg_html = (
                f'<span style="color:{chg_col};font-weight:700;font-size:15px;">'
                f'{chg_arrow} {d:+.2f}%</span>'
            )
        except Exception:
            chg_html = ""

    meta_html = " &nbsp;|&nbsp; ".join(b for b in meta_bits if b)

    website_html = ""
    w_clean = str(website or "").strip()
    if w_clean.startswith(("http://", "https://")):
        s_url = _html.escape(w_clean, quote=True)
        s_btn = _html.escape(str(visit_website_label))
        website_html = (
            f'<a href="{s_url}" target="_blank" rel="noopener noreferrer" '
            'style="background-color:#2962ff;color:#ffffff;padding:8px 16px;border-radius:6px;'
            'text-decoration:none;font-size:14px;font-weight:700;display:inline-block;">'
            f'{s_btn}</a>'
        )

    return (
        '<div class="mlx-company-header">'
        '<div class="mlx-company-header-row">'
        '<div style="flex:1;min-width:260px;">'
        f'<h2 style="margin:0;color:#ffffff;">{s_name} ({s_tkr})</h2>'
        '<p style="margin:6px 0 8px 0;color:#d1d4dc;font-size:14px;">'
        f'<strong style="color:#848e9c;">{s_sec_lbl}:</strong> {s_sec} &nbsp;|&nbsp; '
        f'<strong style="color:#848e9c;">{s_ind_lbl}:</strong> {s_ind} &nbsp;|&nbsp; '
        f'<strong style="color:#848e9c;">{s_emp_lbl}:</strong> {s_emp}'
        '</p>'
        f'<div style="color:#94a3b8;font-size:12px;margin-bottom:10px;">{meta_html}</div>'
        f'{website_html}'
        '</div>'
        '<div class="mlx-price-box">'
        f'<div style="font-size:10px;color:#848e9c;text-transform:uppercase;font-weight:700;letter-spacing:0.6px;">{s_price_lbl} ({s_curr})</div>'
        f'<div style="font-size:28px;font-weight:800;color:#ffffff;line-height:1.2;margin-top:2px;">{s_price}</div>'
        f'<div style="margin-top:2px;min-height:20px;">{chg_html}</div>'
        '</div>'
        '</div>'
        '</div>'
    )


def render_header(title: str, data: Any = None, icon_src: str = "") -> None:
    """Default flush single-line view header renderer."""
    safe_title = _html.escape(str(title or ""))
    if icon_src:
        s_icon = _html.escape(str(icon_src), quote=True)
        st.markdown(
            (
                '<div style="display:flex;align-items:center;gap:14px;margin-bottom:8px;">'
                f'<img src="{s_icon}" alt="Moatlyx" '
                'style="width:44px;height:44px;border-radius:10px;border:1px solid rgba(41,98,255,0.4);" />'
                f'<h1 style="margin:0;padding:0;font-size:2.05rem;font-weight:800;line-height:1.15;">{safe_title}</h1>'
                '</div>'
            ),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<h1 style="margin:0 0 8px 0;padding:0;font-size:2.05rem;font-weight:800;line-height:1.15;">{safe_title}</h1>',
            unsafe_allow_html=True,
        )


def begin_slot_transition(
    slot: Any,
    state_key_name: str,
    key: str,
    title: str,
    subtitle: str = "",
    *,
    include_header: bool = True,
    scroll: bool = True,
    scroll_slot: Any = None,
) -> bool:
    """
    Atomically clear `slot` and display a skeleton whenever `key` differs from session_state[state_key_name].
    Guarantees old content is unmounted BEFORE any new title or data fetch runs.
    """
    changed = st.session_state.get(state_key_name) != key
    if changed:
        skel = (skeleton_header_html(title, subtitle) + skeleton_body_html()) if include_header else skeleton_body_html(title)
        slot.markdown(skel, unsafe_allow_html=True)
        if scroll:
            scroll_to_top_once(key, slot=scroll_slot)
    return changed


def commit_slot_key(state_key_name: str, key: str) -> None:
    """Mark `key` as the committed rendered state for `state_key_name`."""
    st.session_state[state_key_name] = key


def render_with_transition(
    key: str,
    title: str,
    load_fn: Callable[[], Any],
    render_fn: Callable[[Any], None],
    *,
    header_slot: Any = None,
    body_slot: Any = None,
    render_header_fn: Optional[Callable[[str, Any], None]] = None,
    subtitle: str = "",
) -> None:
    """
    Two-slot central transition wrapper:
      1. Skeleton first in BOTH header_slot and body_slot when `key` changed + scroll_to_top_once(key).
      2. Load data via `load_fn()` inside an error boundary.
      3. Swap header & body atomically, or display clean error state with Retry button on failure.
    """
    h_slot = header_slot if header_slot is not None else st.empty()
    b_slot = body_slot if body_slot is not None else st.empty()
    changed = st.session_state.get("_rendered_key") != key

    if changed:
        h_slot.markdown(skeleton_header_html(title, subtitle), unsafe_allow_html=True)
        b_slot.markdown(skeleton_body_html(), unsafe_allow_html=True)
        scroll_to_top_once(key)

    try:
        data = load_fn()
    except Exception as exc:
        with h_slot.container():
            render_header(title)
        with b_slot.container():
            st.error(f"⚠️ Failed to load {title}: {exc}")
            if st.button("🔄 Retry", key=f"_retry_{abs(hash(key))}"):
                st.session_state.pop("_rendered_key", None)
                st.rerun()
        st.session_state["_rendered_key"] = key
        return

    with h_slot.container():
        if render_header_fn is not None:
            render_header_fn(title, data)
        else:
            render_header(title, data)
    with b_slot.container():
        render_fn(data)
    st.session_state["_rendered_key"] = key
