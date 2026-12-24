"""
periods.py — Typed financial period model for Moatlyx (Stage 3 P0-3).

Core invariants:
  1. Annual (FY), Quarterly (Q), and TTM values are distinct typed objects — annual totals can NEVER
     be silently divided by 4 and labeled as annual years.
  2. Forecasts ALWAYS begin strictly after the latest reported period (never forecasting already-ended quarters).
  3. Default growth rates are derived via documented CAGR directly from the displayed history, with the
     exact formula and inputs shown beside the slider.
  4. Year-1 annual forecast is sanity-checked against LTM * (1 + g) before rendering.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum
import re
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


class PeriodKind(Enum):
    ANNUAL = "FY"
    QUARTERLY = "Q"
    TTM = "TTM"


@dataclass(frozen=True)
class PeriodValue:
    value: float
    kind: PeriodKind
    label: str        # e.g. "FY2025", "2026Q3", "TTM to 2026Q3"
    period_end: str   # ISO date the period ended, e.g. "2025-12-31"


def quarter_end_date(year: int, q: int) -> str:
    ends = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}
    return f"{int(year)}-{ends.get(int(q), '12-31')}"


def parse_quarter_label(label) -> Optional[Tuple[int, int]]:
    s = str(label or "").strip().upper()
    m = re.match(r"^(\d{4})\s*[- ]?Q([1-4])$", s)
    if m:
        return int(m.group(1)), int(m.group(2))
    m2 = re.match(r"^Q([1-4])\s*[- ]?(\d{4})$", s)
    if m2:
        return int(m2.group(2)), int(m2.group(1))
    try:
        p = pd.Period(s, freq="Q")
        return int(p.year), int(p.quarter)
    except Exception:
        return None


def latest_completed_calendar_quarter(today: Optional[date] = None) -> Tuple[int, int]:
    """Return the most recent calendar quarter that has already ended on or before `today`."""
    t = today or date.today()
    curr_q = (t.month - 1) // 3 + 1
    if curr_q == 1:
        return t.year - 1, 4
    return t.year, curr_q - 1


def latest_reported_quarter(
    df_fin_q: Optional[pd.DataFrame],
    df_fin_a: Optional[pd.DataFrame] = None,
    today: Optional[date] = None,
) -> Tuple[int, int, str]:
    """
    Identify the latest actually reported quarter from df_fin_q (capped at latest completed calendar quarter).
    Falls back to Q4 of the latest full fiscal year in df_fin_a.
    """
    t = today or date.today()
    max_y, max_q = latest_completed_calendar_quarter(t)

    if df_fin_q is not None and not df_fin_q.empty:
        parsed = []
        for idx in df_fin_q.index:
            pq = parse_quarter_label(idx)
            if pq and (pq[0] < max_y or (pq[0] == max_y and pq[1] <= max_q)):
                parsed.append(pq)
        if parsed:
            parsed.sort()
            ly, lq = parsed[-1]
            return ly, lq, f"{ly}Q{lq}"

    if df_fin_a is not None and not df_fin_a.empty:
        yrs = []
        for idx in df_fin_a.index:
            try:
                y = int(str(idx).strip()[:4])
                if y <= max_y:
                    yrs.append(y)
            except Exception:
                pass
        if yrs:
            ly = max(yrs)
            lq = 4 if ly < max_y else min(4, max_q)
            return ly, lq, f"{ly}Q{lq}"

    return max_y, max_q, f"{max_y}Q{max_q}"


def generate_future_quarters(
    last_year: int,
    last_q: int,
    count: int,
    today: Optional[date] = None,
) -> List[Tuple[int, int, str, str]]:
    """
    Generate `count` forecast quarters strictly AFTER `(last_year, last_q)` and never in the already-ended past.
    Returns list of (year, q, label, period_end).
    """
    t = today or date.today()
    max_done_y, max_done_q = latest_completed_calendar_quarter(t)
    # Advance start anchor if last_reported is behind the latest completed quarter so we never forecast past quarters
    start_y, start_q = last_year, last_q
    if (start_y, start_q) < (max_done_y, max_done_q):
        start_y, start_q = max_done_y, max_done_q

    out: List[Tuple[int, int, str, str]] = []
    cy, cq = start_y, start_q
    for _ in range(int(count)):
        cq += 1
        if cq > 4:
            cq = 1
            cy += 1
        out.append((cy, cq, f"{cy}Q{cq} (Est)", quarter_end_date(cy, cq)))
    return out


def generate_future_years(
    last_full_fy: int,
    count: int,
    today: Optional[date] = None,
) -> List[Tuple[int, str, str]]:
    """
    Generate `count` future fiscal years strictly after `last_full_fy` and >= current year.
    Returns list of (year, label, period_end).
    """
    t = today or date.today()
    start_yr = max(int(last_full_fy), t.year - 1)
    out: List[Tuple[int, str, str]] = []
    for offset in range(1, int(count) + 1):
        yr = start_yr + offset
        out.append((yr, f"FY{yr} (Est)", f"{yr}-12-31"))
    return out


def compute_ltm_from_quarters(
    df_fin_q: Optional[pd.DataFrame],
    col: str,
    today: Optional[date] = None,
) -> Optional[PeriodValue]:
    """Compute exact 4-quarter LTM (TTM) from actual reported quarterly statements."""
    if df_fin_q is None or df_fin_q.empty or col not in df_fin_q.columns:
        return None
    s = pd.to_numeric(df_fin_q[col], errors="coerce").dropna()
    if len(s) < 4:
        return None
    last4 = s.tail(4)
    total = float(last4.sum())
    if not np.isfinite(total):
        return None
    pq = parse_quarter_label(last4.index[-1])
    if pq:
        lbl = f"TTM ({pq[0]}Q{pq[1]})"
        p_end = quarter_end_date(pq[0], pq[1])
    else:
        lbl = "TTM"
        p_end = (today or date.today()).isoformat()
    return PeriodValue(value=total, kind=PeriodKind.TTM, label=lbl, period_end=p_end)


def compute_documented_cagr(
    values: List[float],
    labels: List[str],
    *,
    divisor: float = 1e9,
    unit_suffix: str = "B",
    currency_sym: str = "$",
    fallback: float = 0.10,
    min_cap: float = -0.30,
    max_cap: float = 0.28,
) -> Tuple[float, str, Optional[float]]:
    """
    Compute a realistic, capped default growth rate directly from the displayed annual series
    (capped at max_cap=28% to match Valuation guardrails, and dampened when latest 1Y YoY
    diverges sharply downward from historical CAGR — e.g. Net Income falling -9.2% YoY).
    Returns (default_rate, transparent_formula_text, latest_yoy_or_none).
    Guaranteed 100% reproducible from the displayed numbers on screen.
    """
    clean = [
        (float(v), str(l))
        for v, l in zip(values, labels)
        if v is not None and np.isfinite(float(v))
    ]
    latest_yoy: Optional[float] = None
    if len(clean) >= 2 and abs(clean[-2][0]) > 1e-6:
        latest_yoy = (clean[-1][0] - clean[-2][0]) / abs(clean[-2][0])

    if len(clean) >= 2 and clean[0][0] > 0 and clean[-1][0] > 0:
        n = len(clean) - 1
        start_v, start_l = clean[0]
        end_v, end_l = clean[-1]
        raw_cagr = (end_v / start_v) ** (1.0 / n) - 1.0
        capped_cagr = max(min_cap, min(max_cap, raw_cagr))
        cap_note = f" (capped at {max_cap * 100:.0f}% from {raw_cagr * 100:+.1f}%)" if raw_cagr > max_cap + 1e-4 else (
            f" (floored at {min_cap * 100:.0f}% from {raw_cagr * 100:+.1f}%)" if raw_cagr < min_cap - 1e-4 else ""
        )

        # If latest 1Y YoY decelerated sharply (e.g. negative YoY or < half of capped CAGR), blend 50/50 cleanly
        final_rate = capped_cagr
        blend_note = ""
        if latest_yoy is not None:
            yoy_clamped = max(min_cap, min(max_cap, latest_yoy))
            if (latest_yoy < 0 and capped_cagr > 0) or (capped_cagr > 0.08 and latest_yoy < capped_cagr * 0.5):
                final_rate = round(0.5 * capped_cagr + 0.5 * yoy_clamped, 4)
                blend_note = (
                    f" → Blended 50/50 with Latest 1Y YoY ({latest_yoy * 100:+.1f}%) = {final_rate * 100:+.1f}%"
                )
            else:
                blend_note = f" | Latest 1Y YoY ({clean[-2][1]} → {end_l}): {latest_yoy * 100:+.1f}%"

        formula = (
            f"{n}Y CAGR ({start_l} {currency_sym}{start_v / divisor:.2f}{unit_suffix} → "
            f"{end_l} {currency_sym}{end_v / divisor:.2f}{unit_suffix}): "
            f"({end_v / divisor:.2f} / {start_v / divisor:.2f})^(1/{n}) − 1 = {capped_cagr * 100:+.1f}%{cap_note}{blend_note}"
        )
        return float(final_rate), formula, latest_yoy

    if latest_yoy is not None:
        clamped = max(min_cap, min(max_cap, latest_yoy))
        formula = f"Latest 1Y YoY ({clean[-2][1]} → {clean[-1][1]}): {clamped * 100:+.1f}%"
        return float(clamped), formula, latest_yoy

    return float(fallback), f"Default fallback: {fallback * 100:+.1f}% (insufficient positive history)", None


def validate_year1_vs_ltm(
    year1_forecast: float,
    ltm_val: Optional[float],
    growth_rate: float,
    *,
    tol: float = 0.25,
) -> Tuple[bool, str]:
    """
    Sanity check: Year-1 annual forecast should be consistent with LTM * (1 + g) within `tol`.
    Prevents scale mismatches (such as annual/4 displayed as annual).
    """
    if ltm_val is None or not np.isfinite(ltm_val) or ltm_val <= 0:
        return True, ""
    expected = float(ltm_val) * (1.0 + float(growth_rate))
    if expected <= 0:
        return True, ""
    rel_diff = abs(float(year1_forecast) - expected) / expected
    if rel_diff <= tol:
        return True, ""
    return (
        False,
        f"Sanity warning: Year-1 forecast (${year1_forecast / 1e9:.2f}B) diverges by "
        f"{rel_diff * 100:.1f}% from LTM × (1 + g) (${expected / 1e9:.2f}B).",
    )
