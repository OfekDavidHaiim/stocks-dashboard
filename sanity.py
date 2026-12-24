"""
sanity.py — Central data-sanity filter gate for Moatlyx (Stage 4 P0-2).

Core invariants:
  1. Every displayed or derived metric passes through sanity(metric, value) with explicit BOUNDS.
  2. Out-of-bounds values (e.g. +101,259% share count jump, -1,747% EPS YoY, +13,794% OCF growth,
     1,925% dividend split artifact, 29x Fair Value / Price ratio on SNDK) are NEVER shown as precise
     facts — they become None ("suspected data error"), logged once, and excluded from alerts & chart axes.
  3. Any cap applied (e.g. Margin of Safety capped at -300%) is ALWAYS explicitly labeled as capped.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

_log = logging.getLogger("moatlyx.sanity")


# Plausible display bounds per metric: (min_allowed, max_allowed)
BOUNDS: Dict[str, Tuple[Optional[float], Optional[float]]] = {
    "shares_change_pct":        (-90.0, 200.0),
    "shares_total_change_pct":  (-90.0, 200.0),
    "eps_yoy_pct":              (-500.0, 500.0),
    "ocf_growth_pct":           (-500.0, 1000.0),
    "fcf_growth_pct":           (-500.0, 1000.0),
    "revenue_growth_pct":       (-90.0, 300.0),
    "earnings_growth_pct":      (-500.0, 1000.0),
    "dividend_yoy_pct":         (-100.0, 200.0),
    "fair_value_to_price_ratio": (0.05, 10.0),
    "pe_ratio":                 (2.0, 250.0),
}


def log_suspect(metric: str, value: float, context: str = "") -> None:
    """Record suspected data errors in server logs rather than displaying them as UI fact."""
    try:
        ctx_s = f" [{context}]" if context else ""
        _log.warning("Suspected data error filtered: metric=%s value=%s%s", metric, value, ctx_s)
    except Exception:
        pass


def sanity(metric: str, value, *, context: str = "") -> Tuple[Optional[float], Optional[str]]:
    """
    Central sanity gate: returns (float_value, None) if plausible, else (None, reason).
    """
    if value is None:
        return None, "missing"
    try:
        v = float(value)
        if not math.isfinite(v):
            return None, "non-finite"
    except Exception:
        return None, "invalid"

    lo, hi = BOUNDS.get(metric, (None, None))
    if lo is not None and v < lo:
        log_suspect(metric, v, context=context)
        return None, f"suspected data error (< {lo:g})"
    if hi is not None and v > hi:
        log_suspect(metric, v, context=context)
        return None, f"suspected data error (> {hi:g})"
    return v, None


def infer_growth_metric_for_column(column_name: str) -> str:
    """Map a financial statement DataFrame column name to its canonical sanity BOUNDS key."""
    c = str(column_name or "").strip().lower()
    if "share" in c:
        return "shares_change_pct"
    if "eps" in c:
        return "eps_yoy_pct"
    if "revenue" in c or "sales" in c:
        return "revenue_growth_pct"
    if "operating cash" in c or "ocf" in c:
        return "ocf_growth_pct"
    if "free cash" in c or "fcf" in c:
        return "fcf_growth_pct"
    if "dividend" in c:
        return "dividend_yoy_pct"
    return "earnings_growth_pct"


def filter_series_sanity(
    series: pd.Series,
    metric: str,
    *,
    context: str = "",
) -> Tuple[pd.Series, int]:
    """
    Replace out-of-bounds values in a pandas Series with np.nan so chart axes are never distorted.
    Returns (cleaned_series, filtered_count).
    """
    if series is None or series.empty:
        return series, 0
    cleaned = series.copy().astype(float)
    filtered = 0
    for idx, val in cleaned.items():
        if pd.isna(val):
            continue
        ok_val, reason = sanity(metric, val, context=f"{context}:{idx}" if context else str(idx))
        if ok_val is None and reason and reason != "missing":
            cleaned.loc[idx] = np.nan
            filtered += 1
    return cleaned, filtered


def format_capped_mos(
    raw_mos: Optional[float],
    *,
    cap_low: float = -300.0,
    cap_high: float = 90.0,
) -> Tuple[Optional[float], str]:
    """
    Format Margin of Safety (%) WITHOUT silently hiding caps (fixes PLTR -300% vs raw -529%).
    Returns (clamped_numeric_for_charts, transparent_display_string).
    """
    if raw_mos is None:
        return None, "N/A"
    try:
        v = float(raw_mos)
        if not math.isfinite(v):
            return None, "N/A"
    except Exception:
        return None, "N/A"

    if v < cap_low:
        return cap_low, f"≤ {cap_low:.0f}% (capped; raw {v:.0f}%)"
    if v > cap_high:
        return cap_high, f"≥ +{cap_high:.0f}% (capped; raw {v:+.0f}%)"
    return round(v, 1), f"{v:+.1f}%"
