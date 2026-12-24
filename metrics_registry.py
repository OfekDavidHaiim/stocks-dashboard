"""
metrics_registry.py — Single source of truth for financial metric definitions, formulas,
scales, tooltips, and valuation guardrails across Moatlyx (Stage 3 P0-4).

Core invariants:
  1. Every metric has ONE canonical formula, ONE name, ONE scale, and ONE user-facing explanation.
  2. Two different formulas (e.g. Margin of Safety vs Upside to Fair Value) ALWAYS have distinct names.
  3. DCF growth cap (18.0%) is defined in ONE place and enforced inside the valuation engine.
  4. Extreme Margin of Safety values (e.g. -277% on high-multiple stocks) always render with context.
"""

from __future__ import annotations

from typing import Optional
import math


# Single institutional guardrails enforced inside Valuation Engine & Projections
DCF_GROWTH_CAP_PCT: float = 18.0
PROJECTION_GROWTH_CAP_PCT: float = 28.0
DCF_TERMINAL_GROWTH_PCT: float = 2.5


METRICS = {
    "margin_of_safety": {
        "formula": "(fair_value - price) / fair_value",
        "label": "Margin of Safety",
        "label_he": "מרווח ביטחון (Margin of Safety)",
        "scale": "percent",
        "period": "Spot vs Consensus IV",
        "help": "Discount of current price to intrinsic fair value: (Fair Value − Price) ÷ Fair Value. Negative means trading above fair value.",
        "help_he": "הנחת מחיר השוק ביחס לשווי ההוגן: (שווי הוגן − מחיר) ÷ שווי הוגן. ערך שלילי מצביע על תמחור יתר.",
    },
    "upside_to_fair_value": {
        "formula": "(fair_value - price) / price",
        "label": "Upside to Fair Value",
        "label_he": "אפסייד לשווי הוגן (Upside)",
        "scale": "percent",
        "period": "Spot vs Consensus IV",
        "help": "Percentage return if stock price converged to intrinsic fair value today: (Fair Value − Price) ÷ Price.",
        "help_he": "שיעור התשואה אם מחיר המניה יתכנס היום לשווי ההוגן: (שווי הוגן − מחיר) ÷ מחיר.",
    },
    "debt_to_equity": {
        "formula": "total_debt / stockholders_equity",
        "label": "Debt / Equity (MRQ)",
        "label_he": "יחס חוב להון (MRQ)",
        "scale": "ratio_x",
        "period": "MRQ",
        "help": "Total Debt divided by Stockholders' Equity expressed as a ratio (e.g., 0.50x = 50% of equity).",
        "help_he": "סך החוב חלקי ההון העצמי בסקאלת יחס (לדוגמה: 0.50x = 50% מההון העצמי).",
    },
    "roe": {
        "formula": "net_income_ttm / stockholders_equity",
        "label": "ROE (TTM)",
        "label_he": "תשואה להון ROE (TTM)",
        "scale": "percent",
        "period": "TTM",
        "help": "Return on Equity over the trailing 12 months.",
        "help_he": "תשואה להון העצמי ב-12 החודשים האחרונים.",
    },
    "eps_ttm": {
        "formula": "diluted_eps_ttm",
        "label": "EPS (TTM)",
        "label_he": "רווח למניה EPS (TTM)",
        "scale": "currency",
        "period": "TTM",
        "help": "Diluted Earnings Per Share over the trailing 12 months.",
        "help_he": "רווח מדולל למניה ב-12 החודשים האחרונים.",
    },
    "revenue_growth_yoy": {
        "formula": "(rev_t - rev_t_1) / abs(rev_t_1)",
        "label": "Revenue Growth (YoY)",
        "label_he": "צמיחת הכנסות (YoY)",
        "scale": "percent",
        "period": "YoY",
        "help": "Year-over-year percentage change in total revenue.",
        "help_he": "שינוי שנתי באחוזים בסך ההכנסות.",
    },
}


def compute_margin_of_safety(fair_value: Optional[float], price: Optional[float]) -> Optional[float]:
    """
    Canonical Margin of Safety (%) used EVERYWHERE (Valuation Consensus, Forensic, Screener, Market Pulse):
        MoS (%) = ((fair_value - price) / fair_value) * 100
    """
    if fair_value is None or price is None:
        return None
    try:
        fv = float(fair_value)
        p = float(price)
        if not (math.isfinite(fv) and math.isfinite(p)) or fv <= 0 or p <= 0:
            return None
        return ((fv - p) / fv) * 100.0
    except Exception:
        return None


def compute_upside_to_fair_value(fair_value: Optional[float], price: Optional[float]) -> Optional[float]:
    """
    Canonical Upside to Fair Value (%):
        Upside (%) = ((fair_value - price) / price) * 100
    """
    if fair_value is None or price is None:
        return None
    try:
        fv = float(fair_value)
        p = float(price)
        if not (math.isfinite(fv) and math.isfinite(p)) or fv <= 0 or p <= 0:
            return None
        return ((fv - p) / p) * 100.0
    except Exception:
        return None


def describe_extreme_mos(
    mos_pct: Optional[float],
    fair_value: Optional[float],
    price: Optional[float],
    *,
    currency_sym: str = "$",
    lang: str = "en",
) -> Optional[str]:
    """
    Provide clear institutional context whenever Margin of Safety is extreme (e.g. -277% on high-multiple stocks)
    so it never appears as an unexplained bug.
    """
    if mos_pct is None or fair_value is None or price is None:
        return None
    try:
        m = float(mos_pct)
        fv = float(fair_value)
        p = float(price)
        if fv <= 0 or p <= 0:
            return None
    except Exception:
        return None

    ratio = p / fv
    if m <= -50.0:
        if lang == "he":
            return (
                f"⚠️ **ביטחון מודל נמוך / מכפיל קיצוני (Low Model Confidence):** "
                f"מחיר השוק ({currency_sym}{p:,.2f}) גבוה פי **{ratio:.1f}×** משווי הקונצנזוס הפונדמנטלי ({currency_sym}{fv:,.2f}), "
                f"ולכן מרווח הביטחון ({m:+.1f}%) עמוק בשלילי. השוק מתמחר צמיחה/אופציות עתידיות מעבר לתזרים הנוכחי."
            )
        return (
            f"⚠️ **Low Model Confidence / Extreme Multiple:** "
            f"Current market price ({currency_sym}{p:,.2f}) trades at **{ratio:.1f}×** fundamental 9-model fair value ({currency_sym}{fv:,.2f}), "
            f"producing a deeply negative Margin of Safety ({m:+.1f}%). Market price reflects high future optionality beyond current fundamentals."
        )
    if m >= 75.0:
        if lang == "he":
            return (
                f"⚠️ **פער קיצוני (Low Model Confidence):** "
                f"המודלים מעריכים שווי הוגן גבוה משמעותית ממחיר השוק ({m:+.1f}% Margin of Safety) — "
                f"מומלץ לוודא שאין סיכון עסקי, חד-פעמיות בדוחות או מלכודת ערך."
            )
        return (
            f"⚠️ **Low Model Confidence / Deep Discount Alert:** "
            f"Models imply an unusually wide discount ({m:+.1f}% Margin of Safety) — "
            f"verify for cyclical peak earnings, one-time gains, or value-trap risk."
        )
    return None


def format_dcf_cap_notice(raw_growth_pct: Optional[float], *, lang: str = "en") -> Optional[str]:
    """Unified explanation banner whenever input/analyst growth exceeds DCF_GROWTH_CAP_PCT (18.0%)."""
    if raw_growth_pct is None:
        return None
    try:
        g = float(raw_growth_pct)
        if not math.isfinite(g) or g <= DCF_GROWTH_CAP_PCT + 0.05:
            return None
    except Exception:
        return None
    if lang == "he":
        return (
            f"ℹ️ שים לב: קצב הצמיחה המוצג ({g:+.1f}%) גבוה מתקרת השמרנות המוסדית — "
            f"ולכן בתוך מנוע ה-DCF ל-20 שנה הקצב נחתך אוטומטית ל-**{DCF_GROWTH_CAP_PCT:.1f}%** כדי למנוע הערכות מנופחות."
        )
    return (
        f"ℹ️ Note: Input / analyst 5Y growth ({g:+.1f}%) exceeds our institutional DCF guardrail — "
        f"automatically capped at **{DCF_GROWTH_CAP_PCT:.1f}%** inside the 20-year DCF models to prevent unrealistic compounding."
    )


# --- Time Machine Verdict & Accuracy Summary (Stage 4 P0-3) ---
TM_ACCURATE_MAX_ERR_PCT: float = 15.0
TM_ROUGH_MAX_ERR_PCT: float = 40.0


def time_machine_verdict(error_pct: float, *, lang: str = "en") -> str:
    """Single verdict rule derived strictly from absolute forecast error % (never ✅ on +108% misses!)."""
    a = abs(float(error_pct))
    if a <= TM_ACCURATE_MAX_ERR_PCT:
        return "✅ מדויק" if lang == "he" else "✅ Accurate"
    if a <= TM_ROUGH_MAX_ERR_PCT:
        return "🟡 מקורב" if lang == "he" else "🟡 Rough"
    return "❌ החטיא" if lang == "he" else "❌ Missed"


def time_machine_accuracy_summary(avg_accuracy_pct: float, *, lang: str = "en") -> tuple[str, str]:
    """
    Derive summary tone & text strictly from computed Average Accuracy % (0–100).
    Makes 'Accuracy 0.0% + historically accurate' structurally impossible.
    Returns (severity: 'success'|'warning'|'error', message_text).
    """
    acc = max(0.0, min(100.0, float(avg_accuracy_pct)))
    if acc >= 60.0:
        msg = (
            f"דיוק ממוצע היסטורי: **{acc:.1f}%** — המודלים היו מדויקים יחסית היסטורית עבור מניה זו."
            if lang == "he"
            else f"Mean Backtest Accuracy: **{acc:.1f}%** — The model has historically been accurate for this stock."
        )
        return "success", msg
    if acc >= 30.0:
        msg = (
            f"דיוק ממוצע היסטורי: **{acc:.1f}%** — המודלים היו בכיוון הכללי, אך עם סטיות משמעותיות."
            if lang == "he"
            else f"Mean Backtest Accuracy: **{acc:.1f}%** — The model has been roughly right, with notable misses."
        )
        return "warning", msg
    msg = (
        f"דיוק ממוצע היסטורי: **{acc:.1f}%** — המודלים החטיאו משמעותית היסטורית עבור מניה זו (לא ניתן להסתמך על Backtest זה כמדויק)."
        if lang == "he"
        else f"Mean Backtest Accuracy: **{acc:.1f}%** — The model has historically missed badly for this stock."
    )
    return "error", msg
