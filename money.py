"""
money.py — Single central currency, FX conversion & accounting sanity layer for Moatlyx (Stage 3 P0-2).

Core invariants:
  1. Every monetary value carries explicit metadata (value, currency, period, as_of, source).
  2. Conversion happens ONCE via convert() / convert_statement_df() with recorded FX rate & timestamp.
     DataFrames carry df.attrs["currency_context"] so double-conversion is impossible.
  3. Currency banners are derived from StatementCurrencyContext — ONE banner, ONE source, zero contradictions.
  4. Income statement accounting identities (Revenue - COGS == Gross Profit within 1%) are validated
     before rendering Sankey diagrams.
  5. Debt/Equity scale is normalized in ONE place (never 1.30x alongside 1.3%).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Tuple

import numpy as np
import pandas as pd


CURRENCY_SYMBOLS = {
    "USD": "$",
    "ILS": "₪",
    "EUR": "€",
    "GBP": "£",
    "JPY": "¥",
    "CNY": "¥",
    "RMB": "¥",
    "HKD": "HK$",
    "TWD": "NT$",
    "CAD": "C$",
    "CHF": "CHF ",
    "KRW": "₩",
    "INR": "₹",
    "BRL": "R$",
    "AUD": "A$",
    "SEK": "kr ",
    "DKK": "kr ",
    "NOK": "kr ",
}


def norm_currency_code(code: Optional[str]) -> str:
    c = str(code or "USD").strip().upper()
    if c in ("ILA", "AGOROT"):
        return "ILS"
    if c in ("GBX", "GBP"):
        return "GBP"
    if c == "RMB":
        return "CNY"
    return c or "USD"


def currency_symbol(code: Optional[str]) -> str:
    c = norm_currency_code(code)
    return CURRENCY_SYMBOLS.get(c, f"{c} ")


@dataclass(frozen=True)
class Money:
    """Immutable monetary amount carrying its own currency, period, timestamp, and provenance."""
    value: float
    currency: str
    period: str
    as_of: datetime
    source: str


def convert(m: Money, to_currency: str, fx_rate: float, fx_as_of: Optional[datetime] = None) -> Money:
    """The ONLY scalar conversion point. Records exact FX rate and timestamp in provenance."""
    src_c = norm_currency_code(m.currency)
    dst_c = norm_currency_code(to_currency)
    if src_c == dst_c:
        return m
    if not fx_rate or not np.isfinite(fx_rate) or fx_rate <= 0:
        return m
    ts = fx_as_of or datetime.now(timezone.utc)
    return Money(
        value=float(m.value) * float(fx_rate),
        currency=dst_c,
        period=m.period,
        as_of=ts,
        source=f"{m.source} via FX {float(fx_rate):.4f} @ {ts:%Y-%m-%d}",
    )


@dataclass(frozen=True)
class StatementCurrencyContext:
    """Metadata attached to every statement DataFrame explaining reporting vs display currency."""
    reporting_currency: str
    display_currency: str
    fx_rate: float
    fx_as_of: datetime
    converted: bool
    source: str = "SEC EDGAR / Yahoo Finance"

    @property
    def display_symbol(self) -> str:
        return currency_symbol(self.display_currency)

    @property
    def reporting_symbol(self) -> str:
        return currency_symbol(self.reporting_currency)


def convert_statement_df(
    df: Optional[pd.DataFrame],
    reporting_currency: str,
    to_currency: str,
    fx_spot: Optional[float],
    fx_series: Optional[pd.Series] = None,
    *,
    is_quarterly: bool = False,
    fx_as_of: Optional[datetime] = None,
    source: str = "SEC EDGAR / Filings",
) -> Tuple[Optional[pd.DataFrame], StatementCurrencyContext]:
    """
    Single idempotent DataFrame currency conversion entry point.
    - If df.attrs["currency_context"] already matches `to_currency`, returns immediately (never double-converts!).
    - Otherwise converts monetary columns once using period-end historical FX (falling back to fx_spot)
      and attaches StatementCurrencyContext to out.attrs["currency_context"].
    """
    rep_c = norm_currency_code(reporting_currency)
    dst_c = norm_currency_code(to_currency)
    ts = fx_as_of or datetime.now(timezone.utc)

    # Guard against double conversion
    if df is not None and isinstance(df.attrs.get("currency_context"), StatementCurrencyContext):
        existing: StatementCurrencyContext = df.attrs["currency_context"]
        if existing.display_currency == dst_c:
            return df, existing

    if df is None or df.empty or rep_c == dst_c:
        ctx = StatementCurrencyContext(
            reporting_currency=rep_c,
            display_currency=rep_c,
            fx_rate=1.0,
            fx_as_of=ts,
            converted=False,
            source=source,
        )
        if df is not None:
            out = df.copy()
            out.attrs["currency_context"] = ctx
            return out, ctx
        return df, ctx

    if not fx_spot or not np.isfinite(fx_spot) or float(fx_spot) <= 0:
        ctx = StatementCurrencyContext(
            reporting_currency=rep_c,
            display_currency=rep_c,
            fx_rate=1.0,
            fx_as_of=ts,
            converted=False,
            source=source,
        )
        out = df.copy()
        out.attrs["currency_context"] = ctx
        return out, ctx

    spot_f = float(fx_spot)

    def _is_non_monetary_col(col_name: str) -> bool:
        cl = str(col_name).strip().lower()
        if cl in (
            "diluted average shares", "basic average shares",
            "ordinary shares number", "share issued", "treasury shares number",
            "tax rate for calcs", "number of employees",
        ):
            return True
        if any(k in cl for k in ("tax rate", "margin", "ratio", "employees", "split")):
            return True
        if "shares" in cl and "per" not in cl and "based" not in cl:
            return True
        return False

    fx_clean = None
    if fx_series is not None and not fx_series.empty:
        try:
            fx_clean = fx_series.copy()
            if getattr(fx_clean.index, "tz", None) is not None:
                fx_clean.index = fx_clean.index.tz_localize(None)
            fx_clean = fx_clean.sort_index().dropna()
        except Exception:
            fx_clean = None

    rates = []
    for idx in df.index:
        dt = None
        try:
            if is_quarterly:
                dt = pd.Period(str(idx), freq="Q").end_time.normalize()
            else:
                s_idx = str(idx).strip()
                if s_idx.isdigit() and len(s_idx) == 4:
                    dt = pd.Timestamp(f"{s_idx}-12-31")
        except Exception:
            dt = None

        r = spot_f
        if dt is not None and fx_clean is not None and not fx_clean.empty:
            try:
                pos = fx_clean.index.searchsorted(dt, side="right") - 1
                if 0 <= pos < len(fx_clean):
                    rv = float(fx_clean.iloc[pos])
                    if np.isfinite(rv) and rv > 0:
                        r = rv
                elif pos < 0:
                    rv = float(fx_clean.iloc[0])
                    if np.isfinite(rv) and rv > 0:
                        r = rv
            except Exception:
                r = spot_f
        rates.append(r)

    rate_series = pd.Series(rates, index=df.index, dtype=float)
    out = df.copy()
    for col in out.columns:
        if _is_non_monetary_col(col):
            continue
        col_num = pd.to_numeric(out[col], errors="coerce")
        if col_num.notna().any():
            out[col] = col_num * rate_series

    ctx = StatementCurrencyContext(
        reporting_currency=rep_c,
        display_currency=dst_c,
        fx_rate=spot_f,
        fx_as_of=ts,
        converted=True,
        source=source,
    )
    out.attrs["currency_context"] = ctx
    return out, ctx


def format_currency_banner(ctx: StatementCurrencyContext, lang: str = "en") -> str:
    """
    Build the ONE single currency banner derived strictly from StatementCurrencyContext.
    Returns empty string when reporting and display are both USD (no clutter needed).
    """
    if ctx.reporting_currency == ctx.display_currency == "USD":
        return ""
    dt_str = ctx.fx_as_of.strftime("%d %b %Y")
    rep_sym = ctx.reporting_symbol.strip()
    dst_sym = ctx.display_symbol.strip()
    if ctx.converted:
        if lang == "he":
            return (
                f"💱 מדווח ב-<strong>{ctx.reporting_currency} ({rep_sym})</strong> · "
                f"מוצג ב-<strong>{ctx.display_currency} ({dst_sym})</strong> "
                f"בשער <code>{ctx.fx_rate:.5f}</code> ({dt_str})"
            )
        return (
            f"💱 Reported in <strong>{ctx.reporting_currency} ({rep_sym})</strong> · "
            f"Shown in <strong>{ctx.display_currency} ({dst_sym})</strong> "
            f"at <code>{ctx.fx_rate:.5f}</code> ({dt_str})"
        )
    if lang == "he":
        return (
            f"💱 מדווח ומוצג ב-<strong>{ctx.reporting_currency} ({rep_sym})</strong> "
            f"(שער המרה אינו זמין כרגע)"
        )
    return (
        f"💱 Reported &amp; shown in <strong>{ctx.reporting_currency} ({rep_sym})</strong> "
        f"(live FX conversion unavailable)"
    )


@dataclass(frozen=True)
class IdentityCheckResult:
    """Result of checking Revenue - Cost of Revenue == Gross Profit."""
    ok: bool
    reconciled_gp: Optional[float]
    delta_pct: float
    reconciled: bool
    warning_en: str = ""
    warning_he: str = ""


def validate_income_identity(
    rev: Optional[float],
    cor: Optional[float],
    gp: Optional[float],
    *,
    tol: float = 0.01,
) -> IdentityCheckResult:
    """
    Accounting sanity check for Income Statement & Sankey:
    Verifies | (Revenue - Cost of Revenue) - Gross Profit | / Revenue <= tol (default 1%).
    - Within tolerance: reconciles GP = Revenue - COGS so Sankey flows close cleanly.
    - Beyond tolerance: flags ok=False with an explicit warning (never silently plots broken math!).
    """
    if rev is None or rev <= 0:
        return IdentityCheckResult(ok=False, reconciled_gp=gp, delta_pct=1.0, reconciled=False,
                                   warning_en="Missing or non-positive Revenue.",
                                   warning_he="נתון הכנסות חסר או שלילי.")
    if cor is None or gp is None:
        derived_gp = (rev - abs(cor)) if (gp is None and cor is not None) else gp
        return IdentityCheckResult(ok=True, reconciled_gp=derived_gp, delta_pct=0.0, reconciled=False)

    cor_pos = abs(float(cor))
    expected_gp = float(rev) - cor_pos
    delta = abs(expected_gp - float(gp))
    delta_pct = delta / float(rev)

    if delta_pct <= tol:
        # Close tiny rounding / filing-tag variance (< 1%) so Revenue - COGS == Gross Profit exactly
        return IdentityCheckResult(
            ok=True,
            reconciled_gp=expected_gp,
            delta_pct=delta_pct,
            reconciled=(delta_pct > 1e-6),
        )

    return IdentityCheckResult(
        ok=False,
        reconciled_gp=None,
        delta_pct=delta_pct,
        reconciled=False,
        warning_en=(
            f"Accounting identity mismatch ({delta_pct * 100:.1f}% of revenue): "
            f"Revenue − Cost of Revenue does not match reported Gross Profit. "
            f"Sankey flow suppressed to avoid misleading breakdown."
        ),
        warning_he=(
            f"אי-התאמה חשבונאית ({delta_pct * 100:.1f}% מההכנסות): "
            f"הכנסות פחות עלות ההכנסות אינן תואמות לרווח הגולמי המדווח. "
            f"תרשים ה-Sankey הושהה כדי למנוע הצגת נתון שגוי."
        ),
    )


def normalize_debt_to_equity_ratio(raw_val: Optional[float]) -> Optional[float]:
    """
    Single Debt/Equity normalizer across all views (Tab 3 Financial Health, Compare, Screener).
    Yahoo Finance and Moatlyx's statement fallback both store info['debtToEquity'] in
    percentage points (100 * Total Debt / Stockholders Equity, e.g. 1.30 = 1.30% = 0.013x).
    Always returns the true dimensionless ratio (Debt / Equity).
    """
    if raw_val is None:
        return None
    try:
        v = float(raw_val)
        if not np.isfinite(v) or v < 0:
            return None
        return v / 100.0
    except Exception:
        return None


def format_debt_to_equity(raw_val: Optional[float]) -> Tuple[str, Optional[float]]:
    """Format Debt/Equity in ONE consistent declared ratio scale (e.g. '0.01x')."""
    ratio = normalize_debt_to_equity_ratio(raw_val)
    if ratio is None:
        return "N/A", None
    return f"{ratio:.2f}x", ratio
