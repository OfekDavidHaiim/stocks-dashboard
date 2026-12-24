"""
formatting.py — Single source of truth for formatting every financial number shown in Moatlyx UI.
Guarantees:
  - Missing / NaN / infinite values ALWAYS render as "N/A" (never 0, 0.0, or $0.00).
  - Consistent rounding (2 decimals by default; never raw 16-digit floats).
  - Fractions vs percentages handled explicitly.
"""
import math

_CURRENCY_SYMBOLS = {
    "USD": "$",
    "ILS": "₪",
    "EUR": "€",
    "GBP": "£",
    "JPY": "¥",
    "CNY": "¥",
    "CNH": "¥",
    "TWD": "NT$",
    "HKD": "HK$",
    "CAD": "C$",
    "CHF": "CHF ",
    "DKK": "kr ",
    "SEK": "kr ",
    "NOK": "kr ",
    "AUD": "A$",
    "KRW": "₩",
    "INR": "₹",
    "BRL": "R$",
}


def is_missing(v) -> bool:
    if v is None:
        return True
    try:
        fv = float(v)
        return math.isnan(fv) or math.isinf(fv)
    except Exception:
        return True


def currency_symbol(currency: str = "USD") -> str:
    c = (currency or "USD").strip().upper()
    return _CURRENCY_SYMBOLS.get(c, f"{c} ")


def fmt_money(v, currency: str = "USD", digits: int = 2, show_code_if_non_usd: bool = False) -> str:
    """Format large monetary amounts with T/B/M/K suffixes and currency symbol."""
    if is_missing(v):
        return "N/A"
    fv = float(v)
    c = (currency or "USD").strip().upper()
    sign_prefix = "-" if fv < 0 else ""
    av = abs(fv)
    sym = currency_symbol(c)
    code_tail = f" ({c})" if (show_code_if_non_usd and c != "USD") else ""
    for suffix, scale in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if av >= scale:
            return f"{sign_prefix}{sym}{av / scale:,.{digits}f}{suffix}{code_tail}"
    return f"{sign_prefix}{sym}{av:,.{digits}f}{code_tail}"


def fmt_price(v, currency: str = "USD", digits: int = 2) -> str:
    """Format per-share price (e.g. $457.89). Returns N/A for missing or <= 0."""
    if is_missing(v):
        return "N/A"
    fv = float(v)
    if fv <= 0:
        return "N/A"
    sym = currency_symbol(currency)
    return f"{sym}{fv:,.{digits}f}"


def fmt_pct(v, digits: int = 2, signed: bool = False) -> str:
    """Format a FRACTION (0.1179 -> '11.79%'). Never pass an already-percent number."""
    if is_missing(v):
        return "N/A"
    fv = float(v) * 100.0
    fmt = f"+.{digits}f" if signed else f".{digits}f"
    return f"{fv:{fmt}}%"


def fmt_pct_already(v, digits: int = 2, signed: bool = False) -> str:
    """Format a value already expressed in percent points (11.79 -> '11.79%')."""
    if is_missing(v):
        return "N/A"
    fv = float(v)
    fmt = f"+.{digits}f" if signed else f".{digits}f"
    return f"{fv:{fmt}}%"


def fmt_ratio(v, digits: int = 2) -> str:
    """Format a valuation multiple / ratio (e.g. 22.45x)."""
    if is_missing(v):
        return "N/A"
    return f"{float(v):.{digits}f}x"


def fmt_num(v, digits: int = 2, signed: bool = False) -> str:
    """Format a plain number with thousands separators and fixed decimals."""
    if is_missing(v):
        return "N/A"
    fv = float(v)
    fmt = f"+,.{digits}f" if signed else f",.{digits}f"
    return f"{fv:{fmt}}"
