"""
freshness.py — Central dataset freshness & live-spot contract for Moatlyx (Stage 3 P0-5).

Core invariants:
  1. Every dataset (Screener cache, Spotlight cards, Ticker Tape, Market Pulse) carries explicit
     `as_of` timestamp and `source`.
  2. Any price or dataset older than `max_age_hours` (default 24h / 1 trading day) displays a clear
     "Stale — as of <date>" badge (never silently presented as live).
  3. Spotlight Top-5 cards refresh live spot prices via a single 0.25s batch TradingView scan
     so NVDA/GOOGL/etc. match the live Ticker Tape, falling back to an explicit stale badge if offline.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import html as _html
from typing import Dict, Optional, Tuple

import requests
import streamlit as st


def parse_as_of(ts_val) -> Optional[datetime]:
    """Parse common cache timestamps ('YYYY-MM-DD HH:MM', ISO-8601, datetime) to UTC datetime."""
    if ts_val is None:
        return None
    if isinstance(ts_val, datetime):
        return ts_val if ts_val.tzinfo else ts_val.replace(tzinfo=timezone.utc)
    s = str(ts_val).strip()
    if not s or s == "?":
        return None
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(s[:19], fmt).replace(tzinfo=timezone.utc)
        except Exception:
            continue
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


@dataclass(frozen=True)
class DatasetFreshness:
    as_of: Optional[datetime]
    source: str
    max_age_hours: float = 24.0
    label: str = ""

    def age_hours(self, now: Optional[datetime] = None) -> Optional[float]:
        if self.as_of is None:
            return None
        ref = now or datetime.now(timezone.utc)
        delta = ref - self.as_of
        return max(0.0, delta.total_seconds() / 3600.0)

    def is_stale(self, now: Optional[datetime] = None) -> bool:
        age = self.age_hours(now)
        if age is None:
            return True
        return age > self.max_age_hours

    def short_date(self) -> str:
        if self.as_of is None:
            return "unknown"
        return self.as_of.strftime("%Y-%m-%d")

    def short_utc(self) -> str:
        if self.as_of is None:
            return "unknown"
        return self.as_of.strftime("%Y-%m-%d %H:%M UTC")

    def format_badge_html(self, lang: str = "en", now: Optional[datetime] = None) -> str:
        """Render a single compact HTML freshness pill (amber if stale, green/slate if fresh)."""
        stale = self.is_stale(now)
        age_h = self.age_hours(now)
        s_src = _html.escape(self.source)
        s_lbl = _html.escape(self.label)
        prefix = f"{s_lbl}: " if s_lbl else ""

        if stale:
            if age_h is not None and age_h >= 48:
                age_txt = f"{int(round(age_h / 24.0))}d old" if lang != "he" else f"לפני {int(round(age_h / 24.0))} ימים"
            elif age_h is not None:
                age_txt = f"{int(round(age_h))}h old" if lang != "he" else f"לפני {int(round(age_h))} שעות"
            else:
                age_txt = "age unknown" if lang != "he" else "גיל לא ידוע"
            dt_txt = self.short_date()
            txt = (
                f"⏰ {prefix}נתונים מיושנים (Stale) — נכון ל-{dt_txt} ({age_txt}) · מקור: {s_src}"
                if lang == "he"
                else f"⏰ {prefix}Stale — as of {dt_txt} ({age_txt}) · Source: {s_src}"
            )
            return (
                '<span class="mlx-freshness-badge" style="display:inline-block;background:rgba(245,158,11,0.16);color:#fbbf24;'
                'border:1px solid rgba(245,158,11,0.45);border-radius:6px;padding:4px 10px;'
                f'font-size:12px;font-weight:700;white-space:normal;max-width:100%;line-height:1.35;box-sizing:border-box;">{txt}</span>'
            )

        dt_txt = self.short_utc()
        txt = (
            f"🟢 {prefix}עדכני — {dt_txt} · מקור: {s_src}"
            if lang == "he"
            else f"🟢 {prefix}Fresh — as of {dt_txt} · Source: {s_src}"
        )
        return (
            '<span class="mlx-freshness-badge" style="display:inline-block;background:rgba(16,185,129,0.14);color:#34d399;'
            'border:1px solid rgba(16,185,129,0.38);border-radius:6px;padding:4px 10px;'
            f'font-size:12px;font-weight:600;white-space:normal;max-width:100%;line-height:1.35;box-sizing:border-box;">{txt}</span>'
        )


@st.cache_data(ttl=300, max_entries=64, show_spinner=False)
def fetch_live_spot_prices_batch(tickers: Tuple[str, ...]) -> Tuple[Dict[str, Tuple[float, Optional[float]]], str]:
    """
    Ultra-fast (~0.25s) single batch TradingView Scanner call returning live spot prices & daily change %
    for a list of US tickers, plus exact UTC timestamp string.
    Returns ({ticker: (price, change_pct)}, as_of_utc_str).
    """
    clean = tuple(sorted({str(t).strip().upper() for t in tickers if t and not str(t).upper().endswith(".TA")}))
    as_of_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if not clean:
        return {}, as_of_str

    tv_syms = [t.replace("-", ".") for t in clean]
    out: Dict[str, Tuple[float, Optional[float]]] = {}
    try:
        resp = requests.post(
            "https://scanner.tradingview.com/america/scan",
            json={
                "filter": [{"left": "name", "operation": "in_range", "right": tv_syms}],
                "columns": ["name", "close", "change"],
                "range": [0, max(len(tv_syms) + 10, 50)],
            },
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=4,
        )
        if resp.status_code == 200:
            sym_map = {t.replace("-", "."): t for t in clean}
            for item in resp.json().get("data", []):
                vals = item.get("d", [])
                if len(vals) >= 2 and vals[0] and vals[1] is not None:
                    raw_nm = str(vals[0]).upper()
                    orig_t = sym_map.get(raw_nm, raw_nm)
                    try:
                        p = float(vals[1])
                        chg = float(vals[2]) if (len(vals) >= 3 and vals[2] is not None) else None
                        if p > 0:
                            out[orig_t] = (p, chg)
                    except Exception:
                        pass
    except Exception:
        pass
    return out, as_of_str
