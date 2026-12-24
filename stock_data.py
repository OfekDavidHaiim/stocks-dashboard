import warnings
import logging

warnings.filterwarnings("ignore", message=".*use_container_width.*")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
logging.getLogger("urllib3").setLevel(logging.CRITICAL)

import os
import re
import json
import concurrent.futures
import streamlit as st
import streamlit.components.v1 as components

_early_icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "moatlyx_icon.png")
st.set_page_config(
    page_title="Moatlyx — Institutional Stock Analytics",
    page_icon=_early_icon_path if os.path.exists(_early_icon_path) else "🏰",
    layout="wide",
)

from transitions import (
    view_key,
    slot_container_key,
    slot_container,
    inject_transition_css,
    skeleton_header_html,
    skeleton_body_html,
    scroll_to_top_once,
    scroll_to_anchor_once,
    build_company_header_html,
    begin_slot_transition,
    commit_slot_key,
)
from mobile_styles import inject_mobile_css
# Inject dark #131722 background + transition shimmer CSS + centralized mobile-first CSS immediately on first frame
inject_transition_css()
inject_mobile_css()

import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import urllib.parse
import requests

from advanced_charts import (
    create_sankey_income_statement,
    create_yoy_growth_bar_chart,
    create_valuation_bands_chart,
    fetch_earnings_surprise_data,
    create_earnings_surprise_chart,
)
from forensic_engine import compute_forensic_analysis, generate_investment_memo_html
from portfolio_xray import render_portfolio_xray
from screener_v2 import render_screener_v2_hub
from market_pulse import render_market_pulse_page, prefetch_market_pulse_data
from formatting import fmt_money, fmt_price, fmt_pct, fmt_pct_already, fmt_ratio, fmt_num
from money import (
    Money,
    StatementCurrencyContext,
    convert_statement_df,
    format_currency_banner,
    normalize_debt_to_equity_ratio,
)
from periods import (
    PeriodKind,
    PeriodValue,
    compute_documented_cagr,
    compute_ltm_from_quarters,
    generate_future_quarters,
    generate_future_years,
    latest_reported_quarter,
    parse_quarter_label,
    validate_year1_vs_ltm,
)
from metrics_registry import (
    DCF_GROWTH_CAP_PCT,
    PROJECTION_GROWTH_CAP_PCT,
    METRICS,
    TM_ACCURATE_MAX_ERR_PCT,
    TM_ROUGH_MAX_ERR_PCT,
    compute_margin_of_safety,
    compute_upside_to_fair_value,
    describe_extreme_mos,
    format_dcf_cap_notice,
    time_machine_verdict,
    time_machine_accuracy_summary,
)
from freshness import (
    DatasetFreshness,
    parse_as_of,
    fetch_live_spot_prices_batch,
)
from empty_state import render_empty_state, render_error_state
from sanity import (
    sanity as _sanity_check,
    infer_growth_metric_for_column as _infer_sanity_metric,
    filter_series_sanity as _filter_series_sanity,
)

IS_CLOUD_MODE = bool(os.environ.get("RENDER") or os.environ.get("MOATLYX_CLOUD"))
WATCHLISTS_FILE = "watchlists.json"


@st.cache_resource
def _get_shared_http_session() -> requests.Session:
    """Shared HTTP Keep-Alive connection pool across all sessions (avoids repeated TLS handshakes)."""
    from requests.adapters import HTTPAdapter
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=20, pool_maxsize=20)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    })
    return s


def _downsample_df(df: pd.DataFrame, max_points: int = 550) -> pd.DataFrame:
    """Downsample long daily time series for fast Plotly rendering while preserving first/last points."""
    if df is None or len(df) <= max_points:
        return df
    step = max(1, len(df) // max_points)
    sliced = df.iloc[::step]
    if sliced.index[-1] != df.index[-1]:
        sliced = pd.concat([sliced, df.iloc[[-1]]])
    return sliced

def load_watchlists():
    default_watchlists = {
        "Main Watchlist": [{"title": "General", "tickers": ['MSFT', 'SPOT', 'MELI', 'SOFI', 'SHAK', 'CELH', 'CRM', 'ADBE', 'V', 'NKE', 'ORCL', 'AUDC']}],
        "Semiconductors": [{"title": "General", "tickers": ['NVDA', 'AMD', 'TSM', 'ASML', 'AVGO', 'INTC']}],
        "Finance": [{"title": "General", "tickers": ['JPM', 'BAC', 'MS', 'GS', 'V', 'MA']}]
    }
    if IS_CLOUD_MODE or not os.path.exists(WATCHLISTS_FILE):
        return default_watchlists
    try:
        with open(WATCHLISTS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            cleaned_data = {}
            for name, content in data.items():
                if isinstance(content, list):
                    # Check if it is the new format (list of dicts with title & tickers)
                    # or the old format (list of strings)
                    is_new_format = True
                    for item in content:
                        if not isinstance(item, dict) or "title" not in item or "tickers" not in item:
                            is_new_format = False
                            break
                    
                    if is_new_format:
                        sections = []
                        for section in content:
                            cleaned_tickers = [str(t).upper().strip() for t in section.get("tickers", []) if t]
                            sections.append({
                                "title": str(section.get("title", "General")),
                                "tickers": cleaned_tickers
                            })
                        cleaned_data[str(name)] = sections
                    else:
                        # Old format: flat list of tickers
                        cleaned_tickers = [str(t).upper().strip() for t in content if t]
                        cleaned_data[str(name)] = [{"title": "General", "tickers": cleaned_tickers}]
                else:
                    cleaned_data[str(name)] = [{"title": "General", "tickers": []}]
            return cleaned_data if cleaned_data else default_watchlists
        return default_watchlists
    except Exception:
        return default_watchlists

def save_watchlists(watchlists_dict):
    if IS_CLOUD_MODE:
        return
    try:
        with open(WATCHLISTS_FILE, "w", encoding="utf-8") as f:
            json.dump(watchlists_dict, f, ensure_ascii=False, indent=4)
    except Exception:
        pass


# --- Portfolio Management Helpers ---
PORTFOLIO_FILE = "portfolio.json"

def load_portfolio():
    if IS_CLOUD_MODE:
        return {
            "My Portfolio": [
                {"id": "demo_1", "symbol": "MSFT", "currency": "USD", "buys": [{"p": 385.0, "q": 10.0}], "sells": [], "currentPrice": 420.0, "prevClosePrice": 420.0, "locked": False},
                {"id": "demo_2", "symbol": "NVDA", "currency": "USD", "buys": [{"p": 110.0, "q": 30.0}], "sells": [], "currentPrice": 135.0, "prevClosePrice": 135.0, "locked": False},
                {"id": "demo_3", "symbol": "V", "currency": "USD", "buys": [{"p": 275.0, "q": 12.0}], "sells": [], "currentPrice": 310.0, "prevClosePrice": 310.0, "locked": False},
            ]
        }
    default_portfolio = {
        "Discount": [
            {
                "id": "1",
                "symbol": "NVDA",
                "currency": "USD",
                "buys": [{"p": 102.98, "q": 52.0}],
                "sells": [],
                "currentPrice": 120.0,
                "prevClosePrice": 120.0,
                "locked": False
            }
        ]
    }
    if not os.path.exists(PORTFOLIO_FILE):
        return default_portfolio
    try:
        import random
        with open(PORTFOLIO_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            data = {"Discount": data}
        if isinstance(data, dict):
            if not data:
                return default_portfolio
            for port_name, port_list in data.items():
                if not isinstance(port_list, list):
                    data[port_name] = []
                    continue
                for item in port_list:
                    if "id" not in item:
                        item["id"] = f"{pd.Timestamp.now().timestamp()}_{random.random()}"
                    if "symbol" not in item:
                        item["symbol"] = ""
                    if "currency" not in item:
                        item["currency"] = "USD"
                    if "buys" not in item:
                        item["buys"] = []
                    if "sells" not in item:
                        item["sells"] = []
                    if "currentPrice" not in item:
                        item["currentPrice"] = 0.0
                    elif isinstance(item["currentPrice"], (list, tuple)):
                        item["currentPrice"] = float(item["currentPrice"][0]) if len(item["currentPrice"]) > 0 else 0.0
                    
                    if "prevClosePrice" not in item:
                        item["prevClosePrice"] = item.get("currentPrice", 0.0)
                    elif isinstance(item["prevClosePrice"], (list, tuple)):
                        item["prevClosePrice"] = float(item["prevClosePrice"][0]) if len(item["prevClosePrice"]) > 0 else 0.0
                        
                    if "locked" not in item:
                        item["locked"] = False
            return data
        return default_portfolio
    except Exception:
        return default_portfolio

def save_portfolio(portfolio_data):
    if IS_CLOUD_MODE:
        return
    try:
        with open(PORTFOLIO_FILE, "w", encoding="utf-8") as f:
            json.dump(portfolio_data, f, ensure_ascii=False, indent=4)
    except Exception as e:
        st.error(f"Error saving portfolio: {e}")

def calculate_stock_metrics(stock):
    total_buy_qty = 0.0
    total_buy_cost_raw = 0.0
    for b in stock.get("buys", []):
        qty = float(b.get("q", 0.0))
        price = float(b.get("p", 0.0))
        total_buy_qty += qty
        total_buy_cost_raw += price * qty
        
    cost_factor = 100.0 if stock.get("currency") == "ILS" else 1.0
    
    total_initial_capital = total_buy_cost_raw / cost_factor
    avg_buy_price_raw = (total_buy_cost_raw / total_buy_qty) if total_buy_qty > 0 else 0.0
    
    total_sell_qty = 0.0
    total_sell_revenue_raw = 0.0
    for s in stock.get("sells", []):
        qty = float(s.get("q", 0.0))
        price = float(s.get("p", 0.0))
        total_sell_qty += qty
        total_sell_revenue_raw += price * qty
        
    total_sell_revenue = total_sell_revenue_raw / cost_factor
    remaining_qty = max(0.0, total_buy_qty - total_sell_qty)
    
    realized_pl = total_sell_revenue - ((avg_buy_price_raw / cost_factor) * total_sell_qty)
    curr_price = float(stock.get("currentPrice", 0.0))
    unrealized_pl = ((curr_price - avg_buy_price_raw) / cost_factor) * remaining_qty
    
    current_total_value = (remaining_qty * curr_price) / cost_factor
    remaining_cost_basis = remaining_qty * (avg_buy_price_raw / cost_factor)
    
    return {
        "avg_buy_price": avg_buy_price_raw,
        "realized_pl": realized_pl,
        "unrealized_pl": unrealized_pl,
        "current_total_value": current_total_value,
        "remaining_qty": remaining_qty,
        "remaining_cost_basis": remaining_cost_basis,
        "total_initial_capital": total_initial_capital
    }

def import_portfolio_csv(file_contents):
    import io
    import csv
    import random
    
    text_data = file_contents.decode("utf-8-sig")
    f = io.StringIO(text_data)
    
    first_line = next(f, None)
    if not first_line:
        return []
    delimiter = ";" if ";" in first_line else ","
    f.seek(0)
    
    reader = csv.reader(f, delimiter=delimiter)
    headers = [h.strip().replace('"', '') for h in next(reader, [])]
    
    col_map = {
        "symbol": -1,
        "price": -1,
        "qty": -1,
        "type": -1,
        "marketPrice": -1,
        "locked": -1,
        "currency": -1
    }
    
    for idx, h in enumerate(headers):
        h_lower = h.lower()
        if "מנייה" in h_lower or "symbol" in h_lower:
            col_map["symbol"] = idx
        elif "מחיר" in h_lower and "שוק" not in h_lower:
            col_map["price"] = idx
        elif "כמות" in h_lower or "quantity" in h_lower or "qty" in h_lower:
            col_map["qty"] = idx
        elif "סוג" in h_lower or "type" in h_lower:
            col_map["type"] = idx
        elif "מחיר שוק" in h_lower or "market" in h_lower or "current" in h_lower:
            col_map["marketPrice"] = idx
        elif "נעול" in h_lower or "locked" in h_lower:
            col_map["locked"] = idx
        elif "מטבע" in h_lower or "currency" in h_lower:
            col_map["currency"] = idx
            
    if col_map["symbol"] == -1: col_map["symbol"] = 0
    if col_map["price"] == -1: col_map["price"] = 1
    if col_map["qty"] == -1: col_map["qty"] = 2
    if col_map["type"] == -1: col_map["type"] = 3
    if col_map["marketPrice"] == -1: col_map["marketPrice"] = 4
    if col_map["locked"] == -1: col_map["locked"] = 5
    if col_map["currency"] == -1: col_map["currency"] = 6
    
    imported_data = {}
    for idx, row in enumerate(reader):
        if not row or len(row) < 3:
            continue
        try:
            sym = row[col_map["symbol"]].upper().strip()
            if not sym:
                continue
            
            p = float(row[col_map["price"]]) if col_map["price"] < len(row) else 0.0
            q = float(row[col_map["qty"]]) if col_map["qty"] < len(row) else 0.0
            t_type = row[col_map["type"]].upper().strip() if col_map["type"] < len(row) else "BUY"
            mkt_p = float(row[col_map["marketPrice"]]) if col_map["marketPrice"] < len(row) else 0.0
            is_locked = row[col_map["locked"]].upper().strip() == "YES" if col_map["locked"] < len(row) else False
            curr = row[col_map["currency"]].upper().strip() if col_map["currency"] < len(row) else "USD"
            
            if sym not in imported_data:
                imported_data[sym] = {
                    "id": f"{idx}_{pd.Timestamp.now().timestamp()}_{random.random()}",
                    "symbol": sym,
                    "buys": [],
                    "sells": [],
                    "currentPrice": mkt_p,
                    "prevClosePrice": mkt_p,
                    "locked": is_locked,
                    "currency": curr
                }
            
            if t_type == "SELL":
                imported_data[sym]["sells"].append({"p": p, "q": q})
            else:
                imported_data[sym]["buys"].append({"p": p, "q": q})
                
            if mkt_p > 0:
                imported_data[sym]["currentPrice"] = mkt_p
                imported_data[sym]["prevClosePrice"] = mkt_p
        except Exception:
            continue
            
    stocks_list = list(imported_data.values())
    for s in stocks_list:
        metrics = calculate_stock_metrics(s)
        s["_sort_qty"] = metrics["remaining_qty"]
        
    stocks_list.sort(key=lambda x: x["_sort_qty"] > 0, reverse=True)
    for s in stocks_list:
        if "_sort_qty" in s:
            del s["_sort_qty"]
            
    return stocks_list

def export_portfolio_csv(portfolio_data):
    import io
    import csv
    
    output = io.StringIO()
    output.write('\uFEFF')
    writer = csv.writer(output, delimiter=',')
    
    writer.writerow(["מנייה", "מחיר", "כמות", "סוג", "מחיר שוק", "נעול", "מטבע"])
    for s in portfolio_data:
        sym = s.get("symbol", "")
        mkt_p = s.get("currentPrice", 0.0)
        locked_str = "YES" if s.get("locked") else "NO"
        curr = s.get("currency", "USD")
        
        for b in s.get("buys", []):
            writer.writerow([sym, b.get("p", 0.0), b.get("q", 0.0), "BUY", mkt_p, locked_str, curr])
        for sl in s.get("sells", []):
            writer.writerow([sym, sl.get("p", 0.0), sl.get("q", 0.0), "SELL", mkt_p, locked_str, curr])
            
    return output.getvalue().encode("utf-8")

def get_portfolio_live_price(ticker_symbol: str, currency: str):
    try:
        stock = yf.Ticker(ticker_symbol)
        hist = stock.history(period="2d")
        if not hist.empty:
            price = float(hist['Close'].iloc[-1])
            prev_close = float(hist['Close'].iloc[-2]) if len(hist) >= 2 else price
            return price, prev_close
    except Exception:
        pass
    return None, None

def get_usd_ils_rate():
    try:
        stock = yf.Ticker("USDILS=X")
        hist = stock.history(period="2d")
        if not hist.empty:
            price = hist['Close'].iloc[-1]
            return float(price)
    except Exception:
        pass
    return 3.70

# --- Internationalization ---
from translations import TRANSLATIONS

CURRENCY_SYMBOLS = {
    "USD": "$",
    "ILS": "₪",
    "ILA": "₪",
    "EUR": "€",
    "GBP": "£",
    "GBp": "£",
    "GBX": "£",
    "CNY": "¥",
    "CNH": "¥",
    "JPY": "¥",
    "TWD": "NT$",
    "DKK": "kr",
    "SEK": "kr",
    "NOK": "kr",
    "CHF": "CHF ",
    "CAD": "C$",
    "AUD": "A$",
    "HKD": "HK$",
    "KRW": "₩",
    "INR": "₹",
}

_DYNAMIC_CURRENCY_TR_KEYS = {
    "target_price_fv",
    "intrinsic_value_pv",
    "historical_stock_price",
    "backtest_target_intrinsic",
    "historic_price_undervalued_info",
    "historic_price_overvalued_info",
}

def _norm_currency_code(code: str) -> str:
    if not code:
        return "USD"
    c = str(code).strip()
    if c == "ILA":
        return "ILS"
    if c in ("GBp", "GBX"):
        return "GBP"
    if c == "ZAc":
        return "ZAR"
    if c == "CNH":
        return "CNY"
    return c.upper()

def currency_symbol_for(code: str) -> str:
    if not code:
        return "$"
    c = str(code).strip()
    return CURRENCY_SYMBOLS.get(c) or CURRENCY_SYMBOLS.get(_norm_currency_code(c), f"{_norm_currency_code(c)} ")

def _get_effective_shares(info: dict) -> float:
    if not info:
        return 1.0
    for key in ("impliedSharesOutstanding", "sharesOutstanding"):
        val = info.get(key)
        if val is not None and not pd.isna(val):
            try:
                fval = float(val)
                if fval > 0:
                    return fval
            except Exception:
                pass
    return 1.0

def cs() -> str:
    """Get dynamic currency symbol based on current stock currency."""
    return st.session_state.get("currency_symbol", "$")

def tr(key: str) -> str:
    """Translate UI string based on selected language and handle dynamic currency symbols."""
    lang = st.session_state.get("language", "en")
    val = TRANSLATIONS.get(lang, {}).get(key, key)
    symbol = cs()
    if symbol != "$" and isinstance(val, str) and key in _DYNAMIC_CURRENCY_TR_KEYS:
        val = val.replace("$", symbol)
    return val

@st.cache_data
def translate_text(text: str, sl: str = "en", tl: str = "he") -> str:
    """Translates dynamic text like company description using Google Translate API."""
    if not text or text.strip() == "":
        return text
    if sl == tl:
        return text
    try:
        # Split text into paragraphs/chunks to avoid URL length limits
        paragraphs = text.split("\n")
        translated_paragraphs = []
        for para in paragraphs:
            para = para.strip()
            if not para:
                translated_paragraphs.append("")
                continue
            # Google Translate free endpoint
            encoded_text = urllib.parse.quote(para)
            url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl={sl}&tl={tl}&dt=t&q={encoded_text}"
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                result = response.json()
                translated_segments = []
                for segment in result[0]:
                    if segment[0]:
                        translated_segments.append(segment[0])
                translated_paragraphs.append("".join(translated_segments))
            else:
                translated_paragraphs.append(para)
        return "\n".join(translated_paragraphs)
    except Exception:
        return text

def get_label(label_en: str) -> str:
    """Helper to dynamically translate label to Hebrew if active."""
    return translate_text(label_en) if st.session_state.get("language", "en") == "he" else label_en

# --- Session State Initialization ---
if 'watchlists' not in st.session_state:
    st.session_state.watchlists = load_watchlists()

if 'active_watchlist' not in st.session_state:
    st.session_state.active_watchlist = list(st.session_state.watchlists.keys())[0]

# Maintain reference list for read functions
st.session_state.watchlist = st.session_state.watchlists.get(st.session_state.active_watchlist, [])

if 'selected_ticker' not in st.session_state:
    st.session_state.selected_ticker = 'MSFT'

if 'page_selector' not in st.session_state:
    st.session_state.page_selector = "Dashboard"

if '_saved_dash_tab' not in st.session_state:
    st.session_state._saved_dash_tab = "tab1"

# --- URL Query Params Routing (?page=Dashboard&ticker=TSLA&section=tab4) ---
_PAGE_PARAM_MAP = {
    "market pulse": "Market Pulse",
    "market_pulse": "Market Pulse",
    "pulse": "Market Pulse",
    "dashboard": "Dashboard",
    "dash": "Dashboard",
    "compare": "Compare",
    "compare stocks": "Compare",
    "watchlist": "Watchlist",
    "portfolio": "Portfolio",
    "portfolio tracker": "Portfolio",
    "screener": "Screener",
}
_SECTION_PARAM_MAP = {
    "tab1": "tab1", "price": "tab1",
    "tab2": "tab2", "financials": "tab2", "statements": "tab2",
    "tab3": "tab3", "health": "tab3", "forensic": "tab3",
    "tab4": "tab4", "valuation": "tab4", "valuations": "tab4",
    "tab5": "tab5", "timemachine": "tab5", "time_machine": "tab5",
    "tab6": "tab6", "news": "tab6", "sentiment": "tab6",
    "tab7": "tab7", "dividends": "tab7",
    "tab8": "tab8", "insider": "tab8", "ownership": "tab8",
    "tab9": "tab9", "projections": "tab9",
}

def _sync_query_params():
    """Keep browser URL query params synced with active view, ticker, Compare pair (t1/t2), and Dashboard section."""
    try:
        page = str(st.session_state.get("page_selector", "Dashboard"))
        desired = {
            "page": page,
            "ticker": str(st.session_state.get("selected_ticker", "MSFT")),
        }
        if page == "Dashboard":
            desired["section"] = str(st.session_state.get("_saved_dash_tab", "tab1"))
        elif page == "Compare":
            c_t1 = str(st.session_state.get("_compare_t1_val") or st.session_state.get("compare_t1") or desired["ticker"]).strip().upper()
            c_t2 = str(st.session_state.get("_compare_t2_val") or st.session_state.get("compare_t2") or ("AAPL" if c_t1 != "AAPL" else "NVDA")).strip().upper()
            if c_t1:
                desired["t1"] = c_t1
            if c_t2:
                desired["t2"] = c_t2
        for _qk, _qv in desired.items():
            if st.query_params.get(_qk) != _qv:
                st.query_params[_qk] = _qv
        if page != "Dashboard" and "section" in st.query_params:
            del st.query_params["section"]
        if page != "Compare":
            for _ck in ("t1", "t2"):
                if _ck in st.query_params:
                    del st.query_params[_ck]
    except Exception:
        pass

if "_qp_initialized" not in st.session_state:
    try:
        _qp_page = str(st.query_params.get("page", "") or "").strip().lower()
        if _qp_page in _PAGE_PARAM_MAP:
            st.session_state.page_selector = _PAGE_PARAM_MAP[_qp_page]
        _qp_ticker = str(st.query_params.get("ticker", "") or "").strip().upper()
        if _qp_ticker and re.match(r"^[A-Z0-9.\-\^]{1,12}$", _qp_ticker):
            st.session_state.selected_ticker = _qp_ticker
        _qp_sec = str(st.query_params.get("section", "") or "").strip().lower()
        if _qp_sec in _SECTION_PARAM_MAP:
            st.session_state._saved_dash_tab = _SECTION_PARAM_MAP[_qp_sec]
            st.session_state.dashboard_active_tab = _SECTION_PARAM_MAP[_qp_sec]
        _qp_t1 = str(st.query_params.get("t1", "") or "").strip().upper()
        _qp_t2 = str(st.query_params.get("t2", "") or "").strip().upper()
        if _qp_t1 and re.match(r"^[A-Z0-9.\-\^]{1,12}$", _qp_t1):
            st.session_state._compare_t1_val = _qp_t1
            st.session_state.compare_t1 = _qp_t1
        if _qp_t2 and re.match(r"^[A-Z0-9.\-\^]{1,12}$", _qp_t2):
            st.session_state._compare_t2_val = _qp_t2
            st.session_state.compare_t2 = _qp_t2
    except Exception:
        pass
    st.session_state._qp_initialized = True

# --- Language / Country selection ---
if "country" not in st.session_state:
    st.session_state.country = "USA"

if "currency_symbol" not in st.session_state:
    st.session_state.currency_symbol = "$"

def _get_moatlyx_asset_path(filename: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", filename)


@st.cache_data(show_spinner=False)
def _load_moatlyx_asset_b64(filename: str) -> str:
    import base64 as _b64
    path = _get_moatlyx_asset_path(filename)
    if os.path.exists(path):
        try:
            with open(path, "rb") as _f:
                return _b64.b64encode(_f.read()).decode("ascii")
        except Exception:
            return ""
    return ""


# --- Sidebar Top Brand Header (above Country selector) ---
# Inline base64 for the tiny 12KB brand icon so it renders instantaneously on frame 0 (never an empty square while loading!)
_b64_logo = _load_moatlyx_asset_b64("moatlyx_icon.png")
_static_icon_exists = os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "moatlyx_icon.png"))
_sidebar_icon_src = f"data:image/png;base64,{_b64_logo}" if _b64_logo else ("/app/static/moatlyx_icon.png" if _static_icon_exists else "")
if _sidebar_icon_src:
    st.sidebar.markdown(
        (
            '<div dir="ltr" style="display:flex;align-items:center;gap:12px;padding:4px 2px 14px 2px;'
            'margin-top:-18px;margin-bottom:14px;border-bottom:1px solid rgba(148,163,184,0.18);">'
            '<div class="mlx-logo-box" style="width:48px;height:48px;min-width:48px;min-height:48px;">'
            f'<img src="{_sidebar_icon_src}" alt="Moatlyx" width="48" height="48" '
            'style="width:48px;height:48px;object-fit:cover;display:block;" /></div>'
            '<div style="display:flex;flex-direction:column;justify-content:center;text-align:left;">'
            '<div style="font-family:Outfit,sans-serif;font-size:19px;font-weight:800;color:#f8fafc;letter-spacing:1.6px;line-height:1.15;">MOATLYX</div>'
            '<div style="font-family:Outfit,sans-serif;font-size:9.5px;font-weight:600;color:#94a3b8;letter-spacing:0.7px;text-transform:uppercase;margin-top:3px;line-height:1.25;">SEE THE MOAT. OWN THE VALUE.</div>'
            '</div></div>'
        ),
        unsafe_allow_html=True,
    )
else:
    st.sidebar.markdown("### 🏰 **MOATLYX**\n*SEE THE MOAT. OWN THE VALUE.*")

country_options = [tr("usa"), tr("israel")]
country_index = 0 if st.session_state.country == "USA" else 1
selected_country_label = st.sidebar.selectbox(tr("select_country"), country_options, index=country_index)

new_country = "USA" if selected_country_label == tr("usa") else "Israel"
if new_country != st.session_state.country:
    st.session_state.country = new_country
    st.session_state.language = "en" if new_country == "USA" else "he"
    st.session_state.selected_ticker = "MSFT" if new_country == "USA" else "NICE.TA"
    st.session_state.currency_symbol = "$" if new_country == "USA" else "₪"
    st.rerun()

st.session_state.language = "en" if st.session_state.country == "USA" else "he"

# --- Global Premium Styling & Typography Injection ---
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Rubik:wght@300;400;500;600;700&display=swap');
        
        /* Global TradingView Dark Theme styling */
        html, body, [data-testid="stAppViewContainer"], .main {
            background-color: #131722 !important;
            color: #d1d4dc !important;
            font-family: 'Outfit', 'Rubik', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
        }
        
        /* Sidebar styling — NEVER use `*` wildcard with font-family so Material Symbols icons (open & collapsed) and expander chevrons render cleanly */
        section[data-testid="stSidebar"] {
            background-color: #1c2030 !important;
            border-right: 1px solid #2a2e39 !important;
        }
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] h4,
        section[data-testid="stSidebar"] .stMarkdown {
            color: #d1d4dc !important;
            font-family: 'Outfit', 'Rubik', sans-serif !important;
        }
        [data-testid="stIconMaterial"],
        [data-testid="stExpanderToggleIcon"] {
            font-family: 'Material Symbols Rounded' !important;
            font-feature-settings: 'liga' 1 !important;
            -webkit-font-feature-settings: 'liga' 1 !important;
        }
        
        /* Headers */
        h1, h2, h3, h4, h5, h6 {
            color: #ffffff !important;
            font-family: 'Outfit', 'Rubik', sans-serif !important;
            font-weight: 600 !important;
        }
        
        /* Inputs & Selectboxes */
        input, select, textarea, div[data-baseweb="input"], div[data-baseweb="select"], .stSelectbox, .stTextInput {
            background-color: #1c2030 !important;
            color: #ffffff !important;
        }
        
        /* Styled sub-elements of selects & inputs */
        div[role="listbox"], div[role="option"], ul {
            background-color: #1c2030 !important;
            color: #ffffff !important;
            border: 1px solid #2a2e39 !important;
        }
        
        /* Buttons */
        div.stButton > button {
            background-color: #2962ff !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            font-family: 'Outfit', 'Rubik', sans-serif !important;
            transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
        }
        div.stButton > button:hover {
            background-color: #1e4bd8 !important;
            color: #ffffff !important;
            transform: translateY(-1px) !important;
            box-shadow: 0 4px 12px rgba(41, 98, 255, 0.3) !important;
        }
        
        /* Expanders */
        div[data-testid="stExpander"] {
            background-color: #1c2030 !important;
            border: 1px solid #2a2e39 !important;
            border-radius: 8px !important;
        }
        
        /* Tabs navigation */
        button[data-testid="stTabBarTab"] {
            color: #848e9c !important;
            background-color: transparent !important;
            border: none !important;
            font-weight: 500 !important;
            font-family: 'Outfit', 'Rubik', sans-serif !important;
            transition: all 0.2s ease !important;
        }
        button[data-testid="stTabBarTab"]:hover {
            color: #ffffff !important;
        }
        button[data-testid="stTabBarTab"][aria-selected="true"] {
            color: #2962ff !important;
            border-bottom: 2px solid #2962ff !important;
        }
        
        /* Metric cards */
        div[data-testid="metric-container"] {
            background-color: #1c2030 !important;
            border: 1px solid #2a2e39 !important;
            border-radius: 8px !important;
            padding: 15px !important;
            box-shadow: 0 4px 10px rgba(0, 0, 0, 0.3) !important;
        }
        div[data-testid="metric-container"] [data-testid="stMetricValue"] {
            color: #ffffff !important;
            font-weight: 700 !important;
        }
        div[data-testid="metric-container"] [data-testid="stMetricLabel"] {
            color: #848e9c !important;
        }
        
        /* Horizontal Rule */
        hr {
            border-top: 1px solid #2a2e39 !important;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# --- RTL Styling Injection if Hebrew is Selected ---
if st.session_state.language == "he":
    st.markdown(
        """
        <style>
            [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
                direction: rtl !important;
                text-align: right !important;
            }
            .stMarkdown, .stText, .stTitle, .stHeader, .stSubheader, p, h1, h2, h3, h4, h5, h6, span, label, div {
                text-align: right !important;
            }
            .stRadio > label, .stSelectbox > label, .stSlider > label {
                text-align: right !important;
                display: block;
            }
            /* Correct column visual ordering in RTL */
            [data-testid="stHorizontalBlock"] {
                flex-direction: row-reverse !important;
            }
            [data-testid="column"] {
                direction: rtl !important;
                text-align: right !important;
            }
            /* Adjust sidebar options */
            [data-testid="stSidebarNav"] {
                direction: rtl !important;
            }
            /* Adjust tabs alignment in RTL */
            [data-testid="stTabBar"] {
                direction: rtl !important;
            }
        </style>
        """,
        unsafe_allow_html=True
    )


# --- TradingView Plotly Custom Styling & Monkeypatch ---
if not hasattr(st, "_orig_plotly_chart"):
    st._orig_plotly_chart = st.plotly_chart


# ============================================================
# SECTOR SENTIMENT INTELLIGENCE
# ============================================================
# ──────────────────────────────────────────────────────────────────────────────
# INDUSTRY-LEVEL ETF MAP (checked FIRST — most precise)
# Keys match yfinance `info.get('industry')` strings exactly
# ──────────────────────────────────────────────────────────────────────────────
INDUSTRY_ETF_MAP = {
    # ── Software ──────────────────────────────────────────────────────────────
    "Software - Application":            ("IGV",  "iShares Expanded Tech-Software ETF"),
    "Software - Infrastructure":         ("IGV",  "iShares Expanded Tech-Software ETF"),
    "Information Technology Services":   ("IGV",  "iShares Expanded Tech-Software ETF"),
    "Software": ("IGV", "iShares Expanded Tech-Software ETF"),
    # ── Semiconductors ────────────────────────────────────────────────────────
    "Semiconductors":                    ("SOXX", "iShares Semiconductor ETF"),
    "Semiconductor Equipment & Materials": ("SOXX", "iShares Semiconductor ETF"),
    # ── Consumer Electronics & Hardware ───────────────────────────────────────
    "Consumer Electronics":              ("XLK",  "Technology Select Sector SPDR"),
    "Electronic Components":             ("XLK",  "Technology Select Sector SPDR"),
    "Computer Hardware":                 ("XLK",  "Technology Select Sector SPDR"),
    "Scientific & Technical Instruments":("XLK",  "Technology Select Sector SPDR"),
    # ── Internet / Communication Tech ─────────────────────────────────────────
    "Internet Content & Information":    ("XLC",  "Communication Services SPDR"),
    "Internet Retail":                   ("IBUY", "Amplify Online Retail ETF"),
    "Telecom Services":                  ("XLC",  "Communication Services SPDR"),
    "Entertainment":                     ("XLC",  "Communication Services SPDR"),
    "Electronic Gaming & Multimedia":    ("XLC",  "Communication Services SPDR"),
    # ── Financials ────────────────────────────────────────────────────────────
    "Banks - Diversified":               ("KBE",  "SPDR S&P Bank ETF"),
    "Banks - Regional":                  ("KRE",  "SPDR S&P Regional Banking ETF"),
    "Insurance - Diversified":           ("KIE",  "SPDR S&P Insurance ETF"),
    "Insurance - Life":                  ("KIE",  "SPDR S&P Insurance ETF"),
    "Insurance - Property & Casualty":   ("KIE",  "SPDR S&P Insurance ETF"),
    "Asset Management":                  ("XLF",  "Financial Select Sector SPDR"),
    "Capital Markets":                   ("XLF",  "Financial Select Sector SPDR"),
    "Credit Services":                   ("XLF",  "Financial Select Sector SPDR"),
    "Financial Data & Stock Exchanges":  ("XLF",  "Financial Select Sector SPDR"),
    "Mortgage Finance":                  ("XLF",  "Financial Select Sector SPDR"),
    # ── Healthcare ────────────────────────────────────────────────────────────
    "Biotechnology":                     ("XBI",  "SPDR S&P Biotech ETF"),
    "Drug Manufacturers - General":      ("XPH",  "SPDR S&P Pharmaceuticals ETF"),
    "Drug Manufacturers - Specialty":    ("XPH",  "SPDR S&P Pharmaceuticals ETF"),
    "Medical Devices":                   ("IHI",  "iShares U.S. Medical Devices ETF"),
    "Medical Instruments & Supplies":    ("IHI",  "iShares U.S. Medical Devices ETF"),
    "Diagnostics & Research":            ("XLV",  "Health Care Select Sector SPDR"),
    "Health Information Services":       ("XLV",  "Health Care Select Sector SPDR"),
    "Healthcare Plans":                  ("XLV",  "Health Care Select Sector SPDR"),
    # ── Energy ────────────────────────────────────────────────────────────────
    "Oil & Gas E&P":                     ("XOP",  "SPDR S&P Oil & Gas Exploration ETF"),
    "Oil & Gas Integrated":              ("XLE",  "Energy Select Sector SPDR"),
    "Oil & Gas Midstream":               ("MLPA", "Global X MLP ETF"),
    "Oil & Gas Refining & Marketing":    ("XLE",  "Energy Select Sector SPDR"),
    "Oil & Gas Equipment & Services":    ("OIH",  "VanEck Oil Services ETF"),
    "Uranium":                           ("URA",  "Global X Uranium ETF"),
    # ── Consumer ──────────────────────────────────────────────────────────────
    "Specialty Retail":                  ("XRT",  "SPDR S&P Retail ETF"),
    "Apparel Retail":                    ("XRT",  "SPDR S&P Retail ETF"),
    "Apparel Manufacturing":             ("XRT",  "SPDR S&P Retail ETF"),
    "Auto Manufacturers":                ("CARZ", "First Trust NASDAQ Global Auto ETF"),
    "Auto Parts":                        ("XLY",  "Consumer Discretionary SPDR"),
    "Restaurants":                       ("XLY",  "Consumer Discretionary SPDR"),
    "Leisure":                           ("XLY",  "Consumer Discretionary SPDR"),
    "Gambling":                          ("XLY",  "Consumer Discretionary SPDR"),
    "Travel Services":                   ("AWAY", "ETFMG Travel Tech ETF"),
    "Airlines":                          ("JETS", "U.S. Global Jets ETF"),
    "Lodging":                           ("XLY",  "Consumer Discretionary SPDR"),
    "Beverages - Non-Alcoholic":         ("XLP",  "Consumer Staples SPDR"),
    "Beverages - Alcoholic":             ("XLP",  "Consumer Staples SPDR"),
    "Packaged Foods":                    ("XLP",  "Consumer Staples SPDR"),
    "Grocery Stores":                    ("XLP",  "Consumer Staples SPDR"),
    "Household & Personal Products":     ("XLP",  "Consumer Staples SPDR"),
    "Discount Stores":                   ("XLP",  "Consumer Staples SPDR"),
    # ── Industrials ───────────────────────────────────────────────────────────
    "Aerospace & Defense":               ("ITA",  "iShares U.S. Aerospace & Defense ETF"),
    "Industrial Distribution":           ("XLI",  "Industrial Select Sector SPDR"),
    "Specialty Industrial Machinery":    ("XLI",  "Industrial Select Sector SPDR"),
    "Electrical Equipment & Parts":      ("XLI",  "Industrial Select Sector SPDR"),
    "Engineering & Construction":        ("XLI",  "Industrial Select Sector SPDR"),
    "Railroads":                         ("XTN",  "SPDR S&P Transportation ETF"),
    "Trucking":                          ("XTN",  "SPDR S&P Transportation ETF"),
    "Integrated Freight & Logistics":    ("XTN",  "SPDR S&P Transportation ETF"),
    # ── Materials ─────────────────────────────────────────────────────────────
    "Gold":                              ("GDX",  "VanEck Gold Miners ETF"),
    "Silver":                            ("SIL",  "Global X Silver Miners ETF"),
    "Specialty Chemicals":               ("XLB",  "Materials Select Sector SPDR"),
    "Steel":                             ("SLX",  "VanEck Steel ETF"),
    "Copper":                            ("COPX", "Global X Copper Miners ETF"),
    # ── Real Estate ───────────────────────────────────────────────────────────
    "REIT - Diversified":                ("XLRE", "Real Estate Select Sector SPDR"),
    "REIT - Industrial":                 ("XLRE", "Real Estate Select Sector SPDR"),
    "REIT - Retail":                     ("XLRE", "Real Estate Select Sector SPDR"),
    "REIT - Office":                     ("XLRE", "Real Estate Select Sector SPDR"),
    "REIT - Residential":                ("XLRE", "Real Estate Select Sector SPDR"),
    "REIT - Healthcare Facilities":      ("XLRE", "Real Estate Select Sector SPDR"),
    "Real Estate Services":              ("XLRE", "Real Estate Select Sector SPDR"),
    # ── Utilities ─────────────────────────────────────────────────────────────
    "Utilities - Regulated Electric":    ("XLU",  "Utilities Select Sector SPDR"),
    "Utilities - Regulated Gas":         ("XLU",  "Utilities Select Sector SPDR"),
    "Utilities - Diversified":           ("XLU",  "Utilities Select Sector SPDR"),
}

# ──────────────────────────────────────────────────────────────────────────────
# SECTOR-LEVEL ETF MAP (fallback when no industry match is found)
# ──────────────────────────────────────────────────────────────────────────────
SECTOR_ETF_MAP = {
    "Technology":               ("XLK",  "Technology Select Sector SPDR"),
    "Financial Services":       ("XLF",  "Financial Select Sector SPDR"),
    "Financials":               ("XLF",  "Financial Select Sector SPDR"),
    "Healthcare":               ("XLV",  "Health Care Select Sector SPDR"),
    "Consumer Cyclical":        ("XLY",  "Consumer Discretionary SPDR"),
    "Consumer Defensive":       ("XLP",  "Consumer Staples SPDR"),
    "Industrials":              ("XLI",  "Industrial Select Sector SPDR"),
    "Basic Materials":          ("XLB",  "Materials Select Sector SPDR"),
    "Energy":                   ("XLE",  "Energy Select Sector SPDR"),
    "Real Estate":              ("XLRE", "Real Estate Select Sector SPDR"),
    "Utilities":                ("XLU",  "Utilities Select Sector SPDR"),
    "Communication Services":   ("XLC",  "Communication Services SPDR"),
}

@st.cache_data(ttl=3600)
def get_sector_sentiment_data(ticker_symbol: str, sector: str, industry: str = ""):
    """
    Fetches 3-month performance data for both the stock and its best-fit ETF.
    Industry is checked FIRST (precise match), sector is the fallback.
    Returns a dict with returns, divergence score, and chart-ready DataFrames.
    """
    result = {
        "etf_ticker": None, "etf_name": None,
        "stock_return_3m": None, "etf_return_3m": None,
        "divergence": None, "signal": "neutral",
        "stock_hist": None, "etf_hist": None,
        "stock_return_1m": None, "etf_return_1m": None,
        "stock_return_6m": None, "etf_return_6m": None,
        "stock_vol": None, "etf_vol": None,
        "match_level": "none",  # 'industry' | 'sector' | 'none'
    }

    # 1️⃣ Try industry-level first (most precise)
    etf_info = INDUSTRY_ETF_MAP.get(industry)
    if etf_info:
        result["match_level"] = "industry"
    else:
        # 2️⃣ Fall back to sector-level
        etf_info = SECTOR_ETF_MAP.get(sector)
        if etf_info:
            result["match_level"] = "sector"

    if not etf_info:
        return result

    etf_ticker, etf_name = etf_info
    result["etf_ticker"] = etf_ticker
    result["etf_name"] = etf_name

    try:
        # Fetch 7 months of data to cover 6m, 3m, 1m windows
        end = pd.Timestamp.now()
        start = end - pd.DateOffset(months=7)
        stock_hist = yf.download(ticker_symbol, start=start, end=end, progress=False, auto_adjust=True)
        etf_hist = yf.download(etf_ticker, start=start, end=end, progress=False, auto_adjust=True)

        if stock_hist.empty or etf_hist.empty:
            return result

        # Flatten MultiIndex if present
        if isinstance(stock_hist.columns, pd.MultiIndex):
            stock_hist.columns = stock_hist.columns.get_level_values(0)
        if isinstance(etf_hist.columns, pd.MultiIndex):
            etf_hist.columns = etf_hist.columns.get_level_values(0)

        def pct_return(df, months):
            lookback = end - pd.DateOffset(months=months)
            sub = df[df.index >= lookback]
            if len(sub) < 5:
                return None
            return ((sub["Close"].iloc[-1] / sub["Close"].iloc[0]) - 1) * 100

        result["stock_return_3m"] = pct_return(stock_hist, 3)
        result["etf_return_3m"]   = pct_return(etf_hist, 3)
        result["stock_return_1m"] = pct_return(stock_hist, 1)
        result["etf_return_1m"]   = pct_return(etf_hist, 1)
        result["stock_return_6m"] = pct_return(stock_hist, 6)
        result["etf_return_6m"]   = pct_return(etf_hist, 6)

        if result["stock_return_3m"] is not None and result["etf_return_3m"] is not None:
            result["divergence"] = result["stock_return_3m"] - result["etf_return_3m"]
            if result["divergence"] > 3:
                result["signal"] = "bullish"
            elif result["divergence"] < -3:
                result["signal"] = "bearish"
            else:
                result["signal"] = "neutral"

        # Normalize price series to 100 for comparison chart (use 3M window)
        lookback_3m = end - pd.DateOffset(months=3)
        s_slice = stock_hist[stock_hist.index >= lookback_3m]["Close"]
        e_slice = etf_hist[etf_hist.index >= lookback_3m]["Close"]
        if not s_slice.empty and not e_slice.empty:
            result["stock_hist"] = (s_slice / s_slice.iloc[0]) * 100
            result["etf_hist"]   = (e_slice / e_slice.iloc[0]) * 100

        # Annualized volatility
        def ann_vol(df, months):
            lookback = end - pd.DateOffset(months=months)
            sub = df[df.index >= lookback]["Close"].pct_change().dropna()
            if len(sub) < 10:
                return None
            return sub.std() * (252 ** 0.5) * 100

        result["stock_vol"] = ann_vol(stock_hist, 3)
        result["etf_vol"]   = ann_vol(etf_hist, 3)

    except Exception:
        pass

    return result


@st.cache_data(ttl=3600, max_entries=80, show_spinner=False)
def fetch_stock_news(ticker_symbol: str, limit: int = 8) -> list:
    """
    Fetch recent news articles for any ticker (US & international/.TA) using crumb-free,
    SSL-safe direct HTTP endpoints:
      1. Yahoo Finance Search News API (query2.finance.yahoo.com/v1/finance/search)
      2. Yahoo Finance Direct RSS feed (feeds.finance.yahoo.com/rss/2.0/headline)
      3. yfinance fallback
    Returns list of dicts: {title, publisher, link, pub_date}.
    """
    import xml.etree.ElementTree as ET
    from email.utils import parsedate_to_datetime

    sym = (ticker_symbol or "").strip().upper()
    if not sym:
        return []

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    articles = []
    seen_titles = set()

    # 1. Primary: Direct Yahoo Finance Search News API (crumb-free)
    try:
        url1 = f"https://query2.finance.yahoo.com/v1/finance/search?q={urllib.parse.quote(sym)}&quotesCount=0&newsCount={max(limit, 10)}"
        r1 = requests.get(url1, headers=headers, timeout=4)
        if r1.status_code == 200:
            for item in (r1.json().get("news") or []):
                title = str(item.get("title") or "").strip()
                link = str(item.get("link") or "").strip()
                if not title or not link or title.lower() in seen_titles:
                    continue
                seen_titles.add(title.lower())
                publisher = str(item.get("publisher") or "Yahoo Finance").strip()
                pub_ts = item.get("providerPublishTime")
                try:
                    date_str = pd.to_datetime(pub_ts, unit="s").strftime("%Y-%m-%d %H:%M") if pub_ts else ""
                except Exception:
                    date_str = ""
                articles.append({
                    "title": title,
                    "publisher": publisher,
                    "link": link,
                    "pub_date": date_str,
                })
                if len(articles) >= limit:
                    return articles
    except Exception:
        pass

    # 2. Fallback / Enricher: Direct Yahoo Finance RSS (works great for .TA & international stocks too!)
    if len(articles) < limit:
        try:
            url2 = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={urllib.parse.quote(sym)}&region=US&lang=en-US"
            r2 = requests.get(url2, headers=headers, timeout=4)
            if r2.status_code == 200 and "<item>" in r2.text:
                root = ET.fromstring(r2.content)
                for it in root.findall(".//item"):
                    title = (it.findtext("title") or "").strip()
                    link = (it.findtext("link") or "").strip()
                    if not title or not link or title.lower() in seen_titles:
                        continue
                    seen_titles.add(title.lower())
                    pub_raw = (it.findtext("pubDate") or "").strip()
                    date_str = pub_raw
                    if pub_raw:
                        try:
                            date_str = parsedate_to_datetime(pub_raw).strftime("%Y-%m-%d %H:%M")
                        except Exception:
                            try:
                                date_str = pd.to_datetime(pub_raw).strftime("%Y-%m-%d %H:%M")
                            except Exception:
                                pass
                    src_el = it.find("source")
                    publisher = (src_el.text.strip() if (src_el is not None and src_el.text) else "Yahoo Finance")
                    articles.append({
                        "title": title,
                        "publisher": publisher,
                        "link": link,
                        "pub_date": date_str,
                    })
                    if len(articles) >= limit:
                        break
        except Exception:
            pass

    # 3. Last-resort yfinance fallback (skip in cloud mode where Yahoo blocks datacenter IPs)
    if not articles and not IS_CLOUD_MODE:
        try:
            raw_news = yf.Ticker(sym).news or []
            for item in raw_news[:limit]:
                content = item.get("content", {}) if isinstance(item, dict) else {}
                title = (content.get("title") if content else item.get("title", "")) or ""
                publisher = (content.get("provider", {}).get("displayName") if content else item.get("publisher", "")) or "Yahoo Finance"
                link = (content.get("canonicalUrl", {}).get("url") if content else item.get("link", "")) or ""
                pub_time = (content.get("pubDate") if content else item.get("providerPublishTime", "")) or ""
                try:
                    date_str = pd.to_datetime(pub_time, unit="s").strftime("%Y-%m-%d %H:%M") if isinstance(pub_time, (int, float)) else pd.to_datetime(pub_time).strftime("%Y-%m-%d %H:%M")
                except Exception:
                    date_str = str(pub_time)
                if title and link:
                    articles.append({"title": title, "publisher": publisher, "link": link, "pub_date": date_str})
        except Exception:
            pass

    return articles[:limit]


def create_sector_divergence_chart(stock_hist, etf_hist, ticker_symbol, etf_ticker):
    """Creates a normalized comparison chart of stock vs. sector ETF (base=100)."""
    fig = go.Figure()

    if stock_hist is not None and not stock_hist.empty:
        fig.add_trace(go.Scatter(
            x=stock_hist.index,
            y=stock_hist.values,
            name=ticker_symbol,
            line=dict(color='#2962ff', width=2.5),
            mode='lines'
        ))

    if etf_hist is not None and not etf_hist.empty:
        fig.add_trace(go.Scatter(
            x=etf_hist.index,
            y=etf_hist.values,
            name=f"{etf_ticker} (Sector)",
            line=dict(color='#f59e0b', width=2, dash='dot'),
            mode='lines'
        ))

    # Add baseline
    fig.add_hline(y=100, line_dash="dash", line_color="#444c5e", line_width=1)

    fig.update_layout(
        yaxis_title="Normalized Price (Base = 100)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=40, b=20, l=40, r=20),
        hovermode="x unified",
    )
    return fig


def create_sector_radar_chart(ticker_symbol, etf_ticker, divergence, stock_vol, etf_vol,
                               stock_3m, etf_3m, stock_1m, etf_1m):
    """Creates a radar chart comparing stock vs. sector across multiple dimensions."""
    import math

    def safe_score(val, center=0, scale=20, flip=False):
        if val is None:
            return 50
        score = 50 + (val - center) / scale * 50
        if flip:
            score = 100 - score
        return max(0, min(100, score))

    div_score  = safe_score(divergence, center=0, scale=15)
    mom_3m     = safe_score(stock_3m, center=0, scale=20)
    mom_1m     = safe_score(stock_1m, center=0, scale=10)
    # Lower volatility vs sector is better (flip)
    vol_rel    = 50
    if stock_vol is not None and etf_vol is not None and etf_vol > 0:
        vol_rel = safe_score(etf_vol - stock_vol, center=0, scale=10)  # positive = stock less volatile

    categories = ["Divergence vs Sector", "3M Momentum", "1M Momentum", "Relative Stability", "Divergence vs Sector"]
    values_stock = [div_score, mom_3m, mom_1m, vol_rel, div_score]

    # ETF baseline is always 50 (neutral)
    values_etf = [50, 50, 50, 50, 50]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values_stock,
        theta=categories,
        fill='toself',
        name=ticker_symbol,
        line=dict(color='#2962ff', width=2),
        fillcolor='rgba(41, 98, 255, 0.2)'
    ))
    fig.add_trace(go.Scatterpolar(
        r=values_etf,
        theta=categories,
        fill='toself',
        name=f"{etf_ticker} Sector Baseline",
        line=dict(color='#f59e0b', width=1.5, dash='dot'),
        fillcolor='rgba(245, 158, 11, 0.1)'
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(color='#848e9c', size=9)),
            angularaxis=dict(tickfont=dict(color='#d1d4dc', size=10))
        ),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
        margin=dict(t=30, b=60, l=60, r=60),
    )
    return fig


def apply_tradingview_plotly_style(fig):

    if fig is None:
        return None
    
    bg_color = '#1c2030'
    grid_color = '#2a2e39'
    text_color = '#d1d4dc'
    title_color = '#ffffff'
    
    if hasattr(fig, 'update_layout'):
        fig.update_layout(
            paper_bgcolor=bg_color,
            plot_bgcolor=bg_color,
            font=dict(
                family="'Outfit', 'Rubik', -apple-system, sans-serif",
                color=text_color,
                size=12
            ),
            title_font=dict(
                family="'Outfit', 'Rubik', -apple-system, sans-serif",
                color=title_color,
                size=15
            )
        )
        # Update legend
        fig.update_layout(
            legend=dict(
                bgcolor='rgba(28, 32, 48, 0.8)',
                bordercolor=grid_color,
                borderwidth=1,
                font=dict(color=text_color, size=10)
            )
        )
        
    if hasattr(fig, 'update_xaxes'):
        fig.update_xaxes(
            showgrid=True,
            gridcolor=grid_color,
            linecolor=grid_color,
            zerolinecolor=grid_color,
            title_font=dict(color=text_color, size=11),
            tickfont=dict(color=text_color, size=10)
        )
        
    if hasattr(fig, 'update_yaxes'):
        fig.update_yaxes(
            showgrid=True,
            gridcolor=grid_color,
            linecolor=grid_color,
            zerolinecolor=grid_color,
            title_font=dict(color=text_color, size=11),
            tickfont=dict(color=text_color, size=10)
        )
        
    if hasattr(fig, 'layout'):
        if hasattr(fig.layout, 'annotations') and fig.layout.annotations:
            for ann in fig.layout.annotations:
                if hasattr(ann, 'font') and ann.font:
                    if getattr(ann.font, 'color', None) in ['#4A5568', '#1A365D', 'black', 'rgba(0,0,0,1)', 'rgba(0,0,0,0.8)']:
                        ann.font.color = '#848e9c'
                    ann.font.family = "'Outfit', 'Rubik', sans-serif"
                    
    return fig

def plotly_chart_styled(fig, use_container_width=True, **kwargs):
    styled_fig = apply_tradingview_plotly_style(fig)
    return st._orig_plotly_chart(styled_fig, use_container_width=use_container_width, **kwargs)

st.plotly_chart = plotly_chart_styled

@st.cache_data(ttl=86400)
def get_company_name(ticker_symbol: str) -> str:
    try:
        stock = yf.Ticker(ticker_symbol)
        if stock.info and 'longName' in stock.info:
            return stock.info['longName']
    except Exception:
        pass
    return ticker_symbol

def calculate_technical_consensus(df: pd.DataFrame):
    if df.empty or len(df) < 14:
        return 50.0, tr("hold"), 50.0, 0.0, 0.0, 0.0
        
    close = df['Close']
    current_price = close.iloc[-1]
    
    sma_50 = close.rolling(window=50).mean().iloc[-1] if len(close) >= 50 else current_price
    sma_200 = close.rolling(window=200).mean().iloc[-1] if len(close) >= 200 else current_price
    
    # RSI
    delta = close.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ema_up = up.ewm(com=13, adjust=False).mean()
    ema_down = down.ewm(com=13, adjust=False).mean()
    rs = ema_up / (ema_down + 1e-10)
    rsi_series = 100 - (100 / (1 + rs))
    rsi = rsi_series.iloc[-1]
    
    buy_signals = 0
    sell_signals = 0
    neutral_signals = 0
    
    if rsi < 30:
        buy_signals += 2
    elif rsi < 45:
        buy_signals += 1
    elif rsi > 70:
        sell_signals += 2
    elif rsi > 55:
        sell_signals += 1
    else:
        neutral_signals += 1
        
    if current_price > sma_50:
        buy_signals += 1
    else:
        sell_signals += 1
        
    if current_price > sma_200:
        buy_signals += 1
    else:
        sell_signals += 1
        
    if sma_50 > sma_200:
        buy_signals += 1
    else:
        sell_signals += 1
        
    total_signals = buy_signals + sell_signals + neutral_signals
    if total_signals > 0:
        gauge_value = (buy_signals / total_signals) * 100
    else:
        gauge_value = 50.0
        
    if gauge_value >= 80:
        rec = tr("strong_buy")
    elif gauge_value >= 60:
        rec = tr("buy")
    elif gauge_value >= 40:
        rec = tr("hold")
    elif gauge_value >= 20:
        rec = tr("sell")
    else:
        rec = tr("strong_sell")
        
    return gauge_value, rec, rsi, sma_50, sma_200, current_price

def create_technical_gauge(gauge_value, recommendation):
    title_text = "קונצנזוס טכני" if st.session_state.language == "he" else "Technical Consensus"
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = gauge_value,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': f"<b>{title_text}: {recommendation}</b>", 'font': {'size': 14, 'color': '#ffffff'}},
        gauge = {
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#848e9c", 'tickvals': [10, 30, 50, 70, 90], 'ticktext': [tr("strong_sell"), tr("sell"), tr("hold"), tr("buy"), tr("strong_buy")]},
            'bar': {'color': "#2962ff", 'thickness': 0.25},
            'bgcolor': "#1c2030",
            'borderwidth': 2,
            'bordercolor': "#2a2e39",
            'steps': [
                {'range': [0, 30], 'color': 'rgba(242, 54, 69, 0.15)'},
                {'range': [30, 45], 'color': 'rgba(242, 54, 69, 0.08)'},
                {'range': [45, 55], 'color': 'rgba(132, 142, 156, 0.08)'},
                {'range': [55, 70], 'color': 'rgba(8, 153, 129, 0.08)'},
                {'range': [70, 100], 'color': 'rgba(8, 153, 129, 0.15)'}
            ],
            'threshold': {
                'line': {'color': "#2962ff", 'width': 4},
                'thickness': 0.75,
                'value': gauge_value
            }
        }
    ))
    fig.update_layout(
        paper_bgcolor='#1c2030',
        plot_bgcolor='#1c2030',
        height=280,
        margin=dict(l=30, r=30, t=50, b=20)
    )
    return fig


def render_financial_forecasting_tab(df_fin_a, fin_curr: str = "USD", info: dict = None, df_fin_q=None, ticker_sym: str = ""):
    if df_fin_a is None or df_fin_a.empty:
        st.info("נתוני דוחות פיננסיים שנתיים אינם זמינים עבור מניה זו לצורך חישוב תחזיות." if st.session_state.language == 'he' else "Annual financial statement data is not available for this stock to calculate projections.")
        return

    is_he = (st.session_state.language == "he")
    tkr_key = str(ticker_sym or (info.get("symbol") if info else "") or "TICKER").upper()

    # Exclude incomplete partial YTD year (< 4 quarters) so annual FY history contains ONLY complete fiscal years
    _p_meta_proj = info.get("_partial_year_meta") if info else None
    df_a_work = df_fin_a.copy()
    if _p_meta_proj and _p_meta_proj.get("n_quarters", 4) < 4:
        _p_yr_proj = _p_meta_proj.get("year")
        if _p_yr_proj in df_a_work.index:
            df_a_work = df_a_work[df_a_work.index != _p_yr_proj]

    _fc_proj = _norm_currency_code(fin_curr or "USD")
    df_a_work = _convert_statement_df_to_usd(df_a_work, _fc_proj, is_quarterly=False)
    df_q_work = _convert_statement_df_to_usd(df_fin_q.copy(), _fc_proj, is_quarterly=True) if (df_fin_q is not None and not df_fin_q.empty) else None

    _proj_ctx = df_a_work.attrs.get("currency_context") if isinstance(df_a_work.attrs.get("currency_context"), StatementCurrencyContext) else None
    sym = _proj_ctx.display_symbol if _proj_ctx else "$"

    # Check for columns
    rev_col = 'Total Revenue' if 'Total Revenue' in df_a_work.columns else ('Operating Revenue' if 'Operating Revenue' in df_a_work.columns else None)
    ni_col = 'Net Income' if 'Net Income' in df_a_work.columns else None

    if not rev_col and not ni_col:
        st.info("לא נמצאו עמודות הכנסות או רווח נקי בדוחות השנתיים." if is_he else "No revenue or net income columns found in annual reports.")
        return

    title_text = "תחזית צמיחה פיננסית" if is_he else "Financial Growth Projections"
    st.markdown(f"### 🔮 {title_text}")

    _proj_curr_banner = format_currency_banner(_proj_ctx, lang=st.session_state.language) if _proj_ctx else ""
    if _proj_curr_banner:
        st.markdown(
            f'<div style="background:#162233;border:1px solid #2962ff66;border-left:4px solid #2962ff;'
            f'border-radius:6px;padding:7px 12px;margin-bottom:10px;font-size:12px;color:#e2e8f0;">{_proj_curr_banner}</div>',
            unsafe_allow_html=True,
        )

    # Prepare full annual historical data (up to last 4 complete fiscal years)
    df_sorted = df_a_work.sort_index(ascending=True)
    valid_years = [y for y in df_sorted.index.tolist() if str(y).strip().isdigit()]
    if len(valid_years) < 2:
        st.warning("נדרשת היסטוריה של שנתיים מלאות לפחות כדי לחשב קצב צמיחה." if is_he else "At least 2 full fiscal years of history are required to calculate growth rates.")
        return

    hist_years = valid_years[-4:]
    df_hist = df_sorted.loc[hist_years]
    fy_labels = [f"FY{int(y)}" for y in hist_years]

    # Compute exact 4-quarter LTM (TTM) from actual reported quarterly statements when available
    ltm_rev_pv = compute_ltm_from_quarters(df_q_work, rev_col) if rev_col else None
    ltm_ni_pv = compute_ltm_from_quarters(df_q_work, ni_col) if ni_col else None

    raw_ann_revs = [float(pd.to_numeric(df_hist.loc[y, rev_col], errors="coerce")) if (rev_col and rev_col in df_hist.columns and pd.notna(df_hist.loc[y, rev_col])) else np.nan for y in hist_years]
    raw_ann_nis = [float(pd.to_numeric(df_hist.loc[y, ni_col], errors="coerce")) if (ni_col and ni_col in df_hist.columns and pd.notna(df_hist.loc[y, ni_col])) else np.nan for y in hist_years]

    last_full_fy = int(hist_years[-1])
    last_rev_fy = raw_ann_revs[-1] if (raw_ann_revs and np.isfinite(raw_ann_revs[-1])) else 0.0
    last_ni_fy = raw_ann_nis[-1] if (raw_ann_nis and np.isfinite(raw_ann_nis[-1])) else 0.0

    # Anchor base scale & divisor from full annual / LTM figures
    scale_ref = max(
        abs(last_rev_fy),
        abs(last_ni_fy),
        abs(ltm_rev_pv.value) if ltm_rev_pv else 0.0,
    )
    divisor = 1e9 if scale_ref >= 1e9 else 1e6
    unit_short = "B" if divisor == 1e9 else "M"
    unit_label = ("מיליארד" if divisor == 1e9 else "מיליון") if is_he else ("Billion" if divisor == 1e9 else "Million")

    # Documented default growth rates capped at PROJECTION_GROWTH_CAP_PCT (28%) to match Valuation guardrails
    _proj_cap_dec = PROJECTION_GROWTH_CAP_PCT / 100.0
    def_rev_g, rev_formula_txt, _rev_yoy = compute_documented_cagr(
        raw_ann_revs, fy_labels, divisor=divisor, unit_suffix=unit_short, currency_sym=sym, fallback=0.10, max_cap=_proj_cap_dec
    )
    def_ni_g, ni_formula_txt, _ni_yoy = compute_documented_cagr(
        raw_ann_nis, fy_labels, divisor=divisor, unit_suffix=unit_short, currency_sym=sym, fallback=0.10, max_cap=_proj_cap_dec
    )

    col_c1, col_c2, col_c3 = st.columns(3)
    with col_c1:
        rev_growth_pct = st.slider(
            "קצב צמיחה שנתי חזוי להכנסות (%)" if is_he else "Projected Revenue Annual Growth (%)",
            min_value=-30.0, max_value=40.0,
            value=float(round(def_rev_g * 100.0, 1)),
            step=0.1,
            key=f"proj_rev_growth_{tkr_key}",
        ) / 100.0
    with col_c2:
        ni_growth_pct = st.slider(
            "קצב צמיחה שנתי חזוי לרווח נקי (%)" if is_he else "Projected Net Income Annual Growth (%)",
            min_value=-30.0, max_value=40.0,
            value=float(round(def_ni_g * 100.0, 1)),
            step=0.1,
            key=f"proj_ni_growth_{tkr_key}",
        ) / 100.0
    with col_c3:
        horizon_quarters = st.selectbox(
            "טווח תחזית (רבעונים)" if is_he else "Forecasting Horizon (Quarters)",
            options=[4, 8, 12, 16],
            index=2,
            key=f"proj_horizon_{tkr_key}",
        )

    st.caption(
        f"📐 **Default Growth Formula (capped at +{PROJECTION_GROWTH_CAP_PCT:.0f}% to match Valuation guardrails):**  \n"
        f"• Revenue: `{rev_formula_txt}`  \n"
        f"• Net Income: `{ni_formula_txt}`"
    )

    # Default to Annual (FY Total) so displayed history matches full-year / LTM scale immediately
    view_mode = st.radio(
        "בחר אופן תצוגה:" if is_he else "Select Visualization Mode:",
        options=[
            "שנתי (סך הכל שנתי — FY / TTM)" if is_he else "Annual (Full-Year FY & TTM)",
            "רבעוני (רבעונים מדווחים + תחזית עתידית)" if is_he else "Quarterly (Reported Quarters + Future Forecast)",
        ],
        index=0,
        horizontal=True,
        key=f"proj_view_mode_{tkr_key}",
    )
    is_quarterly_mode = ("רבעוני" in view_mode) or ("Quarterly" in view_mode)

    # Build typed PeriodValue lists for History & Future Forecast (strictly AFTER latest reported period!)
    hist_periods: list[PeriodValue] = []
    hist_ni_map: dict[str, float] = {}
    forecast_periods: list[PeriodValue] = []
    forecast_ni_map: dict[str, float] = {}

    last_rep_y, last_rep_q, last_rep_lbl = latest_reported_quarter(df_q_work, df_a_work)

    # Always compute canonical annual anchor (shared identically by Projections & Manual Valuation Calculator)
    base_rev_ann = ltm_rev_pv.value if (ltm_rev_pv and ltm_rev_pv.value > 0) else last_rev_fy
    base_ni_ann = ltm_ni_pv.value if (ltm_ni_pv is not None) else last_ni_fy
    cur_yr_in_prog = last_full_fy + 1
    _has_partial_cur = bool(ltm_rev_pv and last_rep_y == cur_yr_in_prog and last_rep_q < 4)
    if _has_partial_cur:
        rem_frac = (4 - last_rep_q) / 4.0
        fy_cur_rev = base_rev_ann * ((1.0 + rev_growth_pct) ** rem_frac)
        fy_cur_ni = base_ni_ann * ((1.0 + ni_growth_pct) ** rem_frac)
    else:
        fy_cur_rev = base_rev_ann
        fy_cur_ni = base_ni_ann

    if not is_quarterly_mode:
        # ANNUAL MODE: Full FY20XX actuals + continuous current/in-progress year (e.g. FY2026 Est, NEVER skipped!) + future FY(Est)
        for y, lbl, rv, nv in zip(hist_years, fy_labels, raw_ann_revs, raw_ann_nis):
            if np.isfinite(rv):
                hist_periods.append(PeriodValue(value=rv, kind=PeriodKind.ANNUAL, label=lbl, period_end=f"{int(y)}-12-31"))
                hist_ni_map[lbl] = nv if np.isfinite(nv) else 0.0

        if ltm_rev_pv and ltm_rev_pv.value > 0:
            hist_periods.append(ltm_rev_pv)
            hist_ni_map[ltm_rev_pv.label] = base_ni_ann

        num_years = max(1, horizon_quarters // 4)
        if _has_partial_cur:
            cur_lbl = f"FY{cur_yr_in_prog} (Est · {last_rep_q}Q YTD+)"
            forecast_periods.append(PeriodValue(value=fy_cur_rev, kind=PeriodKind.ANNUAL, label=cur_lbl, period_end=f"{cur_yr_in_prog}-12-31"))
            forecast_ni_map[cur_lbl] = fy_cur_ni
            future_yrs = generate_future_years(cur_yr_in_prog, max(1, num_years - 1))
            for idx_y, (_yr, _ylbl, _yend) in enumerate(future_yrs, start=1):
                f_rev = fy_cur_rev * ((1.0 + rev_growth_pct) ** idx_y)
                f_ni = fy_cur_ni * ((1.0 + ni_growth_pct) ** idx_y)
                forecast_periods.append(PeriodValue(value=f_rev, kind=PeriodKind.ANNUAL, label=_ylbl, period_end=_yend))
                forecast_ni_map[_ylbl] = f_ni
        else:
            future_yrs = generate_future_years(last_full_fy, num_years)
            for idx_y, (_yr, _ylbl, _yend) in enumerate(future_yrs, start=1):
                f_rev = base_rev_ann * ((1.0 + rev_growth_pct) ** idx_y)
                f_ni = base_ni_ann * ((1.0 + ni_growth_pct) ** idx_y)
                forecast_periods.append(PeriodValue(value=f_rev, kind=PeriodKind.ANNUAL, label=_ylbl, period_end=_yend))
                forecast_ni_map[_ylbl] = f_ni

        # Sanity check: first full-year forecast ≈ LTM * (1 + g)
        if forecast_periods and ltm_rev_pv and not _has_partial_cur:
            ok_y1, warn_y1 = validate_year1_vs_ltm(forecast_periods[0].value, ltm_rev_pv.value, rev_growth_pct)
            if not ok_y1:
                st.warning(f"⚠️ {warn_y1}")
    else:
        # QUARTERLY MODE: Actual reported quarters from df_fin_q (NEVER annual÷4 labeled as an annual year!)
        used_actual_q = False
        if df_q_work is not None and not df_q_work.empty and rev_col and rev_col in df_q_work.columns:
            q_rows = []
            for idx_q, row_q in df_q_work.iterrows():
                pq = parse_quarter_label(idx_q)
                rv_q = pd.to_numeric(row_q.get(rev_col), errors="coerce")
                nv_q = pd.to_numeric(row_q.get(ni_col), errors="coerce") if (ni_col and ni_col in df_q_work.columns) else np.nan
                if pq and pd.notna(rv_q) and np.isfinite(float(rv_q)):
                    q_rows.append((pq[0], pq[1], f"{pq[0]}Q{pq[1]}", float(rv_q), float(nv_q) if pd.notna(nv_q) else 0.0))
            q_rows.sort(key=lambda x: (x[0], x[1]))
            q_recent = q_rows[-8:]
            if q_recent:
                used_actual_q = True
                for qy, qq, qlbl, rv_q, nv_q in q_recent:
                    hist_periods.append(PeriodValue(value=rv_q, kind=PeriodKind.QUARTERLY, label=qlbl, period_end=f"{qy}-{qq*3:02d}-28"))
                    hist_ni_map[qlbl] = nv_q

        if not used_actual_q:
            # Explicit fallback ONLY when quarterly statements are unavailable — NEVER labeled as an annual year
            st.info(
                "ℹ️ דוחות רבעוניים מפורטים אינם זמינים — מוצג אומדן רבעוני מחושב (שנתי ÷ 4) בתיוג מפורש."
                if is_he
                else "ℹ️ Detailed quarterly statements unavailable — showing explicitly labeled estimated quarterly run-rate (Annual FY ÷ 4)."
            )
            for y, lbl, rv, nv in zip(hist_years, fy_labels, raw_ann_revs, raw_ann_nis):
                if np.isfinite(rv):
                    est_q_lbl = f"Est. Q ({lbl} ÷ 4)"
                    hist_periods.append(PeriodValue(value=rv / 4.0, kind=PeriodKind.QUARTERLY, label=est_q_lbl, period_end=f"{int(y)}-12-31"))
                    hist_ni_map[est_q_lbl] = (nv / 4.0) if np.isfinite(nv) else 0.0

        # Future quarters strictly AFTER latest reported quarter (never forecasting already-ended quarters!)
        rev_q_growth = ((1.0 + rev_growth_pct) ** 0.25) - 1.0 if rev_growth_pct > -1.0 else rev_growth_pct / 4.0
        ni_q_growth = ((1.0 + ni_growth_pct) ** 0.25) - 1.0 if ni_growth_pct > -1.0 else ni_growth_pct / 4.0
        base_rev_q = (ltm_rev_pv.value / 4.0) if (ltm_rev_pv and ltm_rev_pv.value > 0) else (last_rev_fy / 4.0)
        base_ni_q = (ltm_ni_pv.value / 4.0) if (ltm_ni_pv is not None) else (last_ni_fy / 4.0)

        future_qs = generate_future_quarters(last_rep_y, last_rep_q, horizon_quarters)
        for q_step, (_qy, _qq, _qlbl, _qend) in enumerate(future_qs, start=1):
            fq_rev = base_rev_q * ((1.0 + rev_q_growth) ** q_step)
            fq_ni = base_ni_q * ((1.0 + ni_q_growth) ** q_step)
            forecast_periods.append(PeriodValue(value=fq_rev, kind=PeriodKind.QUARTERLY, label=_qlbl, period_end=_qend))
            forecast_ni_map[_qlbl] = fq_ni

    hist_labels = [p.label for p in hist_periods]
    hist_rev_vals = [p.value for p in hist_periods]
    hist_ni_vals = [hist_ni_map.get(p.label, 0.0) for p in hist_periods]

    forecast_labels = [p.label for p in forecast_periods]
    forecast_rev_vals = [p.value for p in forecast_periods]
    forecast_ni_vals = [forecast_ni_map.get(p.label, 0.0) for p in forecast_periods]

    hist_rev_scaled = [v / divisor for v in hist_rev_vals]
    hist_ni_scaled = [v / divisor for v in hist_ni_vals]
    fore_rev_scaled = [v / divisor for v in forecast_rev_vals]
    fore_ni_scaled = [v / divisor for v in forecast_ni_vals]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=hist_labels,
        y=hist_rev_scaled,
        name="הכנסות (היסטוריה)" if is_he else "Revenue (History)",
        marker_color="#2962ff",
        opacity=0.85,
    ))
    fig.add_trace(go.Bar(
        x=forecast_labels,
        y=fore_rev_scaled,
        name="הכנסות (תחזית)" if is_he else "Revenue (Forecast)",
        marker_color="#089981",
        opacity=0.85,
    ))
    fig.add_trace(go.Scatter(
        x=hist_labels,
        y=hist_ni_scaled,
        mode="lines+markers",
        name="רווח נקי (היסטוריה)" if is_he else "Net Income (History)",
        line=dict(color="#f23645", width=3),
        marker=dict(size=8, color="#f23645"),
    ))
    fig.add_trace(go.Scatter(
        x=forecast_labels,
        y=fore_ni_scaled,
        mode="lines+markers",
        name="רווח נקי (תחזית)" if is_he else "Net Income (Forecast)",
        line=dict(color="#ff7f0e", width=3, dash="dash"),
        marker=dict(size=8, color="#ff7f0e"),
    ))

    mode_tag = ("רבעוני" if is_he else "Quarterly") if is_quarterly_mode else ("שנתי" if is_he else "Annual")
    chart_title = (
        f"תחזית הכנסות ורווח נקי ({mode_tag}) - {unit_label} {sym}"
        if is_he else
        f"Revenue & Net Income Forecast ({mode_tag}) - {unit_label} {sym}"
    )
    fig.update_layout(
        title=f"<b>{chart_title}</b>",
        xaxis=dict(title="תקופה" if is_he else "Period", type="category"),
        yaxis_title=f"{unit_label} {sym}",
        barmode="group",
        hovermode="x unified",
        margin=dict(t=60, b=40, l=40, r=40),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(f"#### {'טבלת נתוני תחזית' if is_he else 'Projection Data Table'}")
    table_data = []
    for pv in hist_periods:
        table_data.append({
            "Period": pv.label,
            "Kind": pv.kind.value,
            "Type": "היסטוריה" if is_he else "History",
            "Revenue": pv.value,
            "Net Income": hist_ni_map.get(pv.label, 0.0),
        })
    for pv in forecast_periods:
        table_data.append({
            "Period": pv.label,
            "Kind": pv.kind.value,
            "Type": "תחזית" if is_he else "Forecast",
            "Revenue": pv.value,
            "Net Income": forecast_ni_map.get(pv.label, 0.0),
        })

    df_table = pd.DataFrame(table_data)
    df_table["Period"] = df_table["Period"].astype(str)

    rev_growths_table = []
    ni_growths_table = []
    for i in range(len(df_table)):
        row_type = df_table.loc[i, "Type"]
        if row_type in ["היסטוריה", "History"]:
            if i == 0 or df_table.loc[i, "Kind"] != df_table.loc[i - 1, "Kind"]:
                rev_growths_table.append("-")
                ni_growths_table.append("-")
            else:
                prev_r = df_table.loc[i - 1, "Revenue"]
                curr_r = df_table.loc[i, "Revenue"]
                prev_n = df_table.loc[i - 1, "Net Income"]
                curr_n = df_table.loc[i, "Net Income"]
                r_change = ((curr_r - prev_r) / abs(prev_r) * 100.0) if abs(prev_r) > 1e-6 else 0.0
                n_change = ((curr_n - prev_n) / abs(prev_n) * 100.0) if abs(prev_n) > 1e-6 else 0.0
                rev_growths_table.append(f"{r_change:+.1f}%")
                ni_growths_table.append(f"{n_change:+.1f}%")
        else:
            label_suffix = " (שנתי)" if is_he else " (Annualized)"
            rev_growths_table.append(f"{rev_growth_pct * 100.0:+.1f}%{label_suffix}")
            ni_growths_table.append(f"{ni_growth_pct * 100.0:+.1f}%{label_suffix}")

    df_table["Revenue Growth"] = rev_growths_table
    df_table["Net Income Growth"] = ni_growths_table
    df_table["Revenue"] = df_table["Revenue"].apply(lambda x: f"{sym}{x / divisor:.2f} {unit_label}")
    df_table["Net Income"] = df_table["Net Income"].apply(lambda x: f"{sym}{x / divisor:.2f} {unit_label}")

    if is_he:
        df_table.columns = ["תקופה", "סוג תקופה", "סטטוס", "הכנסות", "רווח נקי", "צמיחת הכנסות", "צמיחת רווח"]
    else:
        df_table.columns = ["Period", "Basis", "Type", "Revenue", "Net Income", "Revenue Growth", "Net Income Growth"]

    st.dataframe(df_table, use_container_width=True, hide_index=True)

    # Return exact synced anchor & growth parameters so Manual Valuation Calculator matches Projections to the cent (Layer A Item 4)
    _anchor_yr_out = int(cur_yr_in_prog if _has_partial_cur else last_full_fy)
    _anchor_lbl_out = (
        f"FY{cur_yr_in_prog} (Est · {last_rep_q}Q YTD+)"
        if _has_partial_cur
        else (ltm_rev_pv.label if ltm_rev_pv else f"FY{last_full_fy}")
    )
    _ann_lookup = {}
    for _pv in forecast_periods:
        if _pv.kind == PeriodKind.ANNUAL and _pv.period_end and len(_pv.period_end) >= 4:
            try:
                _ann_lookup[int(_pv.period_end[:4])] = {
                    "label": _pv.label,
                    "rev_b": float(_pv.value) / 1e9,
                    "ni_b": float(forecast_ni_map.get(_pv.label, 0.0)) / 1e9,
                }
            except Exception:
                pass
    return {
        "base_rev_usd": float(fy_cur_rev) if fy_cur_rev else None,
        "base_ni_usd": float(fy_cur_ni) if fy_cur_ni is not None else None,
        "ltm_rev_usd": float(base_rev_ann) if base_rev_ann else None,
        "ltm_ni_usd": float(base_ni_ann) if base_ni_ann is not None else None,
        "rev_growth_pct": float(round(rev_growth_pct * 100.0, 2)),
        "ni_growth_pct": float(round(ni_growth_pct * 100.0, 2)),
        "anchor_year": _anchor_yr_out,
        "ltm_label": _anchor_lbl_out,
        "annual_lookup": _ann_lookup,
    }


def render_manual_valuation_calculator(info, df_fin_a, ticker_sym="", df_fin_q=None, synced_proj: dict = None):
    """
    Manual Valuation Calculator — Bull / Base / Bear scenarios.
    Auto-populates from live ticker data (using full 12-Month LTM revenue & net income,
    never partial YTD); user can override any field.
    ticker_sym is included in every widget key so switching stocks
    resets all inputs to the new stock's live values.
    """
    # Sanitize ticker for use as a key suffix (remove special chars)
    _k = ticker_sym.replace(".", "_").replace("-", "_").upper() if ticker_sym else "GENERIC"
    is_he = st.session_state.get("language", "en") == "he"

    # ─── Labels ───────────────────────────────────────────────────────────────
    def lbl(en, he): return he if is_he else en

    st.markdown("---")
    st.markdown(f"## 🧮 {lbl('Manual Valuation Calculator', 'מחשבון הערכת שווי ידנית')}")
    st.info(lbl(
        "Enter the company's financial assumptions below. Fields pre-filled from live LTM (Last 12 Months) data — override anything you like.",
        "הזן נתונים פיננסיים להערכת שווי. השדות ממולאים אוטומטית מנתוני 12 החודשים האחרונים (LTM) — ניתן לשנות כל ערך."
    ))

    sym_cur = cs()
    shares_out = _get_effective_shares(info)
    current_price = info.get('currentPrice') or info.get('regularMarketPrice') or 0.0
    market_cap = info.get('marketCap') or (current_price * shares_out)
    trailing_pe = info.get('trailingPE') or 20.0
    forward_pe  = info.get('forwardPE')  or trailing_pe

    trade_curr = _norm_currency_code(info.get("_trade_currency") or info.get("currency", "USD"))
    fin_curr = _norm_currency_code(info.get("_financial_currency") or info.get("financialCurrency") or trade_curr)
    fx_fin_to_trade, _ = get_fx_data(fin_curr, trade_curr)
    if not fx_fin_to_trade or fx_fin_to_trade <= 0:
        fx_fin_to_trade = info.get("_fx_fin_to_trade") or 1.0

    # Prepare full-years-only annual DataFrame (excluding any incomplete YTD year < 4 quarters)
    _p_meta_mv = info.get("_partial_year_meta") if info else None
    _p_yr_mv = _p_meta_mv.get("year") if (_p_meta_mv and _p_meta_mv.get("n_quarters", 4) < 4) else None
    df_fin_full_a = (
        df_fin_a[df_fin_a.index != _p_yr_mv]
        if (df_fin_a is not None and not df_fin_a.empty and _p_yr_mv in df_fin_a.index)
        else df_fin_a
    )

    # Derive full 12-Month (LTM) Base Revenue & Net Income:
    # Priority 1: Sum of last 4 reported quarters from df_fin_q (true LTM)
    # Priority 2: Yahoo Finance live TTM (info['totalRevenue'] / info['netIncomeToCommon'])
    # Priority 3: Latest COMPLETE annual fiscal year from df_fin_full_a (never partial YTD!)
    base_rev = 0.0
    net_income = 0.0
    ltm_source_note = ""

    if df_fin_q is not None and not df_fin_q.empty:
        rev_col_q = 'Total Revenue' if 'Total Revenue' in df_fin_q.columns else (
            'Operating Revenue' if 'Operating Revenue' in df_fin_q.columns else None)
        if rev_col_q:
            q_rev_s = pd.to_numeric(df_fin_q[rev_col_q], errors='coerce').dropna()
            if len(q_rev_s) >= 4:
                last_4_rev = q_rev_s.tail(4)
                base_rev = float(last_4_rev.sum())
                ltm_source_note = f"LTM ({last_4_rev.index[0]}–{last_4_rev.index[-1]})"
        if 'Net Income' in df_fin_q.columns:
            q_ni_s = pd.to_numeric(df_fin_q['Net Income'], errors='coerce').dropna()
            if len(q_ni_s) >= 4:
                net_income = float(q_ni_s.tail(4).sum())

    if base_rev <= 0:
        info_rev = info.get('totalRevenue')
        if info_rev and not pd.isna(info_rev) and float(info_rev) > 0:
            base_rev = float(info_rev)
            ltm_source_note = "TTM (Yahoo Finance)"

    if base_rev <= 0 and df_fin_full_a is not None and not df_fin_full_a.empty:
        rev_col_f = 'Total Revenue' if 'Total Revenue' in df_fin_full_a.columns else (
            'Operating Revenue' if 'Operating Revenue' in df_fin_full_a.columns else None)
        if rev_col_f:
            vals = pd.to_numeric(df_fin_full_a[rev_col_f], errors='coerce').dropna()
            if not vals.empty:
                base_rev = float(vals.iloc[-1])
                ltm_source_note = f"FY {vals.index[-1]}"

    base_rev_b = (base_rev * fx_fin_to_trade) / 1e9  # convert to billions in trading currency for display

    # Fallback Net Income if quarterly LTM wasn't available
    if net_income == 0:
        info_ni = info.get('netIncomeToCommon')
        if info_ni and not pd.isna(info_ni) and float(info_ni) != 0:
            net_income = float(info_ni)
        elif df_fin_full_a is not None and not df_fin_full_a.empty and 'Net Income' in df_fin_full_a.columns:
            ni_vals = pd.to_numeric(df_fin_full_a['Net Income'], errors='coerce').dropna()
            if not ni_vals.empty:
                net_income = float(ni_vals.iloc[-1])

    base_margin = (net_income / base_rev * 100) if base_rev > 0 else (info.get('profitMargins', 0.15) * 100)
    base_margin = max(min(base_margin, 60.0), -30.0)
    base_ni_b = (net_income * fx_fin_to_trade) / 1e9
    auto_ni_growth = None
    default_anchor_year = int(pd.Timestamp.now().year)

    # Sync Base Revenue, Base Net Income, Revenue Growth, Net Income Growth & Anchor Year directly from Projections engine (Layer A Item 4)
    _has_synced_proj = isinstance(synced_proj, dict) and bool(synced_proj.get("base_rev_usd")) and float(synced_proj["base_rev_usd"]) > 0
    if _has_synced_proj:
        base_rev_b = float(synced_proj["base_rev_usd"]) / 1e9
        if synced_proj.get("ltm_label"):
            ltm_source_note = f"{synced_proj['ltm_label']} (synced identically with Projections engine)"
        if synced_proj.get("base_ni_usd") is not None:
            base_ni_b = float(synced_proj["base_ni_usd"]) / 1e9
            base_margin = max(min((float(synced_proj["base_ni_usd"]) / float(synced_proj["base_rev_usd"])) * 100.0, 60.0), -30.0)
        if synced_proj.get("ni_growth_pct") is not None:
            auto_ni_growth = float(synced_proj["ni_growth_pct"])
        if synced_proj.get("anchor_year"):
            default_anchor_year = int(synced_proj["anchor_year"])

    # Auto-derive realistic recent revenue growth (prefer synced Projections slider -> LTM YoY -> Yahoo revenueGrowth)
    auto_rev_growth = None
    if _has_synced_proj and synced_proj.get("rev_growth_pct") is not None:
        auto_rev_growth = float(synced_proj["rev_growth_pct"])
    if auto_rev_growth is None and df_fin_q is not None and not df_fin_q.empty:
        rev_col_q = 'Total Revenue' if 'Total Revenue' in df_fin_q.columns else (
            'Operating Revenue' if 'Operating Revenue' in df_fin_q.columns else None)
        if rev_col_q:
            q_rev_s = pd.to_numeric(df_fin_q[rev_col_q], errors='coerce').dropna()
            if len(q_rev_s) >= 8:
                ltm_now = float(q_rev_s.tail(4).sum())
                ltm_prev = float(q_rev_s.iloc[-8:-4].sum())
                if ltm_prev > 0:
                    auto_rev_growth = round(((ltm_now - ltm_prev) / ltm_prev) * 100.0, 1)
    if auto_rev_growth is None:
        rev_g = info.get('revenueGrowth')
        earn_g = info.get('earningsGrowth')
        if rev_g and not pd.isna(rev_g):
            auto_rev_growth = round(float(rev_g) * 100.0, 1)
        elif earn_g and not pd.isna(earn_g):
            auto_rev_growth = round(float(earn_g) * 100.0, 1)
        else:
            auto_rev_growth = 10.0
    auto_rev_growth = max(min(auto_rev_growth, 60.0), -30.0)
    if auto_ni_growth is None:
        auto_ni_growth = auto_rev_growth
    auto_ni_growth = max(min(auto_ni_growth, 60.0), -50.0)

    # Keep widget defaults synchronized whenever the Projections sliders above change!
    _sync_sig = (
        round(base_rev_b, 3),
        round(base_ni_b, 3),
        round(auto_rev_growth, 2),
        round(auto_ni_growth, 2),
        default_anchor_year,
    )
    if st.session_state.get(f"_mval_sync_sig_{_k}") != _sync_sig:
        st.session_state[f"_mval_sync_sig_{_k}"] = _sync_sig
        st.session_state[f"mval_base_rev_ltm_{_k}"] = round(float(base_rev_b), 2)
        st.session_state[f"mval_base_ni_ltm_{_k}"] = round(float(base_ni_b), 2)
        st.session_state[f"mval_rev_growth_{_k}"] = float(round(auto_rev_growth, 2))
        st.session_state[f"mval_ni_growth_{_k}"] = float(round(auto_ni_growth, 2))
        st.session_state[f"mval_margin_{_k}"] = round(float(base_margin), 2)
        st.session_state[f"mval_start_year_{_k}"] = int(default_anchor_year)

    mc_b = market_cap / 1e9 if market_cap else 0.0

    # ─── Input Section ────────────────────────────────────────────────────────
    st.markdown(f"### {lbl('📥 Inputs', '📥 קלטים')}")
    if ltm_source_note:
        st.caption(
            f"ℹ️ {'בסיס ההכנסות והרווח מסונכרן למנוע התחזית' if is_he else 'Base Revenue, Net Income & Growth anchored to'}: **{ltm_source_note}**"
        )

    _profit_mode_opts = [
        lbl("Synced Net Income Growth (matches Projections Engine)", "צמיחת רווח נקי מסונכרנת (זהה למנוע התחזית)"),
        lbl("Constant Target Net Margin (%)", "מרווח רווח נקי קבוע (%)"),
    ]
    _profit_mode = st.radio(
        lbl("Profit Projection Method", "שיטת חיזוי רווח נקי"),
        options=_profit_mode_opts,
        index=0,
        horizontal=True,
        key=f"mval_profit_mode_{_k}",
    )
    _use_ni_growth_mode = (_profit_mode == _profit_mode_opts[0])

    ci1, ci2 = st.columns(2, vertical_alignment="top")
    with ci1:
        inp_base_rev = st.number_input(
            lbl("Base Revenue — Anchor ($ Billion)", "הכנסות בסיס — עוגן (מיליארד $)"),
            min_value=0.0, value=round(base_rev_b, 2), step=0.5, format="%.2f",
            key=f"mval_base_rev_ltm_{_k}"
        )
        inp_rev_growth = st.number_input(
            lbl("Revenue Growth Rate (%)", "קצב צמיחת הכנסות (%)"),
            min_value=-50.0, max_value=200.0, value=float(round(auto_rev_growth, 2)), step=0.5,
            key=f"mval_rev_growth_{_k}"
        )
        if _use_ni_growth_mode:
            inp_base_ni = st.number_input(
                lbl("Base Net Income — Anchor ($ Billion)", "רווח נקי בסיס — עוגן (מיליארד $)"),
                min_value=-500.0, value=round(float(base_ni_b), 2), step=0.25, format="%.2f",
                key=f"mval_base_ni_ltm_{_k}"
            )
            inp_ni_growth = st.number_input(
                lbl("Net Income Growth Rate (%)", "קצב צמיחת רווח נקי (%)"),
                min_value=-50.0, max_value=200.0, value=float(round(auto_ni_growth, 2)), step=0.5,
                key=f"mval_ni_growth_{_k}"
            )
            inp_margin = (inp_base_ni / inp_base_rev * 100.0) if inp_base_rev > 0 else float(base_margin)
        else:
            inp_base_ni = float(base_ni_b)
            inp_ni_growth = float(auto_ni_growth)
            inp_margin = st.number_input(
                lbl("Target Net Profit Margin (%)", "מרווח רווח נקי יעד (%)"),
                min_value=-30.0, max_value=80.0, value=round(float(base_margin), 2), step=0.1,
                key=f"mval_margin_{_k}"
            )

    with ci2:
        inp_price = st.number_input(
            lbl(f"Current Share Price ({sym_cur})", f"מחיר מניה נוכחי ({sym_cur})"),
            min_value=0.0, value=float(round(current_price, 2)), step=0.5, format="%.2f",
            key=f"mval_price_{_k}"
        )
        inp_mc = st.number_input(
            lbl("Current Market Cap ($ Billion)", "שווי שוק נוכחי (מיליארד $)"),
            min_value=0.0, value=round(float(mc_b), 2), step=1.0, format="%.2f",
            key=f"mval_mc_{_k}"
        )
        inp_shares_b = st.number_input(
            lbl("Shares Outstanding (Billion)", "מניות במחזור (מיליארד)"),
            min_value=0.001, value=round(shares_out / 1e9, 3), step=0.01, format="%.3f",
            key=f"mval_shares_{_k}"
        )
        _yr_c1, _yr_c2 = st.columns(2, vertical_alignment="bottom")
        inp_base_year = _yr_c1.number_input(
            lbl("Starting Year", "שנת בסיס"),
            min_value=2000, max_value=2040,
            value=int(default_anchor_year),
            step=1, key=f"mval_start_year_{_k}"
        )
        inp_forecast_years = _yr_c2.number_input(
            lbl("Forecast Years", "מספר שנות תחזית"),
            min_value=1, max_value=10, value=5, step=1,
            key=f"mval_years_{_k}"
        )

    # ─── P/E Multiples ────────────────────────────────────────────────────────
    st.markdown(f"### {lbl('📈 Valuation Multiples (P/E)', '📈 מכפילי הערכה (P/E)')}")
    low_default  = max(int(round(trailing_pe * 0.75)), 8)
    base_default = max(int(round(trailing_pe)), 12)
    high_default = max(int(round(trailing_pe * 1.35)), 15)

    pm1, pm2, pm3 = st.columns(3)
    with pm1:
        st.markdown(f"<p style='color:#F87171;font-weight:bold'>🐻 {lbl('Low (Bear)', 'נמוך / פסימי')}</p>", unsafe_allow_html=True)
        inp_pe_low = st.number_input("", min_value=1, value=low_default, step=1, key=f"mval_pe_low_{_k}", label_visibility="collapsed")
    with pm2:
        st.markdown(f"<p style='color:#60A5FA;font-weight:bold'>📈 {lbl('Base (Neutral)', 'בסיס / ניטרלי')}</p>", unsafe_allow_html=True)
        inp_pe_base = st.number_input("", min_value=1, value=base_default, step=1, key=f"mval_pe_base_{_k}", label_visibility="collapsed")
    with pm3:
        st.markdown(f"<p style='color:#34D399;font-weight:bold'>🐂 {lbl('High (Bull)', 'גבוה / אופטימי')}</p>", unsafe_allow_html=True)
        inp_pe_high = st.number_input("", min_value=1, value=high_default, step=1, key=f"mval_pe_high_{_k}", label_visibility="collapsed")

    # ─── Computation ──────────────────────────────────────────────────────────
    fcast_years = int(inp_forecast_years)
    shares_total = inp_shares_b * 1e9

    proj_rows = []
    # Use full unrounded float anchor when inputs match synced defaults so Year 1..5 match Projections to $0.00B
    _is_rev_exact = _has_synced_proj and abs(inp_base_rev - round(float(base_rev_b), 2)) < 1e-6 and abs(inp_rev_growth - round(float(auto_rev_growth), 2)) < 1e-6
    _is_ni_exact = _use_ni_growth_mode and _has_synced_proj and abs(inp_base_ni - round(float(base_ni_b), 2)) < 1e-6 and abs(inp_ni_growth - round(float(auto_ni_growth), 2)) < 1e-6
    _eff_base_rev = float(base_rev_b) if _is_rev_exact else float(inp_base_rev)
    _eff_base_ni = float(base_ni_b) if _is_ni_exact else float(inp_base_ni)
    _ann_lookup_chk = (synced_proj.get("annual_lookup") or {}) if _has_synced_proj else {}

    for i in range(1, fcast_years + 1):
        yr = int(inp_base_year) + i
        rev_b = _eff_base_rev * ((1 + inp_rev_growth / 100.0) ** i)
        if _use_ni_growth_mode:
            profit_b = _eff_base_ni * ((1 + inp_ni_growth / 100.0) ** i)
            eff_margin = (profit_b / rev_b * 100.0) if rev_b > 0 else 0.0
        else:
            profit_b = rev_b * (inp_margin / 100.0)
            eff_margin = float(inp_margin)
        proj_rows.append({
            lbl("Year", "שנה"): yr,
            lbl("Revenue ($B)", "הכנסות (מ$)"):  round(rev_b, 2),
            lbl("Margin (%)", "מרווח (%)"):      round(eff_margin, 2),
            lbl("Profit ($B)", "רווח (מ$)"):     round(profit_b, 2),
        })

    df_proj = pd.DataFrame(proj_rows)

    # Final year profit for valuation
    final_profit_b = df_proj[lbl("Profit ($B)", "רווח (מ$)")].iloc[-1]
    final_profit_total = final_profit_b * 1e9

    def calc_scenario(pe_multiple):
        future_mc   = final_profit_total * pe_multiple          # market cap in $
        future_mc_b = future_mc / 1e9
        target_price = (future_mc / shares_total) if shares_total > 0 else 0.0
        cagr = ((target_price / inp_price) ** (1 / fcast_years) - 1) * 100 if inp_price > 0 and target_price > 0 else 0.0
        upside = ((target_price - inp_price) / inp_price * 100) if inp_price > 0 else 0.0
        return {
            "target_price": target_price,
            "market_cap_b": future_mc_b,
            "cagr": cagr,
            "upside": upside,
            "pe": pe_multiple,
        }

    bear_res = calc_scenario(inp_pe_low)
    base_res = calc_scenario(inp_pe_base)
    bull_res = calc_scenario(inp_pe_high)

    # ─── Projection Table + Explicit Engine Parity Check (Layer A Item 4) ────
    st.markdown("---")
    st.markdown(f"### {lbl('📅 Revenue & Profit Projection', '📅 תחזית הכנסות ורווח')}")
    if _ann_lookup_chk and proj_rows:
        _first_yr = proj_rows[0][lbl("Year", "שנה")]
        if _first_yr in _ann_lookup_chk:
            _eng_r = _ann_lookup_chk[_first_yr]["rev_b"]
            _eng_n = _ann_lookup_chk[_first_yr]["ni_b"]
            _man_r = proj_rows[0][lbl("Revenue ($B)", "הכנסות (מ$)")]
            _man_n = proj_rows[0][lbl("Profit ($B)", "רווח (מ$)")]
            _dr = abs(_man_r - round(_eng_r, 2))
            _dn = abs(_man_n - round(_eng_n, 2))
            _safe_cur = sym_cur.replace("$", "\\$")
            if _dr <= 0.02 and _dn <= 0.02:
                st.success(
                    f"✅ {'התאמה מלאה למנוע התחזית' if is_he else 'Exact Parity with Projections Engine'} "
                    f"(FY{_first_yr}: Revenue {_safe_cur}{_man_r:.2f}B, Profit {_safe_cur}{_man_n:.2f}B — "
                    f"{'פער' if is_he else 'diff'}: {_safe_cur}0.00B)."
                )
            else:
                _diff_reason = (
                    lbl("Constant Target Net Margin mode is active instead of independent Net Income growth", "מצב מרווח רווח קבוע פעיל במקום צמיחת רווח נקי עצמאית")
                    if not _use_ni_growth_mode
                    else lbl("manual user override of base/growth inputs", "שינוי ידני של נתוני בסיס או צמיחה")
                )
                st.info(
                    f"ℹ️ {lbl('Reconciliation vs Projections Engine', 'התאמה מול מנוע התחזית')} (FY{_first_yr}): "
                    f"Manual Profit **{_safe_cur}{_man_n:.2f}B** vs Engine **{_safe_cur}{_eng_n:.2f}B** "
                    f"({_safe_cur}{_man_n - _eng_n:+.2f}B) — {lbl('Cause', 'סיבה')}: {_diff_reason}."
                )
    st.dataframe(df_proj, use_container_width=True, hide_index=True)

    # ─── Bar Chart ────────────────────────────────────────────────────────────
    fig_proj = go.Figure()
    years_labels = [str(r[lbl("Year", "שנה")]) for r in proj_rows]
    rev_vals  = [r[lbl("Revenue ($B)", "הכנסות (מ$)")] for r in proj_rows]
    prof_vals = [r[lbl("Profit ($B)", "רווח (מ$)")] for r in proj_rows]

    fig_proj.add_trace(go.Bar(
        x=years_labels, y=rev_vals,
        name=lbl("Revenue ($B)", "הכנסות (מ$)"),
        marker_color='#3B82F6', opacity=0.85,
        text=[f"{sym_cur}{v:.1f}B" for v in rev_vals], textposition='outside'
    ))
    fig_proj.add_trace(go.Bar(
        x=years_labels, y=prof_vals,
        name=lbl("Profit ($B)", "רווח (מ$)"),
        marker_color='#10B981', opacity=0.85,
        text=[f"{sym_cur}{v:.2f}B" for v in prof_vals], textposition='outside'
    ))
    fig_proj.update_layout(
        title=f"<b>{(ticker_sym + ' · ') if ticker_sym else ''}{inp_rev_growth:.1f}% {lbl('Rev Growth', 'צמיחת הכנסות')} · {inp_margin:.1f}% {lbl('Base Margin', 'מרווח בסיס')}</b>",
        barmode='group', margin=dict(t=60, b=40, l=40, r=40),
        xaxis_title=lbl("Year", "שנה"),
        yaxis_title=lbl("$ Billion", "מיליארד $"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5)
    )
    st.plotly_chart(fig_proj, use_container_width=True)

    # ─── Scenario Cards ───────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(f"### 🎯 {lbl('Target Price Scenarios', 'תרחישי מחיר יעד')} — {fcast_years} {lbl('Year', 'שנה')}")

    def scenario_card(title, color, emoji, res, col):
        arrow = "▲" if res['upside'] >= 0 else "▼"
        col.markdown(f"""
<div style="border:2px solid {color};border-radius:12px;padding:18px;background:rgba(0,0,0,0.25);min-height:200px;">
  <p style="color:{color};font-size:16px;font-weight:bold;margin:0 0 10px 0;">{emoji} {title}</p>
  <table style="width:100%;font-size:13px;color:#E2E8F0;">
    <tr><td>{lbl('P/E Multiple:','מכפיל P/E:')}</td><td style="text-align:right;font-weight:bold;">{res['pe']}x</td></tr>
    <tr><td>{lbl('Target Price:','מחיר יעד:')}</td><td style="text-align:right;font-weight:bold;font-size:17px;color:{color};">{sym_cur}{res['target_price']:.1f}</td></tr>
    <tr><td>{lbl('Est. Market Cap:','שווי שוק משוער:')}</td><td style="text-align:right;">{sym_cur}{res['market_cap_b']:.1f}B</td></tr>
    <tr><td>{lbl('Upside from now:','פוטנציאל מהיום:')}</td><td style="text-align:right;color:{color};">{arrow}{abs(res['upside']):.1f}%</td></tr>
    <tr><td>{lbl('CAGR:','CAGR:')}</td><td style="text-align:right;color:{color};">{res['cagr']:.1f}% / {lbl('yr','שנה')}</td></tr>
  </table>
</div>""", unsafe_allow_html=True)

    sc1, sc2, sc3 = st.columns(3)
    scenario_card(lbl("🐻 Bear Valuation", "🐻 תרחיש פסימי"), "#F87171", "🐻", bear_res, sc1)
    scenario_card(lbl("📈 Base Valuation", "📈 תרחיש ניטרלי"), "#60A5FA", "📈", base_res, sc2)
    scenario_card(lbl("🐂 Bull Valuation", "🐂 תרחיש אופטימי"), "#34D399", "🐂", bull_res, sc3)

    # ─── Scenario Comparison Chart ────────────────────────────────────────────
    st.markdown("---")
    scenarios = [lbl("Bear", "פסימי"), lbl("Base", "ניטרלי"), lbl("Bull", "אופטימי")]
    target_prices = [bear_res['target_price'], base_res['target_price'], bull_res['target_price']]
    colors_sc = ["#F87171", "#60A5FA", "#34D399"]

    fig_sc = go.Figure()
    fig_sc.add_trace(go.Bar(
        x=scenarios, y=target_prices,
        marker_color=colors_sc,
        text=[f"{sym_cur}{p:.1f}" for p in target_prices],
        textposition='outside',
        textfont=dict(size=14, color='white'),
        width=0.4,
    ))
    fig_sc.add_hline(
        y=inp_price,
        line_dash="solid", line_color="#FBBF24", line_width=2.5,
        annotation_text=f"  {lbl('Current Price', 'מחיר נוכחי')}: {sym_cur}{inp_price:.2f}",
        annotation_position="top right",
        annotation_font=dict(color="#FBBF24", size=13)
    )
    fig_sc.update_layout(
        title=f"<b>{lbl('Scenario Target Prices', 'מחירי יעד לפי תרחיש')} ({fcast_years} {lbl('Year Horizon', 'שנים')})</b>",
        yaxis_title=lbl(f"Target Price ({sym_cur})", f"מחיר יעד ({sym_cur})"),
        margin=dict(t=60, b=40, l=40, r=40),
        showlegend=False
    )
    st.plotly_chart(fig_sc, use_container_width=True)

    # ─── Summary Table ────────────────────────────────────────────────────────
    summary_data = [
        {lbl("Scenario","תרחיש"): lbl("🐻 Bear","🐻 פסימי"),   lbl("P/E","P/E"): f"{inp_pe_low}x",  lbl("Target Price","מחיר יעד"): f"{sym_cur}{bear_res['target_price']:.2f}", lbl("Market Cap","שווי שוק"): f"{sym_cur}{bear_res['market_cap_b']:.1f}B", lbl("Upside","פוטנציאל"): f"{bear_res['upside']:+.1f}%", lbl("CAGR","CAGR"): f"{bear_res['cagr']:.1f}%"},
        {lbl("Scenario","תרחיש"): lbl("📈 Base","📈 ניטרלי"),  lbl("P/E","P/E"): f"{inp_pe_base}x", lbl("Target Price","מחיר יעד"): f"{sym_cur}{base_res['target_price']:.2f}", lbl("Market Cap","שווי שוק"): f"{sym_cur}{base_res['market_cap_b']:.1f}B", lbl("Upside","פוטנציאל"): f"{base_res['upside']:+.1f}%", lbl("CAGR","CAGR"): f"{base_res['cagr']:.1f}%"},
        {lbl("Scenario","תרחיש"): lbl("🐂 Bull","🐂 אופטימי"), lbl("P/E","P/E"): f"{inp_pe_high}x", lbl("Target Price","מחיר יעד"): f"{sym_cur}{bull_res['target_price']:.2f}", lbl("Market Cap","שווי שוק"): f"{sym_cur}{bull_res['market_cap_b']:.1f}B", lbl("Upside","פוטנציאל"): f"{bull_res['upside']:+.1f}%", lbl("CAGR","CAGR"): f"{bull_res['cagr']:.1f}%"},
    ]
    st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)




# --- Helper Functions ---
@st.cache_data(ttl=300, show_spinner=False)
def get_ticker_tape_prices():
    """Fetch deterministic 8-symbol live ticker tape with Yahoo primary + TradingView fallback and true fetch UTC timestamp."""
    tickers = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "TSLA", "NICE.TA", "TEVA"]

    def _fetch_one_tape(ticker):
        symbol_upper = ticker.upper()
        is_tase = symbol_upper.endswith(".TA")
        scale = 0.01 if is_tase else 1.0
        currency_sym = "₪" if is_tase else "$"
        try:
            hist, _ = _fetch_direct_yahoo_chart(ticker, range_str="5d")
            if hist is not None and not hist.empty and "Close" in hist.columns:
                closes = hist["Close"].dropna()
                if len(closes) >= 2:
                    price = float(closes.iloc[-1]) * scale
                    prev = float(closes.iloc[-2]) * scale
                    change = ((price - prev) / prev) * 100.0 if prev > 0 else 0.0
                    return {"ticker": ticker, "price": price, "change": change, "symbol": currency_sym}
                elif len(closes) == 1:
                    price = float(closes.iloc[-1]) * scale
                    return {"ticker": ticker, "price": price, "change": 0.0, "symbol": currency_sym}
        except Exception:
            pass
        # Fast TradingView fallback so the 8-ticker lineup never drops symbols inconsistently
        try:
            tv_mkt = "israel" if is_tase else "america"
            tv_s = symbol_upper[:-3] if is_tase else symbol_upper.replace("-", ".")
            r_tv = requests.post(
                f"https://scanner.tradingview.com/{tv_mkt}/scan",
                json={
                    "filter": [{"left": "name", "operation": "equal", "right": tv_s}],
                    "columns": ["name", "close", "change"],
                    "range": [0, 1],
                },
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=3.5,
            )
            if r_tv.status_code == 200:
                d_arr = (r_tv.json().get("data") or [])
                if d_arr and len(d_arr[0].get("d", [])) >= 3 and d_arr[0]["d"][1] is not None:
                    p_tv = float(d_arr[0]["d"][1]) * scale
                    c_tv = float(d_arr[0]["d"][2] or 0.0)
                    return {"ticker": ticker, "price": p_tv, "change": c_tv, "symbol": currency_sym}
        except Exception:
            pass
        return None

    tape_data = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as _ex:
        results = list(_ex.map(_fetch_one_tape, tickers))
    for r in results:
        if r:
            tape_data.append(r)
    fetched_utc = pd.Timestamp.utcnow().strftime("%H:%M UTC")
    return tape_data, fetched_utc

def render_ticker_tape():
    tape_res = get_ticker_tape_prices()
    if isinstance(tape_res, tuple) and len(tape_res) == 2:
        tape_data, _tape_hhmm = tape_res
    else:
        tape_data = tape_res or []
        _tape_hhmm = pd.Timestamp.utcnow().strftime("%H:%M UTC")
    if not tape_data:
        return

    html_items = []
    for item in tape_data:
        color = "#089981" if item['change'] >= 0 else "#f23645"
        sign = "+" if item['change'] >= 0 else ""
        html_items.append(
            f'<span style="display:inline-flex;align-items:center;gap:6px;margin-right:26px;">'
            f'<span style="color:#ffffff;">{item["ticker"]}</span>'
            f'<span style="color:#d1d4dc;">{item["symbol"]}{item["price"]:.2f}</span>'
            f'<span style="color:{color};">{sign}{item["change"]:.2f}%</span>'
            f'</span>'
        )

    one_loop = "".join(html_items)
    # Desktop: seamless infinite CSS scroll; Mobile (<=640px): static manually-swipeable strip (hides .mlx-tape-dup)
    st.markdown(
        f'<div class="mlx-tape-bar" style="display:flex;align-items:center;gap:12px;background-color:#1c2030;border:1px solid #2a2e39;'
        f'border-radius:8px;padding:7px 14px;margin-bottom:18px;box-shadow:0 4px 6px rgba(0,0,0,0.15);overflow:hidden;">'
        f'<span style="background:rgba(16,185,129,0.14);color:#34d399;border:1px solid rgba(16,185,129,0.38);'
        f'border-radius:5px;padding:2px 7px;font-size:10px;font-weight:700;white-space:nowrap;flex-shrink:0;" '
        f'title="Live Yahoo/TradingView market feed (cached 5m)">🟢 Live · {_tape_hhmm} · Yahoo</span>'
        f'<div class="mlx-tape-viewport"><div class="mlx-tape-track">{one_loop}<span class="mlx-tape-dup" style="display:inline-flex;align-items:center;">{one_loop}</span></div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

def _fetch_statement(ticker_obj, method_name, freq, fallback_attr, http_sess=None):
    """
    Fastest-first statement fetcher:
      1. Direct Crumb-free Yahoo fundamentals-timeseries API (~0.25s, immune to yfinance 429/crumb hangs)
      2. yfinance get_* API (fallback, local only)
      3. yfinance legacy property (fallback, local only)
    Returns a DataFrame with rows=dates, cols=metrics.
    """
    # 1. Primary: Direct Crumb-free Yahoo fundamentals-timeseries API
    try:
        import re
        from yfinance import const as _yf_const
        sym = getattr(ticker_obj, "ticker", "")
        if sym:
            key_group = "financials" if "income" in method_name else ("balance-sheet" if "balance" in method_name else "cash-flow")
            keys = _yf_const.fundamentals_keys.get(key_group, [])
            prefix = "annual" if freq == "yearly" else "quarterly"
            if keys:
                type_str = ",".join([prefix + k for k in keys])
                _sess = http_sess or requests
                _hdrs = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
                r = None
                for _host in ("query2.finance.yahoo.com", "query1.finance.yahoo.com"):
                    url = (
                        f"https://{_host}/ws/fundamentals-timeseries/v1/finance/timeseries/{sym}"
                        f"?symbol={sym}&type={type_str}&period1=1420070400&period2=1900000000"
                    )
                    try:
                        r = _sess.get(url, headers=_hdrs, timeout=4.5)
                        if r.status_code == 200:
                            break
                    except Exception:
                        continue
                if r is not None and r.status_code == 200:
                    res = r.json().get("timeseries", {}).get("result", [])
                    cols_dict = {}
                    _det_curr = None
                    for item in res:
                        for k, v in item.items():
                            if k not in ("meta", "timestamp") and isinstance(v, list):
                                raw_k = k[len(prefix):] if k.startswith(prefix) else k
                                pretty_k = re.sub(r"([A-Z]+)", r" \1", raw_k).strip()
                                pts = {}
                                for x in v:
                                    if isinstance(x, dict) and "asOfDate" in x and isinstance(x.get("reportedValue"), dict) and "raw" in x["reportedValue"]:
                                        pts[pd.Timestamp(x["asOfDate"])] = x["reportedValue"]["raw"]
                                        if not _det_curr and x.get("currencyCode"):
                                            _det_curr = str(x["currencyCode"]).strip().upper()
                                if pts:
                                    cols_dict[pretty_k] = pts
                    if cols_dict:
                        df_direct = pd.DataFrame(cols_dict).sort_index()
                        if _det_curr:
                            df_direct.attrs["currency_code"] = _det_curr
                        return df_direct
    except Exception:
        pass
    # 2. Fallback: yfinance get_* API (skip in cloud mode to prevent 30s+ 429 hangs on Render)
    if IS_CLOUD_MODE:
        return pd.DataFrame()
    try:
        fn = getattr(ticker_obj, method_name)
        df = fn(freq=freq, pretty=True, as_dict=False)
        if df is not None and not df.empty:
            return df.T
    except Exception:
        pass
    # 3. Fallback: legacy property
    try:
        df = getattr(ticker_obj, fallback_attr)
        if df is not None and not df.empty:
            return df.T
    except Exception:
        pass
    return pd.DataFrame()



# ============================================================
# ECONOMIC MOAT SCORING ENGINE
# ============================================================

def compute_moat_score(info: dict, cashflow_df=None, balance_sheet_df=None) -> dict:
    """
    Compute an Economic Moat score (1-10) using quantitative proxies.

    The five moat sources (Warren Buffett) mapped to measurable metrics:
    ─────────────────────────────────────────────────────────────────────
    1. Intangible Assets (brand/patents/licenses) → Gross Margin %
    2. Scale / Economies of Scale                 → Operating Margin %
    3. Switching Costs                            → Return on Equity %
    4. Free Cash Flow Generation                  → FCF Margin %
    5. Network Effects / Growth Consistency       → Revenue Growth %

    Each dimension scores 0-2, total 0-10 mapped to 1-10.
    """
    def _safe(key, mult=100.0):
        try:
            v = info.get(key)
            if v is None: return None
            f = float(v)
            import math
            if math.isnan(f) or math.isinf(f): return None
            return round(f * mult, 2)
        except Exception:
            return None

    # ── 1. Pricing Power (Intangible Assets) — Gross Margin ────────────
    gross_margin = _safe("grossMargins")
    if gross_margin is None:    pp = 0.0
    elif gross_margin >= 60:    pp = 2.0
    elif gross_margin >= 40:    pp = 1.5
    elif gross_margin >= 25:    pp = 1.0
    elif gross_margin >= 10:    pp = 0.5
    else:                       pp = 0.0

    # ── 2. Scale Advantages — Operating Margin ─────────────────────────
    op_margin = _safe("operatingMargins")
    if op_margin is None:       scale = 0.0
    elif op_margin >= 30:       scale = 2.0
    elif op_margin >= 20:       scale = 1.5
    elif op_margin >= 12:       scale = 1.0
    elif op_margin >= 5:        scale = 0.5
    else:                       scale = 0.0

    # ── 3. Switching Costs — Return on Equity ──────────────────────────
    roe = _safe("returnOnEquity")
    if roe is None:             sw = 0.0
    elif roe >= 35:             sw = 2.0
    elif roe >= 20:             sw = 1.5
    elif roe >= 12:             sw = 1.0
    elif roe >= 5:              sw = 0.5
    else:                       sw = 0.0

    # ── 4. FCF Moat — Free Cash Flow Margin ────────────────────────────
    revenue  = info.get("totalRevenue")
    fcf_val  = info.get("freeCashflow")
    fcf_margin = None
    try:
        if revenue and fcf_val and float(revenue) > 0:
            fcf_margin = round((float(fcf_val) / float(revenue)) * 100, 2)
    except Exception:
        pass
    if fcf_margin is None:      fcf_m = 0.0
    elif fcf_margin >= 25:      fcf_m = 2.0
    elif fcf_margin >= 15:      fcf_m = 1.5
    elif fcf_margin >= 8:       fcf_m = 1.0
    elif fcf_margin >= 3:       fcf_m = 0.5
    else:                       fcf_m = 0.0

    # ── 5. Network / Growth Consistency — Revenue Growth ───────────────
    rev_growth = _safe("revenueGrowth")
    if rev_growth is None:      net = 0.0
    elif rev_growth >= 20:      net = 2.0
    elif rev_growth >= 10:      net = 1.5
    elif rev_growth >= 5:       net = 1.0
    elif rev_growth >= 0:       net = 0.5
    else:                       net = 0.0

    # ── Compute Raw Total (0-10) ────────────────────────────────────────
    raw = pp + scale + sw + fcf_m + net  # 0.0 – 10.0

    # Clamp to 1-10 (no company gets 0; even terrible companies have some structure)
    moat_score = max(1, min(10, round(raw, 1)))

    # ── Moat Label & Grade ──────────────────────────────────────────────
    if moat_score >= 8:
        moat_label = "Wide Moat"
        moat_label_he = "חפיר רחב"
        moat_color = "#089981"   # green
        moat_icon  = "🏰"
    elif moat_score >= 5:
        moat_label = "Narrow Moat"
        moat_label_he = "חפיר צר"
        moat_color = "#f0b90b"   # yellow
        moat_icon  = "🛡️"
    else:
        moat_label = "No / Weak Moat"
        moat_label_he = "חפיר חלש"
        moat_color = "#f23645"   # red
        moat_icon  = "⚠️"

    return {
        "score":        moat_score,
        "label":        moat_label,
        "label_he":     moat_label_he,
        "color":        moat_color,
        "icon":         moat_icon,
        "breakdown": {
            "pricing_power":  round(pp,    1),   # Intangible Assets
            "scale":          round(scale, 1),   # Scale Advantages
            "switching_costs":round(sw,    1),   # Switching Costs
            "fcf_generation": round(fcf_m, 1),   # FCF Moat
            "network_growth": round(net,   1),   # Network / Growth
        },
        "raw_metrics": {
            "gross_margin":   gross_margin,
            "op_margin":      op_margin,
            "roe":            roe,
            "fcf_margin":     fcf_margin,
            "rev_growth":     rev_growth,
        }
    }


@st.cache_data(ttl=86400, show_spinner=False)
def _get_sec_cik_map() -> dict:
    """Fetch and cache the official SEC ticker-to-10-digit-CIK mapping."""
    try:
        headers = {'User-Agent': 'StocksDashboardApp/1.0 (contact@stocksdashboard.app)'}
        resp = requests.get("https://www.sec.gov/files/company_tickers.json", headers=headers, timeout=6)
        if resp.status_code == 200:
            data = resp.json()
            cik_map = {}
            for v in data.values():
                t = str(v.get('ticker', '')).upper().strip()
                c = str(v.get('cik_str', '')).zfill(10)
                if t and c:
                    cik_map[t] = c
                    cik_map[t.replace('-', '.')] = c
                    cik_map[t.replace('.', '-')] = c
            return cik_map
    except Exception:
        pass
    return {}


def _detect_statement_currency(ticker_symbol: str) -> str:
    """Detect the financial reporting currency directly from Yahoo fundamentals-timeseries."""
    try:
        url = (
            f"https://query2.finance.yahoo.com/ws/fundamentals-timeseries/v1/finance/timeseries/{ticker_symbol}"
            f"?symbol={ticker_symbol}&type=annualTotalRevenue,annualOperatingRevenue,annualNetIncome"
            f"&period1=1483142400&period2=1900000000"
        )
        r = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
            timeout=8,
        )
        if r.status_code == 200:
            res = r.json().get("timeseries", {}).get("result", [])
            for item in res:
                for k, v in item.items():
                    if k not in ("meta", "timestamp") and isinstance(v, list):
                        for pt in reversed(v):
                            if isinstance(pt, dict) and pt.get("currencyCode"):
                                return str(pt["currencyCode"]).strip()
    except Exception:
        pass
    return ""


def _to_fiscal_q_str(e_dt: pd.Timestamp) -> str:
    """
    Map a period-end timestamp to a consistent calendar-quarter key 'YYYYQ#'.
    For 52/53-week fiscal calendars that end 1-6 days into the next quarter
    (e.g. Jan 1-3, Apr 1-3, Jul 1-3, Oct 1-3), shift back 6 days to avoid collisions.
    """
    ts = pd.Timestamp(e_dt)
    if ts.month in (1, 4, 7, 10) and ts.day <= 6:
        ts = ts - pd.Timedelta(days=6)
    return ts.to_period('Q').strftime('%YQ%q')


def _fetch_sec_edgar_statements(ticker_symbol: str, splits_series: pd.Series = None, preferred_currency: str = None, cik_map: dict = None):
    """
    Fetch 10+ years of Annual (10-K/20-F/40-F) and Quarterly (10-Q) financial statements
    from the official SEC EDGAR XBRL API, automatically adjusting historical EPS and
    share counts for subsequent stock splits while keeping currency consistent.
    """
    empty = pd.DataFrame()
    try:
        sym = ticker_symbol.upper().strip()
        if sym.endswith(".TA"):
            return empty, empty, empty, empty, empty, empty
        if cik_map is None:
            cik_map = _get_sec_cik_map()
        cik = cik_map.get(sym)
        if not cik:
            return empty, empty, empty, empty, empty, empty

        headers = {'User-Agent': 'StocksDashboardApp/1.0 (contact@stocksdashboard.app)'}
        resp = requests.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json", headers=headers, timeout=10)
        if resp.status_code != 200:
            return empty, empty, empty, empty, empty, empty
        facts_json = resp.json().get('facts', {})
        gaap = {}
        # Merge ifrs-full first, then us-gaap on top so us-gaap takes precedence when both exist
        for ns in ['ifrs-full', 'us-gaap']:
            if ns in facts_json and isinstance(facts_json[ns], dict):
                gaap.update(facts_json[ns])
        if not gaap:
            return empty, empty, empty, empty, empty, empty

        pref_curr = _norm_currency_code(preferred_currency) if preferred_currency else None

        # Auto-detect the company's TRUE primary SEC reporting currency (e.g. EUR for SPOT,
        # TWD for TSM, CNY for BABA, USD for MELI/MSFT) by counting annual 10-K/20-F/40-F revenue filings.
        _rev_probe_concepts = [
            'RevenueFromContractWithCustomerExcludingAssessedTax',
            'RevenueFromContractWithCustomerIncludingAssessedTax',
            'Revenues', 'SalesRevenueNet', 'Revenue',
            'NetIncomeLoss', 'ProfitLoss',
        ]
        _curr_counts = {}
        for _rc in _rev_probe_concepts:
            _u_dict = gaap.get(_rc, {}).get('units', {})
            for _uk, _uvals in _u_dict.items():
                if not _uk or _uk.lower() == 'shares' or '/' in _uk:
                    continue
                _uk_norm = _norm_currency_code(_uk)
                _ann_cnt = sum(1 for _it in _uvals if _it.get('form') in ('10-K', '20-F', '40-F', '10-K/A', '20-F/A'))
                if _ann_cnt > 0:
                    _curr_counts[_uk_norm] = max(_curr_counts.get(_uk_norm, 0), _ann_cnt)
        if _curr_counts:
            _dominant_sec_curr = max(_curr_counts.items(), key=lambda kv: kv[1])[0]
            # Use dominant currency if none was requested OR if requested currency has < 3 annual filings
            if not pref_curr or _curr_counts.get(pref_curr, 0) < 3:
                pref_curr = _dominant_sec_curr

        def _pick_unit_items(units_dict, is_eps=False, is_shares=False):
            if not units_dict:
                return []
            if is_shares:
                return units_dict.get('shares') or next(iter(units_dict.values()), [])
            if is_eps:
                if pref_curr:
                    for uk, uvals in units_dict.items():
                        if uk.upper() == f"{pref_curr}/SHARES":
                            return uvals
                    return []
                return units_dict.get('USD/shares') or next(iter(units_dict.values()), [])
            if pref_curr:
                for uk, uvals in units_dict.items():
                    if uk.upper() == pref_curr:
                        return uvals
                return []
            return units_dict.get('USD') or next(iter(units_dict.values()), [])

        # Prepare timezone-naive splits series for split adjustment
        splits_clean = pd.Series(dtype=float)
        if splits_series is not None and not splits_series.empty:
            s_pos = splits_series[splits_series > 0].copy()
            if not s_pos.empty:
                s_pos.index = pd.to_datetime(s_pos.index).tz_localize(None)
                splits_clean = s_pos

        FIN_CONCEPTS = {
            'Total Revenue': [
                'RevenueFromContractWithCustomerExcludingAssessedTax',
                'RevenueFromContractWithCustomerIncludingAssessedTax',
                'Revenues', 'SalesRevenueNet', 'SalesRevenueGoodsNet',
                'TotalRevenuesAndOtherIncome', 'RevenuesNetOfInterestExpense',
                'InterestAndDividendIncomeOperating', 'Revenue'
            ],
            'Gross Profit': ['GrossProfit'],
            'Cost Of Revenue': [
                'CostOfGoodsAndServicesSold', 'CostOfRevenue',
                'CostOfGoodsSold', 'CostOfServices'
            ],
            'Operating Income': [
                'OperatingIncomeLoss', 'ProfitLossFromOperatingActivities',
                'IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest'
            ],
            'Net Income': [
                'NetIncomeLoss', 'ProfitLossAttributableToOwnersOfParent',
                'NetIncomeLossAvailableToCommonStockholdersBasic', 'ProfitLoss'
            ],
            'Diluted EPS': [
                'EarningsPerShareDiluted', 'DilutedEarningsLossPerShare',
                'EarningsPerShareBasicAndDiluted', 'IncomeLossFromContinuingOperationsPerDilutedShare'
            ],
            'Basic EPS': [
                'EarningsPerShareBasic', 'BasicEarningsLossPerShare',
                'EarningsPerShareBasicAndDiluted'
            ],
            'Diluted Average Shares': [
                'WeightedAverageNumberOfDilutedSharesOutstanding',
                'WeightedAverageNumberOfSharesOutstandingBasicAndDiluted',
                'WeightedAverageShares'
            ],
            'Basic Average Shares': [
                'WeightedAverageNumberOfSharesOutstandingBasic',
                'WeightedAverageNumberOfSharesOutstandingBasicAndDiluted'
            ],
        }

        CF_CONCEPTS = {
            'Operating Cash Flow': [
                'NetCashProvidedByUsedInOperatingActivities',
                'NetCashProvidedByUsedInOperatingActivitiesContinuingOperations',
                'CashFlowsFromUsedInOperatingActivities'
            ],
            'Capital Expenditure': [
                'PaymentsToAcquirePropertyPlantAndEquipment',
                'PaymentsToAcquireProductiveAssets',
                'CapitalExpendituresIncurredButNotYetPaid',
                'PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities'
            ],
            'Stock Based Compensation': [
                'ShareBasedCompensation', 'AllocatedShareBasedCompensationExpense'
            ],
        }

        BS_CONCEPTS = {
            'Total Assets': ['Assets'],
            'Total Liabilities Net Minority Interest': ['Liabilities'],
            'Stockholders Equity': [
                'StockholdersEquity',
                'StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest',
                'EquityAttributableToOwnersOfParent', 'Equity'
            ],
            'Cash And Cash Equivalents': [
                'CashAndCashEquivalentsAtCarryingValue',
                'CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents',
                'CashAndCashEquivalents'
            ],
            'Total Current Assets': ['AssetsCurrent', 'CurrentAssets'],
            'Total Current Liabilities': ['LiabilitiesCurrent', 'CurrentLiabilities'],
            'Long Term Debt': [
                'LongTermDebtNoncurrent', 'LongTermDebtAndCapitalLeaseObligations', 'LongTermDebt'
            ],
            'Current Debt': ['LongTermDebtCurrent', 'ShortTermBorrowings', 'DebtCurrent'],
            'Total Debt': [
                'DebtInstrumentCarryingAmount',
                'LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities'
            ],
        }

        annual_forms = {'10-K', '10-K/A', '20-F', '20-F/A', '40-F', '40-F/A'}
        primary_fin_forms = annual_forms | {'10-Q', '10-Q/A', 'S-1', 'S-1/A', '6-K', '6-K/A'}
        skip_proxy_forms = {'DEF 14A', 'DEF 14A/A', 'PRE 14A', 'DEFA14A'}

        # Fast memoized date & fiscal-quarter parsers (~100x faster than calling pd.to_datetime 20,000x on 0.1 CPU!)
        _min_yr_keep = pd.Timestamp.now().year - 12
        _ts_cache = {}
        def _fast_ts(s):
            v = _ts_cache.get(s)
            if v is None:
                v = pd.Timestamp(s)
                _ts_cache[s] = v
            return v

        _q_cache = {}
        def _fast_q(e_dt):
            v = _q_cache.get(e_dt)
            if v is None:
                v = _to_fiscal_q_str(e_dt)
                _q_cache[e_dt] = v
            return v

        def _find_match_by_start(entries, target_start, max_end=None):
            best = None
            best_diff = 999
            for ent in entries:
                if max_end is not None and ent['end'] >= max_end:
                    continue
                diff = abs((ent['start'] - target_start).days)
                if diff <= 6:
                    if diff < best_diff or (diff == best_diff and (best is None or ent['filed'] > best['filed'])):
                        best = ent
                        best_diff = diff
            return best

        def _extract_flow_group(concept_dict):
            ann_cols = {}
            q_cols = {}
            ann_q_map = {}  # col -> Series indexed by quarter string of the annual period end
            for col_name, tags in concept_dict.items():
                is_eps = 'EPS' in col_name
                is_shares = 'Shares' in col_name
                s_ann_combined = pd.Series(dtype=float)
                s_q_combined = pd.Series(dtype=float)
                s_ann_q_combined = pd.Series(dtype=float)

                for tag in tags:
                    if tag not in gaap:
                        continue
                    units_dict = gaap[tag].get('units', {})
                    items = _pick_unit_items(units_dict, is_eps=is_eps, is_shares=is_shares)
                    if not items:
                        continue

                    # Deduplicate by (start, end) preferring primary financial filings over proxy/other forms, then latest filed
                    by_span = {}
                    for it in items:
                        if 'start' not in it or 'end' not in it or it.get('val') is None:
                            continue
                        _end_s = it['end']
                        if len(_end_s) >= 4 and _end_s[:4].isdigit() and int(_end_s[:4]) < _min_yr_keep:
                            continue
                        form_u = str(it.get('form', '') or '').upper().strip()
                        if form_u in skip_proxy_forms:
                            continue
                        s_dt = _fast_ts(it['start'])
                        e_dt = _fast_ts(_end_s)
                        f_dt = _fast_ts(it.get('filed', _end_s))
                        val = float(it['val'])
                        if (is_eps or is_shares) and not splits_clean.empty:
                            later_splits = splits_clean[splits_clean.index > f_dt]
                            factor = float(later_splits.prod()) if not later_splits.empty else 1.0
                            val = (val / factor) if is_eps else (val * factor)
                        is_prim = form_u in primary_fin_forms
                        key_span = (s_dt, e_dt)
                        prev_ent = by_span.get(key_span)
                        if prev_ent is None or (is_prim, f_dt) >= (prev_ent['is_prim'], prev_ent['filed']):
                            by_span[key_span] = {
                                'start': s_dt,
                                'end': e_dt,
                                'days': (e_dt - s_dt).days,
                                'filed': f_dt,
                                'is_prim': is_prim,
                                'val': val,
                                'form': form_u,
                                'fp': it.get('fp', ''),
                            }

                    a_rows = []
                    standalone_q, ytd6, ytd9, fy_list = [], [], [], []
                    for ent in by_span.values():
                        days = ent['days']
                        e_dt = ent['end']
                        form, fp = ent['form'], ent['fp']
                        if 325 <= days <= 390 and (form in annual_forms or fp == 'FY'):
                            yr = (e_dt - pd.Timedelta(days=6)).year if (e_dt.month == 1 and e_dt.day <= 6) else e_dt.year
                            qp = _fast_q(e_dt)
                            a_rows.append({'year': yr, 'q_period': qp, 'filed': ent['filed'], 'val': ent['val']})
                            fy_list.append(ent)
                        elif 65 <= days <= 115:
                            standalone_q.append(ent)
                        elif 155 <= days <= 205:
                            ytd6.append(ent)
                        elif 245 <= days <= 295:
                            ytd9.append(ent)

                    if a_rows:
                        df_a_tag = pd.DataFrame(a_rows).sort_values('filed')
                        s_a = df_a_tag.groupby('year').last()['val']
                        s_aq = df_a_tag.groupby('q_period').last()['val']
                        s_ann_combined = s_a if s_ann_combined.empty else s_ann_combined.combine_first(s_a)
                        s_ann_q_combined = s_aq if s_ann_q_combined.empty else s_ann_q_combined.combine_first(s_aq)

                    # Build standalone quarters map, then reconstruct missing Q2/Q3/Q4 from YTD cumulative filings
                    q_tag_map = {}
                    q_tag_filed = {}
                    for ent in sorted(standalone_q, key=lambda x: x['filed']):
                        qp = _to_fiscal_q_str(ent['end'])
                        q_tag_map[qp] = ent['val']
                        q_tag_filed[qp] = ent['filed']

                    if is_shares:
                        # Weighted-average shares are non-additive: fill missing Q2/Q3/Q4 from YTD / FY averages
                        for ent in sorted(ytd6 + ytd9 + fy_list, key=lambda x: x['filed']):
                            qp = _to_fiscal_q_str(ent['end'])
                            if qp not in q_tag_map:
                                q_tag_map[qp] = ent['val']
                    else:
                        # Reconstruct Q2 = YTD_6M - Q1
                        for ent6 in sorted(ytd6, key=lambda x: x['filed']):
                            qp2 = _to_fiscal_q_str(ent6['end'])
                            if qp2 not in q_tag_map:
                                m1 = _find_match_by_start(standalone_q, ent6['start'], max_end=ent6['end'] - pd.Timedelta(days=45))
                                if m1 is not None:
                                    q_tag_map[qp2] = ent6['val'] - m1['val']
                        # Reconstruct Q3 = YTD_9M - YTD_6M
                        for ent9 in sorted(ytd9, key=lambda x: x['filed']):
                            qp3 = _to_fiscal_q_str(ent9['end'])
                            if qp3 not in q_tag_map:
                                m6 = _find_match_by_start(ytd6, ent9['start'], max_end=ent9['end'] - pd.Timedelta(days=45))
                                if m6 is not None:
                                    q_tag_map[qp3] = ent9['val'] - m6['val']
                        # Reconstruct Q4 = FY - YTD_9M
                        for ent_fy in sorted(fy_list, key=lambda x: x['filed']):
                            qp4 = _to_fiscal_q_str(ent_fy['end'])
                            if qp4 not in q_tag_map:
                                m9 = _find_match_by_start(ytd9, ent_fy['start'], max_end=ent_fy['end'] - pd.Timedelta(days=45))
                                if m9 is not None:
                                    q_tag_map[qp4] = ent_fy['val'] - m9['val']

                    if q_tag_map:
                        s_q = pd.Series(q_tag_map).sort_index()
                        s_q_combined = s_q if s_q_combined.empty else s_q_combined.combine_first(s_q)

                if not s_ann_combined.empty:
                    ann_cols[col_name] = s_ann_combined
                if not s_ann_q_combined.empty:
                    ann_q_map[col_name] = s_ann_q_combined
                if not s_q_combined.empty:
                    q_cols[col_name] = s_q_combined

            df_ann_out = pd.DataFrame(ann_cols).sort_index() if ann_cols else pd.DataFrame()
            df_q_out = pd.DataFrame(q_cols).sort_index() if q_cols else pd.DataFrame()

            # Cross-tag fallback: fill any remaining missing Q4 in df_q_out using Annual - (Q1 + Q2 + Q3)
            if not df_q_out.empty and ann_q_map:
                for col_name, s_aq in ann_q_map.items():
                    if col_name not in df_q_out.columns:
                        continue
                    is_shares = 'Shares' in col_name
                    for qp_str, ann_val in s_aq.items():
                        if pd.isna(ann_val):
                            continue
                        if qp_str not in df_q_out.index or pd.isna(df_q_out.loc[qp_str, col_name]):
                            try:
                                p_obj = pd.Period(qp_str, freq='Q')
                                prev_qs = [(p_obj - i).strftime('%YQ%q') for i in (1, 2, 3)]
                                if is_shares:
                                    df_q_out.loc[qp_str, col_name] = ann_val
                                elif all(pq in df_q_out.index and not pd.isna(df_q_out.loc[pq, col_name]) for pq in prev_qs):
                                    q4_val = ann_val - sum(float(df_q_out.loc[pq, col_name]) for pq in prev_qs)
                                    df_q_out.loc[qp_str, col_name] = q4_val
                            except Exception:
                                pass
                df_q_out = df_q_out.sort_index()

            return df_ann_out, df_q_out

        def _extract_bs_group(concept_dict):
            ann_cols = {}
            q_cols = {}
            for col_name, tags in concept_dict.items():
                s_ann_combined = pd.Series(dtype=float)
                s_q_combined = pd.Series(dtype=float)
                for tag in tags:
                    if tag not in gaap:
                        continue
                    units_dict = gaap[tag].get('units', {})
                    items = _pick_unit_items(units_dict, is_eps=False, is_shares=False)
                    if not items:
                        continue
                    a_rows, q_rows = [], []
                    for it in items:
                        if 'end' not in it or 'start' in it or it.get('val') is None:
                            continue
                        _end_s = it['end']
                        if len(_end_s) >= 4 and _end_s[:4].isdigit() and int(_end_s[:4]) < _min_yr_keep:
                            continue
                        e_dt = _fast_ts(_end_s)
                        f_dt = _fast_ts(it.get('filed', _end_s))
                        val = float(it['val'])
                        form = it.get('form', '')
                        fp = it.get('fp', '')
                        qp = _fast_q(e_dt)
                        q_rows.append({'q_period': qp, 'filed': f_dt, 'val': val})
                        if form in annual_forms or fp == 'FY':
                            yr = (e_dt - pd.Timedelta(days=6)).year if (e_dt.month == 1 and e_dt.day <= 6) else e_dt.year
                            a_rows.append({'year': yr, 'filed': f_dt, 'val': val})
                    if a_rows:
                        s_a = pd.DataFrame(a_rows).sort_values('filed').groupby('year').last()['val']
                        s_ann_combined = s_a if s_ann_combined.empty else s_ann_combined.combine_first(s_a)
                    if q_rows:
                        s_q = pd.DataFrame(q_rows).sort_values('filed').groupby('q_period').last()['val']
                        s_q_combined = s_q if s_q_combined.empty else s_q_combined.combine_first(s_q)
                if not s_ann_combined.empty:
                    ann_cols[col_name] = s_ann_combined
                if not s_q_combined.empty:
                    q_cols[col_name] = s_q_combined
            df_ann_out = pd.DataFrame(ann_cols).sort_index() if ann_cols else pd.DataFrame()
            df_q_out = pd.DataFrame(q_cols).sort_index() if q_cols else pd.DataFrame()
            return df_ann_out, df_q_out

        df_fin_sec_a, df_fin_sec_q = _extract_flow_group(FIN_CONCEPTS)
        df_cf_sec_a, df_cf_sec_q   = _extract_flow_group(CF_CONCEPTS)
        df_bs_sec_a, df_bs_sec_q   = _extract_bs_group(BS_CONCEPTS)

        # Post-process Income Statement derived columns
        for df_f in (df_fin_sec_a, df_fin_sec_q):
            if df_f.empty:
                continue
            if 'Total Revenue' in df_f.columns and 'Cost Of Revenue' in df_f.columns:
                if 'Gross Profit' not in df_f.columns:
                    df_f['Gross Profit'] = df_f['Total Revenue'] - df_f['Cost Of Revenue']
                else:
                    df_f['Gross Profit'] = df_f['Gross Profit'].combine_first(df_f['Total Revenue'] - df_f['Cost Of Revenue'])
            if 'Total Revenue' in df_f.columns and 'Gross Profit' in df_f.columns:
                if 'Cost Of Revenue' not in df_f.columns:
                    df_f['Cost Of Revenue'] = df_f['Total Revenue'] - df_f['Gross Profit']
                else:
                    df_f['Cost Of Revenue'] = df_f['Cost Of Revenue'].combine_first(df_f['Total Revenue'] - df_f['Gross Profit'])
            if 'Operating Income' in df_f.columns and 'EBIT' not in df_f.columns:
                df_f['EBIT'] = df_f['Operating Income']
            if 'Net Income' in df_f.columns and 'Normalized Income' not in df_f.columns:
                df_f['Normalized Income'] = df_f['Net Income']
            if 'Net Income' in df_f.columns and 'Diluted EPS' in df_f.columns:
                valid_eps = df_f['Diluted EPS'].replace(0, np.nan)
                implied_sh = (df_f['Net Income'] / valid_eps).where(lambda s: s > 0)
                if 'Diluted Average Shares' not in df_f.columns:
                    df_f['Diluted Average Shares'] = implied_sh
                else:
                    df_f['Diluted Average Shares'] = df_f['Diluted Average Shares'].combine_first(implied_sh)
            if 'Net Income' in df_f.columns and 'Basic EPS' in df_f.columns:
                valid_beps = df_f['Basic EPS'].replace(0, np.nan)
                implied_bsh = (df_f['Net Income'] / valid_beps).where(lambda s: s > 0)
                if 'Basic Average Shares' not in df_f.columns:
                    df_f['Basic Average Shares'] = implied_bsh
                else:
                    df_f['Basic Average Shares'] = df_f['Basic Average Shares'].combine_first(implied_bsh)
            if 'Net Income' in df_f.columns and 'Diluted Average Shares' in df_f.columns:
                valid_sh = df_f['Diluted Average Shares'].replace(0, np.nan)
                if 'Diluted EPS' not in df_f.columns:
                    df_f['Diluted EPS'] = df_f['Net Income'] / valid_sh
                else:
                    df_f['Diluted EPS'] = df_f['Diluted EPS'].combine_first(df_f['Net Income'] / valid_sh)

        # Post-process Cash Flow derived columns
        for df_c in (df_cf_sec_a, df_cf_sec_q):
            if df_c.empty:
                continue
            if 'Capital Expenditure' in df_c.columns:
                capex_abs = df_c['Capital Expenditure'].abs()
                df_c['Capital Expenditure'] = -capex_abs
                if 'Operating Cash Flow' in df_c.columns:
                    df_c['Free Cash Flow'] = df_c['Operating Cash Flow'] - capex_abs.fillna(0)
            elif 'Operating Cash Flow' in df_c.columns:
                df_c['Free Cash Flow'] = df_c['Operating Cash Flow']

        # Post-process Balance Sheet derived columns
        for df_b in (df_bs_sec_a, df_bs_sec_q):
            if df_b.empty:
                continue
            if 'Long Term Debt' in df_b.columns or 'Current Debt' in df_b.columns:
                lt_d = df_b['Long Term Debt'] if 'Long Term Debt' in df_b.columns else pd.Series(0.0, index=df_b.index)
                cur_d = df_b['Current Debt'] if 'Current Debt' in df_b.columns else pd.Series(0.0, index=df_b.index)
                both_na = lt_d.isna() & cur_d.isna()
                sum_debt = (lt_d.fillna(0) + cur_d.fillna(0)).mask(both_na)
                if 'Total Debt' not in df_b.columns:
                    df_b['Total Debt'] = sum_debt
                else:
                    df_b['Total Debt'] = df_b['Total Debt'].combine_first(sum_debt)
            if 'Total Assets' in df_b.columns and 'Stockholders Equity' in df_b.columns:
                implied_liab = df_b['Total Assets'] - df_b['Stockholders Equity']
                if 'Total Liabilities Net Minority Interest' not in df_b.columns:
                    df_b['Total Liabilities Net Minority Interest'] = implied_liab
                else:
                    df_b['Total Liabilities Net Minority Interest'] = df_b['Total Liabilities Net Minority Interest'].combine_first(implied_liab)
            if 'Total Current Assets' in df_b.columns and 'Current Assets' not in df_b.columns:
                df_b['Current Assets'] = df_b['Total Current Assets']
            if 'Total Current Liabilities' in df_b.columns and 'Current Liabilities' not in df_b.columns:
                df_b['Current Liabilities'] = df_b['Total Current Liabilities']

        if pref_curr and not df_fin_sec_a.empty:
            df_fin_sec_a.attrs["currency_code"] = pref_curr
        return df_fin_sec_a, df_bs_sec_a, df_cf_sec_a, df_fin_sec_q, df_bs_sec_q, df_cf_sec_q
    except Exception:
        return empty, empty, empty, empty, empty, empty


def _merge_sec_with_yf(yf_df: pd.DataFrame, sec_df: pd.DataFrame, max_periods: int = 10) -> pd.DataFrame:
    """Merge yfinance DataFrame with SEC EDGAR DataFrame, keeping up to max_periods."""
    if (yf_df is None or yf_df.empty) and (sec_df is None or sec_df.empty):
        return pd.DataFrame()
    if sec_df is None or sec_df.empty:
        return yf_df.tail(max_periods)
    if yf_df is None or yf_df.empty:
        return sec_df.tail(max_periods)
    try:
        yf_clean = yf_df.apply(pd.to_numeric, errors='coerce')
        sec_clean = sec_df.apply(pd.to_numeric, errors='coerce')
        merged = yf_clean.combine_first(sec_clean).sort_index()
        # Drop completely empty rows (e.g., stub years with all NaNs)
        merged = merged.dropna(how='all')
        # For income statements, ensure primary revenue/income metrics aren't all NaN on stub rows
        core_cols = [c for c in ['Total Revenue', 'Operating Revenue', 'Net Income', 'Total Assets', 'Operating Cash Flow'] if c in merged.columns]
        if core_cols:
            merged = merged.dropna(subset=core_cols, how='all')
        return merged.tail(max_periods)
    except Exception:
        return yf_df.tail(max_periods)


def _lookup_fx_series_rate(fx_series: pd.Series, fx_spot: float, dt: pd.Timestamp) -> float:
    """Return historical FX rate on or right before `dt`, falling back to earliest or spot rate."""
    try:
        if fx_series is not None and not fx_series.empty:
            pos = int(fx_series.index.searchsorted(pd.Timestamp(dt).normalize(), side="right")) - 1
            val = float(fx_series.iloc[pos]) if pos >= 0 else float(fx_series.iloc[0])
            if np.isfinite(val) and val > 0:
                return val
    except Exception:
        pass
    return float(fx_spot) if fx_spot and np.isfinite(fx_spot) and fx_spot > 0 else 1.0


def _convert_statement_df_to_usd(df: pd.DataFrame, from_curr: str, is_quarterly: bool = False) -> pd.DataFrame:
    """
    Single idempotent statement currency conversion routed through money.py (Stage 3 P0-2).
    Attaches StatementCurrencyContext to out.attrs['currency_context'] so double-conversion is impossible.
    """
    fc = _norm_currency_code(from_curr or "USD")
    if df is None or df.empty:
        return df
    try:
        fx_spot, fx_series = (1.0, None) if fc == "USD" else get_fx_data(fc, "USD")
        out, _ctx = convert_statement_df(
            df,
            reporting_currency=fc,
            to_currency="USD",
            fx_spot=fx_spot,
            fx_series=fx_series,
            is_quarterly=is_quarterly,
        )
        return out
    except Exception:
        return df


def _scale_adr_eps_if_needed(src_fin_q: pd.DataFrame, ref_fin_q: pd.DataFrame = None,
                             ref_shares: float = None) -> pd.DataFrame:
    """
    Align source `Diluted EPS` / `Basic EPS` to ADR / reference per-share scale when overlapping
    quarters (or `Net Income / Diluted EPS` vs `ref_shares`) reveal an integer ADR multiple.
    """
    if src_fin_q is None or src_fin_q.empty or "Diluted EPS" not in src_fin_q.columns:
        return src_fin_q
    try:
        ratios = []
        if ref_fin_q is not None and not ref_fin_q.empty and "Diluted EPS" in ref_fin_q.columns:
            common = src_fin_q.index.intersection(ref_fin_q.index)
            for idx in common:
                sv = pd.to_numeric(src_fin_q.loc[idx, "Diluted EPS"], errors="coerce")
                rv = pd.to_numeric(ref_fin_q.loc[idx, "Diluted EPS"], errors="coerce")
                if pd.notna(sv) and pd.notna(rv) and abs(sv) > 1e-4 and abs(rv) > 1e-4 and (sv * rv > 0):
                    ratios.append(float(rv) / float(sv))
        if not ratios and ref_shares and ref_shares > 1 and "Net Income" in src_fin_q.columns:
            sub = src_fin_q[["Net Income", "Diluted EPS"]].apply(pd.to_numeric, errors="coerce").dropna().tail(4)
            for _, row in sub.iterrows():
                if abs(row["Diluted EPS"]) > 0.02 and (row["Net Income"] * row["Diluted EPS"] > 0):
                    implied_sh = float(row["Net Income"]) / float(row["Diluted EPS"])
                    if implied_sh > 0:
                        ratios.append(implied_sh / float(ref_shares))
        if not ratios:
            return src_fin_q
        med_r = float(np.median(ratios))
        if not (med_r >= 1.8 or med_r <= 0.55):
            return src_fin_q
        if med_r >= 1.8 and abs(med_r - round(med_r)) / med_r < 0.18:
            mult = float(round(med_r))
        elif med_r <= 0.55 and abs((1.0 / med_r) - round(1.0 / med_r)) / (1.0 / med_r) < 0.18:
            mult = 1.0 / float(round(1.0 / med_r))
        else:
            mult = med_r
        out = src_fin_q.copy()
        for col in ("Diluted EPS", "Basic EPS"):
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce") * mult
        return out
    except Exception:
        return src_fin_q


def _fetch_stockanalysis_quarterly(ticker_symbol: str, fin_curr: str,
                                   ref_fin_q: pd.DataFrame = None,
                                   ref_shares: float = None):
    """
    Fetch ~20 quarters (5 years) of Income Statement, Balance Sheet & Cash Flow from
    StockAnalysis SSR HTML tables (especially valuable for foreign 20-F/6-K and `.TA` stocks).
    Converts values to `fin_curr` and aligns EPS to ADR scale if needed.
    """
    import re
    from bs4 import BeautifulSoup

    empty = (pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    sym = (ticker_symbol or "").strip().upper()
    if not sym:
        return empty

    if sym.endswith(".TA"):
        base_sym = sym[:-3]
        base_urls = [
            f"https://stockanalysis.com/quote/tlv/{base_sym}",
            f"https://stockanalysis.com/stocks/{base_sym.lower()}",
        ]
    elif "-" in sym:
        base_urls = [
            f"https://stockanalysis.com/stocks/{sym.lower().replace('-', '.')}",
            f"https://stockanalysis.com/stocks/{sym.lower()}",
        ]
    else:
        base_urls = [f"https://stockanalysis.com/stocks/{sym.lower()}"]

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    unit_scale_map = {"billions": 1e9, "millions": 1e6, "thousands": 1e3}
    fx_cache: dict[str, tuple[float, pd.Series]] = {}

    def _parse_sa_page(html_text: str, row_spec: dict):
        soup = BeautifulSoup(html_text, "html.parser")
        tbl = soup.find("table")
        if tbl is None:
            return pd.DataFrame()
        page_txt = soup.get_text(" ", strip=True)
        sa_curr = fin_curr
        unit_mult = 1e6
        m_note = re.search(
            r"Financials in\s+(?:(billions|millions|thousands)\s+)?([A-Za-z]{3})\b",
            page_txt, re.IGNORECASE
        )
        if m_note:
            if m_note.group(1):
                unit_mult = unit_scale_map.get(m_note.group(1).lower(), 1e6)
            else:
                unit_mult = 1.0
            sa_curr = _norm_currency_code(m_note.group(2).upper())

        if sa_curr not in fx_cache:
            fx_cache[sa_curr] = get_fx_data(sa_curr, fin_curr) if sa_curr != fin_curr else (1.0, pd.Series(dtype=float))
        fx_spot, fx_series = fx_cache[sa_curr]

        q_keys = []
        q_dates = []
        raw_rows = tbl.find_all("tr")
        for tr_el in raw_rows:
            cells = [c.get_text(" ", strip=True) for c in tr_el.find_all(["th", "td"])]
            if len(cells) < 2:
                continue
            c0 = re.sub(r"\s+", " ", cells[0]).strip().lower()
            if c0.startswith("period ending"):
                parsed_q, parsed_dt = [], []
                for cell in cells[1:]:
                    m_dt = re.search(r"([A-Za-z]{3}\s+\d{1,2},\s+\d{4})", cell)
                    dt_val = pd.to_datetime(m_dt.group(1) if m_dt else cell, errors="coerce")
                    if pd.notna(dt_val):
                        parsed_q.append(_to_fiscal_q_str(dt_val))
                        parsed_dt.append(dt_val.normalize())
                    else:
                        parsed_q.append(None)
                        parsed_dt.append(None)
                if any(parsed_q):
                    q_keys, q_dates = parsed_q, parsed_dt
                    break

        if not q_keys and raw_rows:
            for tr_el in raw_rows[:2]:
                cells = [c.get_text(" ", strip=True) for c in tr_el.find_all(["th", "td"])]
                c0 = re.sub(r"\s+", " ", cells[0]).strip().lower()
                if c0.startswith("fiscal quarter") and len(cells) >= 2:
                    for cell in cells[1:]:
                        m_fq = re.search(r"Q([1-4])\s+(\d{4})", cell, re.IGNORECASE)
                        if m_fq:
                            q_str = f"{m_fq.group(2)}Q{m_fq.group(1)}"
                            q_keys.append(q_str)
                            q_dates.append(pd.Period(q_str, freq="Q").end_time.normalize())
                        else:
                            q_keys.append(None)
                            q_dates.append(None)
                    break

        if not q_keys or not any(q_keys):
            return pd.DataFrame()

        data_by_q: dict[str, dict[str, float]] = {}
        for tr_el in raw_rows:
            cells = [c.get_text(" ", strip=True) for c in tr_el.find_all(["th", "td"])]
            if len(cells) < 2:
                continue
            label = re.sub(r"\s+", " ", cells[0]).strip().lower()
            target = row_spec.get(label)
            if not target:
                continue
            std_col, is_per_share, negate = target
            for col_i, cell_val in enumerate(cells[1:]):
                if col_i >= len(q_keys) or not q_keys[col_i]:
                    continue
                s_val = cell_val.strip().replace(",", "")
                if not s_val or s_val in ("-", "—", "N/A", "nan") or s_val.endswith("%"):
                    continue
                try:
                    num = float(s_val)
                except ValueError:
                    continue
                if not np.isfinite(num):
                    continue
                q_str = q_keys[col_i]
                q_dt = q_dates[col_i]
                fx_rate = _lookup_fx_series_rate(fx_series, fx_spot, q_dt) if q_dt is not None else (fx_spot or 1.0)
                scaled = (num * fx_rate) if is_per_share else (num * unit_mult * fx_rate)
                if negate:
                    scaled = -abs(scaled)
                row_d = data_by_q.setdefault(q_str, {})
                if std_col not in row_d:
                    row_d[std_col] = scaled

        if not data_by_q:
            return pd.DataFrame()
        df = pd.DataFrame.from_dict(data_by_q, orient="index")
        df.index = df.index.astype(str)
        return df.sort_index()

    fin_spec = {
        "revenue": ("Total Revenue", False, False),
        "revenue revenue growth": ("Total Revenue", False, False),
        "gross profit": ("Gross Profit", False, False),
        "gross profit gross profit growth": ("Gross Profit", False, False),
        "operating income": ("Operating Income", False, False),
        "operating income operating income growth": ("Operating Income", False, False),
        "net income": ("Net Income", False, False),
        "net income net income growth": ("Net Income", False, False),
        "net income common": ("Net Income", False, False),
        "net income common net income growth": ("Net Income", False, False),
        "earnings per share": ("Diluted EPS", True, False),
        "earnings per share eps growth": ("Diluted EPS", True, False),
        "eps (diluted)": ("Diluted EPS", True, False),
        "diluted eps": ("Diluted EPS", True, False),
    }
    bs_spec = {
        "cash & equivalents": ("Cash And Cash Equivalents", False, False),
        "cash and equivalents": ("Cash And Cash Equivalents", False, False),
        "cash & short-term investments": ("Cash Cash Equivalents And Short Term Investments", False, False),
        "total current assets": ("Current Assets", False, False),
        "total assets": ("Total Assets", False, False),
        "total debt": ("Total Debt", False, False),
        "shareholders' equity": ("Stockholders Equity", False, False),
        "stockholders' equity": ("Stockholders Equity", False, False),
        "total equity": ("Stockholders Equity", False, False),
    }
    cf_spec = {
        "operating cash flow": ("Operating Cash Flow", False, False),
        "operating cash flow operating cash flow growth (yoy)": ("Operating Cash Flow", False, False),
        "capital expenditures": ("Capital Expenditure", False, True),
        "capital expenditure": ("Capital Expenditure", False, True),
        "free cash flow": ("Free Cash Flow", False, False),
    }

    winning_base = None
    sa_fin_q = pd.DataFrame()
    for base in base_urls:
        try:
            r = requests.get(f"{base}/financials/?p=quarterly", headers=headers, timeout=4)
            if r.status_code == 200:
                parsed = _parse_sa_page(r.text, fin_spec)
                if not parsed.empty:
                    winning_base = base
                    sa_fin_q = parsed
                    break
        except Exception:
            continue

    if not winning_base:
        return empty

    sa_bs_q = pd.DataFrame()
    sa_cf_q = pd.DataFrame()
    for path_suffix, spec, assign_target in (
        ("/financials/balance-sheet/?p=quarterly", bs_spec, "bs"),
        ("/financials/cash-flow-statement/?p=quarterly", cf_spec, "cf"),
    ):
        try:
            r = requests.get(f"{winning_base}{path_suffix}", headers=headers, timeout=4)
            if r.status_code == 200:
                parsed = _parse_sa_page(r.text, spec)
                if assign_target == "bs":
                    sa_bs_q = parsed
                else:
                    sa_cf_q = parsed
        except Exception:
            pass

    if not sa_fin_q.empty:
        sa_fin_q = _scale_adr_eps_if_needed(sa_fin_q, ref_fin_q=ref_fin_q, ref_shares=ref_shares)
        if "Operating Income" in sa_fin_q.columns and "EBIT" not in sa_fin_q.columns:
            sa_fin_q["EBIT"] = sa_fin_q["Operating Income"]
        if "Net Income" in sa_fin_q.columns and "Normalized Income" not in sa_fin_q.columns:
            sa_fin_q["Normalized Income"] = sa_fin_q["Net Income"]

    return sa_fin_q, sa_bs_q, sa_cf_q


def _fetch_tradingview_quarterly(ticker_symbol: str, fin_curr: str,
                                  ref_fin_q: pd.DataFrame = None,
                                  ref_bs_q: pd.DataFrame = None,
                                  ref_shares: float = None):
    """
    Fetch up to 32 quarters (8 years) of historical quarterly fundamentals from TradingView
    Scanner API (`america` / `israel`) and convert from `fundamental_currency_code` into `fin_curr`.
    Includes overlap continuity checks so bank gross-vs-net revenue differences do not pollute data.
    """
    empty = (pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    sym = (ticker_symbol or "").strip().upper()
    if not sym:
        return empty

    if sym.endswith(".TA"):
        market = "israel"
        candidates = [sym[:-3]]
    else:
        market = "america"
        candidates = [sym]
        if "-" in sym:
            candidates.append(sym.replace("-", "."))

    cols = [
        "name", "fundamental_currency_code", "fiscal_period_end_fq",
        "total_revenue_fq_h", "gross_profit_fq_h", "net_income_fq_h",
        "earnings_per_share_diluted_fq_h", "free_cash_flow_fq_h",
        "capital_expenditures_unchanged_fq_h", "ebitda_fq_h",
        "total_assets_fq_h", "total_debt_fq_h",
    ]
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

    row_dict = None
    for cand in candidates:
        try:
            resp = requests.post(
                f"https://scanner.tradingview.com/{market}/scan",
                json={
                    "filter": [{"left": "name", "operation": "equal", "right": cand}],
                    "columns": cols,
                    "range": [0, 3],
                },
                headers=headers,
                timeout=4,
            )
            if resp.status_code == 200:
                items = resp.json().get("data", [])
                if items:
                    d_vals = items[0].get("d", [])
                    if len(d_vals) == len(cols):
                        row_dict = dict(zip(cols, d_vals))
                        if row_dict.get("fiscal_period_end_fq"):
                            break
        except Exception:
            continue

    if not row_dict or not row_dict.get("fiscal_period_end_fq"):
        return empty

    try:
        dt0 = pd.to_datetime(int(row_dict["fiscal_period_end_fq"]), unit="s", utc=True).tz_localize(None)
        p0 = pd.Period(_to_fiscal_q_str(dt0), freq="Q")
    except Exception:
        return empty

    tv_curr = _norm_currency_code(row_dict.get("fundamental_currency_code") or fin_curr)
    fx_spot, fx_series = get_fx_data(tv_curr, fin_curr) if tv_curr != fin_curr else (1.0, pd.Series(dtype=float))

    fin_fields = {
        "total_revenue_fq_h": "Total Revenue",
        "gross_profit_fq_h": "Gross Profit",
        "net_income_fq_h": "Net Income",
        "earnings_per_share_diluted_fq_h": "Diluted EPS",
        "ebitda_fq_h": "EBITDA",
    }
    bs_fields = {
        "total_assets_fq_h": "Total Assets",
        "total_debt_fq_h": "Total Debt",
    }

    max_len = max(
        (len(v) for k, v in row_dict.items() if k.endswith("_fq_h") and isinstance(v, list)),
        default=0
    )
    if max_len == 0:
        return empty

    fin_rows, bs_rows, cf_rows = {}, {}, {}
    for i in range(max_len):
        p_i = p0 - i
        q_str = str(p_i)
        q_dt = p_i.end_time.normalize()
        fx_rate = _lookup_fx_series_rate(fx_series, fx_spot, q_dt)

        f_d = {}
        for tv_k, std_k in fin_fields.items():
            arr = row_dict.get(tv_k)
            if isinstance(arr, list) and i < len(arr) and arr[i] is not None:
                try:
                    val = float(arr[i])
                    if np.isfinite(val):
                        f_d[std_k] = val * fx_rate
                except Exception:
                    pass
        if f_d:
            fin_rows[q_str] = f_d

        b_d = {}
        for tv_k, std_k in bs_fields.items():
            arr = row_dict.get(tv_k)
            if isinstance(arr, list) and i < len(arr) and arr[i] is not None:
                try:
                    val = float(arr[i])
                    if np.isfinite(val):
                        b_d[std_k] = val * fx_rate
                except Exception:
                    pass
        if b_d:
            bs_rows[q_str] = b_d

        fcf_arr = row_dict.get("free_cash_flow_fq_h")
        capex_arr = row_dict.get("capital_expenditures_unchanged_fq_h")
        fcf_val = (float(fcf_arr[i]) * fx_rate) if (isinstance(fcf_arr, list) and i < len(fcf_arr) and fcf_arr[i] is not None) else None
        capex_val = (abs(float(capex_arr[i])) * fx_rate) if (isinstance(capex_arr, list) and i < len(capex_arr) and capex_arr[i] is not None) else None
        c_d = {}
        if fcf_val is not None and np.isfinite(fcf_val):
            c_d["Free Cash Flow"] = fcf_val
        if capex_val is not None and np.isfinite(capex_val):
            c_d["Capital Expenditure"] = -capex_val
        if fcf_val is not None and capex_val is not None and np.isfinite(fcf_val) and np.isfinite(capex_val):
            c_d["Operating Cash Flow"] = fcf_val + capex_val
        if c_d:
            cf_rows[q_str] = c_d

    tv_fin_q = pd.DataFrame.from_dict(fin_rows, orient="index").sort_index() if fin_rows else pd.DataFrame()
    tv_bs_q = pd.DataFrame.from_dict(bs_rows, orient="index").sort_index() if bs_rows else pd.DataFrame()
    tv_cf_q = pd.DataFrame.from_dict(cf_rows, orient="index").sort_index() if cf_rows else pd.DataFrame()

    # Continuity check vs existing Yahoo/SEC/SA quarters (catches bank gross-vs-net revenue)
    if not tv_fin_q.empty and ref_fin_q is not None and not ref_fin_q.empty:
        if "Total Revenue" in tv_fin_q.columns and "Total Revenue" in ref_fin_q.columns:
            common = tv_fin_q.index.intersection(ref_fin_q.index)
            rev_ratios = []
            for idx in common:
                tv_r = pd.to_numeric(tv_fin_q.loc[idx, "Total Revenue"], errors="coerce")
                rf_r = pd.to_numeric(ref_fin_q.loc[idx, "Total Revenue"], errors="coerce")
                if pd.notna(tv_r) and pd.notna(rf_r) and tv_r > 0 and rf_r > 0:
                    rev_ratios.append(float(rf_r) / float(tv_r))
            if rev_ratios:
                med_rev_r = float(np.median(rev_ratios))
                if med_rev_r < 0.67 or med_rev_r > 1.5:
                    tv_fin_q = tv_fin_q.drop(columns=[c for c in ("Total Revenue", "Gross Profit") if c in tv_fin_q.columns])
        tv_fin_q = _scale_adr_eps_if_needed(tv_fin_q, ref_fin_q=ref_fin_q, ref_shares=ref_shares)

    if not tv_bs_q.empty and ref_bs_q is not None and not ref_bs_q.empty:
        if "Total Assets" in tv_bs_q.columns and "Total Assets" in ref_bs_q.columns:
            common = tv_bs_q.index.intersection(ref_bs_q.index)
            a_ratios = []
            for idx in common:
                tv_a = pd.to_numeric(tv_bs_q.loc[idx, "Total Assets"], errors="coerce")
                rf_a = pd.to_numeric(ref_bs_q.loc[idx, "Total Assets"], errors="coerce")
                if pd.notna(tv_a) and pd.notna(rf_a) and tv_a > 0 and rf_a > 0:
                    a_ratios.append(float(rf_a) / float(tv_a))
            if a_ratios:
                med_a_r = float(np.median(a_ratios))
                if med_a_r < 0.67 or med_a_r > 1.5:
                    tv_bs_q = pd.DataFrame()

    if not tv_fin_q.empty and "Net Income" in tv_fin_q.columns and "Normalized Income" not in tv_fin_q.columns:
        tv_fin_q["Normalized Income"] = tv_fin_q["Net Income"]

    return tv_fin_q, tv_bs_q, tv_cf_q


def _enrich_quarterly_history(ticker_symbol: str, fin_curr: str,
                              df_fin_q: pd.DataFrame, df_bs_q: pd.DataFrame, df_cf_q: pd.DataFrame,
                              ref_shares: float = None):
    """
    When Yahoo + SEC EDGAR leave < 30 quarters in core quarterly metrics (foreign 20-F/6-K filers,
    Israeli `.TA` stocks, or dimensional SEC gaps such as Visa EPS), backfill via StockAnalysis
    (up to 20Q GAAP) and TradingView Scanner (up to 32Q), then fill derived statement identities.
    """
    def _col_count(df: pd.DataFrame, col: str) -> int:
        if df is None or df.empty or col not in df.columns:
            return 0
        return int(pd.to_numeric(df[col], errors="coerce").notna().sum())

    def _min_core_depth() -> int:
        counts = [
            _col_count(df_fin_q, "Total Revenue"),
            _col_count(df_fin_q, "Net Income"),
            _col_count(df_fin_q, "Diluted EPS"),
            _col_count(df_fin_q, "Diluted Average Shares"),
            _col_count(df_cf_q, "Operating Cash Flow"),
            _col_count(df_cf_q, "Free Cash Flow"),
            _col_count(df_bs_q, "Total Assets"),
        ]
        return min(counts)

    # Only trigger external StockAnalysis / TradingView scrapers when core quarterly
    # Revenue history is genuinely sparse (< 8 quarters, e.g. foreign/TASE tickers).
    # In cloud mode, skip the slow 3-page StockAnalysis HTML scrape for US stocks and use fast TradingView only.
    _rev_q_count = _col_count(df_fin_q, "Total Revenue")
    if _rev_q_count < 8 and not (IS_CLOUD_MODE and "." not in ticker_symbol):
        try:
            sa_fin_q, sa_bs_q, sa_cf_q = _fetch_stockanalysis_quarterly(
                ticker_symbol, fin_curr, ref_fin_q=df_fin_q, ref_shares=ref_shares
            )
            df_fin_q = _merge_sec_with_yf(df_fin_q, sa_fin_q, max_periods=40)
            df_bs_q = _merge_sec_with_yf(df_bs_q, sa_bs_q, max_periods=40)
            df_cf_q = _merge_sec_with_yf(df_cf_q, sa_cf_q, max_periods=40)
        except Exception:
            pass

    if _col_count(df_fin_q, "Total Revenue") < 8:
        try:
            tv_fin_q, tv_bs_q, tv_cf_q = _fetch_tradingview_quarterly(
                ticker_symbol, fin_curr, ref_fin_q=df_fin_q, ref_bs_q=df_bs_q, ref_shares=ref_shares
            )
            df_fin_q = _merge_sec_with_yf(df_fin_q, tv_fin_q, max_periods=40)
            df_bs_q = _merge_sec_with_yf(df_bs_q, tv_bs_q, max_periods=40)
            df_cf_q = _merge_sec_with_yf(df_cf_q, tv_cf_q, max_periods=40)
        except Exception:
            pass

    # Post-merge derived identities on df_fin_q and df_cf_q
    try:
        if df_fin_q is not None and not df_fin_q.empty:
            rev = pd.to_numeric(df_fin_q["Total Revenue"], errors="coerce") if "Total Revenue" in df_fin_q.columns else None
            gp = pd.to_numeric(df_fin_q["Gross Profit"], errors="coerce") if "Gross Profit" in df_fin_q.columns else None
            cor = pd.to_numeric(df_fin_q["Cost Of Revenue"], errors="coerce") if "Cost Of Revenue" in df_fin_q.columns else None

            if rev is not None and gp is not None:
                derived_cor = rev - gp
                if cor is not None:
                    df_fin_q["Cost Of Revenue"] = cor.combine_first(derived_cor)
                else:
                    df_fin_q["Cost Of Revenue"] = derived_cor
            elif rev is not None and cor is not None:
                derived_gp = rev - cor.abs()
                df_fin_q["Gross Profit"] = gp.combine_first(derived_gp) if gp is not None else derived_gp

            if "Operating Income" in df_fin_q.columns and "EBIT" in df_fin_q.columns:
                op = pd.to_numeric(df_fin_q["Operating Income"], errors="coerce")
                eb = pd.to_numeric(df_fin_q["EBIT"], errors="coerce")
                df_fin_q["Operating Income"] = op.combine_first(eb)
                df_fin_q["EBIT"] = eb.combine_first(op)
            elif "Operating Income" in df_fin_q.columns:
                df_fin_q["EBIT"] = pd.to_numeric(df_fin_q["Operating Income"], errors="coerce")
            elif "EBIT" in df_fin_q.columns:
                df_fin_q["Operating Income"] = pd.to_numeric(df_fin_q["EBIT"], errors="coerce")

            if "Net Income" in df_fin_q.columns:
                ni = pd.to_numeric(df_fin_q["Net Income"], errors="coerce")
                if "Normalized Income" in df_fin_q.columns:
                    df_fin_q["Normalized Income"] = pd.to_numeric(df_fin_q["Normalized Income"], errors="coerce").combine_first(ni)
                else:
                    df_fin_q["Normalized Income"] = ni

                # Derive missing Diluted Average Shares from Net Income / Diluted EPS with plausibility bounds
                if "Diluted EPS" in df_fin_q.columns:
                    eps = pd.to_numeric(df_fin_q["Diluted EPS"], errors="coerce")
                    existing_sh = pd.to_numeric(df_fin_q["Diluted Average Shares"], errors="coerce") if "Diluted Average Shares" in df_fin_q.columns else pd.Series(np.nan, index=df_fin_q.index)
                    med_sh = existing_sh.dropna().median() if not existing_sh.dropna().empty else (float(ref_shares) if ref_shares and ref_shares > 1 else None)
                    valid_eps = (eps.abs() >= 0.05) & ((ni * eps) > 0)
                    est_sh = pd.Series(np.nan, index=df_fin_q.index, dtype=float)
                    est_sh[valid_eps] = ni[valid_eps] / eps[valid_eps]
                    if med_sh and np.isfinite(med_sh) and med_sh > 0:
                        est_sh = est_sh.where((est_sh >= 0.12 * med_sh) & (est_sh <= 4.0 * med_sh))
                    merged_sh = existing_sh.combine_first(est_sh)
                    if merged_sh.notna().any():
                        df_fin_q["Diluted Average Shares"] = merged_sh

                # Conversely derive missing Diluted EPS from Net Income / Diluted Average Shares
                if "Diluted Average Shares" in df_fin_q.columns:
                    sh = pd.to_numeric(df_fin_q["Diluted Average Shares"], errors="coerce")
                    existing_eps = pd.to_numeric(df_fin_q["Diluted EPS"], errors="coerce") if "Diluted EPS" in df_fin_q.columns else pd.Series(np.nan, index=df_fin_q.index)
                    est_eps = pd.Series(np.nan, index=df_fin_q.index, dtype=float)
                    valid_sh = sh > 0
                    est_eps[valid_sh] = ni[valid_sh] / sh[valid_sh]
                    merged_eps = existing_eps.combine_first(est_eps)
                    if merged_eps.notna().any():
                        df_fin_q["Diluted EPS"] = merged_eps
    except Exception:
        pass

    try:
        if df_cf_q is not None and not df_cf_q.empty:
            if "Operating Cash Flow" in df_cf_q.columns and "Capital Expenditure" in df_cf_q.columns:
                ocf = pd.to_numeric(df_cf_q["Operating Cash Flow"], errors="coerce")
                capex = pd.to_numeric(df_cf_q["Capital Expenditure"], errors="coerce")
                derived_fcf = ocf - capex.abs()
                if "Free Cash Flow" in df_cf_q.columns:
                    df_cf_q["Free Cash Flow"] = pd.to_numeric(df_cf_q["Free Cash Flow"], errors="coerce").combine_first(derived_fcf)
                else:
                    df_cf_q["Free Cash Flow"] = derived_fcf
    except Exception:
        pass

    return df_fin_q.tail(40), df_bs_q.tail(40), df_cf_q.tail(40)


def _fetch_direct_yahoo_chart(ticker_symbol: str, range_str: str = "10y", http_sess=None):
    """
    Fetch daily OHLCV + Dividends + Stock Splits + Chart Meta directly from Yahoo Finance v8 chart API
    without yfinance's getcrumb handshake (immune to YFRateLimitError on getcrumb).
    Tries query2 then query1 automatically. Returns (df_history, meta_dict).
    """
    try:
        _sess = http_sess or requests
        _hdrs = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        r = None
        for _host in ("query2.finance.yahoo.com", "query1.finance.yahoo.com"):
            url = f"https://{_host}/v8/finance/chart/{ticker_symbol}?range={range_str}&interval=1d&events=div,split"
            try:
                r = _sess.get(url, headers=_hdrs, timeout=4.5)
                if r.status_code == 200:
                    break
            except Exception:
                continue
        if r is None or r.status_code != 200:
            return pd.DataFrame(), {}
        res = r.json().get("chart", {}).get("result", [])
        if not res:
            return pd.DataFrame(), {}
        d = res[0]
        meta = d.get("meta") or {}
        ts = d.get("timestamp", [])
        if not ts:
            return pd.DataFrame(), meta
        q = d.get("indicators", {}).get("quote", [{}])[0]
        tz_name = meta.get("exchangeTimezoneName") or "America/New_York"
        try:
            idx = pd.to_datetime(ts, unit="s", utc=True).tz_convert(tz_name).normalize()
        except Exception:
            idx = pd.to_datetime(ts, unit="s", utc=True).tz_localize(None).normalize()
        df = pd.DataFrame({
            "Open": pd.to_numeric(q.get("open", []), errors="coerce"),
            "High": pd.to_numeric(q.get("high", []), errors="coerce"),
            "Low": pd.to_numeric(q.get("low", []), errors="coerce"),
            "Close": pd.to_numeric(q.get("close", []), errors="coerce"),
            "Volume": pd.to_numeric(q.get("volume", []), errors="coerce"),
        }, index=idx)
        df = df.dropna(subset=["Close"])
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df["Dividends"] = 0.0
        df["Stock Splits"] = 0.0

        divs = d.get("events", {}).get("dividends", {})
        for k, v in divs.items():
            try:
                dt = pd.to_datetime(int(k), unit="s", utc=True).tz_convert(tz_name).normalize()
                amt = float(v.get("amount", 0.0))
                pos = df.index.searchsorted(dt)
                if pos < len(df.index):
                    df.iloc[pos, df.columns.get_loc("Dividends")] = amt
            except Exception:
                pass

        splits = d.get("events", {}).get("splits", {})
        for k, v in splits.items():
            try:
                dt = pd.to_datetime(int(k), unit="s", utc=True).tz_convert(tz_name).normalize()
                num = float(v.get("numerator", 1.0))
                den = float(v.get("denominator", 1.0))
                if den > 0:
                    pos = df.index.searchsorted(dt)
                    if pos < len(df.index):
                        df.iloc[pos, df.columns.get_loc("Stock Splits")] = num / den
            except Exception:
                pass

        return df, meta
    except Exception:
        return pd.DataFrame(), {}


def _normalize_sec_adr_shares(sec_fin_a: pd.DataFrame, sec_fin_q: pd.DataFrame,
                                yf_fin_a: pd.DataFrame, yf_fin_q: pd.DataFrame,
                                ref_shares: float = None):
    """
    If SEC 20-F reports ordinary shares while Yahoo/trading uses ADRs (e.g. BABA 8:1, TSM 5:1),
    scale SEC share counts and EPS so the merged 10-year series stays on a consistent ADR basis.
    """
    try:
        ratios = []
        if sec_fin_a is not None and not sec_fin_a.empty:
            for sh_col in ("Diluted Average Shares", "Basic Average Shares"):
                if sh_col in sec_fin_a.columns and yf_fin_a is not None and not yf_fin_a.empty and sh_col in yf_fin_a.columns:
                    common = sec_fin_a.index.intersection(yf_fin_a.index)
                    for idx in common:
                        s_v = pd.to_numeric(sec_fin_a.loc[idx, sh_col], errors="coerce")
                        y_v = pd.to_numeric(yf_fin_a.loc[idx, sh_col], errors="coerce")
                        if pd.notna(s_v) and pd.notna(y_v) and s_v > 0 and y_v > 0:
                            ratios.append(float(s_v) / float(y_v))
                    if ratios:
                        break
            if not ratios and yf_fin_q is not None and not yf_fin_q.empty:
                for sh_col in ("Diluted Average Shares", "Basic Average Shares"):
                    if sh_col in sec_fin_a.columns and sh_col in yf_fin_q.columns:
                        s_sec = pd.to_numeric(sec_fin_a[sh_col], errors="coerce").dropna()
                        s_yf = pd.to_numeric(yf_fin_q[sh_col], errors="coerce").dropna()
                        if not s_sec.empty and not s_yf.empty and s_yf.iloc[-1] > 0:
                            ratios.append(float(s_sec.iloc[-1]) / float(s_yf.iloc[-1]))
                            break
            if not ratios and ref_shares and ref_shares > 1:
                for sh_col in ("Diluted Average Shares", "Basic Average Shares"):
                    if sh_col in sec_fin_a.columns:
                        s_sec = pd.to_numeric(sec_fin_a[sh_col], errors="coerce").dropna()
                        if not s_sec.empty:
                            ratios.append(float(s_sec.iloc[-1]) / float(ref_shares))
                            break
        if not ratios:
            return sec_fin_a, sec_fin_q
        med_r = float(np.median(ratios))
        if not (med_r >= 1.8 or med_r <= 0.55):
            return sec_fin_a, sec_fin_q
        if med_r >= 1.8 and abs(med_r - round(med_r)) / med_r < 0.12:
            adr_ratio = float(round(med_r))
        elif med_r <= 0.55 and abs((1.0 / med_r) - round(1.0 / med_r)) / (1.0 / med_r) < 0.12:
            adr_ratio = 1.0 / float(round(1.0 / med_r))
        else:
            adr_ratio = med_r
        for df_s in (sec_fin_a, sec_fin_q):
            if df_s is None or df_s.empty:
                continue
            for sh_col in ("Diluted Average Shares", "Basic Average Shares"):
                if sh_col in df_s.columns:
                    df_s[sh_col] = pd.to_numeric(df_s[sh_col], errors="coerce") / adr_ratio
            for eps_col in ("Diluted EPS", "Basic EPS"):
                if eps_col in df_s.columns:
                    df_s[eps_col] = pd.to_numeric(df_s[eps_col], errors="coerce") * adr_ratio
    except Exception:
        pass
    return sec_fin_a, sec_fin_q


def _fetch_fx_pair_series(from_c: str, to_c: str):
    """Fetch 10-year daily FX series (tz-naive) for from_c -> to_c."""
    def _clean_close(hist_df):
        if hist_df is None or hist_df.empty or "Close" not in hist_df.columns:
            return pd.Series(dtype=float)
        s = pd.to_numeric(hist_df["Close"], errors="coerce").dropna()
        s = s[s > 0]
        if s.empty:
            return pd.Series(dtype=float)
        try:
            s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
        except Exception:
            s.index = pd.to_datetime(s.index).normalize()
        return s[~s.index.duplicated(keep="last")].sort_index()

    h_direct, _ = _fetch_direct_yahoo_chart(f"{from_c}{to_c}=X", range_str="10y")
    s_direct = _clean_close(h_direct)
    if not s_direct.empty:
        return float(s_direct.iloc[-1]), s_direct

    h_inv, _ = _fetch_direct_yahoo_chart(f"{to_c}{from_c}=X", range_str="10y")
    s_inv = _clean_close(h_inv)
    if not s_inv.empty:
        inv = 1.0 / s_inv
        return float(inv.iloc[-1]), inv

    try:
        h_yf = yf.Ticker(f"{from_c}{to_c}=X").history(period="10y")
        s_yf = _clean_close(h_yf)
        if not s_yf.empty:
            return float(s_yf.iloc[-1]), s_yf
    except Exception:
        pass

    return None, pd.Series(dtype=float)


@st.cache_data(ttl=3600, show_spinner=False)
def get_fx_data(from_curr: str, to_curr: str):
    """
    Returns (spot_rate, daily_fx_series) converting 1 unit of `from_curr` into `to_curr`.
    Triangulates through USD when direct cross pair is unavailable.
    """
    from_c = _norm_currency_code(from_curr)
    to_c = _norm_currency_code(to_curr)
    if not from_c or not to_c or from_c == to_c:
        return 1.0, pd.Series(dtype=float)

    rate, series = _fetch_fx_pair_series(from_c, to_c)
    if rate is not None and rate > 0:
        return rate, series

    if from_c != "USD" and to_c != "USD":
        r1, s1 = _fetch_fx_pair_series(from_c, "USD")
        r2, s2 = _fetch_fx_pair_series("USD", to_c)
        if r1 and r2 and r1 > 0 and r2 > 0:
            if not s1.empty and not s2.empty:
                idx = s1.index.union(s2.index).sort_values()
                s1_a = s1.reindex(idx).ffill().bfill()
                s2_a = s2.reindex(idx).ffill().bfill()
                combined = (s1_a * s2_a).dropna()
                if not combined.empty:
                    return float(combined.iloc[-1]), combined
            return float(r1 * r2), pd.Series(dtype=float)

    if from_c == "USD" and to_c == "ILS":
        return 3.70, pd.Series(dtype=float)
    if from_c == "ILS" and to_c == "USD":
        return 1.0 / 3.70, pd.Series(dtype=float)
    return 1.0, pd.Series(dtype=float)


def _append_partial_year_from_quarters(df_fin_a, df_bs_a, df_cf_a, df_fin_q, df_bs_q, df_cf_q):
    """
    If the company has reported 1-4 quarters for a fiscal year newer than the latest annual
    filing in `df_fin_a` (e.g., 2026 Q1-Q3 reported so far before the 2026 10-K), synthesize
    the Year-To-Date (YTD) annual row by summing flow items (Income Statement & Cash Flow)
    and taking the latest snapshot for point-in-time items (Balance Sheet & Share Counts).
    Returns (df_fin_a, df_bs_a, df_cf_a, partial_meta_dict_or_None).
    """
    try:
        if df_fin_q is None or df_fin_q.empty:
            return df_fin_a, df_bs_a, df_cf_a, None

        def _q_year(q_idx):
            s = str(q_idx).strip()
            if len(s) >= 4 and s[:4].isdigit():
                return int(s[:4])
            return None

        q_years = {}
        for q_idx in df_fin_q.index:
            yr = _q_year(q_idx)
            if yr is not None:
                q_years.setdefault(yr, []).append(str(q_idx))

        if not q_years:
            return df_fin_a, df_bs_a, df_cf_a, None

        max_ann_yr = max([int(y) for y in df_fin_a.index if str(y).isdigit()], default=0)
        newer_years = sorted([yr for yr in q_years.keys() if yr > max_ann_yr])
        if not newer_years:
            return df_fin_a, df_bs_a, df_cf_a, None

        partial_meta = None
        for yr in newer_years:
            qs = sorted(q_years[yr])
            if not qs:
                continue

            # 1. Income Statement YTD: sum flow metrics, latest for share counts
            sub_fin = df_fin_q.loc[qs]
            fin_row = {}
            for col in sub_fin.columns:
                s = pd.to_numeric(sub_fin[col], errors="coerce").dropna()
                if s.empty:
                    continue
                if "Share" in str(col):
                    fin_row[col] = float(s.iloc[-1])
                else:
                    fin_row[col] = float(s.sum())

            if "Total Revenue" in fin_row and "Cost Of Revenue" in fin_row and "Gross Profit" not in fin_row:
                fin_row["Gross Profit"] = fin_row["Total Revenue"] - fin_row["Cost Of Revenue"]
            elif "Total Revenue" in fin_row and "Gross Profit" in fin_row and "Cost Of Revenue" not in fin_row:
                fin_row["Cost Of Revenue"] = fin_row["Total Revenue"] - fin_row["Gross Profit"]

            if fin_row:
                if df_fin_a is None or df_fin_a.empty:
                    df_fin_a = pd.DataFrame([fin_row], index=[yr])
                else:
                    df_fin_a = df_fin_a.copy()
                    for k, v in fin_row.items():
                        df_fin_a.loc[yr, k] = v
                    df_fin_a = df_fin_a.sort_index()

            # 2. Cash Flow YTD: sum flow metrics
            if df_cf_q is not None and not df_cf_q.empty:
                cf_qs = [q for q in qs if q in df_cf_q.index]
                if cf_qs:
                    sub_cf = df_cf_q.loc[cf_qs]
                    cf_row = {}
                    for col in sub_cf.columns:
                        s = pd.to_numeric(sub_cf[col], errors="coerce").dropna()
                        if not s.empty:
                            cf_row[col] = float(s.sum())
                    if "Operating Cash Flow" in cf_row and "Capital Expenditure" in cf_row and "Free Cash Flow" not in cf_row:
                        cf_row["Free Cash Flow"] = cf_row["Operating Cash Flow"] - abs(cf_row["Capital Expenditure"])
                    if cf_row:
                        if df_cf_a is None or df_cf_a.empty:
                            df_cf_a = pd.DataFrame([cf_row], index=[yr])
                        else:
                            df_cf_a = df_cf_a.copy()
                            for k, v in cf_row.items():
                                df_cf_a.loc[yr, k] = v
                            df_cf_a = df_cf_a.sort_index()

            # 3. Balance Sheet YTD: latest reported quarter snapshot (point-in-time)
            if df_bs_q is not None and not df_bs_q.empty:
                bs_qs = [q for q in qs if q in df_bs_q.index]
                if bs_qs:
                    sub_bs = df_bs_q.loc[bs_qs]
                    bs_row = {}
                    for col in sub_bs.columns:
                        s = pd.to_numeric(sub_bs[col], errors="coerce").dropna()
                        if not s.empty:
                            bs_row[col] = float(s.iloc[-1])
                    if bs_row:
                        if df_bs_a is None or df_bs_a.empty:
                            df_bs_a = pd.DataFrame([bs_row], index=[yr])
                        else:
                            df_bs_a = df_bs_a.copy()
                            for k, v in bs_row.items():
                                df_bs_a.loc[yr, k] = v
                            df_bs_a = df_bs_a.sort_index()

            partial_meta = {
                "year": int(yr),
                "quarters": qs,
                "n_quarters": len(qs),
            }

        return df_fin_a, df_bs_a, df_cf_a, partial_meta
    except Exception:
        return df_fin_a, df_bs_a, df_cf_a, None


def _build_year_end_forecast_dfs(df_fin_a, df_bs_a, df_cf_a, df_fin_q, df_bs_q, df_cf_q, partial_meta: dict):
    """
    Forecast the remaining unreported quarters to the end of the current partial year
    (e.g., if 2026 Q1-Q3 are reported, seasonally forecasts 2026 Q4 using the YTD YoY growth rate
    applied to 2025 Q4; or Q3+Q4 if only Q1-Q2 are reported).
    Produces BOTH:
      - Quarterly DataFrames with the missing quarters appended (clean 'YYYYQ#' keys)
      - Annual DataFrames with the partial year updated to the projected full 4-quarter sum
    Returns (df_fin_a_f, df_bs_a_f, df_cf_a_f, df_fin_q_f, df_bs_q_f, df_cf_q_f, est_qs, est_rev_yoy_pct).
    """
    if not partial_meta or partial_meta.get("n_quarters", 4) >= 4:
        return df_fin_a, df_bs_a, df_cf_a, df_fin_q, df_bs_q, df_cf_q, [], None

    yr = int(partial_meta["year"])
    reported_qs = sorted(partial_meta.get("quarters", []))
    all_yr_qs = [f"{yr}Q1", f"{yr}Q2", f"{yr}Q3", f"{yr}Q4"]
    missing_qs = [q for q in all_yr_qs if q not in reported_qs]
    if not missing_qs:
        return df_fin_a, df_bs_a, df_cf_a, df_fin_q, df_bs_q, df_cf_q, [], None

    def _forecast_flow_q(df_q, is_income=True):
        if df_q is None or df_q.empty:
            return df_q, {}
        df_q_out = df_q.copy()
        rep_present = [q for q in reported_qs if q in df_q_out.index]
        if not rep_present:
            return df_q_out, {}

        prev_rep_present = [f"{yr - 1}{q[4:]}" for q in rep_present]
        new_q_rows = {mq: {} for mq in missing_qs}

        for col in df_q_out.columns:
            col_all = pd.to_numeric(df_q_out[col], errors="coerce").dropna()
            curr_s = col_all.reindex(rep_present).dropna()
            if curr_s.empty:
                continue

            # Share count is point-in-time -> carry forward latest quarter
            if "Share" in str(col):
                last_sh = float(curr_s.iloc[-1])
                for mq in missing_qs:
                    new_q_rows[mq][col] = last_sh
                continue

            # 1. Compute outlier-proof YoY growth from individual matching quarters (median + latest quarter)
            # Using individual-quarter median + conservative min with latest quarter prevents a mid-year
            # accounting/FX step-change (e.g. MELI Argentina inflation jump) from double-counting!
            q_yoy_list = []
            for rq in rep_present:
                pq = f"{yr - 1}{rq[4:]}"
                if rq in col_all.index and pq in col_all.index:
                    cv = float(col_all.loc[rq])
                    pv = float(col_all.loc[pq])
                    if abs(pv) > 1e-9 and (cv * pv > 0):
                        q_yoy_list.append((cv - pv) / abs(pv))

            robust_yoy = None
            if q_yoy_list:
                med_yoy = float(np.median(q_yoy_list))
                latest_yoy = float(q_yoy_list[-1])
                # Take the more conservative (closer to zero / lower) if there was a huge base distortion
                if med_yoy > 0 and latest_yoy > 0:
                    robust_yoy = min(med_yoy, latest_yoy)
                else:
                    robust_yoy = med_yoy
                robust_yoy = max(-0.25, min(0.35, robust_yoy))

            # Sequential tracker so multi-quarter forecasts (e.g. Q3 -> Q4) chain cleanly
            prev_val_tracker = float(curr_s.iloc[-1])
            med_curr = float(np.median(curr_s.values))

            for mq in missing_qs:
                q_tag = mq[4:]  # e.g. 'Q4'
                q_num = int(q_tag[1])

                # 2. Historical Median Seasonal QoQ for THIS exact quarter (e.g. Q4 vs Q3 over last 4 years)
                seasonal_qoq_samples = []
                for hist_y in range(yr - 5, yr):
                    this_hq = f"{hist_y}Q{q_num}"
                    prev_hq = f"{hist_y}Q{q_num - 1}" if q_num > 1 else f"{hist_y - 1}Q4"
                    if this_hq in col_all.index and prev_hq in col_all.index:
                        v_this = float(col_all.loc[this_hq])
                        v_prev = float(col_all.loc[prev_hq])
                        if abs(v_prev) > 1e-9 and (v_this * v_prev > 0):
                            seasonal_qoq_samples.append((v_this - v_prev) / abs(v_prev))

                med_seasonal_qoq = None
                est_from_seasonal = None
                if seasonal_qoq_samples:
                    # Use last up to 4 years, median automatically ignores one-off +/-50% anomalies
                    med_seasonal_qoq = float(np.median(seasonal_qoq_samples[-4:]))
                    med_seasonal_qoq = max(-0.25, min(0.25, med_seasonal_qoq))
                    if prev_val_tracker > 0:
                        est_from_seasonal = prev_val_tracker * (1.0 + med_seasonal_qoq)

                # 3. Same-quarter-prior-year YoY estimate
                prev_mq = f"{yr - 1}{q_tag}"
                est_from_yoy = None
                pv_same_q = None
                if prev_mq in col_all.index:
                    pv_same_q = float(col_all.loc[prev_mq])
                    if robust_yoy is not None and np.isfinite(pv_same_q):
                        est_from_yoy = pv_same_q * (1.0 + robust_yoy)

                # 4. Blend (favoring seasonal median QoQ when available, as it anchors directly to the current run-rate)
                if est_from_seasonal is not None and est_from_yoy is not None:
                    est_v = 0.65 * est_from_seasonal + 0.35 * est_from_yoy
                elif est_from_seasonal is not None:
                    est_v = est_from_seasonal
                elif est_from_yoy is not None:
                    est_v = est_from_yoy
                else:
                    est_v = med_curr

                # 5. Sanity Guardrail (Cap): prevent any single accounting/FX distortion from creating wild QoQ spikes
                if prev_val_tracker > 0 and est_v > 0:
                    # Allow up to +20% QoQ normally (or up to median seasonal + 2% if legitimately seasonal like holiday Q4, max +25%)
                    max_qoq_up = max(0.20, min(0.25, (med_seasonal_qoq or 0.15) + 0.02))
                    if med_seasonal_qoq is not None and med_seasonal_qoq >= 0:
                        max_qoq_up = min(max_qoq_up, max(0.18, med_seasonal_qoq + 0.03))
                    est_v = min(est_v, prev_val_tracker * (1.0 + max_qoq_up))
                    est_v = max(est_v, prev_val_tracker * 0.75)

                # Secondary YoY guardrail: never exceed 1.35x of same quarter last year (when positive)
                if pv_same_q is not None and pv_same_q > 0 and est_v > 0:
                    est_v = min(est_v, pv_same_q * 1.35)

                new_q_rows[mq][col] = est_v
                prev_val_tracker = est_v

        # Recompute core accounting identities cleanly for each forecasted quarter
        for mq, r_dict in new_q_rows.items():
            if is_income:
                if "Total Revenue" in r_dict and "Cost Of Revenue" in r_dict:
                    r_dict["Gross Profit"] = r_dict["Total Revenue"] - abs(r_dict["Cost Of Revenue"])
                elif "Total Revenue" in r_dict and "Gross Profit" in r_dict:
                    r_dict["Cost Of Revenue"] = r_dict["Total Revenue"] - r_dict["Gross Profit"]
            else:
                if "Operating Cash Flow" in r_dict and "Capital Expenditure" in r_dict:
                    r_dict["Free Cash Flow"] = r_dict["Operating Cash Flow"] - abs(r_dict["Capital Expenditure"])

            for k, v in r_dict.items():
                df_q_out.loc[mq, k] = v

        df_q_out = df_q_out.sort_index()

        # Build projected full-year row by summing all 4 quarters of `yr`
        full_yr_qs = [q for q in all_yr_qs if q in df_q_out.index]
        ann_row = {}
        for col in df_q_out.columns:
            s_full = pd.to_numeric(df_q_out.loc[full_yr_qs, col], errors="coerce").dropna()
            if s_full.empty:
                continue
            if "Share" in str(col):
                ann_row[col] = float(s_full.iloc[-1])
            else:
                ann_row[col] = float(s_full.sum())
        return df_q_out, ann_row

    def _forecast_bs_q(df_q):
        if df_q is None or df_q.empty:
            return df_q, {}
        df_q_out = df_q.copy()
        rep_present = [q for q in reported_qs if q in df_q_out.index]
        if not rep_present:
            return df_q_out, {}
        latest_row = {}
        for col in df_q_out.columns:
            s = pd.to_numeric(df_q_out.loc[rep_present, col], errors="coerce").dropna()
            if not s.empty:
                latest_row[col] = float(s.iloc[-1])
        for mq in missing_qs:
            for k, v in latest_row.items():
                df_q_out.loc[mq, k] = v
        df_q_out = df_q_out.sort_index()
        return df_q_out, latest_row

    df_fin_q_f, fin_ann_row = _forecast_flow_q(df_fin_q, is_income=True)
    df_cf_q_f, cf_ann_row = _forecast_flow_q(df_cf_q, is_income=False)
    df_bs_q_f, bs_ann_row = _forecast_bs_q(df_bs_q)

    df_fin_a_f = df_fin_a.copy() if (df_fin_a is not None and not df_fin_a.empty) else pd.DataFrame()
    if fin_ann_row:
        for k, v in fin_ann_row.items():
            df_fin_a_f.loc[yr, k] = v
        df_fin_a_f = df_fin_a_f.sort_index()

    df_cf_a_f = df_cf_a.copy() if (df_cf_a is not None and not df_cf_a.empty) else pd.DataFrame()
    if cf_ann_row:
        for k, v in cf_ann_row.items():
            df_cf_a_f.loc[yr, k] = v
        df_cf_a_f = df_cf_a_f.sort_index()

    df_bs_a_f = df_bs_a.copy() if (df_bs_a is not None and not df_bs_a.empty) else pd.DataFrame()
    if bs_ann_row:
        for k, v in bs_ann_row.items():
            df_bs_a_f.loc[yr, k] = v
        df_bs_a_f = df_bs_a_f.sort_index()

    # Estimate projected full-year Revenue YoY % for the banner summary
    est_rev_yoy = None
    try:
        r_col = "Total Revenue" if "Total Revenue" in df_fin_a_f.columns else ("Operating Revenue" if "Operating Revenue" in df_fin_a_f.columns else None)
        if r_col and yr in df_fin_a_f.index and (yr - 1) in df_fin_a_f.index:
            r_now = float(df_fin_a_f.loc[yr, r_col])
            r_prev = float(df_fin_a_f.loc[yr - 1, r_col])
            if r_prev > 0:
                est_rev_yoy = ((r_now - r_prev) / r_prev) * 100.0
    except Exception:
        pass

    return df_fin_a_f, df_bs_a_f, df_cf_a_f, df_fin_q_f, df_bs_q_f, df_cf_q_f, missing_qs, est_rev_yoy


@st.cache_data(ttl=3600, show_spinner=False)
def _load_screener_meta_lookup() -> dict:
    """Instant in-memory lookup of ticker -> {name, sector, market_cap} from screener_cache.json (0ms)."""
    try:
        cache = load_screener_cache()
        if cache and isinstance(cache.get("all_stocks"), list):
            return {
                str(r.get("ticker", "")).upper(): {
                    "name": r.get("name"),
                    "sector": r.get("sector"),
                    "market_cap": r.get("market_cap"),
                }
                for r in cache["all_stocks"]
                if r.get("ticker")
            }
    except Exception:
        pass
    return {}


@st.cache_data(ttl=3600, show_spinner=False)
def _get_ticker_autocomplete_options():
    """Build instant company-name + ticker autocomplete options from the 715+ stock cache (0ms)."""
    meta = dict(_load_screener_meta_lookup())
    # Ensure popular global ADRs & Israeli majors are also searchable by name
    _extra_popular = {
        "TSM": ("Taiwan Semiconductor Manufacturing Co.", 1_000_000_000_000),
        "BABA": ("Alibaba Group Holding Ltd.", 250_000_000_000),
        "PDD": ("PDD Holdings Inc. (Temu / Pinduoduo)", 180_000_000_000),
        "SPOT": ("Spotify Technology S.A.", 120_000_000_000),
        "MELI": ("MercadoLibre, Inc.", 110_000_000_000),
        "ASML": ("ASML Holding N.V.", 320_000_000_000),
        "NVO": ("Novo Nordisk A/S", 350_000_000_000),
        "SOFI": ("SoFi Technologies, Inc.", 16_000_000_000),
        "SHAK": ("Shake Shack Inc.", 5_000_000_000),
        "CELH": ("Celsius Holdings, Inc.", 8_000_000_000),
        "CHKP": ("Check Point Software Technologies", 23_000_000_000),
        "NICE.TA": ("NICE Ltd. (Tel Aviv)", 10_000_000_000),
        "TEVA.TA": ("Teva Pharmaceutical (Tel Aviv)", 20_000_000_000),
    }
    for _t, (_nm, _mc) in _extra_popular.items():
        if _t not in meta:
            meta[_t] = {"name": _nm, "sector": "", "market_cap": _mc}

    def _mc_key(item):
        mc = item[1].get("market_cap")
        try:
            return float(mc) if mc is not None and not pd.isna(mc) else 0.0
        except Exception:
            return 0.0

    sorted_items = sorted(meta.items(), key=_mc_key, reverse=True)
    options = []
    label_to_ticker = {}
    for tkr, info_d in sorted_items:
        nm = str(info_d.get("name") or "").strip()
        # Format as "Company Name (TICKER)" sorted by Market Cap descending so typing "Micro" matches "Microsoft (MSFT)" #1!
        lbl = f"{nm} ({tkr})" if nm and nm.upper() != tkr else tkr
        options.append(lbl)
        label_to_ticker[lbl] = tkr
    return options, label_to_ticker


def _render_dashboard_skeleton_html(ticker_label: str) -> str:
    """Render an animated dark shimmer skeleton while a new ticker loads (prevents mixed-ticker views)."""
    safe_t = str(ticker_label or "").replace("<", "").replace(">", "").upper()
    return f"""
    <style>
    @keyframes moatlyxPulse {{
        0% {{ opacity: 0.45; }}
        50% {{ opacity: 0.85; }}
        100% {{ opacity: 0.45; }}
    }}
    .mlx-skel-box {{
        background: linear-gradient(90deg, #1a1f2e 25%, #242b3d 50%, #1a1f2e 75%);
        border: 1px solid rgba(148, 163, 184, 0.12);
        border-radius: 12px;
        animation: moatlyxPulse 1.3s ease-in-out infinite;
    }}
    </style>
    <div style="padding: 8px 0 18px 0;">
        <div style="display:flex; align-items:center; gap:12px; padding:14px 18px; border-radius:12px;
                    background:rgba(41,98,255,0.10); border:1px solid rgba(41,98,255,0.32); margin-bottom:16px;">
            <span style="font-size:1.25rem;">⏳</span>
            <div style="font-size:0.95rem; font-weight:600; color:#e2e8f0;">
                Loading <span style="color:#60a5fa; font-weight:800;">{safe_t}</span> — fetching live price, 10Y financials &amp; 9 valuation models...
            </div>
        </div>
        <div class="mlx-skel-box" style="height: 118px; margin-bottom: 14px;"></div>
        <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap:12px; margin-bottom:14px;">
            <div class="mlx-skel-box" style="height: 82px;"></div>
            <div class="mlx-skel-box" style="height: 82px;"></div>
            <div class="mlx-skel-box" style="height: 82px;"></div>
            <div class="mlx-skel-box" style="height: 82px;"></div>
        </div>
        <div class="mlx-skel-box" style="height: 44px; margin-bottom: 14px;"></div>
        <div class="mlx-skel-box" style="height: 320px;"></div>
    </div>
    """


def _fetch_tradingview_profile(ticker_symbol: str) -> dict:
    """
    Ultra-fast (~0.3s), crumb-free company profile fetcher via TradingView Scanner API.
    Returns longName, sector, industry, fullTimeEmployees, beta, marketCap, ratios & growth.
    Works for US and Israeli (.TA) equities on cloud servers without Yahoo 429 blocks.
    """
    out = {}
    try:
        sym = (ticker_symbol or "").strip().upper()
        if not sym:
            return out
        tv_market = "israel" if sym.endswith(".TA") else "america"
        tv_sym = sym[:-3] if sym.endswith(".TA") else sym.replace("-", ".")
        cols = [
            "name", "description", "sector", "industry", "number_of_employees",
            "beta_5_year", "beta_1_year", "market_cap_basic", "price_earnings_ttm",
            "dividend_yield_recent", "dividends_yield_current",
            "dps_common_stock_prim_issue_fy", "dividend_payout_ratio_ttm",
            "total_revenue_yoy_growth_ttm",
            "earnings_per_share_diluted_yoy_growth_ttm", "price_sales_ratio",
            "book_value_per_share_fq", "price_book_fq",
            "earnings_per_share_diluted_ttm", "total_shares_outstanding_fundamental",
            "total_debt_fq", "cash_n_short_term_invest_fq",
            "total_revenue_ttm", "free_cash_flow_ttm",
            "return_on_equity_fq", "return_on_assets_fq",
            "gross_margin_ttm", "operating_margin_ttm",
            "price_target_average", "price_target_high", "price_target_low",
            "price_target_median", "price_earnings_growth_ttm",
            "recommendation_buy", "recommendation_hold", "recommendation_sell",
            "recommendation_total",
        ]
        # Normalize TradingView sector taxonomy to standard Yahoo/GICS sector names for Sector ETF matching
        _tv_sector_map = {
            "Technology Services": "Technology",
            "Electronic Technology": "Technology",
            "Finance": "Financial Services",
            "Health Technology": "Healthcare",
            "Health Services": "Healthcare",
            "Retail Trade": "Consumer Cyclical",
            "Consumer Services": "Consumer Cyclical",
            "Consumer Durables": "Consumer Cyclical",
            "Consumer Non-Durables": "Consumer Defensive",
            "Energy Minerals": "Energy",
            "Producer Manufacturing": "Industrials",
            "Industrial Services": "Industrials",
            "Transportation": "Industrials",
            "Commercial Services": "Industrials",
            "Distribution Services": "Industrials",
            "Communications": "Communication Services",
            "Utilities": "Utilities",
            "Non-Energy Minerals": "Basic Materials",
            "Process Industries": "Basic Materials",
            "Miscellaneous": "Industrials",
        }
        r = requests.post(
            f"https://scanner.tradingview.com/{tv_market}/scan",
            json={
                "filter": [{"left": "name", "operation": "equal", "right": tv_sym}],
                "columns": cols,
                "range": [0, 1],
            },
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
            timeout=4,
        )
        if r.status_code == 200:
            data = r.json().get("data", [])
            if data:
                vals = dict(zip(cols, data[0].get("d", [])))
                if vals.get("description"):
                    out["longName"] = str(vals["description"])
                    out["shortName"] = str(vals["description"])
                out["_tv_usd_fields"] = True
                _gics_meta = _load_screener_meta_lookup().get(sym, {})
                _gics_ind = str(_gics_meta.get("industry") or "").strip()
                if _gics_ind and _gics_ind.upper() != "N/A":
                    # Prefer official GICS industry over TradingView's FactSet mislabels (fixes AAPL 'Telecommunications Equipment' -> 'Technology Hardware, Storage & Peripherals')
                    out["industry"] = _gics_ind
                elif vals.get("industry"):
                    _tv_ind = str(vals["industry"]).strip()
                    if sym == "AAPL" and _tv_ind.lower() == "telecommunications equipment":
                        _tv_ind = "Consumer Electronics"
                    out["industry"] = _tv_ind
                if vals.get("sector"):
                    _raw_sec = str(vals["sector"])
                    _mapped_sec = _tv_sector_map.get(_raw_sec, _raw_sec)
                    # Reconcile TradingView's non-GICS taxonomy against GICS Communication Services industries (e.g. NFLX, DIS, SPOT, TMUS)
                    # Note: do NOT match hardware 'Telecommunications Equipment' as Communication Services!
                    _ind_lc = str(out.get("industry") or "").lower()
                    _comm_ind_keys = (
                        "movies", "entertainment", "broadcast", "cable", "satellite",
                        "media", "advertising", "publishing", "telecommunications services",
                        "wireless telecommunications", "integrated telecommunication",
                    )
                    if any(k in _ind_lc for k in _comm_ind_keys):
                        _mapped_sec = "Communication Services"
                    # Prefer official GICS sector from screener cache when available (fixes NFLX/META/GOOGL under TV's 'Technology Services')
                    _gics_sec = str(_gics_meta.get("sector") or "").strip()
                    if _gics_sec and _gics_sec.upper() != "N/A":
                        _mapped_sec = _gics_sec
                    out["sector"] = _mapped_sec
                if vals.get("number_of_employees") is not None:
                    try:
                        out["fullTimeEmployees"] = int(float(vals["number_of_employees"]))
                    except Exception:
                        pass
                # Prefer 5-year Beta (matches Yahoo Finance standard) before falling back to 1-year Beta
                _b_raw = vals.get("beta_5_year") if vals.get("beta_5_year") is not None else vals.get("beta_1_year")
                if _b_raw is not None:
                    try:
                        out["beta"] = float(_b_raw)
                    except Exception:
                        pass
                if vals.get("market_cap_basic") is not None:
                    try:
                        out["marketCap"] = float(vals["market_cap_basic"])
                    except Exception:
                        pass
                if vals.get("price_earnings_ttm") is not None:
                    try:
                        pe_v = float(vals["price_earnings_ttm"])
                        if pe_v > 0:
                            out["trailingPE"] = pe_v
                    except Exception:
                        pass
                _dy_raw = vals.get("dividends_yield_current") if vals.get("dividends_yield_current") is not None else vals.get("dividend_yield_recent")
                if _dy_raw is not None:
                    try:
                        out["dividendYield"] = float(_dy_raw) / 100.0
                    except Exception:
                        pass
                if vals.get("dps_common_stock_prim_issue_fy") is not None:
                    try:
                        out["dividendRate"] = float(vals["dps_common_stock_prim_issue_fy"])
                    except Exception:
                        pass
                if vals.get("dividend_payout_ratio_ttm") is not None:
                    try:
                        out["payoutRatio"] = float(vals["dividend_payout_ratio_ttm"]) / 100.0
                    except Exception:
                        pass
                if vals.get("total_revenue_yoy_growth_ttm") is not None:
                    try:
                        out["revenueGrowth"] = float(vals["total_revenue_yoy_growth_ttm"]) / 100.0
                    except Exception:
                        pass
                if vals.get("earnings_per_share_diluted_yoy_growth_ttm") is not None:
                    try:
                        out["earningsGrowth"] = float(vals["earnings_per_share_diluted_yoy_growth_ttm"]) / 100.0
                    except Exception:
                        pass
                if vals.get("price_sales_ratio") is not None:
                    try:
                        ps_v = float(vals["price_sales_ratio"])
                        if ps_v > 0:
                            out["priceToSalesTrailing12Months"] = ps_v
                    except Exception:
                        pass
                if vals.get("book_value_per_share_fq") is not None:
                    try:
                        out["bookValue"] = float(vals["book_value_per_share_fq"])
                    except Exception:
                        pass
                if vals.get("price_book_fq") is not None:
                    try:
                        pb_v = float(vals["price_book_fq"])
                        if pb_v > 0:
                            out["priceToBook"] = pb_v
                    except Exception:
                        pass
                if vals.get("earnings_per_share_diluted_ttm") is not None:
                    try:
                        out["trailingEps"] = float(vals["earnings_per_share_diluted_ttm"])
                    except Exception:
                        pass
                if vals.get("total_shares_outstanding_fundamental") is not None:
                    try:
                        sh_v = float(vals["total_shares_outstanding_fundamental"])
                        if sh_v > 0:
                            out["sharesOutstanding"] = sh_v
                    except Exception:
                        pass
                if vals.get("total_debt_fq") is not None:
                    try:
                        out["totalDebt"] = float(vals["total_debt_fq"])
                    except Exception:
                        pass
                if vals.get("cash_n_short_term_invest_fq") is not None:
                    try:
                        out["totalCash"] = float(vals["cash_n_short_term_invest_fq"])
                    except Exception:
                        pass
                if vals.get("total_revenue_ttm") is not None:
                    try:
                        rev_ttm = float(vals["total_revenue_ttm"])
                        if rev_ttm > 0:
                            out["totalRevenue"] = rev_ttm
                    except Exception:
                        pass
                if vals.get("free_cash_flow_ttm") is not None:
                    try:
                        out["freeCashflow"] = float(vals["free_cash_flow_ttm"])
                    except Exception:
                        pass
                # Store all percentage ratios strictly as fractions (e.g. 1.179 for 117.9%)
                if vals.get("return_on_equity_fq") is not None:
                    try:
                        out["returnOnEquity"] = float(vals["return_on_equity_fq"]) / 100.0
                    except Exception:
                        pass
                if vals.get("return_on_assets_fq") is not None:
                    try:
                        out["returnOnAssets"] = float(vals["return_on_assets_fq"]) / 100.0
                    except Exception:
                        pass
                if vals.get("gross_margin_ttm") is not None:
                    try:
                        out["grossMargins"] = float(vals["gross_margin_ttm"]) / 100.0
                    except Exception:
                        pass
                if vals.get("operating_margin_ttm") is not None:
                    try:
                        out["operatingMargins"] = float(vals["operating_margin_ttm"]) / 100.0
                    except Exception:
                        pass
                # Analyst Price Targets & PEG Ratio
                if vals.get("price_target_average") is not None:
                    try:
                        out["targetMeanPrice"] = float(vals["price_target_average"])
                    except Exception:
                        pass
                if vals.get("price_target_high") is not None:
                    try:
                        out["targetHighPrice"] = float(vals["price_target_high"])
                    except Exception:
                        pass
                if vals.get("price_target_low") is not None:
                    try:
                        out["targetLowPrice"] = float(vals["price_target_low"])
                    except Exception:
                        pass
                if vals.get("price_target_median") is not None:
                    try:
                        out["targetMedianPrice"] = float(vals["price_target_median"])
                    except Exception:
                        pass
                if vals.get("price_earnings_growth_ttm") is not None:
                    try:
                        peg_v = float(vals["price_earnings_growth_ttm"])
                        if peg_v > 0:
                            out["pegRatio"] = peg_v
                    except Exception:
                        pass
                # Analyst Recommendations (Buy / Hold / Sell counts)
                _rb = int(vals["recommendation_buy"]) if vals.get("recommendation_buy") is not None else 0
                _rh = int(vals["recommendation_hold"]) if vals.get("recommendation_hold") is not None else 0
                _rs = int(vals["recommendation_sell"]) if vals.get("recommendation_sell") is not None else 0
                _rt = int(vals["recommendation_total"]) if vals.get("recommendation_total") is not None else (_rb + _rh + _rs)
                if _rt > 0:
                    out["numberOfAnalystOpinions"] = _rt
                    _extra_buy = max(0, _rt - _rb - _rh - _rs)
                    out["_tv_rec_counts"] = {
                        "period": "0m",
                        "strongBuy": _rb,
                        "buy": _extra_buy,
                        "hold": _rh,
                        "sell": _rs,
                        "strongSell": 0,
                    }
                    _buy_ratio = (_rb + _extra_buy) / _rt
                    _sell_ratio = _rs / _rt
                    if _buy_ratio >= 0.70:
                        out["recommendationKey"] = "strong_buy"
                    elif _buy_ratio >= 0.45:
                        out["recommendationKey"] = "buy"
                    elif _sell_ratio >= 0.45:
                        out["recommendationKey"] = "sell"
                    else:
                        out["recommendationKey"] = "hold"
    except Exception:
        pass
    return out


@st.cache_resource(ttl=3600)
def _get_yahoo_crumb_session():
    """
    Create and cache a pure-requests Yahoo Finance session + crumb (no curl_cffi / yfinance hangs).
    Returns (session, crumb) or (None, None).
    """
    try:
        sess = requests.Session()
        sess.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "application/json,text/plain,*/*",
        })
        try:
            sess.get("https://fc.yahoo.com", timeout=4)
        except Exception:
            pass
        for host in ("query2.finance.yahoo.com", "query1.finance.yahoo.com"):
            try:
                rc = sess.get(f"https://{host}/v1/test/getcrumb", timeout=4)
                if rc.status_code == 200 and rc.text and len(rc.text.strip()) > 2 and "<" not in rc.text:
                    return sess, rc.text.strip()
            except Exception:
                continue
    except Exception:
        pass
    return None, None


def _fetch_yahoo_quote_summary(ticker_symbol: str) -> dict:
    """
    Fetch Yahoo Finance v10 quoteSummary in ONE single fast (~0.2s) pure-requests call:
      - assetProfile, summaryDetail, defaultKeyStatistics, financialData (identical to yf.Ticker().info!)
      - recommendationTrend (all 4 months: 0m, -1m, -2m, -3m)
      - majorHoldersBreakdown (insiders%, institutions%, float%, institutionsCount)
      - insiderTransactions (recent insider buys/sells)
    """
    out = {}
    try:
        sym = (ticker_symbol or "").strip().upper()
        if not sym:
            return out
        sess, crumb = _get_yahoo_crumb_session()
        if not sess or not crumb:
            return out
        modules = "assetProfile,summaryDetail,defaultKeyStatistics,financialData,recommendationTrend,majorHoldersBreakdown,insiderTransactions"
        url = f"https://query2.finance.yahoo.com/v10/finance/quoteSummary/{urllib.parse.quote(sym)}?modules={modules}&crumb={urllib.parse.quote(crumb)}"
        r = sess.get(url, timeout=4.5)
        if r.status_code != 200:
            return out
        results = (r.json().get("quoteSummary") or {}).get("result") or []
        if not results:
            return out
        res = results[0]

        def _unwrap(val):
            if isinstance(val, dict):
                if "raw" in val:
                    return val["raw"]
                return None
            return val

        # 1. Merge standard info modules (exact parity with yf.Ticker().info)
        for mod_name in ("assetProfile", "summaryDetail", "defaultKeyStatistics", "financialData"):
            mod = res.get(mod_name)
            if isinstance(mod, dict):
                for k, v in mod.items():
                    if k in ("maxAge", "companyOfficers", "governanceEpochDate", "compensationAsOfEpochDate"):
                        continue
                    uv = _unwrap(v)
                    if uv is not None:
                        out[k] = uv

        # 2. Recommendation Trend (all 4 months)
        rt_list = (res.get("recommendationTrend") or {}).get("trend") or []
        if rt_list:
            rec_rows = []
            for item in rt_list:
                if isinstance(item, dict) and "period" in item:
                    rec_rows.append({
                        "period": item.get("period", "0m"),
                        "strongBuy": int(item.get("strongBuy") or 0),
                        "buy": int(item.get("buy") or 0),
                        "hold": int(item.get("hold") or 0),
                        "sell": int(item.get("sell") or 0),
                        "strongSell": int(item.get("strongSell") or 0),
                    })
            if rec_rows:
                out["_yf_rec_trend"] = rec_rows

        # 3. Major Holders Breakdown
        mh = res.get("majorHoldersBreakdown") or {}
        if isinstance(mh, dict):
            mh_rows = []
            for key in ("insidersPercentHeld", "institutionsPercentHeld", "institutionsFloatPercentHeld", "institutionsCount"):
                uv = _unwrap(mh.get(key))
                if uv is not None:
                    mh_rows.append({"Breakdown": key, "Value": float(uv)})
            if mh_rows:
                out["_yf_major_holders"] = mh_rows

        # 4. Insider Transactions
        it_list = (res.get("insiderTransactions") or {}).get("transactions") or []
        if it_list:
            it_rows = []
            for tx in it_list[:25]:
                if not isinstance(tx, dict):
                    continue
                sd_raw = _unwrap(tx.get("startDate"))
                try:
                    sd_str = pd.to_datetime(int(sd_raw), unit="s").strftime("%Y-%m-%d") if sd_raw else "N/A"
                except Exception:
                    sd_str = (tx.get("startDate") or {}).get("fmt", "N/A") if isinstance(tx.get("startDate"), dict) else "N/A"
                sh_raw = _unwrap(tx.get("shares")) or 0
                val_raw = _unwrap(tx.get("value")) or 0
                it_rows.append({
                    "Start Date": sd_str,
                    "Insider": str(tx.get("filerName") or "N/A"),
                    "Position": str(tx.get("filerRelation") or "N/A"),
                    "Shares": int(sh_raw),
                    "Value": int(val_raw),
                    "Text": str(tx.get("transactionText") or ""),
                    "Ownership": str(tx.get("ownership") or "D"),
                })
            if it_rows:
                out["_yf_insider_trans"] = it_rows
    except Exception:
        pass
    return out


@st.cache_data(ttl=43200, max_entries=80, show_spinner=False)
def _fetch_stockanalysis_rec_trend(ticker_symbol: str):
    """
    Crumb-free, cloud-proof 4-month Analyst Recommendation Trend from StockAnalysis Forecast page.
    Returns DataFrame with columns [period, strongBuy, buy, hold, sell, strongSell] for the latest 4 months.
    """
    try:
        import re
        sym = (ticker_symbol or "").strip().lower()
        if not sym or "." in sym:
            return None
        r = requests.get(
            f"https://stockanalysis.com/stocks/{sym}/forecast/",
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"},
            timeout=5,
        )
        if r.status_code != 200:
            return None
        objs = re.findall(r'\{[^{}]{0,260}strongBuy:\d+[^{}]{0,260}\}', r.text)
        if not objs:
            return None
        parsed = []
        for o in objs:
            sb = re.search(r'strongBuy:(\d+)', o)
            b  = re.search(r'(?<![a-zA-Z])buy:(\d+)', o)
            h  = re.search(r'(?<![a-zA-Z])hold:(\d+)', o)
            s  = re.search(r'(?<![a-zA-Z])sell:(\d+)', o)
            ss = re.search(r'strongSell:(\d+)', o)
            dt = re.search(r'date:"([^"]+)"', o)
            if sb and b and h and s and ss:
                parsed.append({
                    "_date": dt.group(1) if dt else "",
                    "strongBuy": int(sb.group(1)),
                    "buy": int(b.group(1)),
                    "hold": int(h.group(1)),
                    "sell": int(s.group(1)),
                    "strongSell": int(ss.group(1)),
                })
        if not parsed:
            return None
        parsed.sort(key=lambda x: x["_date"], reverse=True)
        latest4 = parsed[:4]
        periods = ["0m", "-1m", "-2m", "-3m"]
        rows = []
        for idx, item in enumerate(latest4):
            rows.append({
                "period": periods[idx],
                "strongBuy": item["strongBuy"],
                "buy": item["buy"],
                "hold": item["hold"],
                "sell": item["sell"],
                "strongSell": item["strongSell"],
            })
        return pd.DataFrame(rows)
    except Exception:
        return None


@st.cache_data(ttl=43200, max_entries=80, show_spinner=False)
def _fetch_openinsider_transactions(ticker_symbol: str):
    """
    Crumb-free, cloud-proof Recent Insider Transactions from OpenInsider (SEC Form 4 filings).
    Returns DataFrame with columns [Start Date, Insider, Position, Shares, Value, Text, Ownership].
    """
    try:
        from bs4 import BeautifulSoup
        sym = (ticker_symbol or "").strip().upper()
        if not sym or "." in sym:
            return None
        r = requests.get(
            f"http://openinsider.com/screener?s={urllib.parse.quote(sym)}&cnt=20",
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"},
            timeout=5,
        )
        if r.status_code != 200 or "tinytable" not in r.text:
            return None
        soup = BeautifulSoup(r.text, "html.parser")
        tbl = soup.select_one("table.tinytable")
        if not tbl:
            return None
        rows = []
        for tr in tbl.select("tbody tr")[:20]:
            tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            if len(tds) < 12:
                continue
            trade_dt = tds[2] or tds[1][:10]
            insider_name = tds[4] or "N/A"
            title = tds[5] or "Insider"
            trade_type = tds[6] or ""
            qty_str = tds[8].replace(",", "").replace("+", "").replace("-", "").strip()
            val_str = tds[11].replace("$", "").replace(",", "").replace("+", "").replace("-", "").strip()
            try:
                qty_int = int(float(qty_str)) if qty_str else 0
            except Exception:
                qty_int = 0
            try:
                val_int = int(float(val_str)) if val_str else 0
            except Exception:
                val_int = 0
            rows.append({
                "Start Date": trade_dt,
                "Insider": insider_name,
                "Position": title,
                "Shares": qty_int,
                "Value": val_int,
                "Text": trade_type,
                "Ownership": "D",
            })
        return pd.DataFrame(rows) if rows else None
    except Exception:
        return None


@st.cache_data(ttl=43200, max_entries=80, show_spinner=False)
def _fetch_nasdaq_institutional_fallback(ticker_symbol: str):
    """
    Crumb-free, cloud-proof Major Holders Breakdown combining:
      - Nasdaq Institutional Holdings API (Institutional % + Number of Institutions from activePositions)
      - Finviz Quote page (Insider Own % or (Shs Outstand - Shs Float) / Shs Outstand)
    """
    try:
        from bs4 import BeautifulSoup
        sym = (ticker_symbol or "").strip().upper()
        if not sym or sym.endswith(".TA"):
            return None
        hdrs = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"}
        inst_pct = None
        inst_count = 0.0
        insiders_pct = None

        # 1. Nasdaq Institutional Holdings (Inst % + Institutions Count)
        try:
            r = requests.get(
                f"https://api.nasdaq.com/api/company/{sym.replace('-', '.')}/institutional-holdings?limit=5&type=TOTAL&sortColumn=marketValue&sortOrder=DESC",
                headers=hdrs,
                timeout=6.0,
            )
            if r.status_code == 200:
                d = r.json().get("data") or {}
                summ = d.get("ownershipSummary") or {}
                pct_str = str((summ.get("SharesOutstandingPCT") or {}).get("value") or "").replace("%", "").strip()
                if pct_str:
                    inst_pct = float(pct_str) / 100.0
                ap_rows = (d.get("activePositions") or {}).get("rows") or []
                for apr in ap_rows:
                    if "total" in str(apr.get("positions", "")).lower():
                        h_str = str(apr.get("holders", "")).replace(",", "").strip()
                        if h_str.isdigit():
                            inst_count = float(h_str)
                            break
        except Exception:
            pass

        # 2. Finviz Quote (Insiders % & fallback Inst %)
        try:
            def _parse_sh_num(s):
                s = str(s or "").strip().upper()
                mult = 1e9 if s.endswith("B") else (1e6 if s.endswith("M") else (1e3 if s.endswith("K") else 1.0))
                s = s.rstrip("BMK")
                return float(s) * mult
            rf = requests.get(f"https://finviz.com/quote.ashx?t={sym.replace('-', '.')}", headers=hdrs, timeout=4.5)
            if rf.status_code == 200:
                soup = BeautifulSoup(rf.text, "html.parser")
                tds = [td.get_text(strip=True) for td in soup.find_all("td")]
                if "Insider Own" in tds:
                    v_in = tds[tds.index("Insider Own") + 1].replace("%", "").strip()
                    if v_in and v_in != "-":
                        insiders_pct = float(v_in) / 100.0
                if insiders_pct is None and "Shs Outstand" in tds and "Shs Float" in tds:
                    try:
                        sh_out = _parse_sh_num(tds[tds.index("Shs Outstand") + 1])
                        sh_flt = _parse_sh_num(tds[tds.index("Shs Float") + 1])
                        if sh_out > 0 and 0 < sh_flt <= sh_out:
                            insiders_pct = max(0.001, (sh_out - sh_flt) / sh_out)
                    except Exception:
                        pass
                if inst_pct is None and "Inst Own" in tds:
                    v_io = tds[tds.index("Inst Own") + 1].replace("%", "").strip()
                    if v_io and v_io != "-":
                        inst_pct = float(v_io) / 100.0
        except Exception:
            pass

        if inst_pct is not None:
            ins_v = insiders_pct if insiders_pct is not None else 0.005
            float_inst = min(0.999, inst_pct / max(0.1, 1.0 - ins_v))
            return pd.DataFrame([
                {"Breakdown": "insidersPercentHeld", "Value": ins_v},
                {"Breakdown": "institutionsPercentHeld", "Value": inst_pct},
                {"Breakdown": "institutionsFloatPercentHeld", "Value": float_inst},
                {"Breakdown": "institutionsCount", "Value": inst_count},
            ])
    except Exception:
        pass
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_dividends_and_holders(ticker_symbol: str):
    """Legacy fallback for dividends/holders if quoteSummary did not populate them."""
    if IS_CLOUD_MODE:
        return None, None, None
    t_obj = yf.Ticker(ticker_symbol)
    def _get(attr):
        try:
            return getattr(t_obj, attr)
        except Exception:
            return None
    _ex = concurrent.futures.ThreadPoolExecutor(max_workers=3)
    f_div = _ex.submit(_get, "dividends")
    f_mh  = _ex.submit(_get, "major_holders")
    f_ins = _ex.submit(_get, "insider_transactions")
    def _wait(fut, sec=3.5):
        try:
            return fut.result(timeout=sec)
        except Exception:
            return None
    res = (_wait(f_div, 3.5), _wait(f_mh, 3.5), _wait(f_ins, 3.5))
    _ex.shutdown(wait=False)
    return res


@st.cache_data(ttl=21600, max_entries=60, show_spinner=False)
def _cached_dashboard_analytics(ticker_symbol: str, avg_pe_val: float, growth_rate_val: float, discount_rate_val: float, lang: str = "en", _cache_v: int = 23):
    """Cache 9-model valuation, Economic Moat, and Forensic Quality Engine per ticker (0ms on tab switches!)."""
    _df_fin_a, _df_bs_a, _df_cf_a, _df_fin_q, _df_bs_q, _df_cf_q, _hist, _inf = fetch_financial_data(ticker_symbol)
    _vals = calculate_valuations(
        _inf, _df_fin_a, avg_pe_val, growth_rate_val, discount_rate_val,
        terminal_growth=2.5, use_wacc=True,
        df_bs=_df_bs_a, df_cf=_df_cf_a, history=_hist
    )
    _moat = compute_moat_score(_inf)
    _for = compute_forensic_analysis(
        ticker_symbol, _inf, _df_fin_a, _df_bs_a, _df_cf_a,
        valuations=_vals, moat=_moat, lang=lang
    )
    return _vals, _moat, _for


@st.cache_data(ttl=21600, max_entries=60, show_spinner=False)
def fetch_financial_data(ticker_symbol: str, _cache_v: int = 23):
    import time as _time

    stock = yf.Ticker(ticker_symbol)
    # Pre-resolve cached resources ON MAIN THREAD before spawning worker threads (prevents Streamlit cache-lock deadlocks!)
    _shared_sess = _get_shared_http_session()
    _sec_cik_map = _get_sec_cik_map()
    _t_start = _time.monotonic()
    _hard_deadline = _t_start + (12.0 if IS_CLOUD_MODE else 14.0)

    def _safe_info():
        if IS_CLOUD_MODE:
            # On Render, Yahoo getcrumb is blocked — go straight to TradingView (~0.3s)!
            return _fetch_tradingview_profile(ticker_symbol)
        d = _fetch_yahoo_quote_summary(ticker_symbol)
        if not d.get("beta") or not d.get("industry") or not d.get("fullTimeEmployees") or not d.get("targetMeanPrice"):
            tv_p = _fetch_tradingview_profile(ticker_symbol)
            for k, v in tv_p.items():
                d.setdefault(k, v)
        if not d.get("sector") or not d.get("freeCashflow"):
            try:
                yf_i = dict(stock.info) if stock.info else {}
                for k, v in yf_i.items():
                    d.setdefault(k, v)
            except Exception:
                pass
        return d

    def _safe_chart():
        h, m = _fetch_direct_yahoo_chart(ticker_symbol, range_str="10y", http_sess=_shared_sess)
        if h is None or h.empty:
            for r_str in ["5y", "1y"]:
                h, m = _fetch_direct_yahoo_chart(ticker_symbol, range_str=r_str, http_sess=_shared_sess)
                if h is not None and not h.empty:
                    break
        return h, m

    # Wave 1: Launch all Yahoo direct calls + TradingView profile in parallel; zero st.cache_* calls in worker threads!
    _ex = concurrent.futures.ThreadPoolExecutor(max_workers=8)
    f_fin_a = _ex.submit(_fetch_statement, stock, "get_income_stmt",   "yearly",    "financials",              _shared_sess)
    f_bs_a  = _ex.submit(_fetch_statement, stock, "get_balance_sheet", "yearly",    "balance_sheet",           _shared_sess)
    f_cf_a  = _ex.submit(_fetch_statement, stock, "get_cash_flow",     "yearly",    "cashflow",                _shared_sess)
    f_fin_q = _ex.submit(_fetch_statement, stock, "get_income_stmt",   "quarterly", "quarterly_financials",    _shared_sess)
    f_bs_q  = _ex.submit(_fetch_statement, stock, "get_balance_sheet", "quarterly", "quarterly_balance_sheet", _shared_sess)
    f_cf_q  = _ex.submit(_fetch_statement, stock, "get_cash_flow",     "quarterly", "quarterly_cashflow",      _shared_sess)
    f_chart = _ex.submit(_safe_chart)
    f_info  = _ex.submit(_safe_info)

    def _res_by_deadline(fut, default):
        rem = max(0.05, _hard_deadline - _time.monotonic())
        try:
            return fut.result(timeout=rem)
        except Exception:
            return default

    # Wait for fast direct Yahoo chart first (~0.4s), then immediately launch SEC EDGAR in parallel with remaining calls.
    # Pass preferred_currency=None so SEC EDGAR auto-detects the company's true primary 10Y reporting currency (EUR/TWD/CNY/USD)!
    history, chart_meta = _res_by_deadline(f_chart, (pd.DataFrame(), {}))
    splits_early = history['Stock Splits'] if (history is not None and not history.empty and 'Stock Splits' in history.columns) else pd.Series(dtype=float)
    f_sec = _ex.submit(
        _fetch_sec_edgar_statements, ticker_symbol, splits_early,
        None, _sec_cik_map
    )

    financials              = _res_by_deadline(f_fin_a, pd.DataFrame())
    balance_sheet           = _res_by_deadline(f_bs_a,  pd.DataFrame())
    cashflow                = _res_by_deadline(f_cf_a,  pd.DataFrame())
    quarterly_financials    = _res_by_deadline(f_fin_q, pd.DataFrame())
    quarterly_balance_sheet = _res_by_deadline(f_bs_q,  pd.DataFrame())
    quarterly_cashflow      = _res_by_deadline(f_cf_q,  pd.DataFrame())
    info                    = _res_by_deadline(f_info,  {})
    _sec_tuple              = _res_by_deadline(f_sec,   None)
    _ex.shutdown(wait=False)

    # Never run slow 5x yfinance history fallback loop in cloud mode (causes 100s hangs!)
    if (history is None or history.empty) and not IS_CLOUD_MODE:
        for p in ["10y", "max", "5y", "1y", "6m"]:
            try:
                h = stock.history(period=p, auto_adjust=False)
                if h is not None and not h.empty:
                    history = h
                    break
            except Exception:
                pass

    if history is None:
        history = pd.DataFrame()

    raw_trade_curr = info.get("currency") or (chart_meta.get("currency") if chart_meta else None) or ("ILA" if ticker_symbol.upper().endswith(".TA") else "USD")
    trade_curr = _norm_currency_code(raw_trade_curr)
    # Detect true financial reporting currency without assuming US-listed ADRs report in USD!
    _yf_stmt_curr = None
    for _st_df in (financials, balance_sheet, cashflow, quarterly_financials):
        if _st_df is not None and hasattr(_st_df, "attrs") and _st_df.attrs.get("currency_code"):
            _yf_stmt_curr = _st_df.attrs["currency_code"]
            break
    _sec_stmt_curr = None
    if _sec_tuple is not None and len(_sec_tuple) >= 1 and _sec_tuple[0] is not None and hasattr(_sec_tuple[0], "attrs"):
        _sec_stmt_curr = _sec_tuple[0].attrs.get("currency_code")

    raw_fin_curr = (
        _yf_stmt_curr
        or _sec_stmt_curr
        or info.get("financialCurrency")
        or _detect_statement_currency(ticker_symbol)
        or trade_curr
    )
    fin_curr = _norm_currency_code(raw_fin_curr)

    df_fin_a = financials.sort_index() if not financials.empty else pd.DataFrame()
    df_bs_a  = balance_sheet.sort_index() if not balance_sheet.empty else pd.DataFrame()
    df_cf_a  = cashflow.sort_index() if not cashflow.empty else pd.DataFrame()

    df_fin_q = quarterly_financials.sort_index() if not quarterly_financials.empty else pd.DataFrame()
    df_bs_q  = quarterly_balance_sheet.sort_index() if not quarterly_balance_sheet.empty else pd.DataFrame()
    df_cf_q  = quarterly_cashflow.sort_index() if not quarterly_cashflow.empty else pd.DataFrame()

    try:
        if not df_fin_a.empty:
            df_fin_a.index = pd.to_datetime(df_fin_a.index).year
            df_fin_a = df_fin_a[~df_fin_a.index.duplicated(keep='last')]
    except Exception:
        pass

    try:
        if not df_bs_a.empty:
            df_bs_a.index = pd.to_datetime(df_bs_a.index).year
            df_bs_a = df_bs_a[~df_bs_a.index.duplicated(keep='last')]
    except Exception:
        pass

    try:
        if not df_cf_a.empty:
            df_cf_a.index = pd.to_datetime(df_cf_a.index).year
            df_cf_a = df_cf_a[~df_cf_a.index.duplicated(keep='last')]
    except Exception:
        pass

    for _q_name in ("df_fin_q", "df_bs_q", "df_cf_q"):
        try:
            _q_df = locals()[_q_name]
            if not _q_df.empty:
                _q_df.index = [_to_fiscal_q_str(dt) for dt in pd.to_datetime(_q_df.index)]
                _q_df = _q_df[~_q_df.index.duplicated(keep='last')]
                if _q_name == "df_fin_q":
                    df_fin_q = _q_df
                elif _q_name == "df_bs_q":
                    df_bs_q = _q_df
                else:
                    df_cf_q = _q_df
        except Exception:
            pass

    # ── Enrich with 10-Year SEC EDGAR Financial Statements (already fetched in parallel — never retry synchronously!) ──
    ref_sh = 0.0
    try:
        ref_sh = float(_get_effective_shares(info) or 0.0)
        if _sec_tuple is not None:
            sec_fin_a, sec_bs_a, sec_cf_a, sec_fin_q, sec_bs_q, sec_cf_q = _sec_tuple
            sec_fin_a, sec_fin_q = _normalize_sec_adr_shares(
                sec_fin_a, sec_fin_q, df_fin_a, df_fin_q, ref_shares=ref_sh if ref_sh > 1 else None
            )
            df_fin_a = _merge_sec_with_yf(df_fin_a, sec_fin_a, max_periods=10)
            df_bs_a  = _merge_sec_with_yf(df_bs_a,  sec_bs_a,  max_periods=10)
            df_cf_a  = _merge_sec_with_yf(df_cf_a,  sec_cf_a,  max_periods=10)
            df_fin_q = _merge_sec_with_yf(df_fin_q, sec_fin_q, max_periods=40)
            df_bs_q  = _merge_sec_with_yf(df_bs_q,  sec_bs_q,  max_periods=40)
            df_cf_q  = _merge_sec_with_yf(df_cf_q,  sec_cf_q,  max_periods=40)
    except Exception:
        pass

    # ── Backfill international / TASE / sparse quarterly metrics + derived identities ──
    try:
        if not (ref_sh and ref_sh > 1) and not df_fin_a.empty:
            for _sh_c in ("Diluted Average Shares", "Basic Average Shares"):
                if _sh_c in df_fin_a.columns:
                    _sh_s = pd.to_numeric(df_fin_a[_sh_c], errors="coerce").dropna()
                    if not _sh_s.empty and _sh_s.iloc[-1] > 1:
                        ref_sh = float(_sh_s.iloc[-1])
                        break
        df_fin_q, df_bs_q, df_cf_q = _enrich_quarterly_history(
            ticker_symbol, fin_curr, df_fin_q, df_bs_q, df_cf_q,
            ref_shares=ref_sh if ref_sh > 1 else None
        )
    except Exception:
        pass

    # ── Populate price/profile from instant local screener_cache.json + chart_meta (0ms!) ──
    try:
        if not info.get("sector") or not info.get("longName"):
            try:
                _m = _load_screener_meta_lookup().get(ticker_symbol.upper(), {})
                if _m:
                    if _m.get("name"):
                        info.setdefault("longName", _m["name"])
                        info.setdefault("shortName", _m["name"])
                    if _m.get("sector") and _m.get("sector") != "N/A":
                        info.setdefault("sector", _m["sector"])
                    if _m.get("market_cap") and _m.get("market_cap") > 0:
                        info.setdefault("marketCap", float(_m["market_cap"]))
            except Exception:
                pass

        if chart_meta:
            info.setdefault("currency", chart_meta.get("currency", raw_trade_curr))
            info.setdefault("longName", chart_meta.get("longName") or chart_meta.get("shortName") or ticker_symbol)
            info.setdefault("shortName", chart_meta.get("shortName") or ticker_symbol)
            if chart_meta.get("regularMarketPrice"):
                info.setdefault("currentPrice", float(chart_meta["regularMarketPrice"]))
                info.setdefault("regularMarketPrice", float(chart_meta["regularMarketPrice"]))
            if chart_meta.get("fiftyTwoWeekHigh"):
                info.setdefault("fiftyTwoWeekHigh", float(chart_meta["fiftyTwoWeekHigh"]))
            if chart_meta.get("fiftyTwoWeekLow"):
                info.setdefault("fiftyTwoWeekLow", float(chart_meta["fiftyTwoWeekLow"]))

        if history is not None and not history.empty and "Close" in history.columns:
            last_close = float(history["Close"].iloc[-1])
            info.setdefault("currentPrice", last_close)
            info.setdefault("regularMarketPrice", last_close)
            info.setdefault("fiftyDayAverage", float(history["Close"].tail(50).mean()))
            info.setdefault("twoHundredDayAverage", float(history["Close"].tail(200).mean()))
            info.setdefault("fiftyTwoWeekHigh", float(history["Close"].tail(252).max()))
            info.setdefault("fiftyTwoWeekLow", float(history["Close"].tail(252).min()))
    except Exception:
        pass

    # Handle ILA (Israeli Agorot -> ILS) and GBp/GBX (British Pence -> GBP) on share-price fields only
    try:
        if raw_trade_curr in ("ILA", "GBp", "GBX"):
            scale = 0.01
            if history is not None and not history.empty:
                for col in ['Open', 'High', 'Low', 'Close']:
                    if col in history.columns:
                        history[col] = history[col] * scale
            # Note: trailingEps, forwardEps, bookValue and dividendRate are already in major units (ILS/GBP), not Agorot/Pence
            price_keys = [
                'currentPrice', 'regularMarketPrice', 'previousClose', 'open', 'dayLow', 'dayHigh',
                'fiftyTwoWeekHigh', 'fiftyTwoWeekLow', 'fiftyDayAverage', 'twoHundredDayAverage',
                'targetHighPrice', 'targetLowPrice', 'targetMeanPrice', 'targetMedianPrice', 'navPrice'
            ]
            for key in price_keys:
                if key in info and info[key] is not None:
                    try:
                        info[key] = float(info[key]) * scale
                    except Exception:
                        pass
    except Exception:
        pass

    # ── Fetch live FX rate between financial reporting currency & trading currency ──
    fx_fin_to_trade, _ = get_fx_data(fin_curr, trade_curr)
    info["_trade_currency"] = trade_curr
    info["_financial_currency"] = fin_curr
    info["financialCurrency"] = fin_curr
    info["_fx_fin_to_trade"] = fx_fin_to_trade
    # TradingView Scanner returns statement totals (totalRevenue, freeCashflow, totalDebt, totalCash)
    # already converted into trade_curr (USD). When fin_curr != trade_curr (e.g. SPOT=EUR, TSM=TWD, BABA=CNY),
    # convert those TradingView totals into fin_curr so calculate_valuations converts everything uniformly once!
    if info.get("_tv_usd_fields"):
        info["_trailing_eps_currency"] = trade_curr
        if fin_curr != trade_curr and fx_fin_to_trade and fx_fin_to_trade > 0:
            _tv_to_fin = 1.0 / fx_fin_to_trade
            for _tv_k in ("totalRevenue", "freeCashflow", "totalDebt", "totalCash"):
                if info.get(_tv_k) is not None and not pd.isna(info.get(_tv_k)):
                    try:
                        info[_tv_k] = float(info[_tv_k]) * _tv_to_fin
                    except Exception:
                        pass

    # ── Fallback `info` population from financial statements when yfinance info is incomplete ──
    try:
        def _latest_col_val(df_s, cols):
            if df_s is None or df_s.empty:
                return None
            for c in cols:
                if c in df_s.columns:
                    s = pd.to_numeric(df_s[c], errors="coerce").dropna()
                    if not s.empty:
                        return float(s.iloc[-1])
            return None

        sh_out = info.get("impliedSharesOutstanding") or info.get("sharesOutstanding") or _latest_col_val(df_fin_q, ["Diluted Average Shares", "Basic Average Shares"]) or _latest_col_val(df_fin_a, ["Diluted Average Shares", "Basic Average Shares"])
        if sh_out and sh_out > 0:
            info.setdefault("sharesOutstanding", sh_out)
            if info.get("currentPrice"):
                # Always keep marketCap synchronized with live currentPrice * sharesOutstanding
                info["marketCap"] = float(info["currentPrice"]) * float(sh_out)

        t_eps_fin = _latest_col_val(df_fin_a, ["Diluted EPS", "Basic EPS"])
        if t_eps_fin is not None:
            t_eps_trade = t_eps_fin * fx_fin_to_trade
            info.setdefault("trailingEps", t_eps_trade)
            if info.get("currentPrice") and t_eps_trade > 0:
                info.setdefault("trailingPE", float(info["currentPrice"]) / t_eps_trade)

        rev_v = _latest_col_val(df_fin_a, ["Total Revenue", "Operating Revenue"])
        gp_v = _latest_col_val(df_fin_a, ["Gross Profit"])
        op_v = _latest_col_val(df_fin_a, ["Operating Income"])
        ni_v = _latest_col_val(df_fin_a, ["Net Income"])
        ocf_v = _latest_col_val(df_cf_a, ["Operating Cash Flow"])
        fcf_v = _latest_col_val(df_cf_a, ["Free Cash Flow"])
        ast_v = _latest_col_val(df_bs_a, ["Total Assets"])
        liab_v = _latest_col_val(df_bs_a, ["Total Liabilities Net Minority Interest"])

        # Also backfill revenueGrowth & earningsGrowth from df_fin_a so Economic Moat & Growth Estimates never show N/A
        if info.get("revenueGrowth") is None and df_fin_a is not None and not df_fin_a.empty and "Total Revenue" in df_fin_a.columns:
            _rs = pd.to_numeric(df_fin_a["Total Revenue"], errors="coerce").dropna()
            if len(_rs) >= 2 and _rs.iloc[-2] > 0:
                info["revenueGrowth"] = float((_rs.iloc[-1] - _rs.iloc[-2]) / abs(_rs.iloc[-2]))
        if info.get("earningsGrowth") is None and df_fin_a is not None and not df_fin_a.empty:
            for _ec in ("Diluted EPS", "Net Income"):
                if _ec in df_fin_a.columns:
                    _es = pd.to_numeric(df_fin_a[_ec], errors="coerce").dropna()
                    if len(_es) >= 2 and _es.iloc[-2] > 0:
                        info["earningsGrowth"] = float((_es.iloc[-1] - _es.iloc[-2]) / abs(_es.iloc[-2]))
                        break
        eq_v = _latest_col_val(df_bs_a, ["Stockholders Equity", "Common Stock Equity"])
        dbt_v = _latest_col_val(df_bs_a, ["Total Debt", "Long Term Debt"])
        csh_v = _latest_col_val(df_bs_a, ["Cash And Cash Equivalents"])
        ca_v = _latest_col_val(df_bs_a, ["Current Assets", "Total Current Assets"])
        cl_v = _latest_col_val(df_bs_a, ["Current Liabilities", "Total Current Liabilities"])

        if rev_v is not None:
            info.setdefault("totalRevenue", rev_v)
        if gp_v is not None:
            info.setdefault("grossProfits", gp_v)
        if ni_v is not None:
            info.setdefault("netIncomeToCommon", ni_v)
        if ocf_v is not None:
            info.setdefault("operatingCashflow", ocf_v)
        if fcf_v is not None:
            info.setdefault("freeCashflow", fcf_v)
        if dbt_v is not None:
            info.setdefault("totalDebt", dbt_v)
        if csh_v is not None:
            info.setdefault("totalCash", csh_v)
        if rev_v and rev_v > 0:
            if gp_v is not None:
                info.setdefault("grossMargins", gp_v / rev_v)
            if op_v is not None:
                info.setdefault("operatingMargins", op_v / rev_v)
            if ni_v is not None:
                info.setdefault("profitMargins", ni_v / rev_v)
        if eq_v and eq_v > 0:
            if ni_v is not None:
                info.setdefault("returnOnEquity", ni_v / eq_v)
            if sh_out and sh_out > 0:
                bv_trade = (eq_v / sh_out) * fx_fin_to_trade
                info.setdefault("bookValue", bv_trade)
                if info.get("currentPrice") and bv_trade > 0:
                    info.setdefault("priceToBook", float(info["currentPrice"]) / bv_trade)
            if dbt_v is not None:
                info.setdefault("debtToEquity", (dbt_v / eq_v) * 100.0)
        if ast_v and ast_v > 0 and ni_v is not None:
            info.setdefault("returnOnAssets", ni_v / ast_v)
        if ca_v and cl_v and cl_v > 0:
            info.setdefault("currentRatio", ca_v / cl_v)
    except Exception:
        pass

    # ── Synthesize partial/YTD year from reported quarters if current year 10-K is not yet filed ──
    df_fin_a, df_bs_a, df_cf_a, _partial_meta = _append_partial_year_from_quarters(
        df_fin_a, df_bs_a, df_cf_a, df_fin_q, df_bs_q, df_cf_q
    )
    if _partial_meta:
        info["_partial_year_meta"] = _partial_meta

    info["_raw_currency"] = raw_trade_curr
    info["currency"] = trade_curr
    info["financialCurrency"] = fin_curr
    info["_trade_currency"] = trade_curr
    info["_financial_currency"] = fin_curr
    info["_fx_fin_to_trade"] = fx_fin_to_trade
    info["_trailing_eps_currency"] = trade_curr

    return df_fin_a, df_bs_a, df_cf_a, df_fin_q, df_bs_q, df_cf_q, history, info

def get_live_price_info(ticker_symbol: str):
    try:
        symbol_upper = ticker_symbol.upper().strip()
        is_tase = symbol_upper.endswith(".TA")
        # Normalize US share-class dot notation (e.g. BRK.B -> BRK-B) for Yahoo Finance
        yf_sym = symbol_upper if is_tase else symbol_upper.replace(".", "-")
        scale = 0.01 if is_tase else 1.0
        symbol = "₪" if is_tase else "$"

        hist, _ = _fetch_direct_yahoo_chart(yf_sym, range_str="5d")
        if hist is None or hist.empty:
            stock = yf.Ticker(yf_sym)
            hist = stock.history(period="2d")

        if len(hist) >= 2:
            current_price = hist['Close'].iloc[-1] * scale
            prev_close = hist['Close'].iloc[-2] * scale
            daily_change = ((current_price - prev_close) / prev_close) * 100
            return current_price, daily_change, symbol
        elif len(hist) == 1:
            return hist['Close'].iloc[-1] * scale, 0.0, symbol
    except Exception:
        return None, None, "$"
    return None, None, "$"


def create_combo_chart(df: pd.DataFrame, column_name: str, title: str, color: str, change_label: str = None, x_label: str = None, value_label: str = None, y_title: str = None, divisor: float = 1e9):
    if column_name not in df.columns or df[column_name].dropna().empty:
        return None

    if change_label is None:
        change_label = tr("yoy_change")
    if x_label is None:
        x_label = tr("year")
    _fc_lbl = st.session_state.get("tab2_display_currency") or st.session_state.get("fin_currency", "USD") or "USD"
    _fc_sym = currency_symbol_for(_fc_lbl)
    if value_label is None:
        value_label = tr("value_billion_usd") if _fc_lbl == "USD" else (f"ערך (מיליארדי {_fc_lbl} {_fc_sym})" if st.session_state.language == "he" else f"Value (Billions {_fc_lbl} {_fc_sym})")
    if y_title is None:
        y_title = tr("billions_usd") if _fc_lbl == "USD" else (f"מיליארדים ({_fc_lbl} {_fc_sym})" if st.session_state.language == "he" else f"Billions ({_fc_lbl} {_fc_sym})")

    chart_df = df[[column_name]].copy().dropna()
    chart_df['Scaled_Value'] = chart_df[column_name] / divisor

    diff = chart_df[column_name].diff()
    abs_previous = chart_df[column_name].shift(1).abs()
    raw_chg = (diff / abs_previous) * 100
    _san_metric = _infer_sanity_metric(column_name)
    chart_df['Change (%)'], _n_san_filt = _filter_series_sanity(raw_chg, _san_metric, context=column_name)

    x_cats = [str(idx) for idx in chart_df.index]
    pct_texts = [f"{v:.2f}%" if pd.notna(v) else ("N/A*" if pd.notna(r) else "") for v, r in zip(chart_df['Change (%)'], raw_chg)]
    _chart_title = (
        f"{title} <span style='font-size:11px;color:#fbbf24;'>({_n_san_filt} suspect outlier(s) filtered)</span>"
        if _n_san_filt > 0 else title
    )

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=x_cats,
        y=chart_df['Scaled_Value'],
        name=value_label,
        marker_color=color,
        opacity=0.8
    ))

    fig.add_trace(go.Scatter(
        x=x_cats,
        y=chart_df['Change (%)'],
        name=change_label,
        yaxis='y2',
        mode='lines+markers+text',
        text=pct_texts,
        textposition='top center',
        line=dict(color='#ff7f0e', width=3),
        marker=dict(size=8, color='#ff7f0e')
    ))

    fig.update_layout(
        title=_chart_title,
        xaxis=dict(title=x_label, type='category', categoryorder='array', categoryarray=x_cats, automargin=True),
        yaxis=dict(title=y_title, side='left', automargin=True, title_font=dict(size=11)),
        yaxis2=dict(title=change_label, overlaying='y', side='right', showgrid=False, automargin=True, title_font=dict(size=11)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
        margin=dict(t=64, b=24, l=48, r=48)
    )

    return fig

def create_line_chart(series: pd.Series, title: str, y_label: str):
    if series.empty:
        return None

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=series.index,
        y=series.values,
        mode='lines',
        line=dict(color='#1f77b4', width=2),
        fill='tozeroy',
        fillcolor='rgba(31, 119, 180, 0.2)'
    ))

    fig.update_layout(
        title=title,
        xaxis=dict(title=tr("date_label")),
        yaxis=dict(title=y_label),
        hovermode="x unified",
        margin=dict(t=40, b=20)
    )
    return fig




@st.cache_data(ttl=21600, show_spinner=False)
def _get_risk_free_rate():
    """Fetch current 10-Year US Treasury yield via crumb-free direct Yahoo chart (cached 6h); fallback 4.5%."""
    try:
        hist, _ = _fetch_direct_yahoo_chart("^TNX", range_str="5d")
        if hist is not None and not hist.empty and "Close" in hist.columns:
            rate = float(hist["Close"].dropna().iloc[-1])
            if 0.5 < rate < 15.0:
                return round(rate, 2)
    except Exception:
        pass
    return 4.5  # current approximate 10Y US yield


def _compute_wacc(info, risk_free_rate=4.5, market_premium=5.5, fallback_discount=10.0, fx_fin_to_trade=1.0):
    """
    Compute WACC using CAPM for cost of equity and after-tax cost of debt.
    Converts statement debt/cash/interest from financial currency to trading currency to match marketCap.
    Returns (wacc_pct, beta_used, cost_of_equity_pct).
    """
    beta = info.get('beta')
    if beta is None or pd.isna(beta) or beta <= 0:
        beta = 1.1  # market average

    cost_of_equity = risk_free_rate + beta * market_premium

    fx = fx_fin_to_trade if (fx_fin_to_trade and fx_fin_to_trade > 0) else 1.0
    total_debt = (info.get('totalDebt', 0) or 0) * fx
    total_cash = (info.get('totalCash', 0) or 0) * fx
    market_cap = info.get('marketCap', 0) or 0
    net_debt = max(total_debt - total_cash, 0)
    total_capital = market_cap + net_debt

    if total_capital <= 0 or net_debt <= 0:
        # All equity — WACC equals cost of equity
        wacc = cost_of_equity
    else:
        equity_weight = market_cap / total_capital
        debt_weight = net_debt / total_capital
        tax_rate = 0.21  # US corporate tax rate
        interest_expense = (info.get('interestExpense', 0) or 0) * fx
        if interest_expense < 0:
            interest_expense = abs(interest_expense)
        cost_of_debt_pretax = (interest_expense / net_debt * 100) if net_debt > 0 else risk_free_rate + 1.5
        cost_of_debt_pretax = min(max(cost_of_debt_pretax, risk_free_rate), 15.0)
        cost_of_debt_aftertax = cost_of_debt_pretax * (1 - tax_rate)
        wacc = equity_weight * cost_of_equity + debt_weight * cost_of_debt_aftertax

    wacc = min(max(wacc, 6.0), 18.0)
    return round(wacc, 2), round(beta, 2), round(cost_of_equity, 2)


def _derive_growth_rates(info, df_fin, base_growth, df_cf=None):
    """
    Derive realistic, recent-years-anchored growth rates for Revenue, EPS (without NRI), OCF, and FCF.
    Uses ONLY the most recent 3–4 full fiscal years (Recent 3Y CAGR + Median YoY + Latest YoY)
    instead of 10-year historical averages that overstate growth for maturing companies.
    Returns dict: {eps_g, rev_g, ocf_g, fcf_g} each as a percentage (e.g. 11.2 for 11.2%).
    """
    def clamp(v, lo=-15.0, hi=30.0):
        return min(max(v, lo), hi)

    sh_series = None
    if df_fin is not None and not df_fin.empty:
        sh_col = 'Diluted Average Shares' if 'Diluted Average Shares' in df_fin.columns else (
            'Basic Average Shares' if 'Basic Average Shares' in df_fin.columns else None)
        if sh_col:
            sh_series = pd.to_numeric(df_fin[sh_col], errors='coerce').dropna()
            sh_series = sh_series[sh_series > 0]

    def _recent_growth(series_raw, per_share=False, lookback=3):
        """
        Compute robust recent growth (%) over the last `lookback` annual transitions (last 4 years):
          55% Recent 3Y CAGR + 25% Median Annual YoY + 20% Latest 1Y YoY
        """
        if series_raw is None or series_raw.empty:
            return None
        s = pd.to_numeric(series_raw, errors='coerce').dropna().sort_index()
        if per_share and sh_series is not None and not sh_series.empty:
            common_idx = s.index.intersection(sh_series.index)
            if len(common_idx) >= 2:
                s = s.loc[common_idx] / sh_series.loc[common_idx]
        s = s[s > 0]
        if len(s) < 2:
            return None

        # Anchor strictly on recent years (e.g., last 4 fiscal years = 3 annual transitions)
        s_rec = s.tail(lookback + 1)
        n = len(s_rec) - 1
        cagr_rec = ((float(s_rec.iloc[-1]) / float(s_rec.iloc[0])) ** (1.0 / n) - 1.0) * 100.0

        yoy_vals = (s_rec.pct_change().dropna() * 100.0).clip(-40.0, 60.0)
        if yoy_vals.empty:
            return clamp(cagr_rec, -25.0, 45.0)
        med_yoy = float(yoy_vals.median())
        last_yoy = float(yoy_vals.iloc[-1])
        blended = 0.55 * cagr_rec + 0.25 * med_yoy + 0.20 * last_yoy
        return clamp(blended, -25.0, 45.0)

    # --- 1. Organic Revenue Growth (recent 3Y Total Revenue — NOT buyback-inflated) ---
    rev_g = clamp(base_growth, -10.0, 25.0)
    hist_rev_g = None
    if df_fin is not None and not df_fin.empty:
        rev_col = 'Total Revenue' if 'Total Revenue' in df_fin.columns else (
            'Operating Revenue' if 'Operating Revenue' in df_fin.columns else None)
        if rev_col:
            hist_rev_g = _recent_growth(df_fin[rev_col], per_share=False, lookback=3)

    live_rev_g = info.get('revenueGrowth')
    live_rev_ok = (live_rev_g is not None and not pd.isna(live_rev_g) and -0.40 < float(live_rev_g) < 0.80)
    if hist_rev_g is not None and live_rev_ok:
        rev_g = clamp(0.70 * hist_rev_g + 0.30 * (float(live_rev_g) * 100.0), -12.0, 28.0)
    elif hist_rev_g is not None:
        rev_g = clamp(hist_rev_g, -12.0, 28.0)
    elif live_rev_ok:
        rev_g = clamp(float(live_rev_g) * 100.0, -12.0, 28.0)

    # --- 2. EPS Growth (recent 3Y per-share Normalized Income / Diluted EPS, anchored to rev_g) ---
    eps_g = rev_g
    hist_eps_g = None
    if df_fin is not None and not df_fin.empty:
        eps_col = 'Diluted EPS' if 'Diluted EPS' in df_fin.columns else (
            'Basic EPS' if 'Basic EPS' in df_fin.columns else None)
        if eps_col:
            hist_eps_g = _recent_growth(df_fin[eps_col], per_share=False, lookback=3)
        if hist_eps_g is None:
            ni_col = 'Normalized Income' if 'Normalized Income' in df_fin.columns else (
                'Net Income' if 'Net Income' in df_fin.columns else None)
            if ni_col:
                hist_eps_g = _recent_growth(df_fin[ni_col], per_share=True, lookback=3)

    live_earn_g = info.get('earningsGrowth')
    live_earn_ok = (live_earn_g is not None and not pd.isna(live_earn_g) and -0.40 < float(live_earn_g) < 0.80)
    if hist_eps_g is not None and live_earn_ok:
        eps_raw = 0.75 * hist_eps_g + 0.25 * (float(live_earn_g) * 100.0)
    elif hist_eps_g is not None:
        eps_raw = hist_eps_g
    elif live_earn_ok:
        eps_raw = float(live_earn_g) * 100.0
    else:
        eps_raw = rev_g

    # Realistic multi-year guardrail: sustainable EPS growth cannot indefinitely exceed Revenue growth by > +4.5%
    if rev_g > 0:
        eps_cap = min(28.0, rev_g + 4.5)
        eps_floor = max(-10.0, rev_g - 6.0)
        eps_g = clamp(min(max(eps_raw, eps_floor), eps_cap), -10.0, 28.0)
    else:
        eps_g = clamp(eps_raw, -12.0, 25.0)

    # --- 3. Operating Cash Flow (OCF) & Free Cash Flow (FCF) Growth (recent 3Y, balanced average) ---
    cf_source = df_cf if (df_cf is not None and not df_cf.empty) else df_fin
    core_anchor = 0.50 * rev_g + 0.50 * eps_g
    ocf_g = core_anchor
    fcf_g = core_anchor

    if cf_source is not None and not cf_source.empty:
        ocf_col = 'Operating Cash Flow' if 'Operating Cash Flow' in cf_source.columns else (
            'Cash Flow From Continuing Operating Activities' if 'Cash Flow From Continuing Operating Activities' in cf_source.columns else None)
        if ocf_col:
            rec_ocf = _recent_growth(cf_source[ocf_col], per_share=True, lookback=3)
            if rec_ocf is not None:
                # Smooth working-capital noise using balanced average (never biased max())
                ocf_blend = 0.50 * rec_ocf + 0.50 * core_anchor
                ocf_g = clamp(min(ocf_blend, max(rev_g, eps_g) + 2.5), -10.0, 25.0)

        fcf_col = 'Free Cash Flow' if 'Free Cash Flow' in cf_source.columns else None
        if fcf_col:
            rec_fcf = _recent_growth(cf_source[fcf_col], per_share=True, lookback=3)
            if rec_fcf is not None:
                # Smooth CapEx cycles and keep FCF growth anchored realistically to operating fundamentals
                fcf_blend = 0.45 * rec_fcf + 0.55 * (0.50 * ocf_g + 0.50 * core_anchor)
                fcf_g = clamp(min(fcf_blend, max(rev_g, eps_g) + 2.5), -10.0, 25.0)
        else:
            fcf_g = ocf_g

    return {
        'eps_g': round(eps_g, 2),
        'rev_g': round(rev_g, 2),
        'ocf_g': round(ocf_g, 2),
        'fcf_g': round(fcf_g, 2),
    }


def calculate_valuations(info, df_fin, avg_pe, growth_rate, discount_rate=10.0, years=5,
                         terminal_growth=2.5, use_wacc=True, df_bs=None, df_cf=None, history=None):
    """
    Calculates the 9 core Intrinsic Value models in the company's own financial reporting currency,
    then converts the resulting per-share Intrinsic Value and Target Price into the stock's trading currency
    (e.g. USD for US/ADR stocks, ILS ₪ for .TA Israeli stocks).
    """
    valuations = {}
    shares_out = _get_effective_shares(info)

    # Exclude incomplete YTD year (< 4 quarters) from valuation multiples & growth regressions
    _p_meta = info.get("_partial_year_meta") if info else None
    if _p_meta and _p_meta.get("n_quarters", 4) < 4:
        _p_yr = _p_meta.get("year")
        if df_fin is not None and not df_fin.empty and _p_yr in df_fin.index:
            df_fin = df_fin[df_fin.index != _p_yr]
        if df_bs is not None and not df_bs.empty and _p_yr in df_bs.index:
            df_bs = df_bs[df_bs.index != _p_yr]
        if df_cf is not None and not df_cf.empty and _p_yr in df_cf.index:
            df_cf = df_cf[df_cf.index != _p_yr]

    current_price = info.get('currentPrice')
    if not current_price or pd.isna(current_price) or current_price <= 0:
        return valuations

    trailing_eps = info.get('trailingEps')
    book_value = info.get('bookValue')

    # Determine trading currency vs financial reporting currency and live/historical FX
    raw_trade_curr = info.get("_trade_currency") or info.get("currency", "USD") if info else "USD"
    trade_curr = _norm_currency_code(raw_trade_curr)
    raw_fin_curr = info.get("_financial_currency") or info.get("financialCurrency") or trade_curr if info else trade_curr
    fin_curr = _norm_currency_code(raw_fin_curr)

    fx_fin_to_trade, fx_series = get_fx_data(fin_curr, trade_curr)
    if not fx_fin_to_trade or fx_fin_to_trade <= 0:
        fx_fin_to_trade = info.get("_fx_fin_to_trade") or 1.0
    fx_trade_to_fin = 1.0 / fx_fin_to_trade

    price_fin = float(current_price) * fx_trade_to_fin
    sym = currency_symbol_for(fin_curr)
    trade_sym = currency_symbol_for(trade_curr)

    # --- WACC: Auto compute or use provided discount_rate ---
    rf_rate = 4.5
    if use_wacc and info:
        try:
            wacc_val, beta_val, coe_val = _compute_wacc(info, risk_free_rate=rf_rate, fx_fin_to_trade=fx_fin_to_trade)
            discount_rate_used = wacc_val
        except Exception:
            discount_rate_used = discount_rate
            beta_val = info.get('beta', 1.1) or 1.1
            coe_val = rf_rate + beta_val * 5.5
    else:
        discount_rate_used = discount_rate
        beta_val = info.get('beta', 1.1) or 1.1
        coe_val = discount_rate

    dr = discount_rate_used  # short alias

    # --- Differentiated per-model growth rates (all statement figures in fin_curr) ---
    base_growth_val = growth_rate if (growth_rate is not None and not pd.isna(growth_rate)) else 10.0
    derived = _derive_growth_rates(info, df_fin, base_growth_val, df_cf=df_cf)
    eps_g = derived['eps_g']
    rev_g = derived['rev_g']
    ocf_g_raw = derived.get('ocf_g', eps_g)
    fcf_g_raw = derived['fcf_g']

    def clamp_g(v, lo=-20.0, hi=50.0):
        return min(max(v, lo), hi)

    pe_g  = clamp_g(eps_g, -10.0, 40.0)
    rev_g = clamp_g(rev_g, -10.0, 40.0)
    ocf_g = clamp_g(ocf_g_raw, -10.0, 40.0)
    fcf_g = clamp_g(fcf_g_raw, -10.0, 40.0)
    tg    = clamp_g(terminal_growth, 0.0, 5.0)
    tg_20 = tg   # Unified terminal growth (2.5%) across ALL 20-year DCF & Gordon Terminal models

    # --- Shared base data (strictly in fin_curr) ---
    total_revenue = info.get('totalRevenue')
    if (total_revenue is None or pd.isna(total_revenue)) and df_fin is not None and not df_fin.empty:
        rev_col = 'Total Revenue' if 'Total Revenue' in df_fin.columns else (
            'Operating Revenue' if 'Operating Revenue' in df_fin.columns else None)
        if rev_col and not df_fin[rev_col].dropna().empty:
            total_revenue = df_fin[rev_col].dropna().iloc[-1]
    if total_revenue is None or pd.isna(total_revenue) or total_revenue <= 0:
        total_revenue = (price_fin * shares_out) / 3.0
    current_rev_per_share = total_revenue / shares_out

    # Convert trailing_eps into fin_curr when needed
    trailing_eps_fin = None
    if trailing_eps is not None and not pd.isna(trailing_eps) and trailing_eps > 0:
        eps_curr = _norm_currency_code(info.get("_trailing_eps_currency") or trade_curr)
        if eps_curr == fin_curr:
            trailing_eps_fin = float(trailing_eps)
        elif eps_curr == trade_curr:
            trailing_eps_fin = float(trailing_eps) * fx_trade_to_fin
        else:
            r_eps_fx, _ = get_fx_data(eps_curr, fin_curr)
            trailing_eps_fin = float(trailing_eps) * (r_eps_fx if r_eps_fx > 0 else 1.0)

    # --- EPS Without NRI (Normalized Income per share in fin_curr) ---
    eps_no_nri = None
    if df_fin is not None and not df_fin.empty and 'Normalized Income' in df_fin.columns:
        norm_s = df_fin['Normalized Income'].dropna()
        if not norm_s.empty and norm_s.iloc[-1] > 0:
            latest_norm_eps = norm_s.iloc[-1] / shares_out
            if trailing_eps_fin is not None and trailing_eps_fin > 0:
                eps_no_nri = max(latest_norm_eps, trailing_eps_fin)
            else:
                eps_no_nri = latest_norm_eps

    if eps_no_nri is None or pd.isna(eps_no_nri) or eps_no_nri <= 0:
        if trailing_eps_fin is not None and trailing_eps_fin > 0:
            eps_no_nri = trailing_eps_fin
        else:
            net_income = info.get('netIncomeToCommon') or info.get('netIncome')
            if net_income and net_income > 0:
                eps_no_nri = net_income / shares_out
            else:
                eps_no_nri = price_fin / 15.0

    # --- Operating Cash Flow (OCF) & Free Cash Flow (FCF) in fin_curr ---
    ocf = None
    if df_cf is not None and not df_cf.empty:
        for c_name in ['Operating Cash Flow', 'Cash Flow From Continuing Operating Activities']:
            if c_name in df_cf.columns and not df_cf[c_name].dropna().empty:
                val_ocf = df_cf[c_name].dropna().iloc[-1]
                if val_ocf > 0:
                    ocf = val_ocf
                    break
    if ocf is None or pd.isna(ocf) or ocf <= 0:
        ocf_info = info.get('operatingCashflow')
        if ocf_info and not pd.isna(ocf_info) and ocf_info > 0:
            ocf = ocf_info

    fcf = None
    if df_cf is not None and not df_cf.empty and 'Free Cash Flow' in df_cf.columns:
        fcf_s = df_cf['Free Cash Flow'].dropna()
        if not fcf_s.empty and fcf_s.iloc[-1] > 0:
            fcf = fcf_s.iloc[-1]
    if fcf is None or pd.isna(fcf) or fcf <= 0:
        fcf_info = info.get('freeCashflow')
        if fcf_info and not pd.isna(fcf_info) and fcf_info > 0:
            fcf = fcf_info
        elif ocf and ocf > 0:
            capex = info.get('capitalExpenditures')
            capex_val = abs(capex) if (capex and not pd.isna(capex)) else (ocf * 0.20)
            if ocf - capex_val > 0:
                fcf = ocf - capex_val
    if fcf is None or pd.isna(fcf) or fcf <= 0:
        fcf = max(eps_no_nri * shares_out * 0.80, total_revenue * 0.08)

    if ocf is None or pd.isna(ocf) or ocf <= 0:
        ocf = max(fcf * 1.25, eps_no_nri * shares_out * 1.15)

    ocf_per_share = ocf / shares_out
    fcf_per_share = fcf / shares_out

    # --- Book Value Per Share in fin_curr (always prefer Balance Sheet Equity / Shares) ---
    bv = None
    if df_bs is not None and not df_bs.empty:
        for eq_col in ['Stockholders Equity', 'Common Stock Equity', 'Total Equity Gross Minority Interest']:
            if eq_col in df_bs.columns and not df_bs[eq_col].dropna().empty:
                eq_val = df_bs[eq_col].dropna().iloc[-1]
                if eq_val > 0:
                    bv = eq_val / shares_out
                    break
    if (bv is None or pd.isna(bv) or bv <= 0) and book_value and not pd.isna(book_value) and book_value > 0:
        bv = float(book_value) * fx_trade_to_fin
    if bv is None or pd.isna(bv) or bv <= 0:
        bv = price_fin / 3.0

    # --- Net Cash / Debt Per Share in fin_curr ---
    total_debt = info.get('totalDebt', 0) or 0
    total_cash = info.get('totalCash', 0) or 0
    if pd.isna(total_debt): total_debt = 0
    if pd.isna(total_cash): total_cash = 0
    net_cash_per_share = (total_cash - total_debt) / shares_out

    equal_weight = 1.0 / 9.0

    # Helper for realistic 20-year 3-stage DCF (Yrs 1-5 Growth -> Yrs 6-10 Linear Fade -> Yrs 11-20 Terminal + Net Cash)
    def _calc_20y_discounted(base_ps, growth_pct, disc_pct, term_pct=2.5):
        g_init = min(max(growth_pct, 2.0), 18.0) / 100.0
        d = max(disc_pct, 6.0) / 100.0
        gt = min(max(term_pct, 1.5), 4.0) / 100.0
        cf_curr = float(base_ps)
        pv_total = 0.0
        for yr_k in range(1, 21):
            if yr_k <= 5:
                g_k = g_init
            elif yr_k <= 10:
                fade_frac = (yr_k - 5) / 5.0
                g_k = g_init + (gt - g_init) * fade_frac
            else:
                g_k = gt
            cf_curr *= (1.0 + g_k)
            pv_total += cf_curr / ((1.0 + d) ** yr_k)
        return max(pv_total + net_cash_per_share, pv_total * 0.5, price_fin * 0.05)

    # =========================================================
    # MODEL 1: Discounted Cash Flow 20-year (DCF-20)
    # =========================================================
    ocf_g_20 = min(max(ocf_g, 2.0), 18.0)
    intrinsic_dcf20 = _calc_20y_discounted(ocf_per_share, ocf_g_20, dr, tg_20)
    future_dcf20 = intrinsic_dcf20 * ((1 + dr / 100.0) ** years)
    valuations['Discounted Cash Flow 20-year (DCF-20)'] = {
        'intrinsic_value': intrinsic_dcf20,
        'future_price_5y': future_dcf20,
        'future_price': future_dcf20,
        'growth_used': ocf_g_20,
        'discount_used': dr,
        'weight': equal_weight,
        'description': f"20-year discounted Operating Cash Flow/Share ({sym}{ocf_per_share:.2f}): Yrs 1–5 at {ocf_g_20:.1f}%, Yrs 6–10 fade to {tg_20:.1f}%, Yrs 11–20 at {tg_20:.1f}%, WACC {dr:.1f}%, net cash adj ({sym}{net_cash_per_share:+.2f}/sh)."
    }

    # =========================================================
    # MODEL 2: Discounted Free Cash Flow 20-year (DFCF-20)
    # =========================================================
    fcf_g_20 = min(max(fcf_g, 2.0), 18.0)
    intrinsic_dfcf20 = _calc_20y_discounted(fcf_per_share, fcf_g_20, dr, tg_20)
    future_dfcf20 = intrinsic_dfcf20 * ((1 + dr / 100.0) ** years)
    valuations['Discounted Free Cash Flow 20-year (DFCF-20)'] = {
        'intrinsic_value': intrinsic_dfcf20,
        'future_price_5y': future_dfcf20,
        'future_price': future_dfcf20,
        'growth_used': fcf_g_20,
        'discount_used': dr,
        'weight': equal_weight,
        'description': f"20-year discounted Free Cash Flow/Share ({sym}{fcf_per_share:.2f}): Yrs 1–5 at {fcf_g_20:.1f}%, Yrs 6–10 fade to {tg_20:.1f}%, Yrs 11–20 at {tg_20:.1f}%, WACC {dr:.1f}%, net cash adj ({sym}{net_cash_per_share:+.2f}/sh)."
    }

    # =========================================================
    # MODEL 3: Discounted Net Income 20-year (DNI-20)
    # =========================================================
    ni_g_20 = min(max(pe_g, 2.0), 18.0)
    intrinsic_dni20 = _calc_20y_discounted(eps_no_nri, ni_g_20, dr, tg_20)
    future_dni20 = intrinsic_dni20 * ((1 + dr / 100.0) ** years)
    valuations['Discounted Net Income 20-year (DNI-20)'] = {
        'intrinsic_value': intrinsic_dni20,
        'future_price_5y': future_dni20,
        'future_price': future_dni20,
        'growth_used': ni_g_20,
        'discount_used': dr,
        'weight': equal_weight,
        'description': f"20-year discounted Net Income/Share ({sym}{eps_no_nri:.2f}): Yrs 1–5 at {ni_g_20:.1f}%, Yrs 6–10 fade to {tg_20:.1f}%, Yrs 11–20 at {tg_20:.1f}%, WACC {dr:.1f}%, net cash adj ({sym}{net_cash_per_share:+.2f}/sh)."
    }

    # =========================================================
    # MODEL 4: Discounted Free Cash Flow Terminal (DFCF-Terminal)
    # =========================================================
    fcf_g_term = min(max(fcf_g, 2.0), 18.0)
    pv_stage1 = 0.0
    for i in range(1, years + 1):
        fcf_i = fcf_per_share * ((1.0 + fcf_g_term / 100.0) ** i)
        pv_stage1 += fcf_i / ((1.0 + dr / 100.0) ** i)

    future_fcf_N = fcf_per_share * ((1.0 + fcf_g_term / 100.0) ** years)
    eff_dr = max(dr, tg + 1.5)
    terminal_value = future_fcf_N * (1.0 + tg / 100.0) / ((eff_dr - tg) / 100.0)
    pv_terminal = terminal_value / ((1.0 + dr / 100.0) ** years)

    intrinsic_dfcf_term = max(pv_stage1 + pv_terminal + net_cash_per_share, (pv_stage1 + pv_terminal) * 0.5)
    future_dfcf_term = intrinsic_dfcf_term * ((1.0 + dr / 100.0) ** years)
    valuations['Discounted Free Cash Flow Terminal (DFCF-Terminal)'] = {
        'intrinsic_value': intrinsic_dfcf_term,
        'future_price_5y': future_dfcf_term,
        'future_price': future_dfcf_term,
        'growth_used': fcf_g_term,
        'discount_used': dr,
        'weight': equal_weight,
        'description': f"Gordon Growth Terminal DCF on FCF/Share ({sym}{fcf_per_share:.2f}): {years}yr growth at {fcf_g_term:.1f}%, perpetual terminal growth {tg:.1f}%, WACC {dr:.1f}%."
    }

    # =========================================================
    # Historical Multiples Calculation (Mean PS, Mean PE Without NRI, Mean PB)
    # Historical closing prices are converted to fin_curr using historical FX rates.
    # =========================================================
    ps_hist_list = []
    pe_hist_list = []
    pb_hist_list = []

    if df_fin is not None and not df_fin.empty and history is not None and not history.empty:
        rev_col_h = 'Total Revenue' if 'Total Revenue' in df_fin.columns else (
            'Operating Revenue' if 'Operating Revenue' in df_fin.columns else None)

        close_fin_series = pd.Series(dtype=float)
        try:
            h_close = pd.to_numeric(history['Close'], errors='coerce').dropna()
            try:
                h_idx_naive = pd.to_datetime(h_close.index).tz_localize(None).normalize()
            except Exception:
                h_idx_naive = pd.to_datetime(h_close.index).normalize()
            h_close_naive = pd.Series(h_close.values, index=h_idx_naive)
            if fin_curr == trade_curr:
                close_fin_series = h_close_naive
            elif fx_series is not None and not fx_series.empty:
                fx_aligned = fx_series.reindex(h_idx_naive.union(fx_series.index)).sort_index().ffill().bfill().reindex(h_idx_naive)
                fx_aligned = fx_aligned.where(fx_aligned > 0, fx_fin_to_trade)
                close_fin_series = h_close_naive / fx_aligned
            else:
                close_fin_series = h_close_naive * fx_trade_to_fin
        except Exception:
            close_fin_series = pd.Series(dtype=float)

        for yr in df_fin.index:
            try:
                yr_int = int(yr)
                yr_prices = close_fin_series[close_fin_series.index.year == yr_int].dropna()
                if yr_prices.empty:
                    continue
                avg_p_yr = float(yr_prices.mean())
                if avg_p_yr <= 0:
                    continue

                row_fin = df_fin.loc[yr]
                sh_yr = row_fin.get('Diluted Average Shares', row_fin.get('Basic Average Shares', shares_out))
                if pd.isna(sh_yr) or sh_yr <= 0:
                    sh_yr = shares_out

                # Historical P/S (both price and revenue in fin_curr)
                if rev_col_h:
                    r_yr = row_fin.get(rev_col_h, 0)
                    if r_yr and not pd.isna(r_yr) and r_yr > 0:
                        ps_yr = avg_p_yr / (r_yr / sh_yr)
                        if 0.1 <= ps_yr <= 60.0:
                            ps_hist_list.append(ps_yr)

                # Historical P/E Without NRI (both price and earnings in fin_curr)
                ni_yr = row_fin.get('Normalized Income', row_fin.get('Net Income', 0))
                if ni_yr and not pd.isna(ni_yr) and ni_yr > 0:
                    eps_yr = ni_yr / sh_yr
                    if eps_yr > 0:
                        pe_yr = avg_p_yr / eps_yr
                        if 3.0 <= pe_yr <= 85.0:
                            pe_hist_list.append(pe_yr)

                # Historical P/B (both price and book value in fin_curr)
                if df_bs is not None and not df_bs.empty and yr in df_bs.index:
                    row_bs = df_bs.loc[yr]
                    eq_yr = None
                    for eq_c in ['Stockholders Equity', 'Common Stock Equity', 'Total Equity Gross Minority Interest']:
                        if eq_c in row_bs and not pd.isna(row_bs[eq_c]) and row_bs[eq_c] > 0:
                            eq_yr = row_bs[eq_c]
                            break
                    if eq_yr and eq_yr > 0:
                        bv_yr = eq_yr / sh_yr
                        if bv_yr > 0:
                            pb_yr = avg_p_yr / bv_yr
                            if 0.2 <= pb_yr <= 120.0:
                                pb_hist_list.append(pb_yr)
            except Exception:
                continue

    # =========================================================
    # MODEL 5: Mean Price to Sales (PS) Ratio
    # =========================================================
    curr_ps = (price_fin / current_rev_per_share) if (fin_curr != trade_curr and current_rev_per_share > 0) else info.get('priceToSalesTrailing12Months')
    if curr_ps is None or pd.isna(curr_ps) or curr_ps <= 0:
        curr_ps = (price_fin / current_rev_per_share) if current_rev_per_share > 0 else 3.0
    if ps_hist_list:
        mean_ps = sum(ps_hist_list) / len(ps_hist_list)
    else:
        mean_ps = min(max(curr_ps, 0.5), 20.0)

    intrinsic_mean_ps = current_rev_per_share * mean_ps
    future_mean_ps = intrinsic_mean_ps * ((1.0 + rev_g / 100.0) ** years)
    valuations['Mean Price to Sales (PS) Ratio'] = {
        'intrinsic_value': intrinsic_mean_ps,
        'future_price_5y': future_mean_ps,
        'future_price': future_mean_ps,
        'growth_used': rev_g,
        'discount_used': dr,
        'weight': equal_weight,
        'description': f"Multiplies Revenue/Share ({sym}{current_rev_per_share:.2f}) by historical Mean P/S ratio ({mean_ps:.2f}x)."
    }

    # =========================================================
    # MODEL 6: Mean Price to Earnings (PE) Ratio Without NRI
    # =========================================================
    if pe_hist_list:
        mean_pe_no_nri = sum(pe_hist_list) / len(pe_hist_list)
    elif avg_pe and not pd.isna(avg_pe) and avg_pe > 0:
        mean_pe_no_nri = min(max(avg_pe, 8.0), 45.0)
    else:
        t_pe = (price_fin / eps_no_nri) if (fin_curr != trade_curr and eps_no_nri > 0) else (info.get('trailingPE') or 18.0)
        mean_pe_no_nri = min(max(t_pe, 8.0), 45.0)

    intrinsic_mean_pe = eps_no_nri * mean_pe_no_nri
    future_mean_pe = intrinsic_mean_pe * ((1.0 + pe_g / 100.0) ** years)
    valuations['Mean Price to Earnings (PE) Ratio Without NRI'] = {
        'intrinsic_value': intrinsic_mean_pe,
        'future_price_5y': future_mean_pe,
        'future_price': future_mean_pe,
        'growth_used': pe_g,
        'discount_used': dr,
        'weight': equal_weight,
        'description': f"Multiplies EPS Without NRI ({sym}{eps_no_nri:.2f}) by historical Mean P/E Without NRI ({mean_pe_no_nri:.2f}x)."
    }

    # =========================================================
    # MODEL 7: Mean Price to Book (PB) Ratio
    # =========================================================
    curr_pb = (price_fin / bv) if (fin_curr != trade_curr and bv > 0) else info.get('priceToBook')
    if curr_pb is None or pd.isna(curr_pb) or curr_pb <= 0:
        curr_pb = (price_fin / bv) if bv > 0 else 3.0
    if pb_hist_list:
        mean_pb = sum(pb_hist_list) / len(pb_hist_list)
    else:
        mean_pb = min(max(curr_pb, 0.5), 40.0)

    roe = info.get('returnOnEquity')
    book_g = (roe * 100.0) if (roe and not pd.isna(roe) and roe > 0) else pe_g
    book_g = min(max(book_g, 3.0), 25.0)

    intrinsic_mean_pb = bv * mean_pb
    future_mean_pb = intrinsic_mean_pb * ((1.0 + book_g / 100.0) ** years)
    valuations['Mean Price to Book (PB) Ratio'] = {
        'intrinsic_value': intrinsic_mean_pb,
        'future_price_5y': future_mean_pb,
        'future_price': future_mean_pb,
        'growth_used': book_g,
        'discount_used': dr,
        'weight': equal_weight,
        'description': f"Multiplies Book Value/Share ({sym}{bv:.2f}) by historical Mean P/B ratio ({mean_pb:.2f}x)."
    }

    # =========================================================
    # MODEL 8: Price to Sales Growth (PSG) Ratio
    # =========================================================
    net_margin_ratio = (eps_no_nri * shares_out) / total_revenue if total_revenue > 0 else 0.15
    net_margin_ratio = min(max(net_margin_ratio, 0.05), 0.50)
    fair_psg_benchmark = min(max(net_margin_ratio * 1.35, 0.15), 0.55)
    rev_g_psg = min(max(rev_g, 5.0), 30.0)
    fair_ps_from_psg = fair_psg_benchmark * rev_g_psg

    intrinsic_psg = current_rev_per_share * fair_ps_from_psg
    future_psg = intrinsic_psg * ((1.0 + rev_g_psg / 100.0) ** years)
    valuations['Price to Sales Growth (PSG) Ratio'] = {
        'intrinsic_value': intrinsic_psg,
        'future_price_5y': future_psg,
        'future_price': future_psg,
        'growth_used': rev_g_psg,
        'discount_used': dr,
        'weight': equal_weight,
        'description': f"Revenue/Share ({sym}{current_rev_per_share:.2f}) × Fair P/S ({fair_ps_from_psg:.2f}x) derived from {rev_g_psg:.1f}% sales growth and {fair_psg_benchmark:.2f} fair PSG."
    }

    # =========================================================
    # MODEL 9: Price to Earnings Growth (PEG) Ratio Without NRI
    # =========================================================
    eps_g_peg = min(max(pe_g, 6.0), 35.0)
    fair_peg = 1.0  # Standard Peter Lynch / OracleValue fair PEG = 1.0
    fair_pe_from_peg = fair_peg * eps_g_peg

    intrinsic_peg = eps_no_nri * fair_pe_from_peg
    future_peg = intrinsic_peg * ((1.0 + eps_g_peg / 100.0) ** years)
    valuations['Price to Earnings Growth (PEG) Ratio Without NRI'] = {
        'intrinsic_value': intrinsic_peg,
        'future_price_5y': future_peg,
        'future_price': future_peg,
        'growth_used': eps_g_peg,
        'discount_used': dr,
        'weight': equal_weight,
        'description': f"EPS Without NRI ({sym}{eps_no_nri:.2f}) × Fair P/E ({fair_pe_from_peg:.1f}x at Fair PEG = 1.0 and {eps_g_peg:.1f}% EPS growth)."
    }

    # Convert all 9 model outputs from financial currency (fin_curr) to trading currency (trade_curr)
    for m_name, m_val in valuations.items():
        iv_fin = float(m_val['intrinsic_value'])
        fv_fin = float(m_val['future_price_5y'])
        m_val['intrinsic_value_fin'] = iv_fin
        m_val['future_price_fin'] = fv_fin
        m_val['intrinsic_value'] = iv_fin * fx_fin_to_trade
        m_val['future_price_5y'] = fv_fin * fx_fin_to_trade
        m_val['future_price'] = fv_fin * fx_fin_to_trade
        if fin_curr != trade_curr:
            m_val['description'] += (
                f" [Native {fin_curr}: IV {sym}{iv_fin:,.2f}, {years}Y {sym}{fv_fin:,.2f}"
                f" → {trade_curr} {trade_sym}{m_val['intrinsic_value']:,.2f} @ {fx_fin_to_trade:.4f}]"
            )

    # Store metadata for UI use
    valuations['_meta'] = {
        'wacc': dr,
        'beta': beta_val,
        'cost_of_equity': coe_val,
        'rf_rate': rf_rate,
        'terminal_growth': tg,
        'eps_growth': pe_g,
        'eps_growth_dcf': ni_g_20,
        'rev_growth': rev_g,
        'fcf_growth': fcf_g,
        'fcf_growth_dcf': fcf_g_20,
        'ocf_growth': ocf_g,
        'ocf_growth_dcf': ocf_g_20,
        'dcf_growth_cap': 18.0,
        'years': years,
        'trade_currency': trade_curr,
        'fin_currency': fin_curr,
        'trade_symbol': trade_sym,
        'fin_symbol': sym,
        'fx_fin_to_trade': fx_fin_to_trade,
    }

    return valuations


def create_valuation_chart(valuations, current_price, years=5):
    if not valuations:
        return None

    meta = valuations.get('_meta', {})
    models = {k: v for k, v in valuations.items() if k != '_meta'}
    if not models:
        return None

    names = list(models.keys())
    intrinsic_values = [v['intrinsic_value'] for v in models.values()]
    avg_intrinsic = sum(intrinsic_values) / len(intrinsic_values)
    sym = meta.get('trade_symbol') or cs()
    is_he = (st.session_state.get("language", "en") == "he")

    # Color-code each of the 9 bars like the reference Valuation Chart:
    # Green if >= current_price, Yellow/Amber if moderately below, Red if significantly below (< 60% of price)
    bar_colors = []
    for iv in intrinsic_values:
        if iv >= current_price:
            bar_colors.append('#2EA043')  # Rich green
        elif iv >= current_price * 0.60:
            bar_colors.append('#E5B822')  # Warm yellow/gold
        else:
            bar_colors.append('#D9483B')  # Coral red

    # Append the 10th summary bar at the bottom: Average Intrinsic Value (Moatlyx Value)
    avg_label = "Moatlyx Value (ממוצע)" if is_he else "Moatlyx Value (Average)"
    all_names = names + [f"<b>{avg_label}</b>"]
    all_values = intrinsic_values + [avg_intrinsic]
    avg_bar_color = '#84BE82' if avg_intrinsic >= current_price else '#F59E0B'
    bar_colors.append(avg_bar_color)

    value_texts = [f"  <b>{sym}{v:,.2f}</b>" for v in all_values]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        y=all_names,
        x=all_values,
        orientation='h',
        marker=dict(
            color=bar_colors,
            line=dict(width=0),
            cornerradius=4
        ),
        text=value_texts,
        textposition='outside',
        textfont=dict(size=12, color='#FFFFFF', family="Outfit, Rubik, Arial"),
        cliponaxis=False,
        hovertemplate='<b>%{y}</b><br>Intrinsic Value: ' + sym + '%{x:,.2f}<extra></extra>'
    ))

    # Vertical dashed line 1: Current Stock Price
    stock_price_lbl = f"מחיר מניה: {sym}{current_price:,.2f}" if is_he else f"Stock price: {sym}{current_price:,.2f}"
    fig.add_vline(
        x=current_price,
        line_dash="dash",
        line_color="#94A3B8",
        line_width=2,
        annotation_text=f"<b>{stock_price_lbl}</b>",
        annotation_position="bottom",
        annotation_font=dict(color="#E2E8F0", size=12, family="Outfit, Rubik, Arial")
    )

    # Vertical dashed line 2: Moatlyx Value Average
    avg_line_lbl = f"Moatlyx Value: {sym}{avg_intrinsic:,.2f}"
    fig.add_vline(
        x=avg_intrinsic,
        line_dash="dash",
        line_color="#2EA043" if avg_intrinsic >= current_price else "#F59E0B",
        line_width=2,
        annotation_text=f"<b>{avg_line_lbl}</b>",
        annotation_position="top",
        annotation_font=dict(color="#84BE82" if avg_intrinsic >= current_price else "#F59E0B", size=12, family="Outfit, Rubik, Arial")
    )

    max_x = max(max(all_values), current_price) * 1.22
    chart_title = "תרשים הערכת שווי (ממוצע 9 מודלים)" if is_he else "Valuation Chart — 9-Model Summary"

    fig.update_layout(
        title=dict(
            text=f"<b>{chart_title}</b>",
            font=dict(size=18, color="#FFFFFF", family="Outfit, Rubik, sans-serif"),
            x=0.0
        ),
        xaxis=dict(
            range=[0, max_x],
            showgrid=True,
            gridcolor="#2a2e39",
            zeroline=True,
            zerolinecolor="#475569",
            title=""
        ),
        yaxis=dict(
            autorange="reversed",
            showgrid=False,
            tickfont=dict(size=12, color="#D1D4DC", family="Outfit, Rubik, sans-serif")
        ),
        plot_bgcolor="#131722",
        paper_bgcolor="#1c2030",
        margin=dict(t=65, b=55, l=260, r=90),
        height=540,
        showlegend=False,
        bargap=0.38
    )

    return fig


def create_future_valuation_chart(valuations, current_price, years=5):
    """
    Creates a separate horizontal bar chart showing the projected 5-Year Future Stock Price
    for each of the 9 valuation models + the 10th summary bar (Site 5-Year Average Target),
    compared against the current stock price.
    """
    if not valuations:
        return None

    meta = valuations.get('_meta', {})
    models = {k: v for k, v in valuations.items() if k != '_meta'}
    if not models:
        return None

    names = list(models.keys())
    future_values = [v.get('future_price_5y', v.get('future_price', 0)) for v in models.values()]
    avg_future = sum(future_values) / len(future_values)
    sym = meta.get('trade_symbol') or cs()
    is_he = (st.session_state.get("language", "en") == "he")

    # Color-code each of the 9 bars based on 5-year target vs current price:
    bar_colors = []
    for fv in future_values:
        if fv >= current_price * 1.25:
            bar_colors.append('#10B981')  # Strong emerald green (>25% 5Y upside)
        elif fv >= current_price:
            bar_colors.append('#3B82F6')  # Royal blue (0% to 25% 5Y upside)
        elif fv >= current_price * 0.70:
            bar_colors.append('#E5B822')  # Warm amber
        else:
            bar_colors.append('#D9483B')  # Coral red

    avg_label = f"Moatlyx יעד ל-{years} שנים (ממוצע)" if is_he else f"Moatlyx {years}Y Target (Average)"
    all_names = names + [f"<b>{avg_label}</b>"]
    all_values = future_values + [avg_future]
    avg_bar_color = '#34D399' if avg_future >= current_price else '#F59E0B'
    bar_colors.append(avg_bar_color)

    value_texts = []
    for v in all_values:
        up_pct = ((v - current_price) / current_price * 100.0) if current_price > 0 else 0.0
        value_texts.append(f"  <b>{sym}{v:,.2f}</b> ({up_pct:+.1f}%)")

    fig = go.Figure()

    fig.add_trace(go.Bar(
        y=all_names,
        x=all_values,
        orientation='h',
        marker=dict(
            color=bar_colors,
            line=dict(width=0),
            cornerradius=4
        ),
        text=value_texts,
        textposition='outside',
        textfont=dict(size=12, color='#FFFFFF', family="Outfit, Rubik, Arial"),
        cliponaxis=False,
        hovertemplate='<b>%{y}</b><br>' + (f'מחיר יעד ({years} שנים): ' if is_he else f'{years}-Year Target Price: ') + sym + '%{x:,.2f}<extra></extra>'
    ))

    # Vertical dashed line 1: Current Stock Price
    stock_price_lbl = f"מחיר מניה היום: {sym}{current_price:,.2f}" if is_he else f"Current Price: {sym}{current_price:,.2f}"
    fig.add_vline(
        x=current_price,
        line_dash="dash",
        line_color="#94A3B8",
        line_width=2,
        annotation_text=f"<b>{stock_price_lbl}</b>",
        annotation_position="bottom",
        annotation_font=dict(color="#E2E8F0", size=12, family="Outfit, Rubik, Arial")
    )

    # Vertical dashed line 2: Moatlyx 5-Year Average Target Price
    avg_line_lbl = f"Moatlyx יעד ל-{years} שנים: {sym}{avg_future:,.2f}" if is_he else f"Moatlyx {years}Y Target: {sym}{avg_future:,.2f}"
    fig.add_vline(
        x=avg_future,
        line_dash="dash",
        line_color="#10B981" if avg_future >= current_price else "#F59E0B",
        line_width=2,
        annotation_text=f"<b>{avg_line_lbl}</b>",
        annotation_position="top",
        annotation_font=dict(color="#34D399" if avg_future >= current_price else "#F59E0B", size=12, family="Outfit, Rubik, Arial")
    )

    max_x = max(max(all_values), current_price) * 1.28
    chart_title = (
        f"תחזית הערכת שווי לעוד {years} שנים מהיום (לפי 9 המודלים)"
        if is_he
        else f"{years}-Year Projected Target Price Chart — 9-Model Forecast"
    )

    fig.update_layout(
        title=dict(
            text=f"<b>{chart_title}</b>",
            font=dict(size=18, color="#FFFFFF", family="Outfit, Rubik, sans-serif"),
            x=0.0
        ),
        xaxis=dict(
            range=[0, max_x],
            showgrid=True,
            gridcolor="#2a2e39",
            zeroline=True,
            zerolinecolor="#475569",
            title=""
        ),
        yaxis=dict(
            autorange="reversed",
            showgrid=False,
            tickfont=dict(size=12, color="#D1D4DC", family="Outfit, Rubik, sans-serif")
        ),
        plot_bgcolor="#131722",
        paper_bgcolor="#1c2030",
        margin=dict(t=65, b=55, l=260, r=125),
        height=540,
        showlegend=False,
        bargap=0.38
    )

    return fig



def create_stock_price_chart(df: pd.DataFrame, ticker_symbol: str, show_bollinger: bool = False):
    if df.empty:
        return None

    df = df.copy()
    df['SMA 50'] = df['Close'].rolling(window=50).mean()
    df['SMA 200'] = df['Close'].rolling(window=200).mean()
    if show_bollinger:
        df['MA20'] = df['Close'].rolling(window=20).mean()
        df['STD20'] = df['Close'].rolling(window=20).std()
        df['Upper'] = df['MA20'] + (df['STD20'] * 2)
        df['Lower'] = df['MA20'] - (df['STD20'] * 2)
    # Downsample >1Y daily histories to ~550 points for fast Plotly serialization
    df = _downsample_df(df, max_points=550)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df.index,
        y=df['Close'],
        mode='lines',
        name=tr("close_price"),
        line=dict(color='#1f77b4', width=2),
        fill='tozeroy',
        fillcolor='rgba(31, 119, 180, 0.05)'
    ))

    if show_bollinger:
        if not df['Upper'].dropna().empty:
            fig.add_trace(go.Scatter(
                x=df.index,
                y=df['Upper'],
                mode='lines',
                name=tr("show_bollinger") + " (Upper)",
                line=dict(color='rgba(173, 216, 230, 0.6)', width=1, dash='dash'),
            ))
            fig.add_trace(go.Scatter(
                x=df.index,
                y=df['Lower'],
                mode='lines',
                name=tr("show_bollinger") + " (Lower)",
                line=dict(color='rgba(173, 216, 230, 0.6)', width=1, dash='dash'),
                fill='tonexty',
                fillcolor='rgba(173, 216, 230, 0.05)'
            ))

    if not df['SMA 50'].dropna().empty:
        fig.add_trace(go.Scatter(
            x=df.index,
            y=df['SMA 50'],
            mode='lines',
            name=tr("sma_50"),
            line=dict(color='#ff7f0e', width=1.5, dash='dash')
        ))

    if not df['SMA 200'].dropna().empty:
        fig.add_trace(go.Scatter(
            x=df.index,
            y=df['SMA 200'],
            mode='lines',
            name=tr("sma_200"),
            line=dict(color='#2ca02c', width=1.5, dash='dot')
        ))

    fig.update_layout(
        title=dict(text=f"<b>{ticker_symbol} - {tr('price_history_ma')}</b>", x=0.01, xanchor="left", font=dict(size=14)),
        xaxis_title=tr("date_label"),
        yaxis_title=tr("stock_price_usd"),
        hovermode="x unified",
        margin=dict(t=52, b=66, l=46, r=20),
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5, font=dict(size=11))
    )

    return fig


def create_rsi_chart(df: pd.DataFrame):
    if df.empty or len(df) < 14:
        return None
    
    close = df['Close']
    delta = close.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ema_up = up.ewm(com=13, adjust=False).mean()
    ema_down = down.ewm(com=13, adjust=False).mean()
    rs = ema_up / ema_down
    rsi = 100 - (100 / (1 + rs))
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index,
        y=rsi,
        mode='lines',
        name='RSI',
        line=dict(color='#8A2BE2', width=2)
    ))
    
    fig.add_hline(y=70, line_dash="dash", line_color="rgba(239, 68, 68, 0.8)", annotation_text=tr("rsi_overbought"), annotation_position="top right")
    fig.add_hline(y=30, line_dash="dash", line_color="rgba(16, 185, 129, 0.8)", annotation_text=tr("rsi_oversold"), annotation_position="bottom right")
    
    fig.update_layout(
        title=f"<b>RSI (14)</b>",
        yaxis=dict(range=[10, 90], title="RSI Value"),
        xaxis_title=tr("date_label"),
        hovermode="x unified",
        margin=dict(t=40, b=20, l=40, r=40),
        height=200
    )
    return fig


def create_macd_chart(df: pd.DataFrame):
    if df.empty or len(df) < 26:
        return None
    
    close = df['Close']
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - signal_line
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index,
        y=macd_line,
        mode='lines',
        name='MACD Line',
        line=dict(color='#1E90FF', width=1.5)
    ))
    fig.add_trace(go.Scatter(
        x=df.index,
        y=signal_line,
        mode='lines',
        name='Signal Line',
        line=dict(color='#FF8C00', width=1.5)
    ))
    
    colors = ['rgba(16, 185, 129, 0.6)' if val >= 0 else 'rgba(239, 68, 68, 0.6)' for val in macd_hist]
    fig.add_trace(go.Bar(
        x=df.index,
        y=macd_hist,
        name='Histogram',
        marker_color=colors
    ))
    
    fig.update_layout(
        title=f"<b>MACD (12, 26, 9)</b>",
        yaxis_title="Value",
        xaxis_title=tr("date_label"),
        hovermode="x unified",
        margin=dict(t=40, b=20, l=40, r=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=250
    )
    return fig


def create_volume_chart(df: pd.DataFrame):
    if df.empty or 'Volume' not in df.columns:
        return None
        
    df = df.copy()
    if 'Open' in df.columns:
        colors = ['#10B981' if close >= open_val else '#EF4444' for close, open_val in zip(df['Close'], df['Open'])]
    else:
        colors = ['#10B981'] * len(df)
        
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df.index,
        y=df['Volume'],
        name=tr("trading_volume"),
        marker_color=colors,
        opacity=0.75
    ))
    
    fig.update_layout(
        title=f"<b>{tr('volume_chart')}</b>",
        yaxis_title=tr("volume_chart"),
        xaxis_title=tr("date_label"),
        hovermode="x unified",
        margin=dict(t=40, b=20, l=40, r=40),
        height=200
    )
    return fig


def check_ratio(val, ratio_type):
    if val is None:
        return tr("na"), "neutral", tr("data_not_available_short")

    if ratio_type == "current_ratio":
        status = "good" if val >= 1.5 else ("critical" if val < 1.0 else "warning")
        return f"{val:.2f}x", status, tr("current_ratio_desc")
    elif ratio_type == "debt_to_equity":
        ratio = normalize_debt_to_equity_ratio(val)
        if ratio is None:
            return tr("na"), "neutral", tr("data_not_available_short")
        status = "good" if ratio <= 1.0 else ("critical" if ratio > 2.0 else "warning")
        desc = tr("debt_to_equity_desc")
        pct_eq = ratio * 100.0
        if st.session_state.language == "he":
            desc += f" (סקאלת יחס: {ratio:.2f}x = {pct_eq:.1f}% מההון העצמי)"
        else:
            desc += f" (Ratio scale: {ratio:.2f}x = {pct_eq:.1f}% of equity)"
        return f"{ratio:.2f}x", status, desc
    elif ratio_type == "roe":
        pct = val * 100.0
        status = "good" if pct >= 15.0 else ("critical" if pct < 5.0 else "warning")
        return f"{pct:.2f}%", status, tr("roe_desc")
    elif ratio_type == "roa":
        pct = val * 100.0
        status = "good" if pct >= 8.0 else ("critical" if pct < 3.0 else "warning")
        return f"{pct:.2f}%", status, tr("roa_desc")
    elif ratio_type == "gross_margin":
        pct = val * 100.0
        status = "good" if pct >= 40.0 else ("critical" if pct < 20.0 else "warning")
        return f"{pct:.2f}%", status, tr("gross_margin_desc")
    elif ratio_type == "operating_margin":
        pct = val * 100.0
        status = "good" if pct >= 15.0 else ("critical" if pct < 5.0 else "warning")
        return f"{pct:.2f}%", status, tr("operating_margin_desc")
    return tr("na"), "neutral", ""


def render_ratio_card(label, value_str, status, description):
    colors = {
        'good': {'bg': '#1c2030', 'border': '#089981', 'text': '#089981'},
        'warning': {'bg': '#1c2030', 'border': '#ff7f0e', 'text': '#ff7f0e'},
        'critical': {'bg': '#1c2030', 'border': '#f23645', 'text': '#f23645'},
        'neutral': {'bg': '#1c2030', 'border': '#848e9c', 'text': '#ffffff'}
    }
    c = colors[status]
    lang = st.session_state.get("language", "en")
    border_style = f"border-right: 5px solid {c['border']};" if lang == "he" else f"border-left: 5px solid {c['border']};"
    card_html = f"""
    <div style="background-color: {c['bg']} !important; border: 1px solid #2a2e39 !important; {border_style} padding: 15px; border-radius: 8px; margin-bottom: 15px; box-shadow: 0 4px 6px rgba(0,0,0,0.15); height: 160px; box-sizing: border-box;">
        <h4 style="margin: 0; color: #848e9c !important; font-size: 12px; font-weight: 600; text-transform: uppercase; font-family: 'Outfit', 'Rubik', sans-serif; text-align: {'right' if lang == 'he' else 'left'} !important;">{label}</h4>
        <h2 style="margin: 5px 0; color: {c['text']} !important; font-size: 24px; font-weight: 700; font-family: 'Outfit', 'Rubik', sans-serif; text-align: {'right' if lang == 'he' else 'left'} !important;">{value_str}</h2>
        <p style="margin: 0; color: #d1d4dc !important; font-size: 11px; line-height: 1.4; font-family: 'Outfit', 'Rubik', sans-serif; text-align: {'right' if lang == 'he' else 'left'} !important;">{description}</p>
    </div>
    """
    return card_html


def render_portfolio_card(label, value_str, status, description=""):
    colors = {
        'good': {'bg': '#1c2030', 'border': '#089981', 'text': '#089981'},
        'warning': {'bg': '#1c2030', 'border': '#ff7f0e', 'text': '#ff7f0e'},
        'critical': {'bg': '#1c2030', 'border': '#f23645', 'text': '#f23645'},
        'neutral': {'bg': '#1c2030', 'border': '#848e9c', 'text': '#ffffff'}
    }
    c = colors.get(status, colors['neutral'])
    lang = st.session_state.get("language", "en")
    border_style = f"border-right: 5px solid {c['border']};" if lang == "he" else f"border-left: 5px solid {c['border']};"
    align_text = 'right' if lang == 'he' else 'left'
    
    desc_html = ""
    if description:
        desc_html = f'<p style="margin: 0; color: #d1d4dc !important; font-size: 10px; line-height: 1.4; font-family: \'Outfit\', \'Rubik\', sans-serif; text-align: {align_text} !important;">{description}</p>'
        
    card_html = f"""
    <div style="background-color: {c['bg']} !important; border: 1px solid #2a2e39 !important; {border_style} padding: 15px; border-radius: 8px; margin-bottom: 15px; box-shadow: 0 4px 6px rgba(0,0,0,0.15); box-sizing: border-box; min-height: 120px;">
        <h4 style="margin: 0; color: #848e9c !important; font-size: 11px; font-weight: 600; text-transform: uppercase; font-family: 'Outfit', 'Rubik', sans-serif; text-align: {align_text} !important;">{label}</h4>
        <h2 style="margin: 5px 0; color: {c['text']} !important; font-size: 18px; font-weight: 700; font-family: 'Outfit', 'Rubik', sans-serif; text-align: {align_text} !important;">{value_str}</h2>
        {desc_html}
    </div>
    """
    return card_html



# ============================================================
# FINANCIAL SCREENER ENGINE — S&P 500 & NASDAQ (15 METRICS)
# ============================================================
SCREENER_CACHE_FILE = "screener_cache.json"

# ── Fallback static list (S&P 500 + NASDAQ-100 leaders) ──────────────────────
_SP500_FALLBACK = [
    "AAPL","MSFT","NVDA","AVGO","ORCL","AMD","QCOM","AMAT","TXN","KLAC",
    "LRCX","ADI","MCHP","MPWR","ON","SNPS","CDNS","CRM","ADBE","NOW","INTU",
    "CSCO","META","GOOGL","GOOG","NFLX","AMZN","TSLA","HD","MCD","SBUX","BKNG",
    "JPM","BAC","WFC","GS","MS","V","MA","UNH","JNJ","LLY","ABBV","MRK","PFE",
    "XOM","CVX","COP","NEE","SO","DUK","WMT","COST","PG","KO","PEP","PM",
    "HON","CAT","RTX","GE","EMR","ETN","UNP","CSX","UPS","FDX","LMT","BA",
    "LIN","APD","SHW","AMT","PLD","EQIX","PANW","CRWD","FTNT","ZS","NET","DDOG",
    "SNOW","TEAM","WDAY","HUBS","VEEV","PYPL","SPGI","MCO","ICE","CME","BLK","SCHW",
    "TMO","ABT","DHR","BMY","AMGN","GILD","REGN","VRTX","ISRG","SYK","MDT","BSX",
    "AXON","MSI","FAST","GWW","NUE","STLD","FCX","NEM","IBM","ANET","PLTR","APP",
    "MELI","ASML","PDD","ARM","MRVL","MU","INTC","NXPI","ROP","ADSK","PAYX","CTAS",
    "ODFL","CPRT","ROST","MNST","LULU","ORLY","AZO","CMG","MAR","HLT","URI","PWR",
    "TT","PH","ITW","DE","MMM","GD","NOC","TDG","HWM","AXP","C","USB","PNC","TFC",
    "COF","BX","KKR","APO","CB","PGR","TRV","ALL","AON","MMC","AJG","FI","FIS",
    "ADP","BR","MSCI","NDAQ","CBOE","ELV","CI","HUM","HCA","MCK","COR","CAH","IDXX",
    "IQV","A","EW","ZBH","BDX","GEHC","RMD","DXCM","ALGN","BIIB","MRNA","ILMN",
    "SLB","EOG","MPC","PSX","VLO","OXY","HES","DVN","FANG","HAL","BKR","KMI","WMB",
    "OKE","TRGP","PG","CL","KMB","EL","MDLZ","HSY","GIS","K","SJM","MKC","HRL",
    "TSN","ADM","BG","STZ","BF-B","TAP","MO","TGT","LOW","TJX","DG","DLTR","BBY",
    "EBAY","ETSY","EXPE","ABNB","UBER","DASH","LYFT","RCL","CCL","NCLH","DAL","UAL",
    "LUV","GM","F","TSCO","DRI","YUM","DPZ","NKE","DECK","LEN","DHI","PHM","NVR",
    "SHW","ECL","PPG","NUE","VMC","MLM","ALB","CF","MOS","CTVA","DOW","DD","LYB",
    "WELL","O","SPG","PSA","DLR","CCI","SBAC","VICI","EXR","AVB","EQR","INVH","MAA",
    "CEG","VST","NRG","PEG","ED","XEL","WEC","ES","EIX","PCG","AWK","AEP","EXC","SRE",
    "TMUS","VZ","T","CMCSA","CHTR","DIS","WBD","EA","TTWO","OMC","IPG","LYV","MTCH",
]

# Exact Yahoo Finance timeseries keys covering all 15 Financial Statements metrics
_SCREENER_FIN_KEYS = [
    # Income Statement (8 metrics)
    "TotalRevenue", "OperatingRevenue", "GrossProfit", "CostOfRevenue", "ReconciledCostOfRevenue",
    "OperatingIncome", "TotalOperatingIncomeAsReported", "EBIT",
    "NetIncome", "NetIncomeCommonStockholders",
    "DilutedEPS", "BasicEPS",
    "DilutedAverageShares", "BasicAverageShares", "OrdinarySharesNumber", "ShareIssued",
    # Cash Flow & Balance Sheet (7 metrics)
    "FreeCashFlow", "OperatingCashFlow", "CapitalExpenditure",
    "TotalAssets", "TotalLiabilitiesNetMinorityInterest",
    "TotalDebt", "LongTermDebt", "NetDebt",
    "CashAndCashEquivalents", "CashCashEquivalentsAndShortTermInvestments",
    "StockholdersEquity", "CommonStockEquity",
]

_SECTOR_NORM_MAP = {
    "Information Technology": "Technology",
    "Technology": "Technology",
    "Financials": "Financial Services",
    "Finance": "Financial Services",
    "Financial Services": "Financial Services",
    "Health Care": "Healthcare",
    "Healthcare": "Healthcare",
    "Consumer Discretionary": "Consumer Cyclical",
    "Consumer Cyclical": "Consumer Cyclical",
    "Consumer Staples": "Consumer Defensive",
    "Consumer Defensive": "Consumer Defensive",
    "Industrials": "Industrials",
    "Communication Services": "Communication Services",
    "Telecommunications": "Communication Services",
    "Energy": "Energy",
    "Real Estate": "Real Estate",
    "Materials": "Basic Materials",
    "Basic Materials": "Basic Materials",
    "Utilities": "Utilities",
}


def _normalize_sector(sec_str: str) -> str:
    if not sec_str:
        return "N/A"
    s = str(sec_str).strip()
    return _SECTOR_NORM_MAP.get(s, s if s not in ("", "Miscellaneous", "N/A") else "N/A")


@st.cache_data(ttl=86400)
def get_sp500_and_nasdaq_universe() -> tuple:
    """
    Fetch all S&P 500 + NASDAQ stocks and bulk metadata (name, market_cap, price, sector, industry).
    Returns (sorted_tickers_list, metadata_dict).
    """
    import requests
    from bs4 import BeautifulSoup

    wiki_headers = {"User-Agent": "StocksDashboard/1.0 (https://github.com/stocks-dashboard; contact@example.com)"}
    nasdaq_headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"}

    tickers = set()
    meta = {}

    # 1. Bulk metadata from official Nasdaq Screener API (all exchanges: NASDAQ + NYSE)
    try:
        r_all = requests.get(
            "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=25&download=true",
            headers=nasdaq_headers,
            timeout=15
        )
        if r_all.status_code == 200:
            rows = r_all.json().get("data", {}).get("rows", [])
            for x in rows:
                sym = str(x.get("symbol", "")).strip().upper().replace("/", "-").replace(".", "-")
                if not sym or len(sym) > 5 or not sym.replace("-", "").isalpha():
                    continue
                try:
                    mcap = float(str(x.get("marketCap", "0")).replace(",", ""))
                except Exception:
                    mcap = 0.0
                try:
                    price = float(str(x.get("lastsale", "0")).replace("$", "").replace(",", ""))
                except Exception:
                    price = 0.0
                meta[sym] = {
                    "name": str(x.get("name") or sym).replace(" Common Stock", "").replace(" Class A", "").strip(),
                    "market_cap": mcap,
                    "current_price": price,
                    "sector": _normalize_sector(x.get("sector")),
                    "industry": str(x.get("industry") or "N/A").strip(),
                }
    except Exception:
        pass

    # 2. All S&P 500 constituents from Wikipedia (~503 stocks)
    try:
        r_sp = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=wiki_headers, timeout=12)
        if r_sp.status_code == 200:
            soup = BeautifulSoup(r_sp.text, "html.parser")
            table = soup.find("table", {"id": "constituents"})
            if table:
                for tr_row in table.find_all("tr")[1:]:
                    tds = tr_row.find_all("td")
                    if len(tds) >= 4:
                        sym = tds[0].text.strip().upper().replace(".", "-")
                        name = tds[1].text.strip()
                        gics_sec = _normalize_sector(tds[2].text.strip())
                        gics_ind = tds[3].text.strip()
                        if sym:
                            tickers.add(sym)
                            if sym not in meta:
                                meta[sym] = {
                                    "name": name,
                                    "market_cap": 0.0,
                                    "current_price": 0.0,
                                    "sector": gics_sec,
                                    "industry": gics_ind,
                                }
                            else:
                                if gics_sec != "N/A":
                                    meta[sym]["sector"] = gics_sec
                                if gics_ind:
                                    meta[sym]["industry"] = gics_ind
                                if name and len(name) < len(meta[sym].get("name", "")):
                                    meta[sym]["name"] = name
    except Exception:
        pass

    # 3. Official NASDAQ-100 constituents (~101 stocks)
    try:
        r_ndx = requests.get("https://api.nasdaq.com/api/quote/list-type/nasdaq100", headers=nasdaq_headers, timeout=10)
        if r_ndx.status_code == 200:
            rows = r_ndx.json().get("data", {}).get("data", {}).get("rows", [])
            for x in rows:
                sym = str(x.get("symbol", "")).strip().upper().replace(".", "-")
                if sym:
                    tickers.add(sym)
    except Exception:
        pass

    # 4. Established US NASDAQ-listed stocks (Market Cap >= $5B, excluding foreign-currency ADRs)
    try:
        r_nq = requests.get(
            "https://api.nasdaq.com/api/screener/stocks?tableonly=true&exchange=NASDAQ&download=true",
            headers=nasdaq_headers,
            timeout=15
        )
        if r_nq.status_code == 200:
            rows = r_nq.json().get("data", {}).get("rows", [])
            for x in rows:
                sym = str(x.get("symbol", "")).strip().upper().replace("/", "-").replace(".", "-")
                if not sym or len(sym) > 5 or not sym.replace("-", "").isalpha():
                    continue
                if len(sym) == 5 and sym[-1] in {"W", "R", "U", "P", "Y", "F"}:
                    continue
                raw_name = str(x.get("name") or "")
                if "Depositary" in raw_name or " ADR" in raw_name or " ADS" in raw_name:
                    continue
                country = str(x.get("country") or "").strip()
                if country and country not in ("United States", "USA", ""):
                    continue
                try:
                    mcap = float(str(x.get("marketCap", "0")).replace(",", ""))
                except Exception:
                    mcap = 0.0
                if mcap >= 5_000_000_000:  # >= $5B market cap NASDAQ companies
                    tickers.add(sym)
    except Exception:
        pass

    # Ensure fallback S&P 500 + NASDAQ leaders are always included
    if len(tickers) < 200:
        tickers.update(_SP500_FALLBACK)
    else:
        for s in _SP500_FALLBACK:
            tickers.add(s)

    _bad = {"TEST", "ZZZZ", "ZVZZT", "ZAZZT", "ZBZZT", "ZCZZT", "GOOG", "FOX", "NWS"}
    clean_universe = [
        t for t in sorted(tickers)
        if t and len(t) <= 5 and t not in _bad and t.replace("-", "").isalpha()
    ]
    return clean_universe, meta


def _get_screener_universe() -> list:
    try:
        u, _ = get_sp500_and_nasdaq_universe()
        if u:
            return u
    except Exception:
        pass
    return sorted(list(set(_SP500_FALLBACK)))


# ── 15-Metric Financial Statements Weights (Sum = 1.00) ───────────────────────
# Covers every metric in Tab 2 (📈 Financial Statements):
# Group A: Income Statement Metrics (55% total)
# Group B: Cash Flow & Balance Sheet Metrics (45% total)
METRIC_WEIGHTS = {
    # ── Income Statement Metrics (55%) ──────────────────────────────────────
    "rev_score_raw":        0.09,  # 1. Total Revenue (Scale + YoY growth + 3Y CAGR + consistency)
    "gp_score_raw":         0.07,  # 2. Gross Profit (Scale + YoY growth + multi-year expansion)
    "ni_op_score_raw":      0.10,  # 3. Net Income & Operating Income (Scale + growth & consistency)
    "cost_to_revenue_pct":  0.05,  # 4. Cost of Revenue (% of Revenue — inverted: lower is better)
    "gross_margin":         0.07,  # 5. Gross Margin %
    "profit_margins":       0.08,  # 6. Profit Margin % (Operating Margin % + Net Margin %)
    "eps_score_raw":        0.05,  # 7. Diluted EPS (Level + YoY growth + multi-year trend)
    "buyback_score":        0.04,  # 8. Shares Outstanding (Buybacks / shrinking share count)
    # ── Cash Flow & Balance Sheet Metrics (45%) ─────────────────────────────
    "fcf_score_raw":        0.10,  # 9. Free Cash Flow (Scale + FCF Margin % + FCF Growth)
    "ocf_score_raw":        0.08,  # 10. Operating Cash Flow (Scale + OCF Margin % + OCF Growth)
    "assets_return_raw":    0.06,  # 11. Total Assets (Scale + ROA % + ROE % + Asset growth)
    "balance_ratio":        0.05,  # 12. Total Liabilities coverage (Assets / Liabilities)
    "debt_payoff_raw":      0.05,  # 13. Total Debt vs FCF / Net Debt strength
    "cash_strength_raw":    0.05,  # 14. Cash on Hand (Scale + Cash / Debt & Cash % of Assets)
    "leverage_composite":   0.06,  # 15. Leverage Ratios (Debt/Assets % + Liab/Assets % — inverted)
}


def _safe_float(val):
    """Safely convert a value to float, returning None on failure."""
    import math
    try:
        if val is None:
            return None
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except Exception:
        return None


def _safe_metric(info, key, multiplier=100.0):
    """Safely extract and scale a yfinance metric to percentage."""
    v = _safe_float(info.get(key))
    if v is None:
        return None
    return round(v * multiplier, 2)


def _extract_ts_series(df: pd.DataFrame, candidates: list) -> list:
    """
    Extract chronological list of float values [oldest, ..., newest]
    from a Yahoo Finance timeseries DataFrame for the first matching row.
    """
    if df is None or df.empty:
        return []
    for name in candidates:
        if name in df.index:
            s = df.loc[name].dropna().sort_index()
            vals = [_safe_float(v) for v in s.values]
            vals = [v for v in vals if v is not None]
            if vals:
                return vals
    return []


def _calc_yoy_growth(vals: list, clip_min=-90.0, clip_max=250.0):
    """Compute YoY growth % from chronological series [..., prev, latest]."""
    if not vals or len(vals) < 2:
        return None
    prev, curr = vals[-2], vals[-1]
    if prev == 0:
        return None
    if prev < 0 and curr < 0:
        return -40.0
    if prev < 0 and curr > 0:
        return 60.0
    if prev > 0 and curr < 0:
        return -75.0
    pct = ((curr - prev) / abs(prev)) * 100.0
    return round(pct, 2)


def _calc_cagr_and_consistency(vals: list):
    """
    Compute multi-year CAGR % and consistency (0-100 % of years with growth)
    from chronological series [oldest, ..., newest].
    """
    if not vals or len(vals) < 2:
        return None, None
    n = len(vals) - 1
    up_years = sum(1 for i in range(1, len(vals)) if vals[i] > vals[i - 1] and vals[i] > 0)
    consistency = round((up_years / n) * 100.0, 1)
    first, last = vals[0], vals[-1]
    cagr = None
    if first > 0 and last > 0 and n >= 1:
        try:
            cagr = round(((last / first) ** (1.0 / n) - 1.0) * 100.0, 2)
        except Exception:
            cagr = None
    return cagr, consistency


def _clip(val, low, high):
    if val is None:
        return None
    return max(low, min(high, val))


def _log_scale_score(dollar_val: float, min_exp=8.5, max_exp=11.5) -> float:
    """Map a positive dollar figure ($300M..$300B+) onto a 0..100 log10 scale."""
    import math
    if not dollar_val or dollar_val <= 0:
        return 0.0
    lg = math.log10(max(1.0, dollar_val))
    return max(0.0, min(100.0, ((lg - min_exp) / (max_exp - min_exp)) * 100.0))


def score_single_stock_from_ts(sym: str, ts_df: pd.DataFrame, meta_info: dict = None, yf_info: dict = None):
    """
    Extract all 15 Financial Statements metrics (Income Statement + Cash Flow + Balance Sheet)
    from the multi-year timeseries DataFrame (with fallback to yf_info).
    """
    meta_info = meta_info or {}
    yf_info = yf_info or {}

    raw_name = str(meta_info.get("name") or yf_info.get("longName") or "")
    if "Depositary" in raw_name or " ADR" in raw_name or " ADS" in raw_name:
        return None

    sc_trade_curr = _norm_currency_code(meta_info.get("currency") or yf_info.get("currency") or "USD")
    sc_fin_curr = _norm_currency_code(yf_info.get("financialCurrency") or meta_info.get("financialCurrency") or sc_trade_curr or "USD")
    sc_fin_fx = float(get_fx_data(sc_fin_curr, "USD")[0] or 1.0) if (sc_fin_curr and sc_fin_curr != "USD") else 1.0
    sc_trade_fx = float(get_fx_data(sc_trade_curr, "USD")[0] or 1.0) if (sc_trade_curr and sc_trade_curr != "USD") else 1.0
    if sc_fin_fx <= 0:
        sc_fin_fx = 1.0
    if sc_trade_fx <= 0:
        sc_trade_fx = 1.0

    def _ex_usd(keys):
        vals = _extract_ts_series(ts_df, keys)
        return [v * sc_fin_fx for v in vals] if sc_fin_fx != 1.0 else vals

    def _yf_fin_usd(key):
        v = _safe_float(yf_info.get(key))
        return (v * sc_fin_fx) if v is not None else None

    # ── 1. Total Revenue (supports OperatingRevenue & GrossProfit + CostOfRevenue fallback) ──
    rev_vals = _ex_usd(["TotalRevenue", "OperatingRevenue"])
    if not rev_vals and ts_df is not None and not ts_df.empty:
        gp_r = next((k for k in ["GrossProfit"] if k in ts_df.index), None)
        cr_r = next((k for k in ["CostOfRevenue", "ReconciledCostOfRevenue"] if k in ts_df.index), None)
        if gp_r and cr_r:
            s_gp = pd.to_numeric(ts_df.loc[gp_r], errors="coerce")
            s_cr = pd.to_numeric(ts_df.loc[cr_r], errors="coerce").abs()
            s_sum = (s_gp + s_cr).dropna().sort_index()
            rev_vals = [float(v) * sc_fin_fx for v in s_sum.values if pd.notna(v) and float(v) > 0]
    total_revenue = rev_vals[-1] if rev_vals else _yf_fin_usd("totalRevenue")
    revenue_growth = _calc_yoy_growth(rev_vals)
    if revenue_growth is None:
        revenue_growth = _safe_metric(yf_info, "revenueGrowth")
    revenue_cagr, rev_consistency = _calc_cagr_and_consistency(rev_vals)

    # Require meaningful revenue (>= $500M) for S&P 500 & NASDAQ institutional quality
    if not total_revenue or total_revenue < 500_000_000:
        return None

    # ── 2. Cost of Revenue & 3. Gross Profit ────────────────────────────────
    cost_vals = _ex_usd(["CostOfRevenue", "ReconciledCostOfRevenue"])
    gp_vals = _ex_usd(["GrossProfit"])

    cost_of_revenue = cost_vals[-1] if cost_vals else None
    gross_profit = gp_vals[-1] if gp_vals else _yf_fin_usd("grossProfits")

    if gross_profit is None and total_revenue is not None and cost_of_revenue is not None:
        gross_profit = total_revenue - cost_of_revenue
    if cost_of_revenue is None and total_revenue is not None and gross_profit is not None:
        cost_of_revenue = max(0.0, total_revenue - gross_profit)

    gross_profit_growth = _calc_yoy_growth(gp_vals)
    if gross_profit_growth is None and revenue_growth is not None:
        gross_profit_growth = revenue_growth
    gp_cagr, gp_consistency = _calc_cagr_and_consistency(gp_vals)

    cost_to_revenue_pct = None
    if cost_of_revenue is not None and total_revenue > 0:
        cost_to_revenue_pct = round((cost_of_revenue / total_revenue) * 100.0, 2)
    elif yf_info.get("grossMargins") is not None:
        gm_raw = _safe_float(yf_info.get("grossMargins"))
        if gm_raw is not None:
            cost_to_revenue_pct = round((1.0 - gm_raw) * 100.0, 2)

    cost_efficiency_change = None
    if len(cost_vals) >= 2 and len(rev_vals) >= 2 and rev_vals[-2] > 0 and rev_vals[-1] > 0:
        prev_cr = (cost_vals[-2] / rev_vals[-2]) * 100.0
        curr_cr = (cost_vals[-1] / rev_vals[-1]) * 100.0
        cost_efficiency_change = round(curr_cr - prev_cr, 2)  # negative = cost ratio improved!

    # ── 4. Operating Income & 5. Net Income ─────────────────────────────────
    op_vals = _ex_usd(["OperatingIncome", "TotalOperatingIncomeAsReported", "EBIT"])
    ni_vals = _ex_usd(["NetIncome", "NetIncomeCommonStockholders"])

    operating_income = op_vals[-1] if op_vals else None
    net_income = ni_vals[-1] if ni_vals else _yf_fin_usd("netIncomeToCommon")

    op_income_growth = _calc_yoy_growth(op_vals)
    earnings_growth = _calc_yoy_growth(ni_vals)
    if earnings_growth is None:
        earnings_growth = _safe_metric(yf_info, "earningsGrowth")
    ni_cagr, ni_consistency = _calc_cagr_and_consistency(ni_vals)
    op_cagr, op_consistency = _calc_cagr_and_consistency(op_vals)

    # ── 5 & 6. Gross Margin %, Operating Margin %, Net Profit Margin % ──────
    gross_margin = round((gross_profit / total_revenue) * 100.0, 2) if (gross_profit is not None and total_revenue > 0) else _safe_metric(yf_info, "grossMargins")
    operating_margin = round((operating_income / total_revenue) * 100.0, 2) if (operating_income is not None and total_revenue > 0) else _safe_metric(yf_info, "operatingMargins")
    net_margin = round((net_income / total_revenue) * 100.0, 2) if (net_income is not None and total_revenue > 0) else _safe_metric(yf_info, "profitMargins")

    # Guard against one-time tax benefit distorting Net Margin above Operating Margin
    eff_net_margin = net_margin
    if net_margin is not None and operating_margin is not None and net_margin > operating_margin + 12.0:
        eff_net_margin = operating_margin

    pm_parts = [v for v in [operating_margin, eff_net_margin] if v is not None]
    profit_margins = round(sum(pm_parts) / len(pm_parts), 2) if pm_parts else None

    # ── 7. Diluted EPS (with automatic NetIncome / Shares derivation when Yahoo omits EPS) ──
    sh_vals = _extract_ts_series(ts_df, ["DilutedAverageShares", "OrdinarySharesNumber", "ShareIssued", "BasicAverageShares"])
    shares_outstanding = sh_vals[-1] if sh_vals else _safe_float(yf_info.get("sharesOutstanding"))

    eps_vals = _ex_usd(["DilutedEPS", "BasicEPS"])
    if not eps_vals and ts_df is not None and not ts_df.empty:
        ni_key = next((k for k in ["NetIncome", "NetIncomeCommonStockholders"] if k in ts_df.index), None)
        sh_key = next((k for k in ["DilutedAverageShares", "OrdinarySharesNumber", "ShareIssued", "BasicAverageShares"] if k in ts_df.index), None)
        if ni_key and sh_key:
            s_ni = pd.to_numeric(ts_df.loc[ni_key], errors="coerce")
            s_sh = pd.to_numeric(ts_df.loc[sh_key], errors="coerce").replace(0, np.nan)
            s_eps_calc = (s_ni / s_sh).dropna().sort_index()
            eps_vals = [float(v) * sc_fin_fx for v in s_eps_calc.values if pd.notna(v) and np.isfinite(float(v))]
    _yf_eps_usd = _safe_float(yf_info.get("trailingEps"))
    diluted_eps = eps_vals[-1] if eps_vals else ((_yf_eps_usd * sc_trade_fx) if _yf_eps_usd is not None else ((net_income / shares_outstanding) if (net_income is not None and shares_outstanding and shares_outstanding > 0) else None))
    eps_growth = _calc_yoy_growth(eps_vals)
    if eps_growth is None:
        eps_growth = earnings_growth
    eps_cagr, eps_consistency = _calc_cagr_and_consistency(eps_vals)

    # ── 8. Shares Outstanding (Buybacks vs Dilution) ────────────────────────
    share_change_pct = None
    buyback_score = None
    if len(sh_vals) >= 2 and sh_vals[0] > 0 and sh_vals[-1] > 0:
        n_sh = len(sh_vals) - 1
        share_change_pct = round(((sh_vals[-1] / sh_vals[0]) ** (1.0 / n_sh) - 1.0) * 100.0, 2)
        reductions = sum(1 for i in range(1, len(sh_vals)) if sh_vals[i] < sh_vals[i - 1])
        freq_score = (reductions / n_sh) * 100.0
        rate_score = max(0.0, min(100.0, 65.0 - share_change_pct * 9.0))
        buyback_score = round(0.5 * freq_score + 0.5 * rate_score, 1)

    # ── 9. Free Cash Flow & 10. Operating Cash Flow ─────────────────────────
    fcf_vals = _ex_usd(["FreeCashFlow"])
    ocf_vals = _ex_usd(["OperatingCashFlow"])
    capex_vals = _ex_usd(["CapitalExpenditure"])

    operating_cash_flow = ocf_vals[-1] if ocf_vals else _yf_fin_usd("operatingCashflow")
    free_cash_flow = fcf_vals[-1] if fcf_vals else _yf_fin_usd("freeCashflow")
    if free_cash_flow is None and operating_cash_flow is not None and capex_vals:
        free_cash_flow = operating_cash_flow - abs(capex_vals[-1])

    fcf_margin = round((free_cash_flow / total_revenue) * 100.0, 2) if (free_cash_flow is not None and total_revenue > 0) else None
    ocf_margin = round((operating_cash_flow / total_revenue) * 100.0, 2) if (operating_cash_flow is not None and total_revenue > 0) else None

    fcf_growth = _calc_yoy_growth(fcf_vals)
    ocf_growth = _calc_yoy_growth(ocf_vals)
    fcf_cagr, fcf_consistency = _calc_cagr_and_consistency(fcf_vals)
    ocf_cagr, ocf_consistency = _calc_cagr_and_consistency(ocf_vals)
    fcf_growth_score = fcf_consistency

    # ── 11. Total Assets & 12. Total Liabilities ────────────────────────────
    assets_vals = _ex_usd(["TotalAssets"])
    liab_vals = _ex_usd(["TotalLiabilitiesNetMinorityInterest"])
    eq_vals = _ex_usd(["StockholdersEquity", "CommonStockEquity"])

    total_assets = assets_vals[-1] if assets_vals else _yf_fin_usd("totalAssets")
    total_liabilities = liab_vals[-1] if liab_vals else _yf_fin_usd("totalLiab")
    stockholders_equity = eq_vals[-1] if eq_vals else (
        (total_assets - total_liabilities) if (total_assets is not None and total_liabilities is not None) else None
    )

    assets_growth = _calc_yoy_growth(assets_vals)
    roa = round((net_income / total_assets) * 100.0, 2) if (net_income is not None and total_assets and total_assets > 0) else _safe_metric(yf_info, "returnOnAssets")
    roe = round((net_income / stockholders_equity) * 100.0, 2) if (net_income is not None and stockholders_equity and stockholders_equity > 0) else _safe_metric(yf_info, "returnOnEquity")

    balance_ratio = None
    if total_assets and total_assets > 0 and total_liabilities and total_liabilities > 0:
        balance_ratio = round(total_assets / total_liabilities, 2)

    # ── 13. Total Debt & 14. Cash on Hand ───────────────────────────────────
    debt_vals = _ex_usd(["TotalDebt", "LongTermDebt"])
    cash_vals = _ex_usd(["CashCashEquivalentsAndShortTermInvestments", "CashAndCashEquivalents"])

    total_debt = debt_vals[-1] if debt_vals else (_yf_fin_usd("totalDebt") or 0.0)
    total_cash = cash_vals[-1] if cash_vals else (_yf_fin_usd("totalCash") or 0.0)
    net_debt = (total_debt - total_cash) if (total_debt is not None and total_cash is not None) else None

    cash_to_debt = None
    if total_cash is not None and total_debt is not None:
        if total_debt <= 0 and total_cash > 0:
            cash_to_debt = 10.0
        elif total_debt > 0:
            cash_to_debt = round(min(10.0, total_cash / total_debt), 2)

    cash_to_assets_pct = round((total_cash / total_assets) * 100.0, 2) if (total_cash is not None and total_assets and total_assets > 0) else None

    # ── 15. Leverage Ratios (Liabilities/Assets %, Debt/Assets %, Debt/Equity)
    liab_to_assets_pct = round((total_liabilities / total_assets) * 100.0, 2) if (total_liabilities is not None and total_assets and total_assets > 0) else None
    debt_ratio = round((total_debt / total_assets) * 100.0, 2) if (total_debt is not None and total_assets and total_assets > 0) else None
    debt_to_equity = round(total_debt / stockholders_equity, 2) if (total_debt is not None and stockholders_equity and stockholders_equity > 0) else None

    # ── Composite Raw Signals (Blending Scale + Multi-Year Growth + Consistency)
    def _blend_growth_and_scale(yoy, cagr, cons, dollar_val, min_e=8.7, max_e=11.5):
        g_parts = []
        if yoy is not None:
            g_parts.append(_clip(yoy, -50.0, 80.0) * 0.45)
        if cagr is not None:
            g_parts.append(_clip(cagr, -40.0, 65.0) * 0.35)
        if cons is not None:
            g_parts.append(cons * 0.20)
        g_sc = sum(g_parts) if g_parts else 0.0
        s_sc = _log_scale_score(dollar_val, min_e, max_e)
        return round(0.65 * g_sc + 0.35 * s_sc, 2)

    rev_score_raw = _blend_growth_and_scale(revenue_growth, revenue_cagr, rev_consistency, total_revenue, 9.0, 11.6)
    gp_score_raw = _blend_growth_and_scale(gross_profit_growth, gp_cagr, gp_consistency, gross_profit, 8.7, 11.3)

    ni_blend = _blend_growth_and_scale(earnings_growth, ni_cagr, ni_consistency, net_income, 8.3, 11.0)
    op_blend = _blend_growth_and_scale(op_income_growth, op_cagr, op_consistency, operating_income, 8.3, 11.0)
    ni_op_parts = [v for v in [ni_blend, op_blend] if v is not None]
    ni_op_score_raw = round(sum(ni_op_parts) / len(ni_op_parts), 2) if ni_op_parts else None

    eps_score_raw = None
    if eps_growth is not None or diluted_eps is not None:
        eps_g = _clip(eps_growth or 0.0, -50.0, 85.0) * 0.50 + _clip(eps_cagr or 0.0, -40.0, 65.0) * 0.30 + (eps_consistency or 50.0) * 0.20
        eps_lvl = _clip((diluted_eps or 0.0) * 4.0, 0.0, 40.0)
        eps_score_raw = round(0.75 * eps_g + 0.25 * eps_lvl, 2)

    fcf_g_blend = _blend_growth_and_scale(fcf_growth, fcf_cagr, fcf_consistency, free_cash_flow, 8.3, 11.0)
    fcf_score_raw = None
    if fcf_margin is not None or fcf_g_blend is not None:
        fcf_score_raw = round(
            (_clip(fcf_margin or 0.0, -25.0, 50.0) * 0.45) + ((fcf_g_blend or 0.0) * 0.55),
            2
        )

    ocf_g_blend = _blend_growth_and_scale(ocf_growth, ocf_cagr, ocf_consistency, operating_cash_flow, 8.5, 11.1)
    ocf_score_raw = None
    if ocf_margin is not None or ocf_g_blend is not None:
        ocf_score_raw = round(
            (_clip(ocf_margin or 0.0, -25.0, 55.0) * 0.45) + ((ocf_g_blend or 0.0) * 0.55),
            2
        )

    assets_return_raw = None
    if roa is not None or roe is not None:
        assets_return_raw = round(
            (_clip(roa or 0.0, -20.0, 40.0) * 0.45) +
            (_clip(roe or 0.0, -30.0, 75.0) * 0.35) +
            (_log_scale_score(total_assets, 9.0, 11.6) * 0.20),
            2
        )

    debt_payoff_raw = None
    if total_debt is not None:
        if total_debt <= 0:
            debt_payoff_raw = 100.0
        elif free_cash_flow and free_cash_flow > 0:
            debt_payoff_raw = round(_clip((free_cash_flow / total_debt) * 100.0, -50.0, 150.0), 2)
        else:
            debt_payoff_raw = -25.0

    cash_strength_raw = None
    if cash_to_debt is not None or cash_to_assets_pct is not None:
        cash_strength_raw = round(
            ((cash_to_debt or 0.0) * 6.0) +
            (_clip(cash_to_assets_pct or 0.0, 0.0, 50.0) * 0.45) +
            (_log_scale_score(total_cash, 8.5, 11.0) * 0.35),
            2
        )

    leverage_composite = None
    if debt_ratio is not None or liab_to_assets_pct is not None:
        dr = debt_ratio if debt_ratio is not None else 40.0
        lr = liab_to_assets_pct if liab_to_assets_pct is not None else 55.0
        leverage_composite = round(0.55 * dr + 0.45 * lr, 2)  # lower is better

    _p_meta = _safe_float(meta_info.get("current_price"))
    _p_yf = _safe_float(yf_info.get("currentPrice")) or _safe_float(yf_info.get("regularMarketPrice"))
    price = _p_meta if (_p_meta and sc_trade_curr == "USD") else ((_p_meta or _p_yf or 0.0) * sc_trade_fx)
    _mc_meta = _safe_float(meta_info.get("market_cap"))
    _mc_yf = _safe_float(yf_info.get("marketCap"))
    mcap = _mc_meta if (_mc_meta and sc_trade_curr == "USD") else ((_mc_meta or _mc_yf or 0.0) * sc_trade_fx)

    return {
        "ticker":                 sym,
        "name":                   meta_info.get("name") or yf_info.get("longName") or yf_info.get("shortName") or sym,
        "sector":                 _normalize_sector(meta_info.get("sector") or yf_info.get("sector")),
        "industry":               meta_info.get("industry") or yf_info.get("industry") or "N/A",
        "market_cap":             mcap,
        "current_price":          price,
        "currency":               "USD",
        # ── 8 Income Statement Metrics ────────────────────────────────────────
        "total_revenue":          total_revenue,
        "revenue_growth":         revenue_growth,
        "revenue_cagr":           revenue_cagr,
        "gross_profit":           gross_profit,
        "gross_profit_growth":    gross_profit_growth,
        "operating_income":       operating_income,
        "op_income_growth":       op_income_growth,
        "net_income":             net_income,
        "earnings_growth":        earnings_growth,
        "cost_of_revenue":        cost_of_revenue,
        "cost_to_revenue_pct":    cost_to_revenue_pct,
        "cost_efficiency_change": cost_efficiency_change,
        "gross_margin":           gross_margin,
        "operating_margin":       operating_margin,
        "net_margin":             net_margin,
        "profit_margins":         profit_margins,
        "diluted_eps":            diluted_eps,
        "eps_growth":             eps_growth,
        "shares_outstanding":     shares_outstanding,
        "share_change_pct":       share_change_pct,
        "buyback_score":          buyback_score,
        # ── 7 Cash Flow & Balance Sheet Metrics ──────────────────────────────
        "free_cash_flow":         free_cash_flow,
        "fcf_margin":             fcf_margin,
        "fcf_growth":             fcf_growth,
        "fcf_growth_score":       fcf_growth_score,
        "operating_cash_flow":    operating_cash_flow,
        "ocf_margin":             ocf_margin,
        "ocf_growth":             ocf_growth,
        "total_assets":           total_assets,
        "assets_growth":          assets_growth,
        "roa":                    roa,
        "roe":                    roe,
        "total_liabilities":      total_liabilities,
        "balance_ratio":          balance_ratio,
        "total_debt":             total_debt,
        "net_debt":               net_debt,
        "total_cash":             total_cash,
        "cash_to_debt":           cash_to_debt,
        "cash_to_assets_pct":     cash_to_assets_pct,
        "liab_to_assets_pct":     liab_to_assets_pct,
        "debt_ratio":             debt_ratio,
        "debt_to_equity":         debt_to_equity,
        # ── Internal Scoring Signals ─────────────────────────────────────────
        "rev_score_raw":          rev_score_raw,
        "gp_score_raw":           gp_score_raw,
        "ni_op_score_raw":        ni_op_score_raw,
        "eps_score_raw":          eps_score_raw,
        "fcf_score_raw":          fcf_score_raw,
        "ocf_score_raw":          ocf_score_raw,
        "assets_return_raw":      assets_return_raw,
        "debt_payoff_raw":        debt_payoff_raw,
        "cash_strength_raw":      cash_strength_raw,
        "leverage_composite":     leverage_composite,
        # ── Final Category & Composite Scores (0-100) ────────────────────────
        "income_score":           0.0,
        "cashflow_score":         0.0,
        "balance_sheet_score":    0.0,
        "composite_score":        0.0,
    }


def _percentile_score(sorted_valid: list, target, invert=False) -> float:
    """
    Fast O(log N) percentile score (0-100) of target within a sorted list of valid values.
    If invert=True, lower values score higher (used for Cost/Rev % and Leverage Ratios).
    """
    import bisect
    if not sorted_valid or target is None:
        return 45.0
    idx = bisect.bisect_right(sorted_valid, target)
    pct = (idx / len(sorted_valid)) * 100.0
    res = (100.0 - pct) if invert else pct
    return round(res, 1)


def _compute_all_scores(rows: list) -> list:
    """
    Compute percentile-based sub-scores (Income Statement, Cash Flow, Balance Sheet)
    and overall Composite Score across all 15 Financial Statements metrics.
    """
    if not rows:
        return rows

    field_specs = {
        # Income Statement (weight sum = 0.55)
        "rev_score_raw":       ("rev_score_raw",       False, "inc", 0.09),
        "gp_score_raw":        ("gp_score_raw",        False, "inc", 0.07),
        "ni_op_score_raw":     ("ni_op_score_raw",     False, "inc", 0.10),
        "cost_to_revenue_pct": ("cost_to_revenue_pct", True,  "inc", 0.05),  # Lower Cost/Rev % is better
        "gross_margin":        ("gross_margin",        False, "inc", 0.07),
        "profit_margins":      ("profit_margins",      False, "inc", 0.08),
        "eps_score_raw":       ("eps_score_raw",       False, "inc", 0.05),
        "buyback_score":       ("buyback_score",       False, "inc", 0.04),
        # Cash Flow (weight sum = 0.18)
        "fcf_score_raw":       ("fcf_score_raw",       False, "cf",  0.10),
        "ocf_score_raw":       ("ocf_score_raw",       False, "cf",  0.08),
        # Balance Sheet & Leverage (weight sum = 0.27)
        "assets_return_raw":   ("assets_return_raw",   False, "bs",  0.06),
        "balance_ratio":       ("balance_ratio",       False, "bs",  0.05),
        "debt_payoff_raw":     ("debt_payoff_raw",     False, "bs",  0.05),
        "cash_strength_raw":   ("cash_strength_raw",   False, "bs",  0.05),
        "leverage_composite":  ("leverage_composite",  True,  "bs",  0.06),  # Lower leverage is better
    }

    sorted_cols = {}
    for key, (field, _, _, _) in field_specs.items():
        vals = sorted(v for v in (r.get(field) for r in rows) if v is not None)
        sorted_cols[key] = vals

    for r in rows:
        inc_weighted = 0.0
        cf_weighted = 0.0
        bs_weighted = 0.0
        for key, (field, invert, group, weight) in field_specs.items():
            pct = _percentile_score(sorted_cols[key], r.get(field), invert=invert)
            if group == "inc":
                inc_weighted += pct * weight
            elif group == "cf":
                cf_weighted += pct * weight
            else:
                bs_weighted += pct * weight

        inc_score = round(inc_weighted / 0.55, 1)
        cf_score = round(cf_weighted / 0.18, 1)
        bs_score = round(bs_weighted / 0.27, 1)
        comp = inc_weighted + cf_weighted + bs_weighted

        # Quality guardrails: penalize negative Net Income, Operating Income, or Free Cash Flow
        if (r.get("net_income") or 0) <= 0:
            comp -= 15.0
        if (r.get("operating_income") or 0) <= 0:
            comp -= 10.0
        if (r.get("free_cash_flow") or 0) <= 0:
            comp -= 12.0

        r["income_score"] = max(0.0, min(100.0, inc_score))
        r["cashflow_score"] = max(0.0, min(100.0, cf_score))
        r["balance_sheet_score"] = max(0.0, min(100.0, bs_score))
        r["composite_score"] = round(max(0.0, min(100.0, comp)), 2)

    return rows


def _fetch_direct_timeseries_df(sym: str, sess) -> pd.DataFrame:
    """
    Directly query Yahoo Finance's fundamentals-timeseries endpoint without requiring
    yfinance's crumb/cookie handshake (which is prone to 429 rate-limiting).
    """
    type_str = ",".join(["annual" + k for k in _SCREENER_FIN_KEYS])
    url = (
        f"https://query2.finance.yahoo.com/ws/fundamentals-timeseries/v1/finance/timeseries/{sym}"
        f"?symbol={sym}&type={type_str}&period1=1483142400&period2=1900000000"
    )
    r = sess.get(url, timeout=10)
    if r.status_code == 429:
        raise RuntimeError("429 rate limited")
    if r.status_code != 200:
        return pd.DataFrame()
    res = r.json().get("timeseries", {}).get("result", [])
    rows = {}
    for item in res:
        for k, v in item.items():
            if k not in ("meta", "timestamp") and isinstance(v, list):
                clean_k = k[6:] if k.startswith("annual") else k
                pts = {
                    pd.Timestamp(x["asOfDate"]): x["reportedValue"]["raw"]
                    for x in v
                    if isinstance(x, dict) and "asOfDate" in x and isinstance(x.get("reportedValue"), dict) and "raw" in x["reportedValue"]
                }
                if pts:
                    rows[clean_k] = pts
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame.from_dict(rows, orient="index")
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[sorted(df.columns)]


def run_screener_scan(progress_bar=None, status_text=None, max_workers: int = 20, top_n: int = 20):
    """
    Scan all S&P 500 & NASDAQ stocks across all 15 Financial Statements metrics.
    Uses bulk metadata from Nasdaq/Wikipedia + fast single-call Yahoo Finance
    fundamentals-timeseries per ticker (~15-20 seconds total).
    """
    import concurrent.futures
    import requests
    import time

    universe, meta_map = get_sp500_and_nasdaq_universe()
    total = len(universe)
    rows = []
    completed = 0

    sess = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=max_workers, pool_maxsize=max_workers)
    sess.mount("https://", adapter)
    sess.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    })

    def _fetch_one(sym):
        for attempt in range(3):
            try:
                ts_df = _fetch_direct_timeseries_df(sym, sess)
                if ts_df is not None and not ts_df.empty:
                    m_info = meta_map.get(sym, {})
                    scored = score_single_stock_from_ts(sym, ts_df, meta_info=m_info)
                    if scored is not None:
                        return scored
                return None
            except Exception as e:
                err = str(e).lower()
                if "rate" in err or "429" in err or "401" in err or "timeout" in err:
                    time.sleep((attempt + 1) * 1.2)
                    continue
                return None
        return None

    def _update_ui(sym):
        pct = completed / total if total else 0
        if progress_bar is not None:
            try:
                progress_bar.progress(min(pct, 1.0))
            except Exception:
                pass
        if status_text is not None:
            try:
                status_text.markdown(
                    f'<span style="color:#848e9c;font-size:13px;">'
                    f'📈 Scanning S&P 500 & NASDAQ Financial Statements: <b>{sym}</b>&nbsp;({completed}/{total})'
                    f'</span>',
                    unsafe_allow_html=True
                )
            except Exception:
                pass

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_fetch_one, sym): sym for sym in universe}
        for fut in concurrent.futures.as_completed(futures):
            completed += 1
            sym = futures[fut]
            if completed % 8 == 0 or completed == total:
                _update_ui(sym)
            try:
                res = fut.result()
                if res is not None:
                    rows.append(res)
            except Exception:
                pass

    rows = _compute_all_scores(rows)
    rows.sort(key=lambda x: x["composite_score"], reverse=True)
    top = rows[:top_n]

    # ── Top 10 per sector (all sectors found in the scan) ──────────────────
    from collections import defaultdict
    _sector_map = defaultdict(list)
    for row in rows:
        sec = (row.get("sector") or "").strip()
        if sec and sec not in ("N/A", ""):
            _sector_map[sec].append(row)

    by_sector = {
        sec: stocks[:10]
        for sec, stocks in sorted(_sector_map.items())
        if stocks
    }

    cache_data = {
        "timestamp":     pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "universe_size": len(rows),
        "top_20":        top,
        "by_sector":     by_sector,
        "all_stocks":    rows,
    }
    # Zero-wipe protection: never overwrite a valid screener_cache.json with an empty/failed scan
    if len(rows) >= 20:
        try:
            with open(SCREENER_CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(cache_data, f, ensure_ascii=False, indent=2, default=str)
        except Exception:
            pass
    else:
        prev_cache = load_screener_cache()
        if prev_cache and prev_cache.get("top_20"):
            return prev_cache

    return cache_data


def load_screener_cache():
    """Load previously saved screener results from disk. Returns None if not found."""
    if not os.path.exists(SCREENER_CACHE_FILE):
        return None
    try:
        with open(SCREENER_CACHE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "top_20" in data and isinstance(data["top_20"], list):
            return data
    except Exception:
        pass
    return None


# --- Sidebar Navigation (all 6 views carry crisp icons) ---
st.sidebar.title(tr("navigation"))
pages = ["Market Pulse", "Dashboard", "Compare", "Watchlist", "Portfolio", "Screener"]
page_format_func = lambda x: (
    ("🌐 Market Pulse" if st.session_state.language == "en" else "🌐 דופק השוק (Market Pulse)") if x == "Market Pulse" else
    (f"📈 {tr('dashboard')}" if not str(tr("dashboard")).startswith(("📈", "🏰", "🌐")) else tr("dashboard")) if x == "Dashboard" else
    (f"⚖️ {tr('compare_stocks')}" if not str(tr("compare_stocks")).startswith("⚖") else tr("compare_stocks")) if x == "Compare" else
    (f"⭐ {tr('watchlist')}" if not str(tr("watchlist")).startswith("⭐") else tr("watchlist")) if x == "Watchlist" else
    (f"💼 {tr('portfolio')}" if not str(tr("portfolio")).startswith("💼") else tr("portfolio")) if x == "Portfolio" else
    (f"🏆 {tr('screener')}" if not str(tr("screener")).startswith("🏆") else tr("screener"))
)
def _on_sidebar_nav_change():
    st.session_state.page_selector = st.session_state._sidebar_nav_radio


st.session_state._sidebar_nav_radio = (
    st.session_state.page_selector if st.session_state.page_selector in pages else pages[0]
)
st.sidebar.radio(
    tr("select_view"),
    pages,
    format_func=page_format_func,
    key="_sidebar_nav_radio",
    on_change=_on_sidebar_nav_change,
)

# Sidebar subtle footer & legal disclaimer
_disc_txt = (
    "למטרות מחקר ומידע בלבד · אינו מהווה ייעוץ השקעות"
    if st.session_state.language == "he"
    else "For research & educational purposes only · Not financial advice"
)
st.sidebar.markdown(
    f'<div style="margin-top:24px;padding-top:12px;border-top:1px solid rgba(148,163,184,0.14);font-size:10.5px;color:#64748b;line-height:1.45;"><b style="color:#94a3b8;">Moatlyx</b> · moatlyx.com<br/>{_disc_txt}</div>',
    unsafe_allow_html=True,
)

# Sync URL query params
_sync_query_params()

# Render top ticker tape (instant CSS track)
render_ticker_tape()

# Dedicated scroll slot (never shifts sibling delta indices)
_scroll_slot = st.empty()

# === CENTRAL TRANSITION SLOT (Layer A Item 1 — All-Path Atomic Keyed Transitions) ===
# Fixed page slot: switching ANY top-level view (Sidebar, direct URL, refresh) atomically displays skeleton FIRST,
# prefetches that view's primary data WHILE skeleton is visible, and mounts a keyed container so React unmounts the prior page cleanly!
_app_page_slot = st.empty()
_active_page_key = view_key(
    st.session_state.page_selector,
    st.session_state.selected_ticker if st.session_state.page_selector == "Dashboard" else "",
    st.session_state.get("_saved_dash_tab", "tab1") if st.session_state.page_selector == "Dashboard" else "",
)
_active_top_key = view_key(st.session_state.page_selector, "", "")
_page_disp_title = page_format_func(st.session_state.page_selector)
_page_transitioned = begin_slot_transition(
    _app_page_slot,
    "_rendered_page_key",
    _active_top_key,
    _page_disp_title,
    subtitle="Fetching live market & financial data...",
    include_header=True,
    scroll=True,
    scroll_slot=_scroll_slot,
)
if _page_transitioned:
    try:
        _p_cur = st.session_state.page_selector
        if _p_cur == "Dashboard" and st.session_state.selected_ticker:
            fetch_financial_data(st.session_state.selected_ticker)
        elif _p_cur == "Compare":
            _pt1 = st.session_state.get("_compare_t1_val") or st.session_state.selected_ticker
            _pt2 = st.session_state.get("_compare_t2_val") or ("AAPL" if _pt1 != "AAPL" else "NVDA")
            if _pt1:
                fetch_financial_data(_pt1)
            if _pt2:
                fetch_financial_data(_pt2)
        elif _p_cur == "Screener":
            _sc_pre = load_screener_cache()
            if _sc_pre and _sc_pre.get("top_20"):
                fetch_live_spot_prices_batch(tuple(str(s.get("ticker", "")).upper() for s in _sc_pre["top_20"][:5] if s.get("ticker")))
        elif _p_cur == "Market Pulse":
            prefetch_market_pulse_data()
        elif _p_cur == "Watchlist":
            _wl_cur_secs = st.session_state.get("watchlists", {}).get(st.session_state.get("active_watchlist", ""), [])
            _wl_syms = tuple(t for sec in _wl_cur_secs for t in sec.get("tickers", []) if t)[:24]
            if _wl_syms:
                fetch_live_spot_prices_batch(_wl_syms)
        elif _p_cur == "Portfolio":
            _p_dict_pre = st.session_state.get("portfolio_dict") or load_portfolio()
            _p_act_pre = st.session_state.get("active_portfolio") or (next(iter(_p_dict_pre.keys()), None) if isinstance(_p_dict_pre, dict) else None)
            _p_items_pre = _p_dict_pre.get(_p_act_pre, []) if (_p_act_pre and isinstance(_p_dict_pre, dict)) else []
            _p_syms_pre = tuple({str(it.get("symbol", "")).upper().strip() for it in _p_items_pre if it.get("symbol")})
            if _p_syms_pre:
                fetch_live_spot_prices_batch(_p_syms_pre)
            if "usd_rate" not in st.session_state:
                st.session_state.usd_rate = get_usd_ils_rate()
    except Exception:
        pass

with slot_container(_app_page_slot, slot_container_key("mlx_page", _active_top_key)):
    # ==========================================
    # PAGE 1: DASHBOARD
    # ==========================================
    if st.session_state.page_selector == "Dashboard":
        if _sidebar_icon_src:
            _pt_full = str(tr("page_title"))
            if " — " in _pt_full:
                _pt_main, _pt_sub = _pt_full.split(" — ", 1)
                _pt_html = f'{_pt_main}<span class="mlx-brand-sub"> — {_pt_sub}</span>'
            else:
                _pt_html = _pt_full
            st.markdown(
                f'<div class="mlx-brand-row" style="display:flex;align-items:center;gap:14px;margin-bottom:6px;">'
                f'<div class="mlx-logo-box" style="width:44px;height:44px;min-width:44px;min-height:44px;">'
                f'<img src="{_sidebar_icon_src}" alt="Moatlyx" width="44" height="44" style="width:44px;height:44px;object-fit:cover;display:block;" /></div>'
                f'<h1 style="margin:0;padding:0;font-size:2.1rem;font-weight:800;line-height:1.15;">{_pt_html}</h1>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.title(tr("page_title"))

        # --- Ticker Autocomplete by Company Name (715+ stocks) + Free-Text Fallback ---
        _ac_options, _ac_map = _get_ticker_autocomplete_options()
        _pending_quick_t = st.session_state.pop("_pending_quick_ticker", None)

        def _on_quick_search_pick():
            _sel_lbl = st.session_state.get("_dash_quick_search")
            if _sel_lbl and _sel_lbl in _ac_map:
                st.session_state._pending_quick_ticker = _ac_map[_sel_lbl]
                st.session_state.pop("_rendered_dash_section_key", None)
                st.session_state.pop("_rendered_t2_key", None)
                st.session_state.pop("_rendered_tm_yr_key", None)
            st.session_state._dash_quick_search = None

        with st.container(key="mlx_search_bar"):
            _srch_c1, _srch_c2 = st.columns([3.2, 2.8], vertical_alignment="center")
            with _srch_c1:
                _ac_ph = (
                    "🔎 חיפוש מהיר לפי שם חברה או טיקר (לדוגמה: Apple, Nvidia, TSLA)..."
                    if st.session_state.language == "he"
                    else "🔎 Quick search by company name or ticker (e.g. Apple, Nvidia, TSLA)..."
                )
                st.selectbox(
                    "Quick Search",
                    options=_ac_options,
                    index=None,
                    placeholder=_ac_ph,
                    label_visibility="collapsed",
                    key="_dash_quick_search",
                    on_change=_on_quick_search_pick,
                )
            with _srch_c2:
                with st.form("ticker_search_form", clear_on_submit=False, border=False):
                    _tf_c1, _tf_c2 = st.columns([3.4, 1.5], vertical_alignment="center")
                    _cur_box_t = _pending_quick_t or st.session_state.selected_ticker
                    _typed_ticker = _tf_c1.text_input(
                        tr("ticker_input_placeholder"),
                        value=_cur_box_t,
                        label_visibility="collapsed",
                        placeholder=tr("ticker_input_placeholder"),
                        key=f"_ticker_input_box_{_cur_box_t}",
                    ).upper().strip()
                    _load_lbl = "🔍 טען" if st.session_state.language == "he" else "🔍 Load"
                    _submitted_ticker = _tf_c2.form_submit_button(_load_lbl, use_container_width=True, type="primary")

        # Reserved slots so switching tickers atomically clears old charts (Zero mixed-ticker UI)
        _ticker_err_slot = st.empty()
        _dash_body = st.empty()

        _requested_ticker = _pending_quick_t or (_typed_ticker if (_submitted_ticker and _typed_ticker) else None)
        _prefetched_dash_data = None
        _ticker_just_switched = False
        if _requested_ticker and _requested_ticker != st.session_state.selected_ticker:
            _ticker_just_switched = True
            _t_key = view_key("Dashboard", _requested_ticker, st.session_state.get("_saved_dash_tab", "tab1"))
            _dash_body.markdown(
                skeleton_header_html(_requested_ticker, "fetching live price, 10Y financials & 9 valuation models...") + skeleton_body_html(),
                unsafe_allow_html=True,
            )
            scroll_to_top_once(_t_key, slot=_scroll_slot)
            _chk_res = fetch_financial_data(_requested_ticker)
            _chk_hist = _chk_res[6] if _chk_res and len(_chk_res) >= 7 else None
            if _chk_hist is not None and not _chk_hist.empty:
                st.session_state.selected_ticker = _requested_ticker
                st.session_state.pop("_rendered_dash_section_key", None)
                st.session_state.pop("_rendered_t2_key", None)
                st.session_state.pop("_rendered_tm_yr_key", None)
                _prefetched_dash_data = _chk_res
                _sync_query_params()
            else:
                _inv_msg = (
                    f"❌ הטיקר '{_requested_ticker}' לא נמצא או אינו תקין. שמרתי את הדשבורד הקודם ({st.session_state.selected_ticker})."
                    if st.session_state.language == "he"
                    else f"❌ Ticker '{_requested_ticker}' was not found or has no market data. Keeping previous dashboard ({st.session_state.selected_ticker})."
                )
                _ticker_err_slot.error(_inv_msg)

        ticker_input = st.session_state.selected_ticker
        if ticker_input and _prefetched_dash_data is None and ticker_input != st.session_state.get("_last_loaded_dash_ticker"):
            _ticker_just_switched = True
            _t_key2 = view_key("Dashboard", ticker_input, st.session_state.get("_saved_dash_tab", "tab1"))
            _dash_body.markdown(
                skeleton_header_html(ticker_input, "fetching live price, 10Y financials & 9 valuation models...") + skeleton_body_html(),
                unsafe_allow_html=True,
            )
            scroll_to_top_once(_t_key2, slot=_scroll_slot)
            _prefetched_dash_data = fetch_financial_data(ticker_input)

        # Warm active section external data WHILE the ticker skeleton is still visibly mounted
        if ticker_input and _ticker_just_switched and _prefetched_dash_data is not None:
            try:
                _pre_info = _prefetched_dash_data[7] if len(_prefetched_dash_data) >= 8 else {}
                _pre_tab = st.session_state.get("_saved_dash_tab", "tab1")
                if _pre_tab == "tab1":
                    fetch_earnings_surprise_data(ticker_input)
                elif _pre_tab == "tab6":
                    _ps_sec = (_pre_info or {}).get("sector", "")
                    _ps_ind = (_pre_info or {}).get("industry", "")
                    if (_ps_ind and _ps_ind in INDUSTRY_ETF_MAP) or (_ps_sec and _ps_sec in SECTOR_ETF_MAP):
                        get_sector_sentiment_data(ticker_input, _ps_sec, _ps_ind)
                    fetch_stock_news(ticker_input, limit=16)
                elif _pre_tab == "tab8":
                    _fetch_openinsider_transactions(ticker_input)
            except Exception:
                pass

        if ticker_input:
            df_fin_a, df_bs_a, df_cf_a, df_fin_q, df_bs_q, df_cf_q, history, info = (
                _prefetched_dash_data if _prefetched_dash_data is not None else fetch_financial_data(ticker_input)
            )
            st.session_state._last_loaded_dash_ticker = ticker_input
            if info:
                currency = info.get("_trade_currency") or info.get("currency", "USD")
                st.session_state.currency_symbol = currency_symbol_for(currency)
                st.session_state["fin_currency"] = _norm_currency_code(info.get("_financial_currency") or info.get("financialCurrency") or currency)

            if history is not None and not history.empty:
                # --- Precompute Valuation & Financial Metrics (True 10-Year Historical Series) ---
                shares_out = _get_effective_shares(info)
                trade_curr = _norm_currency_code(info.get("_trade_currency") or info.get("currency", "USD")) if info else "USD"
                fin_curr = _norm_currency_code(info.get("_financial_currency") or info.get("financialCurrency") or trade_curr) if info else trade_curr
                fx_fin_to_trade, fx_series = get_fx_data(fin_curr, trade_curr)
                if not fx_fin_to_trade or fx_fin_to_trade <= 0:
                    fx_fin_to_trade = (info.get("_fx_fin_to_trade") if info else None) or 1.0

                h_idx_naive = pd.to_datetime(history.index).tz_localize(None)

                # 1. Historical Split-Adjusted Share Count for 10Y Market Cap
                hist_shares_series = pd.Series(float(shares_out), index=history.index)
                try:
                    sh_pts = pd.Series(dtype=float)
                    if df_fin_q is not None and not df_fin_q.empty:
                        sh_col_q = 'Diluted Average Shares' if 'Diluted Average Shares' in df_fin_q.columns else (
                            'Basic Average Shares' if 'Basic Average Shares' in df_fin_q.columns else None)
                        if sh_col_q:
                            sq = pd.to_numeric(df_fin_q[sh_col_q], errors='coerce').dropna()
                            sq = sq[sq > 0]
                            if not sq.empty:
                                q_dates = pd.PeriodIndex(sq.index, freq='Q').end_time.tz_localize(None)
                                sh_pts = pd.Series(sq.values, index=q_dates)
                    if sh_pts.empty and df_fin_a is not None and not df_fin_a.empty:
                        sh_col_a = 'Diluted Average Shares' if 'Diluted Average Shares' in df_fin_a.columns else (
                            'Basic Average Shares' if 'Basic Average Shares' in df_fin_a.columns else None)
                        if sh_col_a:
                            sa = pd.to_numeric(df_fin_a[sh_col_a], errors='coerce').dropna()
                            sa = sa[sa > 0]
                            if not sa.empty:
                                a_dates = pd.to_datetime([f"{int(y)}-12-31" for y in sa.index])
                                sh_pts = pd.Series(sa.values, index=a_dates)
                    if not sh_pts.empty:
                        sh_pts = sh_pts[~sh_pts.index.duplicated(keep='last')].sort_index()
                        sh_daily = sh_pts.reindex(h_idx_naive.union(sh_pts.index)).sort_index().ffill().bfill().reindex(h_idx_naive)
                        if shares_out > 1:
                            sh_daily.loc[h_idx_naive > sh_pts.index[-1]] = float(shares_out)
                        sh_daily.index = history.index
                        hist_shares_series = sh_daily
                except Exception:
                    pass

                history['Market Cap (T)'] = (history['Close'] * hist_shares_series) / 1e12

                # 2. Historical Time-Varying TTM EPS for Accurate 10Y P/E Ratio
                trailing_eps = info.get('trailingEps', 0) or 0
                avg_pe    = 15.0  # Default fallback
                median_pe = 15.0  # Default fallback
                try:
                    ttm_pts = pd.Series(dtype=float)
                    if df_fin_q is not None and not df_fin_q.empty:
                        eps_col_q = 'Diluted EPS' if 'Diluted EPS' in df_fin_q.columns else (
                            'Basic EPS' if 'Basic EPS' in df_fin_q.columns else None)
                        if eps_col_q:
                            sq_eps = pd.to_numeric(df_fin_q[eps_col_q], errors='coerce').dropna()
                            if len(sq_eps) >= 4:
                                ttm_q = sq_eps.rolling(4, min_periods=4).sum().dropna()
                                if not ttm_q.empty:
                                    q_dates = pd.PeriodIndex(ttm_q.index, freq='Q').end_time.tz_localize(None)
                                    ttm_pts = pd.Series(ttm_q.values, index=q_dates)

                    ann_pts = pd.Series(dtype=float)
                    if df_fin_a is not None and not df_fin_a.empty:
                        eps_col_a = 'Diluted EPS' if 'Diluted EPS' in df_fin_a.columns else (
                            'Basic EPS' if 'Basic EPS' in df_fin_a.columns else None)
                        if eps_col_a:
                            sa_eps = pd.to_numeric(df_fin_a[eps_col_a], errors='coerce').dropna()
                            if not sa_eps.empty:
                                a_dates = pd.to_datetime([f"{int(y)}-12-31" for y in sa_eps.index])
                                ann_pts = pd.Series(sa_eps.values, index=a_dates)

                    combined_eps_pts = ttm_pts.combine_first(ann_pts).sort_index() if not ttm_pts.empty else ann_pts.sort_index()
                    combined_eps_pts = combined_eps_pts[~combined_eps_pts.index.duplicated(keep='last')]

                    if not combined_eps_pts.empty:
                        eps_daily = combined_eps_pts.reindex(h_idx_naive.union(combined_eps_pts.index)).sort_index().ffill().bfill().reindex(h_idx_naive)
                        # Convert statement EPS from fin_curr to trade_curr before comparing with price or TTM trailing_eps
                        if fin_curr != trade_curr:
                            if fx_series is not None and not fx_series.empty:
                                h_dates_norm = pd.to_datetime(h_idx_naive).normalize()
                                fx_daily = fx_series.reindex(h_dates_norm.union(fx_series.index)).sort_index().ffill().bfill().reindex(h_dates_norm)
                                fx_daily = fx_daily.where(fx_daily > 0, fx_fin_to_trade)
                                eps_daily = pd.Series(eps_daily.values * fx_daily.values, index=h_idx_naive)
                            else:
                                eps_daily = eps_daily * fx_fin_to_trade
                        if trailing_eps and not pd.isna(trailing_eps) and trailing_eps != 0:
                            eps_daily.loc[h_idx_naive > combined_eps_pts.index[-1]] = float(trailing_eps)
                        eps_daily.index = history.index
                    elif trailing_eps and not pd.isna(trailing_eps) and trailing_eps != 0:
                        eps_daily = pd.Series(float(trailing_eps), index=history.index)
                    else:
                        eps_daily = pd.Series(dtype=float)

                    if not eps_daily.empty:
                        valid_eps_daily = eps_daily.where(eps_daily.abs() >= 0.05)
                        history['Estimated P/E'] = (history['Close'] / valid_eps_daily).clip(-250.0, 250.0)
                        _pe_series = history['Estimated P/E'].dropna()
                        if not _pe_series.empty:
                            _pe_pos = _pe_series[(_pe_series > 0) & (_pe_series <= 200)]
                            _pe_ref = _pe_pos if not _pe_pos.empty else _pe_series
                            avg_pe    = round(float(_pe_ref.mean()),   2)
                            median_pe = round(float(_pe_ref.median()), 2)
                except Exception:
                    if trailing_eps != 0:
                        history['Estimated P/E'] = history['Close'] / trailing_eps
                        _pe_series = history['Estimated P/E'].dropna()
                        if not _pe_series.empty:
                            avg_pe    = round(float(_pe_series.mean()),   2)
                            median_pe = round(float(_pe_series.median()), 2)

                current_price = info.get('currentPrice', history['Close'].iloc[-1] if not history.empty else 0)

                peg_ratio = info.get('pegRatio', None)
                trailing_pe = info.get('trailingPE', None)
                implied_5y_growth = None
                if peg_ratio and trailing_pe and peg_ratio > 0:
                    implied_5y_growth = trailing_pe / peg_ratio

                growth_rate = implied_5y_growth if implied_5y_growth and implied_5y_growth > 0 else 10.0
                discount_rate = 10.0

                # Cached 9-model valuation + Economic Moat + Forensic Quality (instant 0ms on tab switches & warm reloads!)
                valuations, moat, _cached_forensic = _cached_dashboard_analytics(
                    ticker_input, float(avg_pe), float(growth_rate), float(discount_rate),
                    lang=st.session_state.language
                )


                with slot_container(_dash_body, slot_container_key("mlx_dash", ticker_input)):
                    # --- 1. Company Profile Card ---
                    long_name = info.get('longName', ticker_input)
                    sector = info.get('sector', 'N/A')
                    industry = info.get('industry', 'N/A')
                    employees = info.get('fullTimeEmployees', 'N/A')
                    website = info.get('website', '')
                    summary = info.get('longBusinessSummary', 'No business summary available.')

                    # Dynamically translate sector, industry and summary if Hebrew is selected
                    if st.session_state.language == "he":
                        if sector != 'N/A': sector = translate_text(sector)
                        if industry != 'N/A': industry = translate_text(industry)
                        if summary != 'No business summary available.': summary = translate_text(summary)

                    website_btn_html = (
                        f'<a href="{website}" target="_blank" style="background-color: #2962ff; color: white; padding: 8px 16px; border-radius: 6px; text-decoration: none; font-size: 14px; font-weight: bold; font-family: Outfit, Rubik, sans-serif; display: inline-block;">{tr("visit_website")}</a>'
                        if website else ''
                    )
                    # Compute live header price & daily change % directly from history + info (single source of truth)
                    _hdr_price_str = fmt_price(current_price, trade_curr)
                    _day_chg_pct_val = None
                    try:
                        if history is not None and len(history) >= 2 and "Close" in history.columns:
                            _p_last = float(history["Close"].iloc[-1])
                            _p_prev = float(history["Close"].iloc[-2])
                            if _p_prev > 0:
                                _day_chg_pct_val = ((_p_last - _p_prev) / _p_prev) * 100.0
                    except Exception:
                        pass
                    _hdr_eps_ttm = info.get("trailingEps")
                    _hdr_eps_str = f"EPS (TTM): <b>{fmt_price(_hdr_eps_ttm, trade_curr)}</b>" if (_hdr_eps_ttm is not None and not pd.isna(_hdr_eps_ttm) and float(_hdr_eps_ttm) > 0) else ""
                    _hdr_mcap_str = f"Market Cap: <b>{fmt_money(info.get('marketCap'), trade_curr)}</b>" if info.get("marketCap") else ""
                    _hdr_ts_str = pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC")
                    _hdr_meta_list = [x for x in [_hdr_mcap_str, _hdr_eps_str, f"Updated: {_hdr_ts_str} (Yahoo/TV)"] if x]

                    _emp_disp = f"{int(employees):,}" if isinstance(employees, (int, float)) else str(employees)
                    _price_lbl_hdr = "מחיר מניה חי" if st.session_state.language == "he" else "Current Price"
                    _hdr_html = build_company_header_html(
                        long_name=long_name,
                        ticker=ticker_input,
                        sector_label=tr("sector"),
                        sector=sector,
                        industry_label=tr("industry"),
                        industry=industry,
                        employees_label=tr("employees"),
                        employees_str=_emp_disp,
                        meta_bits=_hdr_meta_list,
                        price_label=_price_lbl_hdr,
                        trade_curr=trade_curr,
                        price_str=_hdr_price_str,
                        day_chg_pct=_day_chg_pct_val,
                        website=website,
                        visit_website_label=tr("visit_website"),
                    )
                    st.markdown(_hdr_html, unsafe_allow_html=True)

                    # --- Economic Moat Card (cached) ---
                    moat_score = moat["score"]
                    moat_color = moat["color"]
                    moat_icon  = moat["icon"]
                    moat_lbl   = moat["label_he"] if st.session_state.language == "he" else moat["label"]
                    bd         = moat["breakdown"]
                    rm         = moat["raw_metrics"]
                    is_rtl     = st.session_state.language == "he"
                    moat_title = "חפיר כלכלי" if is_rtl else "Economic Moat"
                    moat_what  = "מה זה חפיר כלכלי?" if is_rtl else "What is an Economic Moat?"
                    moat_desc  = ("חפיר כלכלי הוא יתרון תחרותי ייחודי המגן על הרווחיות לאורך זמן (מושג של וורן באפט)."
                                  if is_rtl else
                                  "An economic moat is a durable competitive advantage protecting long-term profitability (Warren Buffett concept).")

                    # ── Score dots (filled vs empty) — built as a single line ──────
                    filled = int(moat_score)
                    dots_html = (
                        f'<span style="color:{moat_color};font-size:18px;">{"●" * filled}</span>'
                        f'<span style="color:#2a2e39;font-size:18px;">{"●" * (10 - filled)}</span>'
                    )

                    # ── Breakdown rows — each row is one line, no leading whitespace ─
                    moat_keys = [
                        ("pricing_power",   ("🏷️ כוח תמחור / מותג"  if is_rtl else "🏷️ Pricing Power / Brand"),    rm.get("gross_margin")),
                        ("scale",           ("📦 יתרון לגודל"        if is_rtl else "📦 Scale Advantage"),            rm.get("op_margin")),
                        ("switching_costs", ("🔒 עלויות החלפה / ROE" if is_rtl else "🔒 Switching Costs / ROE"),     rm.get("roe")),
                        ("fcf_generation",  ("💵 ייצור FCF"           if is_rtl else "💵 FCF Generation"),             rm.get("fcf_margin")),
                        ("network_growth",  ("📶 צמיחה / אפקט רשת"   if is_rtl else "📶 Growth / Network Effect"),    rm.get("rev_growth")),
                    ]
                    rows_html = ""
                    for key, label, metric_val in moat_keys:
                        pts = bd[key]
                        bar_pct = int((pts / 2.0) * 100)
                        bc = "#089981" if pts >= 1.5 else ("#f0b90b" if pts >= 1.0 else "#f23645")
                        ms = f"{metric_val:.1f}%" if metric_val is not None else "N/A"
                        rows_html += (
                            f'<div style="display:flex;align-items:center;gap:10px;margin:7px 0;">'
                            f'<div style="flex:1;font-size:12px;color:#d1d4dc;font-family:Outfit,Rubik,sans-serif;">{label}</div>'
                            f'<div style="width:100px;background:#1e222d;border-radius:4px;height:7px;overflow:hidden;">'
                            f'<div style="width:{bar_pct}%;height:100%;background:{bc};border-radius:4px;"></div></div>'
                            f'<div style="width:36px;text-align:right;font-size:11px;color:{bc};font-weight:700;">{pts}/2</div>'
                            f'<div style="width:52px;text-align:right;font-size:11px;color:#848e9c;">{ms}</div>'
                            f'</div>'
                        )

                    # ── Assemble full card as a single string, NO leading whitespace ─
                    _moat_html = (
                        f'<div class="mlx-moat-card" style="background:#1c2030;border:1px solid #2a2e39;border-left:4px solid {moat_color};'
                        f'padding:18px 20px 14px 20px;border-radius:10px;margin-bottom:18px;">'
                        f'<div style="display:flex;align-items:flex-start;justify-content:space-between;flex-wrap:wrap;gap:12px;">'
                        f'<div>'
                        f'<span style="font-size:11px;color:#848e9c;text-transform:uppercase;font-weight:600;'
                        f'font-family:Outfit,Rubik,sans-serif;">🏰 {moat_title}</span>'
                        f'<div style="display:flex;align-items:center;gap:12px;margin-top:6px;">'
                        f'<span class="mlx-moat-score-num" style="font-size:42px;font-weight:900;color:{moat_color};'
                        f'font-family:Outfit,Rubik,sans-serif;line-height:1;">{moat_score}</span>'
                        f'<div>'
                        f'<div style="font-size:14px;font-weight:700;color:{moat_color};'
                        f'font-family:Outfit,Rubik,sans-serif;">{moat_icon} {moat_lbl}</div>'
                        f'<div style="margin-top:5px;">{dots_html}</div>'
                        f'</div></div></div>'
                        f'<div class="mlx-moat-desc" style="font-size:11px;color:#848e9c;max-width:260px;'
                        f'font-family:Outfit,Rubik,sans-serif;line-height:1.6;">'
                        f'<strong style="color:#d1d4dc;">{moat_what}</strong><br>{moat_desc}</div>'
                        f'</div>'
                        f'<hr style="border:none;border-top:1px solid #2a2e39;margin:12px 0;">'
                        f'{rows_html}'
                        f'</div>'
                    )
                    st.markdown(_moat_html, unsafe_allow_html=True)

                    # --- Forensic Quality, Master Conviction Score (0-100) & Institutional Investment Memo (cached) ---
                    try:
                        forensic = _cached_forensic
                        _fm_sc = forensic["master_score"]
                        _fm_gr = forensic["grade"]
                        _fm_col = forensic["master_color"]
                        _fm_verd = forensic["verdict_he"] if is_rtl else forensic["verdict_en"]
                        _fp = forensic["piotroski"]
                        _fz = forensic["altman_z"]
                        _fr = forensic["roic_wacc"]
                        _z_txt = f"{_fz['score']:.2f}" if _fz["score"] is not None else "N/A"
                        _roic_txt = f"{_fr['roic']:.1f}%" if _fr["roic"] is not None else "N/A"
                        _sp_txt = f"{_fr['spread']:+.1f}%" if _fr["spread"] is not None else "N/A"

                        # Unified Margin of Safety badge matching Tab 4 Valuation Consensus: (IV - Price) / IV
                        _mos_kpi_html = ""
                        try:
                            _v_mods = {k: v for k, v in (valuations or {}).items() if k != "_meta" and isinstance(v, dict) and v.get("intrinsic_value")}
                            if _v_mods and current_price and float(current_price) > 0:
                                _avg_iv_hdr = sum(float(v["intrinsic_value"]) for v in _v_mods.values()) / len(_v_mods)
                                if _avg_iv_hdr > 0:
                                    _mos_hdr = ((_avg_iv_hdr - float(current_price)) / _avg_iv_hdr) * 100.0
                                    _mos_col = "#089981" if _mos_hdr >= 10 else ("#f0b90b" if _mos_hdr >= -5 else "#f23645")
                                    _mos_zone = ("מתחת לשווי הוגן" if is_rtl else "Undervalued") if _mos_hdr >= 0 else ("מעל שווי הוגן" if is_rtl else "Overvalued")
                                    _mos_kpi_html = (
                                        f'<div class="mlx-score-tile" style="background:#131722;border:1px solid #2a2e39;border-top:2px solid {_mos_col};border-radius:8px;padding:8px 14px;text-align:center;min-width:126px;">'
                                        f'<div class="mlx-score-tile-lbl" style="font-size:10px;color:#848e9c;font-weight:700;">MARGIN OF SAFETY</div>'
                                        f'<div class="mlx-score-tile-val" style="font-size:19px;font-weight:800;color:{_mos_col};">{_mos_hdr:+.2f}%</div>'
                                        f'<div class="mlx-score-tile-sub" style="font-size:9px;color:#848e9c;">{_mos_zone}</div></div>'
                                    )
                        except Exception:
                            pass

                        _forensic_hdr_html = (
                            f'<div class="mlx-conviction-card" style="background:#1c2030;border:1px solid #2a2e39;border-left:4px solid {_fm_col};'
                            f'padding:16px 20px;border-radius:10px;margin-bottom:14px;">'
                            f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:14px;">'
                            f'<div>'
                            f'<div style="font-size:11px;color:#848e9c;text-transform:uppercase;font-weight:700;">🚨 {"ציון-על ואיכות פורנזית (Master Conviction Score)" if is_rtl else "Master Conviction Score & Forensic Quality Engine"}</div>'
                            f'<div style="display:flex;align-items:baseline;gap:12px;margin-top:4px;">'
                            f'<span style="font-size:38px;font-weight:900;color:{_fm_col};line-height:1;">{_fm_sc}</span>'
                            f'<span style="font-size:15px;color:#848e9c;font-weight:700;">/100</span>'
                            f'<span style="background:{_fm_col};color:#fff;font-weight:800;font-size:13px;padding:3px 10px;border-radius:6px;">{_fm_gr} · {_fm_verd}</span>'
                            f'</div></div>'
                            f'<div class="mlx-score-grid" style="display:flex;gap:14px;flex-wrap:wrap;">'
                            f'<div class="mlx-score-tile" style="background:#131722;border:1px solid #2a2e39;border-top:2px solid {_fp["color"]};border-radius:8px;padding:8px 14px;text-align:center;min-width:118px;">'
                            f'<div class="mlx-score-tile-lbl" style="font-size:10px;color:#848e9c;font-weight:700;">PIOTROSKI F-SCORE</div>'
                            f'<div class="mlx-score-tile-val" style="font-size:19px;font-weight:800;color:{_fp["color"]};">{_fp["score"]}/{_fp["applicable"] or 9}</div>'
                            f'<div class="mlx-score-tile-sub" style="font-size:9px;color:#848e9c;">{_fp["zone_he"] if is_rtl else _fp["zone_en"]}</div></div>'
                            f'<div class="mlx-score-tile" style="background:#131722;border:1px solid #2a2e39;border-top:2px solid {_fz["color"]};border-radius:8px;padding:8px 14px;text-align:center;min-width:118px;">'
                            f'<div class="mlx-score-tile-lbl" style="font-size:10px;color:#848e9c;font-weight:700;">ALTMAN Z-SCORE</div>'
                            f'<div class="mlx-score-tile-val" style="font-size:19px;font-weight:800;color:{_fz["color"]};">{_z_txt}</div>'
                            f'<div class="mlx-score-tile-sub" style="font-size:9px;color:#848e9c;">{_fz["zone_he"] if is_rtl else _fz["zone_en"]}</div></div>'
                            f'<div class="mlx-score-tile" style="background:#131722;border:1px solid #2a2e39;border-top:2px solid {_fr["color"]};border-radius:8px;padding:8px 14px;text-align:center;min-width:135px;">'
                            f'<div class="mlx-score-tile-lbl" style="font-size:10px;color:#848e9c;font-weight:700;">ROIC vs WACC ({_fr["wacc"]:.1f}%)</div>'
                            f'<div class="mlx-score-tile-val" style="font-size:19px;font-weight:800;color:{_fr["color"]};">{_roic_txt} <span style="font-size:12px;">({_sp_txt})</span></div>'
                            f'<div class="mlx-score-tile-sub" style="font-size:9px;color:#848e9c;">{_fr["zone_he"] if is_rtl else _fr["zone_en"]}</div></div>'
                            f'{_mos_kpi_html}'
                            f'</div></div></div>'
                        )
                        st.markdown(_forensic_hdr_html, unsafe_allow_html=True)

                        _f_exp_lbl = (
                            f"🔬 פירוט איכות פורנזית, דגלים ירוקים/אדומים ({len(forensic['green_flags'])}🟢 / {len(forensic['red_flags'])}🚩) וייצוא דו״ח אנליסט"
                            if is_rtl
                            else f"🔬 Forensic Breakdown, Green/Red Flags ({len(forensic['green_flags'])}🟢 / {len(forensic['red_flags'])}🚩) & Export Analyst Memo"
                        )
                        with st.expander(_f_exp_lbl, expanded=False):
                            fc_bull, fc_bear = st.columns(2)
                            with fc_bull:
                                st.markdown(f"**{'🟢 דגלים ירוקים ויתרונות (Bull Case)' if is_rtl else '🟢 Green Flags & Strengths (Bull Case)'}**")
                                if forensic["green_flags"]:
                                    for gf in forensic["green_flags"]:
                                        st.success(f"✅ {gf}")
                                else:
                                    st.caption("—" if is_rtl else "No major green flags detected.")
                            with fc_bear:
                                st.markdown(f"**{'🔴 דגלים אדומים וסיכונים (Bear Case)' if is_rtl else '🔴 Red Flags & Risks (Bear Case)'}**")
                                if forensic["red_flags"]:
                                    for rf in forensic["red_flags"]:
                                        st.error(f"🚩 {rf}")
                                else:
                                    st.info("לא זוהו דגלים אדומים חריגים!" if is_rtl else "No major red flags detected!")

                            st.markdown("---")
                            st.markdown(f"**{'📋 צ׳קליסט Piotroski F-Score (9 בדיקות פורנזיות)' if is_rtl else '📋 Piotroski F-Score 9-Point Forensic Checklist'}**")
                            _p_tbl = pd.DataFrame([
                                {
                                    ("סטטוס" if is_rtl else "Pass"): ("✅" if c["passed"] is True else ("❌" if c["passed"] is False else "➖")),
                                    ("בדיקה" if is_rtl else "Criterion"): c["name"],
                                    ("נתון" if is_rtl else "Reading"): c["detail"],
                                }
                                for c in _fp["checks"]
                            ])
                            st.dataframe(_p_tbl, use_container_width=True, hide_index=True)

                            _memo_html = generate_investment_memo_html(
                                ticker_input, info, forensic, moat, valuations,
                                currency_sym=cs(), lang=st.session_state.language
                            )
                            st.download_button(
                                label="📄 " + ("הורד דו״ח אנליסט Moatlyx (HTML — ניתן להדפיס ל-PDF)" if is_rtl else "Download Moatlyx Investment Memo (HTML / Print-to-PDF)"),
                                data=_memo_html.encode("utf-8"),
                                file_name=f"Moatlyx_{ticker_input}_Investment_Memo.html",
                                mime="text/html",
                                key=f"btn_dl_memo_{ticker_input}",
                                use_container_width=True,
                            )
                    except Exception:
                        pass


                    # --- Quick Actions Expander ---

                    quick_actions_title = "⚡ פעולות מהירות (הוספה למעקב / תיק השקעות)" if st.session_state.language == "he" else "⚡ Quick Actions (Add to Watchlist / Portfolio)"
                    with st.expander(quick_actions_title, expanded=False):
                        col_qa_wl, col_qa_port = st.columns(2)
                    
                        with col_qa_wl:
                            if "watchlists" in st.session_state and st.session_state.watchlists:
                                wl_options = []
                                for wl_name, wl_sections in st.session_state.watchlists.items():
                                    for section in wl_sections:
                                        wl_options.append((wl_name, section["title"]))
                                if wl_options:
                                    select_wl_lbl = "הוסף לרשימת מעקב:" if st.session_state.language == "he" else "Add to Watchlist:"
                                    selected_wl_opt = st.selectbox(
                                        select_wl_lbl,
                                        options=wl_options,
                                        format_func=lambda x: f"{x[0]} ➡️ {x[1]}",
                                        key="quick_add_watchlist_selector"
                                    )
                                    if st.button("➕ " + ("הוסף למעקב" if st.session_state.language == "he" else "Add to Watchlist"), key="quick_add_wl_btn", use_container_width=True):
                                        target_wl, target_sec = selected_wl_opt
                                        for section in st.session_state.watchlists[target_wl]:
                                            if section["title"] == target_sec:
                                                ticker_exists = any(ticker_input in s["tickers"] for s in st.session_state.watchlists[target_wl])
                                                if not ticker_exists:
                                                    section["tickers"].append(ticker_input)
                                                    save_watchlists(st.session_state.watchlists)
                                                    st.success(f"{ticker_input} added to {target_wl} ({target_sec})!")
                                                    st.rerun()
                                                else:
                                                    st.warning(f"{ticker_input} is already in {target_wl}!")
                                                
                        with col_qa_port:
                            if "portfolio_dict" in st.session_state and st.session_state.portfolio_dict:
                                port_options = list(st.session_state.portfolio_dict.keys())
                                if port_options:
                                    select_port_lbl = "הוסף לתיק השקעות:" if st.session_state.language == "he" else "Add to Portfolio:"
                                    selected_port_opt = st.selectbox(
                                        select_port_lbl,
                                        options=port_options,
                                        key="quick_add_portfolio_selector"
                                    )
                                    if st.button("💼 " + ("הוסף לתיק" if st.session_state.language == "he" else "Add to Portfolio"), key="quick_add_port_btn", use_container_width=True):
                                        import random
                                        exists_in_port = any(pos.get("symbol") == ticker_input for pos in st.session_state.portfolio_dict[selected_port_opt])
                                        if not exists_in_port:
                                            st.session_state.portfolio_dict[selected_port_opt].append({
                                                "id": f"{pd.Timestamp.now().timestamp()}_{random.random()}",
                                                "symbol": ticker_input,
                                                "currency": "USD" if not ticker_input.endswith(".TA") else "ILS",
                                                "buys": [{"p": 0.0, "q": 0.0}],
                                                "sells": [],
                                                "currentPrice": 0.0,
                                                "prevClosePrice": 0.0,
                                                "locked": False
                                            })
                                            save_portfolio(st.session_state.portfolio_dict)
                                            st.success(f"{ticker_input} added to Portfolio '{selected_port_opt}'!")
                                            st.rerun()
                                        else:
                                            st.warning(f"{ticker_input} is already in Portfolio '{selected_port_opt}'!")

                    with st.expander(tr("company_description")):
                        st.write(summary)
                    # --- 2. Lazy-Loaded Tabs (only the active tab executes — ~85% faster!) ---
                    _dash_tab_map = {
                        "tab1": tr("price_market_trend"),
                        "tab2": tr("financial_statements"),
                        "tab3": tr("financial_health_check"),
                        "tab4": tr("valuation_consensus"),
                        "tab5": tr("time_machine_backtest"),
                        "tab6": tr("news_market_sentiment"),
                        "tab7": get_label("💰 Dividends"),
                        "tab8": tr("insider_ownership_tab"),
                        "tab9": get_label("🔮 Projections"),
                    }
                    _valid_dash_tabs = list(_dash_tab_map.keys())
                    if "dashboard_active_tab" not in st.session_state or st.session_state["dashboard_active_tab"] not in _valid_dash_tabs:
                        _saved_t = st.session_state.get("_saved_dash_tab", "tab1")
                        st.session_state["dashboard_active_tab"] = _saved_t if _saved_t in _valid_dash_tabs else "tab1"

                    def _on_dash_tab_change():
                        st.session_state._saved_dash_tab = st.session_state.dashboard_active_tab
                        _sync_query_params()

                    st.markdown('<div id="mlx-dash-tabs-anchor" style="height:1px;margin:0;padding:0;"></div>', unsafe_allow_html=True)
                    with st.container(key="mlx_dash_tabs"):
                        _active_dash_tab = st.radio(
                            "Dashboard Section",
                            options=_valid_dash_tabs,
                            format_func=lambda k: _dash_tab_map[k],
                            horizontal=True,
                            key="dashboard_active_tab",
                            on_change=_on_dash_tab_change,
                            label_visibility="collapsed",
                        )
                    st.session_state._saved_dash_tab = _active_dash_tab
                    st.markdown("<hr style='margin: 6px 0 14px 0; border-color: rgba(148,163,184,0.16);'/>", unsafe_allow_html=True)

                    # Fixed Dashboard section slot: switching between ANY of the 9 sections atomically unmounts old tab DOM
                    # via keyed container, prefetches that section's data WHILE skeleton is displayed, and keeps scroll anchored
                    # at the tab bar (never yanking the user back above Company Header / Economic Moat!).
                    _dash_section_slot = st.empty()
                    _prev_dash_sec_key = str(st.session_state.get("_rendered_dash_section_key") or "")
                    _dash_sec_key = view_key("Dashboard", ticker_input, _active_dash_tab)
                    _sec_transitioned = begin_slot_transition(
                        _dash_section_slot,
                        "_rendered_dash_section_key",
                        _dash_sec_key,
                        _dash_tab_map[_active_dash_tab],
                        include_header=False,
                        scroll=False,
                    )
                    if _sec_transitioned and _prev_dash_sec_key.startswith(f"Dashboard|{str(ticker_input).strip().upper()}|"):
                        scroll_to_anchor_once(_dash_sec_key, "mlx-dash-tabs-anchor", slot=_scroll_slot, top_offset_px=64)
                    if _sec_transitioned:
                        try:
                            if _active_dash_tab == "tab1":
                                fetch_earnings_surprise_data(ticker_input)
                            elif _active_dash_tab == "tab6":
                                _r_sec = info.get("sector", "")
                                _r_ind = info.get("industry", "")
                                if (_r_ind and _r_ind in INDUSTRY_ETF_MAP) or (_r_sec and _r_sec in SECTOR_ETF_MAP):
                                    get_sector_sentiment_data(ticker_input, _r_sec, _r_ind)
                                fetch_stock_news(ticker_input, limit=16)
                            elif _active_dash_tab == "tab8":
                                _fetch_openinsider_transactions(ticker_input)
                        except Exception:
                            pass

                    with slot_container(_dash_section_slot, slot_container_key("mlx_sec", ticker_input, _active_dash_tab)):
                        # ==========================================
                        # TAB 1: PRICE & MARKET TREND
                        # ==========================================
                        if _active_dash_tab == "tab1":
                            st.subheader(tr("stock_price_perf"))
                            price_period = st.radio(tr("select_chart_period"), [tr("price_period_1y"), tr("price_period_2y"), tr("price_period_5y"), tr("price_period_10y")],
                                                    horizontal=True, key="price_period_selector")

                            if price_period == tr("price_period_1y"):
                                history_slice = history.tail(252)
                            elif price_period == tr("price_period_2y"):
                                history_slice = history.tail(504)
                            elif price_period == tr("price_period_5y"):
                                history_slice = history.tail(1260)
                            else:
                                history_slice = history

                            st.markdown("##### " + tr("technical_analysis"))

                            # Compute technical consensus
                            gauge_val, rec, rsi_val, sma_50, sma_200, curr_pr = calculate_technical_consensus(history_slice)

                            # Keep indicator toggles ABOVE the 2-column chart+gauge row so Price Chart & Gauge align at identical Y=0!
                            col_chk1, col_chk2, col_chk3, _chk_sp = st.columns([1.4, 1.5, 1.8, 3.3], vertical_alignment="center")
                            chk_rsi = col_chk1.checkbox(tr("show_rsi"), value=False, key="chk_rsi")
                            chk_macd = col_chk2.checkbox(tr("show_macd"), value=False, key="chk_macd")
                            chk_boll = col_chk3.checkbox(tr("show_bollinger"), value=False, key="chk_boll")

                            col_chart, col_gauge = st.columns([7, 3], vertical_alignment="top")

                            with col_chart:
                                fig_price = create_stock_price_chart(history_slice, ticker_input, show_bollinger=chk_boll)
                                if fig_price:
                                    st.plotly_chart(fig_price, use_container_width=True)

                                if chk_rsi:
                                    fig_rsi = create_rsi_chart(history_slice)
                                    if fig_rsi:
                                        st.plotly_chart(fig_rsi, use_container_width=True)

                                if chk_macd:
                                    fig_macd = create_macd_chart(history_slice)
                                    if fig_macd:
                                        st.plotly_chart(fig_macd, use_container_width=True)

                                fig_vol = create_volume_chart(history_slice)
                                if fig_vol:
                                    st.plotly_chart(fig_vol, use_container_width=True)
                    
                            with col_gauge:
                                fig_gauge = create_technical_gauge(gauge_val, rec)
                                if fig_gauge:
                                    st.plotly_chart(fig_gauge, use_container_width=True)
                            
                                # Detail card for technical indicators
                                st.markdown(f"""
                        <div style="background-color: #131722; border: 1px solid #2a2e39; border-radius: 8px; padding: 15px; font-size: 13px; font-family: 'Outfit', 'Rubik', sans-serif;">
                            <div style="display: flex; justify-content: space-between; margin-bottom: 8px; border-bottom: 1px solid #2a2e39; padding-bottom: 4px;">
                                <span style="color: #848e9c; font-weight: 500;">RSI (14):</span>
                                <span style="font-weight: bold; color: {'#089981' if rsi_val < 30 else ('#f23645' if rsi_val > 70 else '#ffffff')}">{rsi_val:.2f}</span>
                            </div>
                            <div style="display: flex; justify-content: space-between; margin-bottom: 8px; border-bottom: 1px solid #2a2e39; padding-bottom: 4px;">
                                <span style="color: #848e9c; font-weight: 500;">SMA (50):</span>
                                <span style="font-weight: bold; color: {'#089981' if curr_pr > sma_50 else '#f23645'}">{cs()}{sma_50:.2f}</span>
                            </div>
                            <div style="display: flex; justify-content: space-between; padding-bottom: 4px;">
                                <span style="color: #848e9c; font-weight: 500;">SMA (200):</span>
                                <span style="font-weight: bold; color: {'#089981' if curr_pr > sma_200 else '#f23645'}">{cs()}{sma_200:.2f}</span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                            st.markdown("---")
                            _is_he = st.session_state.language == "he"
                            _has_pe_t1 = ('Estimated P/E' in history_slice.columns and not history_slice['Estimated P/E'].dropna().empty)
                            _mcpe_h1, _mcpe_h2 = st.columns([2, 1], vertical_alignment="center")
                            _mcpe_h1.subheader(tr("market_cap_pe_history"))
                            _use_median = False
                            if _has_pe_t1:
                                _use_median = _mcpe_h2.checkbox(
                                    "חציון (Median) במקום ממוצע" if _is_he else "Use Median instead of Average",
                                    value=False,
                                    key="pe_use_median",
                                    help=("החציון עמיד יותר מפני תנועות מחיר קיצוניות (outliers)."
                                          if _is_he else
                                          "Median is more robust than mean when the stock had extreme price moves."),
                                )

                            col_p1, col_p2 = st.columns(2, vertical_alignment="top")

                            fig_mcap = create_line_chart(history_slice['Market Cap (T)'], tr("market_cap_history"),
                                                         tr("trillions_usd"))
                            if fig_mcap:
                                col_p1.plotly_chart(fig_mcap, use_container_width=True)

                            if _has_pe_t1:
                                _pe_slice_s = history_slice['Estimated P/E'].dropna()
                                _pe_slice_pos = _pe_slice_s[(_pe_slice_s > 0) & (_pe_slice_s <= 200)]
                                _pe_slice_ref_s = _pe_slice_pos if not _pe_slice_pos.empty else _pe_slice_s
                                fig_pe = create_line_chart(
                                    history_slice['Estimated P/E'],
                                    tr("est_pe_ratio_history"),
                                    tr("pe_ratio")
                                )
                                if fig_pe:
                                    if _use_median:
                                        _slice_ref_pe = round(float(_pe_slice_ref_s.median()), 2)
                                        _ref_label    = ("חציון תקופה: {avg:.1f}x" if _is_he else "Period Median: {avg:.1f}x").format(avg=_slice_ref_pe)
                                        _ref_color    = "#f0b90b"
                                    else:
                                        _slice_ref_pe = round(float(_pe_slice_ref_s.mean()), 2)
                                        _ref_label    = tr("period_average").format(avg=_slice_ref_pe)
                                        _ref_color    = "red"
                                    fig_pe.add_hline(
                                        y=_slice_ref_pe,
                                        line_dash="dash",
                                        line_color=_ref_color,
                                        annotation_text=_ref_label,
                                        annotation_position="top left"
                                    )
                                    col_p2.plotly_chart(fig_pe, use_container_width=True)
                                    # Info note when EPS is negative
                                    if trailing_eps < 0:
                                        col_p2.caption(
                                            "⚠️ רווחים שליליים — מכפיל P/E שלילי מוצג" if _is_he
                                            else "⚠️ Negative earnings — displaying negative P/E ratio"
                                        )
                            else:
                                col_p2.info(tr("pe_ratio_unavailable"))

                            # ── FEATURE 3A: 10-YEAR HISTORICAL VALUATION PRICE BANDS (FASTGRAPHS / PETER LYNCH) ──
                            st.markdown("---")
                            _is_he_t1 = (st.session_state.language == "he")
                            st.subheader(
                                "📈 רצועות שווי היסטוריות ל-10 שנים (Valuation Price Bands — FastGraphs)"
                                if _is_he_t1
                                else "📈 10-Year Historical Valuation Price Bands (FastGraphs / Peter Lynch)"
                            )
                            _band_metric = st.radio(
                                "בחר מכפיל לרצועות השווי:" if _is_he_t1 else "Select Valuation Band Metric:",
                                options=["P/E", "P/FCF", "P/S"],
                                horizontal=True,
                                key="t1_val_band_metric",
                            )
                            fig_bands, band_stats = create_valuation_bands_chart(
                                history=history,
                                df_fin_a=df_fin_a, df_fin_q=df_fin_q,
                                df_cf_a=df_cf_a, df_cf_q=df_cf_q,
                                hist_shares=hist_shares_series,
                                info=info,
                                ticker_symbol=ticker_input,
                                band_metric=_band_metric,
                                currency_sym=cs(),
                                fx_fin_to_trade=fx_fin_to_trade,
                                fx_series=fx_series,
                                fin_curr=fin_curr,
                                trade_curr=trade_curr,
                                lang=st.session_state.language,
                            )
                            if fig_bands and band_stats:
                                _b_col = band_stats["status_color"]
                                _b_st = band_stats["status_he"] if _is_he_t1 else band_stats["status_en"]
                                st.markdown(
                                    f'<div style="background:#1c2030;border:1px solid #2a2e39;border-left:4px solid {_b_col};'
                                    f'border-radius:8px;padding:10px 16px;margin-bottom:12px;font-size:13px;color:#d1d4dc;">'
                                    f'<span style="background:{_b_col};color:#fff;font-weight:800;font-size:11px;padding:3px 9px;border-radius:5px;">{_b_st}</span> &nbsp;|&nbsp; '
                                    f'{"מכפיל נוכחי" if _is_he_t1 else "Current"} {_band_metric}: <b>{band_stats["current_multiple"]:.1f}x</b> &nbsp;|&nbsp; '
                                    f'{"חציון 10 שנים" if _is_he_t1 else "10Y Median"}: <b>{band_stats["median_multiple"]:.1f}x</b> &nbsp;|&nbsp; '
                                    f'{"אחוזון היסטורי" if _is_he_t1 else "10Y Percentile"}: <b>{band_stats["percentile"]:.0f}%</b> &nbsp;|&nbsp; '
                                    f'{"מחיר לפי חציון היסטורי" if _is_he_t1 else "Implied Fair Price @ Median"}: <b>{cs()}{band_stats["fair_price_at_median"]:,.2f}</b>'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )
                                st.plotly_chart(fig_bands, use_container_width=True)
                            else:
                                render_empty_state(
                                    "10-Year Valuation Price Bands" if not _is_he_t1 else "רצועות שווי היסטוריות (10 שנים)",
                                    f"Insufficient positive {band_metric} history to compute historical valuation bands for {ticker_input}."
                                    if not _is_he_t1
                                    else f"אין מספיק היסטוריה חיובית של {band_metric} לחישוב רצועות שווי עבור {ticker_input}.",
                                    lang=st.session_state.language,
                                    hint="Try switching to P/S (Sales) for early-stage or negative-earnings companies." if not _is_he_t1 else "נסה לעבור למכפיל P/S (מכירות) עבור חברות בצמיחה.",
                                )

                            # ── FEATURE 3B: EARNINGS SURPRISE & POST-EARNINGS 1-DAY REACTION TRACKER ──
                            st.markdown("---")
                            st.subheader(
                                "🎯 מעקב הפתעות רווחים (Earnings Surprise) ותגובת המניה לאחר דוח"
                                if _is_he_t1
                                else "🎯 Earnings Surprise & Post-Earnings Reaction Tracker"
                            )
                            try:
                                df_surp, next_earn = fetch_earnings_surprise_data(ticker_input)
                            except Exception as _surp_exc:
                                df_surp, next_earn = pd.DataFrame(), {}
                                render_error_state(
                                    "Earnings Surprise Tracker" if not _is_he_t1 else "מעקב הפתעות רווחים",
                                    str(_surp_exc),
                                    retry_key=f"retry_surp_{ticker_input}",
                                    lang=st.session_state.language,
                                )
                            if next_earn.get("date"):
                                _d_u = next_earn.get("days_until")
                                _est_s = f" | {'צפי EPS' if _is_he_t1 else 'Consensus EPS'}: <b>{cs()}{next_earn['eps_estimate']:.2f}</b>" if next_earn.get("eps_estimate") is not None else ""
                                st.markdown(
                                    f'<div style="background:#152038;border:1px solid #2962ff60;border-left:4px solid #2962ff;'
                                    f'border-radius:8px;padding:10px 16px;margin-bottom:12px;font-size:13px;color:#e2e8f0;">'
                                    f'📅 <strong>{"מועד הדוח הרבעוני הבא" if _is_he_t1 else "Next Earnings Date"}:</strong> '
                                    f'<b style="color:#60a5fa;">{next_earn["date"]}</b> '
                                    f'({f"בעוד {_d_u} ימים" if _is_he_t1 else f"in {_d_u} days"}){_est_s}'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )
                            fig_surp, df_surp_enr, surp_sum = create_earnings_surprise_chart(
                                df_surp, history, ticker_input, currency_sym=cs(), lang=st.session_state.language
                            )
                            if fig_surp and surp_sum:
                                _n_q_surp = int(surp_sum.get("total", len(df_surp_enr)))
                                if _n_q_surp == 1 and df_surp_enr is not None and not df_surp_enr.empty:
                                    _q0 = df_surp_enr.iloc[0]
                                    _q0_lbl = _q0.get("Quarter", "")
                                    _q0_rep = _q0.get("Report Date", "")
                                    st.info(
                                        f"ℹ️ **רבעון מדווח אחרון בלבד (Latest Quarter Only — Cal. {_q0_lbl}, דווח ב-{_q0_rep}):** "
                                        f"פיד האנליסטים בענן חושף כרגע את הרבעון המדווח האחרון בלבד (ללא היסטוריית 8 רבעונים)."
                                        if _is_he_t1
                                        else f"ℹ️ **Latest Quarter Only (Cal. {_q0_lbl}, reported {_q0_rep}):** "
                                             f"Live cloud consensus feed currently returns only the latest completed quarter for {ticker_input} (multi-quarter consensus history is unavailable from cloud feed). Period basis: Calendar Quarter."
                                    )
                                else:
                                    _surp_src = next_earn.get("source") or "Market Feeds"
                                    st.caption(
                                        f"📅 Period basis: **Calendar Quarter** with official report dates ({_n_q_surp} completed past quarters) · Source: **{_surp_src}**."
                                        if not _is_he_t1
                                        else f"📅 בסיס תקופה: **רבעון קלנדרי** עם תאריכי דיווח רשמיים ({_n_q_surp} רבעוני עבר שהסתיימו) · מקור: **{_surp_src}**."
                                    )
                                es1, es2, es3, es4 = st.columns(4)
                                es1.metric("אחוז עקיפת תחזיות (Beat Rate)" if _is_he_t1 else "Beat Rate", f"{surp_sum['beat_rate']:.0f}%", f"{surp_sum['beats']}/{surp_sum['total']} Qtrs")
                                es2.metric("הפתעת EPS ממוצעת" if _is_he_t1 else "Avg EPS Surprise", f"{surp_sum['avg_surprise']:+.1f}%")
                                es3.metric("תגובת מניה ממוצעת (1D)" if _is_he_t1 else "Avg 1D Reaction", f"{surp_sum['avg_post_move']:+.1f}%" if surp_sum.get("avg_post_move") is not None else "N/A")
                                es4.metric("תנודתיות ממוצעת בדוח (±1D)" if _is_he_t1 else "Avg Earnings Move (±1D)", f"±{surp_sum['avg_abs_move']:.1f}%" if surp_sum.get("avg_abs_move") is not None else "N/A")
                                st.plotly_chart(fig_surp, use_container_width=True)
                            else:
                                render_empty_state(
                                    "Earnings Surprise History" if not _is_he_t1 else "היסטוריית הפתעות רווחים (EPS)",
                                    f"No completed-quarter analyst EPS consensus vs actual history is currently available from market feeds for {ticker_input}."
                                    if not _is_he_t1
                                    else f"לא נמצאה היסטוריית צפי אנליסטים מול EPS בפועל עבור רבעונים שהסתיימו בטיקר {ticker_input}.",
                                    lang=st.session_state.language,
                                    hint="Upcoming earnings dates are still shown above when announced by the company." if not _is_he_t1 else "מועד הדוח הבא עדיין מוצג למעלה כאשר החברה מפרסמת אותו.",
                                )

                        # ==========================================
                        # TAB 2: FINANCIAL STATEMENTS
                        # ==========================================
                        elif _active_dash_tab == "tab2":
                            st.subheader(tr("income_statement_metrics"))

                            # --- TIMEFRAME SELECTOR + 2-TO-10 YEARS DRAGGABLE SLIDER ---
                            col_tf1, col_tf2 = st.columns([1, 2], vertical_alignment="center")
                            with col_tf1:
                                timeframe_choice = st.radio(
                                    tr("select_data_timeframe"),
                                    (tr("timeframe_annual"), tr("timeframe_quarterly")),
                                    horizontal=True,
                                    key="timeframe_choice_tab2"
                                )
                            with col_tf2:
                                _slider_lbl = (
                                    "📅 בחר טווח שנים להצגה (גרור לבחירה בין 2 ל-10 שנים אחורה)"
                                    if st.session_state.language == "he"
                                    else "📅 Select Years to Display (Drag between 2 and 10 years)"
                                )
                                selected_years_tab2 = st.slider(
                                    _slider_lbl,
                                    min_value=2,
                                    max_value=10,
                                    value=10,
                                    step=1,
                                    key="tab2_years_slider"
                                )

                            is_quarterly = (timeframe_choice == tr("timeframe_quarterly"))
                            _p_meta_t2 = info.get("_partial_year_meta") if info else None
                            _has_partial_yr = bool(_p_meta_t2 and _p_meta_t2.get("year") is not None and 0 < _p_meta_t2.get("n_quarters", 0) < 4)
                            forecast_eoy_chk = False
                            if _has_partial_yr:
                                _p_yr_chk = _p_meta_t2["year"]
                                _rem_q_cnt = 4 - int(_p_meta_t2["n_quarters"])
                                _chk_lbl = (
                                    f"🔮 חזה את {_rem_q_cnt} הרבעונים שנותרו עד סוף שנת {_p_yr_chk} (תחזית שנה מלאה Est. לכל הגרפים — בשנתי וברבעוני)"
                                    if st.session_state.language == "he"
                                    else f"🔮 Forecast Remaining {_rem_q_cnt} Quarter(s) to End of {_p_yr_chk} (Full-Year Est. across Annual & Quarterly Charts)"
                                )
                                forecast_eoy_chk = st.checkbox(
                                    _chk_lbl,
                                    value=False,
                                    key=f"tab2_forecast_eoy_{ticker_input}",
                                )

                            _src_fin_a, _src_bs_a, _src_cf_a = df_fin_a, df_bs_a, df_cf_a
                            _src_fin_q, _src_bs_q, _src_cf_q = df_fin_q, df_bs_q, df_cf_q
                            _est_qs_list = []
                            _est_rev_yoy = None
                            if forecast_eoy_chk and _has_partial_yr:
                                (
                                    _src_fin_a, _src_bs_a, _src_cf_a,
                                    _src_fin_q, _src_bs_q, _src_cf_q,
                                    _est_qs_list, _est_rev_yoy,
                                ) = _build_year_end_forecast_dfs(
                                    df_fin_a, df_bs_a, df_cf_a,
                                    df_fin_q, df_bs_q, df_cf_q,
                                    _p_meta_t2,
                                )

                            max_slice = selected_years_tab2 * 4 if is_quarterly else selected_years_tab2
                            df_fin = (_src_fin_q.tail(max_slice) if _src_fin_q is not None and not _src_fin_q.empty else _src_fin_q) if is_quarterly else (_src_fin_a.tail(max_slice) if _src_fin_a is not None and not _src_fin_a.empty else _src_fin_a)
                            df_bs = (_src_bs_q.tail(max_slice) if _src_bs_q is not None and not _src_bs_q.empty else _src_bs_q) if is_quarterly else (_src_bs_a.tail(max_slice) if _src_bs_a is not None and not _src_bs_a.empty else _src_bs_a)
                            df_cf = (_src_cf_q.tail(max_slice) if _src_cf_q is not None and not _src_cf_q.empty else _src_cf_q) if is_quarterly else (_src_cf_a.tail(max_slice) if _src_cf_a is not None and not _src_cf_a.empty else _src_cf_a)
                            _tab2_fin_curr = _norm_currency_code(info.get("_financial_currency") or info.get("financialCurrency") or "USD")
                            df_fin = _convert_statement_df_to_usd(df_fin, _tab2_fin_curr, is_quarterly=is_quarterly)
                            df_bs = _convert_statement_df_to_usd(df_bs, _tab2_fin_curr, is_quarterly=is_quarterly)
                            df_cf = _convert_statement_df_to_usd(df_cf, _tab2_fin_curr, is_quarterly=is_quarterly)
                            _t2_ctx = df_fin.attrs.get("currency_context") if (df_fin is not None and isinstance(df_fin.attrs.get("currency_context"), StatementCurrencyContext)) else None
                            _tab2_display_curr = _t2_ctx.display_currency if _t2_ctx else ("USD" if _tab2_fin_curr == "USD" else _tab2_fin_curr)
                            _tab2_display_sym = currency_symbol_for(_tab2_display_curr)
                            st.session_state["tab2_display_currency"] = _tab2_display_curr

                            _p_ytd_label = None
                            _p_est_label = None
                            if _has_partial_yr:
                                _p_yr = _p_meta_t2.get("year")
                                _p_nq = _p_meta_t2.get("n_quarters", 0)
                                if forecast_eoy_chk and _est_qs_list:
                                    if not is_quarterly:
                                        _p_est_label = f"{_p_yr} (Est.)"
                                        for _df_name in ("df_fin", "df_bs", "df_cf"):
                                            _d = locals().get(_df_name)
                                            if _d is not None and not _d.empty and _p_yr in _d.index:
                                                _d = _d.copy()
                                                _d.index = [_p_est_label if idx == _p_yr else idx for idx in _d.index]
                                                if _df_name == "df_fin":
                                                    df_fin = _d
                                                elif _df_name == "df_bs":
                                                    df_bs = _d
                                                else:
                                                    df_cf = _d
                                    else:
                                        _est_set = set(_est_qs_list)
                                        for _df_name in ("df_fin", "df_bs", "df_cf"):
                                            _d = locals().get(_df_name)
                                            if _d is not None and not _d.empty:
                                                _d = _d.copy()
                                                _d.index = [f"{idx} (Est)" if str(idx) in _est_set else idx for idx in _d.index]
                                                if _df_name == "df_fin":
                                                    df_fin = _d
                                                elif _df_name == "df_bs":
                                                    df_bs = _d
                                                else:
                                                    df_cf = _d
                                elif not is_quarterly:
                                    _p_ytd_label = f"{_p_yr} ({_p_nq}Q YTD)"
                                    for _df_name in ("df_fin", "df_bs", "df_cf"):
                                        _d = locals().get(_df_name)
                                        if _d is not None and not _d.empty and _p_yr in _d.index:
                                            _d = _d.copy()
                                            _d.index = [_p_ytd_label if idx == _p_yr else idx for idx in _d.index]
                                            if _df_name == "df_fin":
                                                df_fin = _d
                                            elif _df_name == "df_bs":
                                                df_bs = _d
                                            else:
                                                df_cf = _d

                            _t2_yr_slot = st.empty()
                            _t2_tf_tag = "q" if is_quarterly else "a"
                            _t2_tf_lbl = "Quarterly" if is_quarterly else "Annual"
                            _t2_yr_key = view_key("FinStmt", ticker_input, f"{_t2_tf_tag}_{selected_years_tab2}_{int(forecast_eoy_chk)}")
                            begin_slot_transition(
                                _t2_yr_slot,
                                "_rendered_t2_key",
                                _t2_yr_key,
                                f"{ticker_input} ({selected_years_tab2}Y {_t2_tf_lbl})",
                                include_header=False,
                                scroll=False,
                            )
                            with slot_container(_t2_yr_slot, slot_container_key("mlx_t2", ticker_input, _t2_tf_tag, selected_years_tab2, int(forecast_eoy_chk))):
                                change_label = tr("qoq_change") if is_quarterly else tr("yoy_change")
                                x_label = tr("quarter") if is_quarterly else tr("year")
                                time_prefix = tr("timeframe_quarterly").split()[0] if is_quarterly else tr("timeframe_annual").split()[0]

                                # ── Data coverage & ONE derived currency banner (Stage 3 P0-2) ──
                                _single_curr_banner = format_currency_banner(_t2_ctx, lang=st.session_state.language) if _t2_ctx else ""
                                if _single_curr_banner:
                                    st.markdown(
                                        f'<div style="background:#162233;border:1px solid #2962ff66;border-left:4px solid #2962ff;'
                                        f'border-radius:6px;padding:8px 14px;margin-bottom:10px;font-size:12px;color:#e2e8f0;">'
                                        f'{_single_curr_banner}</div>',
                                        unsafe_allow_html=True,
                                    )
                                if df_fin is not None and not df_fin.empty:
                                    n_periods = len(df_fin)
                                    _yr_min, _yr_max = str(df_fin.index[0]), str(df_fin.index[-1])
                                    if is_quarterly:
                                        coverage_note = (
                                            f"Showing {n_periods} quarters ({_yr_min} – {_yr_max} | {selected_years_tab2} Years Selected)"
                                            if st.session_state.language == "en"
                                            else f"מציג {n_periods} רבעונים ({_yr_min} – {_yr_max} | נבחרו {selected_years_tab2} שנים אחורה)"
                                        )
                                    else:
                                        coverage_note = (
                                            f"Showing {n_periods} years ({_yr_min} – {_yr_max} | {selected_years_tab2} Years Selected)"
                                            if st.session_state.language == "en"
                                            else f"מציג {n_periods} שנים ({_yr_min} – {_yr_max} | נבחרו {selected_years_tab2} שנים אחורה)"
                                        )
                                    st.markdown(
                                        f'<div style="background:#1a2035;border:1px solid #2a2e39;border-left:3px solid #2962ff;'
                                        f'border-radius:6px;padding:8px 14px;margin-bottom:12px;font-size:12px;color:#848e9c;">'
                                        f'📅 <strong style="color:#d1d4dc;">{coverage_note}</strong> &#x2014; '
                                        f'{"Source: SEC EDGAR (10-K / 10-Q), Yahoo Finance & International Filings" if st.session_state.language == "en" else "מקור: SEC EDGAR (10-K / 10-Q), Yahoo Finance והשלמת דוחות בינלאומיים"}'
                                        f'</div>',
                                        unsafe_allow_html=True
                                    )
                                    if forecast_eoy_chk and _est_qs_list and _p_meta_t2:
                                        _act_span = f"{_p_meta_t2['quarters'][0]}–{_p_meta_t2['quarters'][-1]}" if len(_p_meta_t2.get('quarters', [])) > 1 else _p_meta_t2['quarters'][0]
                                        _est_span = ", ".join(_est_qs_list)
                                        _yoy_txt = (
                                            f" &nbsp;|&nbsp; {'צפי צמיחת הכנסות שנתית' if st.session_state.language == 'he' else 'Est. Full-Year Rev Growth'}: <strong style='color:#10b981;'>{_est_rev_yoy:+.1f}%</strong>"
                                            if _est_rev_yoy is not None else ""
                                        )
                                        _fc_msg = (
                                            f"🔮 <strong>מצב תחזית שנה מלאה ({_p_meta_t2['year']} Est.)</strong>: מבוסס על <strong>{_p_meta_t2['n_quarters']} רבעונים בפועל</strong> ({_act_span}) + <strong>חיזוי עונתי לרבעונים שנותרו</strong> ({_est_span}) לפי קצב הצמיחה השנה (YTD YoY).{_yoy_txt}"
                                            if st.session_state.language == "he"
                                            else f"🔮 <strong>Full-Year Forecast Mode ({_p_meta_t2['year']} Est.)</strong>: Combining <strong>{_p_meta_t2['n_quarters']} actual quarters</strong> ({_act_span}) + <strong>seasonal forecast</strong> for remaining quarter(s) ({_est_span}) using YTD YoY growth.{_yoy_txt}"
                                        )
                                        st.markdown(
                                            f'<div style="background:#1c1b36;border:1px solid #6366f180;border-left:4px solid #8b5cf6;'
                                            f'border-radius:6px;padding:8px 14px;margin-bottom:12px;font-size:12px;color:#e2e8f0;">'
                                            f'{_fc_msg}</div>',
                                            unsafe_allow_html=True
                                        )
                                    elif _p_ytd_label and _p_meta_t2:
                                        _q_span = f"{_p_meta_t2['quarters'][0]}–{_p_meta_t2['quarters'][-1]}" if len(_p_meta_t2.get('quarters', [])) > 1 else _p_meta_t2['quarters'][0]
                                        _ytd_msg = (
                                            f"📌 <strong>{_p_ytd_label}</strong>: שנת {_p_meta_t2['year']} טרם הסתיימה — מוצגת סכימה מצטברת של <strong>{_p_meta_t2['n_quarters']} רבעונים</strong> שדווחו עד כה ({_q_span}). נתוני מאזן משקפים את הרבעון האחרון שדווח."
                                            if st.session_state.language == "he"
                                            else f"📌 <strong>{_p_ytd_label}</strong>: {_p_meta_t2['year']} is still in progress — showing cumulative sum of <strong>{_p_meta_t2['n_quarters']} reported quarters</strong> so far ({_q_span}). Balance sheet reflects the latest reported quarter."
                                        )
                                        st.markdown(
                                            f'<div style="background:#1f2437;border:1px solid #2a2e39;border-left:3px solid #f0b90b;'
                                            f'border-radius:6px;padding:7px 14px;margin-bottom:12px;font-size:12px;color:#d1d4dc;">'
                                            f'{_ytd_msg}</div>',
                                            unsafe_allow_html=True
                                        )

                                if df_fin is not None and not df_fin.empty:
                                    earnings_choice = st.radio(
                                        tr("select_earnings_metric"),
                                        ("Net Income (Bottom Line)", "Operating Income / EBIT"),
                                        horizontal=True,
                                        key="earnings_metric_choice"
                                    )
                                    # Translate option for logic/display
                                    earnings_choice_translated = tr("net_income_bottom_line") if earnings_choice == "Net Income (Bottom Line)" else tr("operating_income_ebit")

                                    col_f1, col_f2 = st.columns(2)

                                    rev_col = 'Total Revenue' if 'Total Revenue' in df_fin.columns else 'Operating Revenue'
                                    if rev_col in df_fin.columns:
                                        rev_title = tr("quarterly_revenue") if is_quarterly else tr("annual_revenue")
                                        fig_rev = create_combo_chart(df_fin, rev_col, rev_title, "#2ca02c",
                                                                     change_label, x_label)
                                        if fig_rev:
                                            col_f1.plotly_chart(fig_rev, use_container_width=True)

                                    # ── Gross Profit chart ─────────────────────────────
                                    gross_col = 'Gross Profit' if 'Gross Profit' in df_fin.columns else None
                                    if gross_col:
                                        gp_title = ("Quarterly Gross Profit" if is_quarterly else "Annual Gross Profit") if st.session_state.language == "en" else ("רווח גולמי רבעוני" if is_quarterly else "רווח גולמי שנתי")
                                        fig_gp = create_combo_chart(df_fin, gross_col, gp_title, "#00b09b",
                                                                     change_label, x_label)
                                        if fig_gp:
                                            col_f2.plotly_chart(fig_gp, use_container_width=True)
                                    else:
                                        # Fall back: show earnings chart in col_f2
                                        pass

                                    earn_target_col = None
                                    if earnings_choice == "Net Income (Bottom Line)":
                                        earn_target_col = 'Net Income' if 'Net Income' in df_fin.columns else None
                                    else:
                                        if 'Operating Income' in df_fin.columns:
                                            earn_target_col = 'Operating Income'
                                        elif 'EBIT' in df_fin.columns:
                                            earn_target_col = 'EBIT'

                                    col_f3, col_f4 = st.columns(2)
                                    if earn_target_col and earn_target_col in df_fin.columns:
                                        earn_title = (tr("quarterly_earnings") if is_quarterly else tr("annual_earnings")).format(metric=earnings_choice_translated)
                                        fig_net = create_combo_chart(df_fin, earn_target_col,
                                                                     earn_title, "#1f77b4",
                                                                     change_label, x_label)
                                        if fig_net:
                                            col_f3.plotly_chart(fig_net, use_container_width=True)
                                    else:
                                        col_f3.warning(
                                            tr("data_unavailable").format(metric=earnings_choice_translated, timeframe=time_prefix))

                                    # ── Cost of Revenue chart ──────────────────────────
                                    cor_col = 'Cost Of Revenue' if 'Cost Of Revenue' in df_fin.columns else (
                                        'Cost of Revenue' if 'Cost of Revenue' in df_fin.columns else None)
                                    if cor_col:
                                        cor_title = ("Cost of Revenue" if st.session_state.language == "en" else "עלות ההכנסות") + (" (Quarterly)" if is_quarterly else " (Annual)")
                                        fig_cor = create_combo_chart(df_fin, cor_col, cor_title, "#ff7043",
                                                                     change_label, x_label)
                                        if fig_cor:
                                            col_f4.plotly_chart(fig_cor, use_container_width=True)

                                    # ── FEATURE 1: INTERACTIVE SANKEY INCOME STATEMENT (APP ECONOMY INSIGHTS STYLE) ──
                                    st.markdown("---")
                                    _is_he_t2 = (st.session_state.language == "he")
                                    st.subheader(
                                        "🌊 תרשים זרימת הכנסות ורווחים (Sankey Income Statement)"
                                        if _is_he_t2
                                        else "🌊 Interactive Sankey Income Statement (Revenue → Net Income Flow)"
                                    )
                                    _sankey_periods = list(df_fin.index)[::-1]
                                    if _sankey_periods:
                                        _sk_col1, _ = st.columns([1.4, 3])
                                        _sel_sk_p = _sk_col1.selectbox(
                                            "בחר תקופה לתרשים הזרימה (10 שנים / YTD):" if _is_he_t2 else "Select Period for Sankey Flow (10Y / YTD):",
                                            options=_sankey_periods,
                                            index=0,
                                            key=f"sankey_period_{ticker_input}_{'q' if is_quarterly else 'a'}",
                                        )
                                        _sankey_slot = st.empty()
                                        _sk_key = view_key("Sankey", ticker_input, f"{'q' if is_quarterly else 'a'}_{_sel_sk_p}")
                                        begin_slot_transition(
                                            _sankey_slot,
                                            "_rendered_sankey_key",
                                            _sk_key,
                                            f"{ticker_input} Sankey ({_sel_sk_p})",
                                            include_header=False,
                                            scroll=False,
                                        )
                                        fig_sankey = create_sankey_income_statement(
                                            df_fin, _sel_sk_p, ticker_symbol=ticker_input, currency_sym=_tab2_display_sym, lang=st.session_state.language
                                        )
                                        with slot_container(_sankey_slot, slot_container_key("mlx_sk", ticker_input, "q" if is_quarterly else "a", _sel_sk_p)):
                                            # Compact numeric Revenue -> Gross Profit -> Op. Income -> Net Income flow strip (crystal clear on 360px phones!)
                                            try:
                                                _sk_row = df_fin.loc[_sel_sk_p]
                                                _sk_rev = pd.to_numeric(_sk_row.get("Total Revenue", _sk_row.get("Operating Revenue")), errors="coerce")
                                                _sk_gp = pd.to_numeric(_sk_row.get("Gross Profit"), errors="coerce")
                                                _sk_op = pd.to_numeric(_sk_row.get("Operating Income", _sk_row.get("EBIT")), errors="coerce")
                                                _sk_ni = pd.to_numeric(_sk_row.get("Net Income"), errors="coerce")
                                                if pd.notna(_sk_rev) and float(_sk_rev) > 0:
                                                    _rv_f = float(_sk_rev)
                                                    def _sk_tile(lbl_t, val_v, col_t):
                                                        if pd.isna(val_v):
                                                            return ""
                                                        vf = float(val_v)
                                                        pct_r = (vf / _rv_f) * 100.0
                                                        return (
                                                            f'<div style="background:#131722;border:1px solid #2a2e39;border-top:2px solid {col_t};'
                                                            f'border-radius:8px;padding:8px 10px;">'
                                                            f'<div style="font-size:11.5px;color:#b8c4d4;font-weight:600;">{lbl_t}</div>'
                                                            f'<div style="font-size:16px;font-weight:800;color:#ffffff;">{fmt_money(vf, _tab2_display_curr)}</div>'
                                                            f'<div style="font-size:11.5px;color:{col_t};font-weight:700;">{pct_r:.1f}% {"מהכנסות" if _is_he_t2 else "of Rev"}</div>'
                                                            f'</div>'
                                                        )
                                                    _sk_tiles_html = "".join([
                                                        _sk_tile("הכנסות" if _is_he_t2 else "Revenue", _sk_rev, "#2962ff"),
                                                        _sk_tile("רווח גולמי" if _is_he_t2 else "Gross Profit", _sk_gp, "#089981"),
                                                        _sk_tile("רווח תפעולי" if _is_he_t2 else "Op. Income", _sk_op, "#10b981"),
                                                        _sk_tile("רווח נקי" if _is_he_t2 else "Net Income", _sk_ni, "#00d4aa"),
                                                    ])
                                                    if _sk_tiles_html:
                                                        st.markdown(
                                                            f'<div class="mlx-sankey-summary" style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin-bottom:10px;">'
                                                            f'{_sk_tiles_html}</div>',
                                                            unsafe_allow_html=True,
                                                        )
                                            except Exception:
                                                pass
                                            if fig_sankey:
                                                st.plotly_chart(fig_sankey, use_container_width=True)
                                            else:
                                                _sk_warn = st.session_state.pop("_sankey_sanity_warning", None)
                                                render_empty_state(
                                                    "Sankey Income Statement" if not _is_he_t2 else "תרשים זרימה (Sankey)",
                                                    _sk_warn or ("Revenue / profit line items are incomplete for this period." if not _is_he_t2 else "רכיבי הכנסות/רווח חסרים לתקופה זו."),
                                                    lang=st.session_state.language,
                                                )
                                        commit_slot_key("_rendered_sankey_key", _sk_key)

                                    st.markdown("---")
                                    # --- Margin Charts (Gross + Net/Op side by side) ---
                                    col_mg1, col_mg2 = st.columns(2)

                                    # Gross Margin % (derive GP = Revenue - COGS for any period where GP is missing so range aligns with 2026!)
                                    _cor_col_gm = 'Cost Of Revenue' if 'Cost Of Revenue' in df_fin.columns else (
                                        'Cost of Revenue' if 'Cost of Revenue' in df_fin.columns else None
                                    )
                                    if rev_col and rev_col in df_fin.columns and (gross_col or _cor_col_gm):
                                        gm_df = pd.DataFrame(index=df_fin.index)
                                        gm_df[rev_col] = pd.to_numeric(df_fin[rev_col], errors="coerce")
                                        if gross_col and gross_col in df_fin.columns:
                                            gm_df["_gp"] = pd.to_numeric(df_fin[gross_col], errors="coerce")
                                        else:
                                            gm_df["_gp"] = np.nan
                                        if _cor_col_gm and _cor_col_gm in df_fin.columns:
                                            _cor_s = pd.to_numeric(df_fin[_cor_col_gm], errors="coerce").abs()
                                            gm_df["_gp"] = gm_df["_gp"].fillna(gm_df[rev_col] - _cor_s)
                                        gm_df = gm_df.dropna()
                                        gm_df = gm_df[gm_df[rev_col] != 0]
                                        if not gm_df.empty:
                                            gm_df['Gross Margin (%)'] = (gm_df['_gp'] / gm_df[rev_col]) * 100
                                            gm_x = [str(idx) for idx in gm_df.index]
                                            fig_gm = go.Figure()
                                            fig_gm.add_trace(go.Scatter(
                                                x=gm_x,
                                                y=gm_df['Gross Margin (%)'],
                                                mode='lines+markers+text',
                                                name='Gross Margin %',
                                                text=gm_df['Gross Margin (%)'].round(1).astype(str) + '%',
                                                textposition='top center',
                                                line=dict(color='#00b09b', width=3),
                                                marker=dict(size=8, color='#00b09b'),
                                                fill='tozeroy',
                                                fillcolor='rgba(0,176,155,0.1)',
                                                cliponaxis=False
                                            ))
                                            x_pad = 0.5
                                            fig_gm.update_layout(
                                                title=f"<b>{'Gross Margin %' if st.session_state.language == 'en' else 'מרווח גולמי %'} ({time_prefix})</b>",
                                                xaxis=dict(title=x_label, type='category', categoryorder='array', categoryarray=gm_x, range=[-x_pad, len(gm_df) - 1 + x_pad]),
                                                yaxis=dict(title='%', ticksuffix='%'),
                                                hovermode="x unified", margin=dict(t=40, b=20)
                                            )
                                            fig_gm = apply_tradingview_plotly_style(fig_gm)
                                            col_mg1.plotly_chart(fig_gm, use_container_width=True)
                                            if str(gm_df.index[-1]) != str(df_fin.index[-1]):
                                                col_mg1.caption(
                                                    f"ℹ️ Gross Margin ends at {gm_df.index[-1]} ({df_fin.index[-1]} Cost of Revenue not yet reported separately)."
                                                    if st.session_state.language == "en"
                                                    else f"ℹ️ מרווח גולמי מסתיים ב-{gm_df.index[-1]} (עלות ההכנסות ל-{df_fin.index[-1]} טרם דווחה בנפרד)."
                                                )

                                    # Net / Operating Profit Margin %
                                    if rev_col and earn_target_col and rev_col in df_fin.columns and earn_target_col in df_fin.columns:
                                        margin_df = df_fin[[rev_col, earn_target_col]].copy().dropna()
                                        margin_df = margin_df[margin_df[rev_col] != 0]
                                        if not margin_df.empty:
                                            margin_df['Margin (%)'] = (margin_df[earn_target_col] / margin_df[rev_col]) * 100
                                            mg_x = [str(idx) for idx in margin_df.index]
                                            fig_margin = go.Figure()
                                            fig_margin.add_trace(go.Scatter(
                                                x=mg_x,
                                                y=margin_df['Margin (%)'],
                                                mode='lines+markers+text',
                                                name=tr("profit_margin"),
                                                text=margin_df['Margin (%)'].round(2).astype(str) + '%',
                                                textposition='top center',
                                                line=dict(color='#d62728', width=3),
                                                marker=dict(size=8, color='#d62728'),
                                                fill='tozeroy',
                                                fillcolor='rgba(214, 39, 40, 0.1)',
                                                cliponaxis=False
                                            ))
                                            x_padding = 0.5
                                            x_max_index = len(margin_df) - 1
                                            fig_margin.update_layout(
                                                title=f"<b>{tr('profit_margin')} ({time_prefix})</b> ({earnings_choice_translated} / {tr('revenue')})",
                                                xaxis=dict(title=x_label, type='category', categoryorder='array', categoryarray=mg_x, range=[-x_padding, x_max_index + x_padding]),
                                                yaxis=dict(title=tr("percentage"), ticksuffix='%'),
                                                hovermode="x unified", margin=dict(t=40, b=20)
                                            )
                                            fig_margin = apply_tradingview_plotly_style(fig_margin)
                                            col_mg2.plotly_chart(fig_margin, use_container_width=True)

                                else:
                                    st.warning(tr("income_statement_unavailable").format(timeframe=time_prefix))

                                st.markdown("---")
                                st.subheader(tr("eps_title"))

                                eps_col = 'Diluted EPS' if 'Diluted EPS' in df_fin.columns else (
                                    'Basic EPS' if 'Basic EPS' in df_fin.columns else None)

                                if eps_col and not df_fin[eps_col].dropna().empty:
                                    eps_col_translated = tr("diluted_eps") if eps_col == 'Diluted EPS' else tr("basic_eps")
                                    eps_title = (tr("quarterly_eps") if is_quarterly else tr("annual_eps")).format(metric=eps_col_translated)
                                    fig_eps = create_combo_chart(
                                        df_fin,
                                        eps_col,
                                        eps_title,
                                        "#FF9F36",
                                        change_label,
                                        x_label,
                                        value_label=tr("eps_usd"),
                                        y_title=tr("usd_sign"),
                                        divisor=1.0
                                    )
                                    if fig_eps:
                                        st.plotly_chart(fig_eps, use_container_width=True)
                                else:
                                    st.info(tr("eps_unavailable").format(timeframe=time_prefix))

                                st.markdown("---")
                                st.subheader(tr("share_count_title"))

                                share_col = 'Diluted Average Shares' if 'Diluted Average Shares' in df_fin.columns else (
                                    'Basic Average Shares' if 'Basic Average Shares' in df_fin.columns else None)

                                if share_col and not df_fin[share_col].dropna().empty:
                                    shares_title = tr("quarterly_shares_outstanding") if is_quarterly else tr("annual_shares_outstanding")
                                    fig_shares = create_combo_chart(
                                        df_fin,
                                        share_col,
                                        shares_title,
                                        "#E377C2",
                                        change_label,
                                        x_label,
                                        value_label=tr("shares_billions"),
                                        y_title=tr("billions")
                                    )
                                    if fig_shares:
                                        st.plotly_chart(fig_shares, use_container_width=True)

                                    historical_shares = df_fin[share_col].dropna()
                                    if len(historical_shares) > 1:
                                        latest_shares = float(historical_shares.iloc[-1])
                                        oldest_shares = float(historical_shares.iloc[0])
                                        _step_pcts = (historical_shares.pct_change().dropna() * 100.0)
                                        _, _sh_step_filt = _filter_series_sanity(_step_pcts, "shares_change_pct", context=f"{ticker_input}:shares")
                                        _cum_pct = ((latest_shares - oldest_shares) / oldest_shares * 100.0) if oldest_shares > 0 else None
                                        _cum_ok, _cum_reason = _sanity_check("shares_total_change_pct", _cum_pct, context=f"{ticker_input}:shares_cum")
                                        if _sh_step_filt > 0 or _cum_ok is None:
                                            st.info(
                                                "ℹ️ נתוני כמות המניות ההיסטוריים כוללים קפיצת יחידות/פיצול/ADR חשודה — התראת דילול/רכישה עצמית מצטברת סוננה (N/A — suspected data error)."
                                                if st.session_state.language == "he"
                                                else "ℹ️ Share count history contains a suspected unit/split/ADR-scale anomaly — cumulative buyback/dilution alert suppressed (N/A — suspected data error)."
                                            )
                                        elif latest_shares < oldest_shares:
                                            st.success(
                                                tr("buyback_alert").format(pct=((oldest_shares - latest_shares) / oldest_shares) * 100))
                                        elif latest_shares > oldest_shares:
                                            st.warning(
                                                tr("dilution_alert").format(pct=((latest_shares - oldest_shares) / oldest_shares) * 100))
                                else:
                                    st.info(tr("share_count_unavailable").format(timeframe=time_prefix))

                                st.markdown("---")

                                st.subheader(tr("cash_flow_metrics"))
                                if df_cf is not None and not df_cf.empty:
                                    col_cf1, col_cf2 = st.columns(2)

                                    fcf_col = 'Free Cash Flow'
                                    if fcf_col in df_cf.columns:
                                        fcf_title = tr("quarterly_fcf") if is_quarterly else tr("annual_fcf")
                                        fig_fcf = create_combo_chart(df_cf, fcf_col, fcf_title,
                                                                     "#00CC96", change_label, x_label)
                                        if fig_fcf:
                                            col_cf1.plotly_chart(fig_fcf, use_container_width=True)

                                    ocf_col = 'Operating Cash Flow'
                                    if ocf_col in df_cf.columns:
                                        ocf_title = tr("quarterly_ocf") if is_quarterly else tr("annual_ocf")
                                        fig_ocf = create_combo_chart(df_cf, ocf_col, ocf_title,
                                                                     "#AB63FA", change_label, x_label)
                                        if fig_ocf:
                                            col_cf2.plotly_chart(fig_ocf, use_container_width=True)
                                else:
                                    st.warning(tr("cash_flow_unavailable").format(timeframe=time_prefix))

                                st.markdown("---")
                                st.subheader(tr("balance_sheet_metrics"))
                                if df_bs is not None and not df_bs.empty:
                                    col_b1, col_b2 = st.columns(2)
                                    if 'Total Assets' in df_bs.columns:
                                        fig_assets = create_combo_chart(df_bs, 'Total Assets', f"{time_prefix} - {tr('total_assets')}", "#9467bd",
                                                                        change_label, x_label)
                                        if fig_assets:
                                            col_b1.plotly_chart(fig_assets, use_container_width=True)

                                    liab_col = 'Total Liabilities Net Minority Interest' if 'Total Liabilities Net Minority Interest' in df_bs.columns else 'Total Liabilities'
                                    if liab_col in df_bs.columns:
                                        fig_liab = create_combo_chart(df_bs, liab_col, f"{time_prefix} - {tr('total_liabilities')}", "#d62728", change_label,
                                                                      x_label)
                                        if fig_liab:
                                            col_b2.plotly_chart(fig_liab, use_container_width=True)

                                    col_b3, col_b4 = st.columns(2)
                                    if 'Total Debt' in df_bs.columns:
                                        fig_debt = create_combo_chart(df_bs, 'Total Debt', f"{time_prefix} - {tr('total_debt')}", "#8c564b", change_label,
                                                                      x_label)
                                        if fig_debt:
                                            col_b3.plotly_chart(fig_debt, use_container_width=True)

                                    cash_col = 'Cash And Cash Equivalents'
                                    if cash_col in df_bs.columns:
                                        fig_cash = create_combo_chart(df_bs, cash_col, f"{time_prefix} - {tr('cash_on_hand')}", "#17becf", change_label,
                                                                      x_label)
                                        if fig_cash:
                                            col_b4.plotly_chart(fig_cash, use_container_width=True)

                                    # --- NEW: Leverage Ratios (Liabilities & Debt vs Assets) ---
                                    st.markdown("---")
                                    st.subheader(tr("asset_financing_leverage"))

                                    assets_col = 'Total Assets'
                                    debt_col = 'Total Debt'

                                    if assets_col in df_bs.columns:
                                        lev_df = pd.DataFrame(index=df_bs.index)
                                        lev_x = [str(idx) for idx in lev_df.index]
                                        has_lev_data = False
                                        fig_lev = go.Figure()

                                        if liab_col in df_bs.columns:
                                            lev_df['Liabilities to Assets (%)'] = (df_bs[liab_col] / df_bs[assets_col]) * 100
                                            fig_lev.add_trace(go.Scatter(
                                                x=lev_x,
                                                y=lev_df['Liabilities to Assets (%)'],
                                                mode='lines+markers+text',
                                                name=tr("total_liab_assets"),
                                                text=lev_df['Liabilities to Assets (%)'].round(1).astype(str) + '%',
                                                textposition='top center',
                                                line=dict(color='#d62728', width=3),
                                                marker=dict(size=8),
                                                cliponaxis=False
                                            ))
                                            has_lev_data = True

                                        if debt_col in df_bs.columns:
                                            lev_df['Debt to Assets (%)'] = (df_bs[debt_col] / df_bs[assets_col]) * 100
                                            fig_lev.add_trace(go.Scatter(
                                                x=lev_x,
                                                y=lev_df['Debt to Assets (%)'],
                                                mode='lines+markers+text',
                                                name=tr("total_debt_assets"),
                                                text=lev_df['Debt to Assets (%)'].round(1).astype(str) + '%',
                                                textposition='bottom center',
                                                line=dict(color='#8c564b', width=3, dash='dash'),
                                                marker=dict(size=8),
                                                cliponaxis=False
                                            ))
                                            has_lev_data = True

                                        if has_lev_data:
                                            x_padding = 0.5
                                            x_max_index = len(lev_df) - 1

                                            fig_lev.update_layout(
                                                title=f"<b>{tr('leverage_ratios_title')} ({time_prefix})</b>",
                                                xaxis=dict(
                                                    title=x_label,
                                                    type='category',
                                                    categoryorder='array',
                                                    categoryarray=lev_x,
                                                    range=[-x_padding, x_max_index + x_padding]
                                                ),
                                                yaxis=dict(title=tr("percentage"), ticksuffix='%'),
                                                hovermode="x unified",
                                                margin=dict(t=40, b=20),
                                                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                                            )
                                            st.plotly_chart(fig_lev, use_container_width=True)
                                        else:
                                            st.info(tr("leverage_data_incomplete").format(timeframe=time_prefix))

                                else:
                                    st.warning(tr("balance_sheet_unavailable").format(timeframe=time_prefix))

                                st.markdown("---")
                                st.write(f"### {get_label('Export Financial Data')}")
                                col_export1, col_export2, col_export3 = st.columns(3)
                    
                                if df_fin is not None and not df_fin.empty:
                                    csv_is = df_fin.to_csv()
                                    col_export1.download_button(
                                        label=f"📥 {get_label('Download Income Statement')} (CSV)",
                                        data=csv_is,
                                        file_name=f"{ticker_input}_income_statement.csv",
                                        mime="text/csv",
                                        key=f"btn_dl_is_{ticker_input}"
                                    )
                                if df_bs is not None and not df_bs.empty:
                                    csv_bs = df_bs.to_csv()
                                    col_export2.download_button(
                                        label=f"📥 {get_label('Download Balance Sheet')} (CSV)",
                                        data=csv_bs,
                                        file_name=f"{ticker_input}_balance_sheet.csv",
                                        mime="text/csv",
                                        key=f"btn_dl_bs_{ticker_input}"
                                    )
                                if df_cf is not None and not df_cf.empty:
                                    csv_cf = df_cf.to_csv()
                                    col_export3.download_button(
                                        label=f"📥 {get_label('Download Cash Flow')} (CSV)",
                                        data=csv_cf,
                                        file_name=f"{ticker_input}_cash_flow.csv",
                                        mime="text/csv",
                                        key=f"btn_dl_cf_{ticker_input}"
                                    )
                            commit_slot_key("_rendered_t2_key", _t2_yr_key)

                        # ==========================================
                        # TAB 3: FINANCIAL HEALTH CHECK
                        # ==========================================
                        elif _active_dash_tab == "tab3":
                            st.subheader(tr("solvency_profitability_metrics"))
                            st.markdown(tr("solvency_explanation"))

                            h_col1, h_col2, h_col3 = st.columns(3)

                            cr_val = info.get('currentRatio')
                            cr_str, cr_status, cr_desc = check_ratio(cr_val, "current_ratio")
                            h_col1.markdown(render_ratio_card(tr("current_ratio"), cr_str, cr_status, cr_desc),
                                            unsafe_allow_html=True)

                            de_val = info.get('debtToEquity')
                            de_str, de_status, de_desc = check_ratio(de_val, "debt_to_equity")
                            h_col2.markdown(render_ratio_card(tr("debt_to_equity"), de_str, de_status, de_desc),
                                            unsafe_allow_html=True)

                            roe_val = info.get('returnOnEquity')
                            roe_str, roe_status, roe_desc = check_ratio(roe_val, "roe")
                            h_col3.markdown(render_ratio_card(tr("roe"), roe_str, roe_status, roe_desc),
                                            unsafe_allow_html=True)

                            h_col4, h_col5, h_col6 = st.columns(3)

                            roa_val = info.get('returnOnAssets')
                            roa_str, roa_status, roa_desc = check_ratio(roa_val, "roa")
                            h_col4.markdown(render_ratio_card(tr("roa"), roa_str, roa_status, roa_desc),
                                            unsafe_allow_html=True)

                            gm_val = info.get('grossMargins')
                            gm_str, gm_status, gm_desc = check_ratio(gm_val, "gross_margin")
                            h_col5.markdown(render_ratio_card(tr("gross_margin"), gm_str, gm_status, gm_desc),
                                            unsafe_allow_html=True)

                            om_val = info.get('operatingMargins')
                            om_str, om_status, om_desc = check_ratio(om_val, "operating_margin")
                            h_col6.markdown(render_ratio_card(tr("operating_margin"), om_str, om_status, om_desc),
                                            unsafe_allow_html=True)

                            st.markdown("---")
                            with st.expander("📈 " + get_label("Historical Financial Ratios (10-Year Table)")):
                                years_in_both = sorted(list(set(df_fin_a.index).intersection(set(df_bs_a.index))), reverse=True)
                                if years_in_both:
                                    ratios_rows = []
                                    for yr in years_in_both:
                                        row_bs = df_bs_a.loc[yr]
                                        row_fin = df_fin_a.loc[yr]
                                
                                        ca = row_bs.get('Total Current Assets', None)
                                        cl = row_bs.get('Total Current Liabilities', None)
                                        curr_ratio = f"{ca / cl:.2f}x" if (ca and cl and cl > 0 and not pd.isna(ca) and not pd.isna(cl)) else 'N/A'
                                
                                        debt = row_bs.get('Total Debt', None)
                                        eq = row_bs.get('Stockholders Equity', None)
                                        de_ratio = f"{debt / eq:.2f}x" if (debt and eq and eq > 0 and not pd.isna(debt) and not pd.isna(eq)) else 'N/A'
                                
                                        rev = row_fin.get('Total Revenue', row_fin.get('Operating Revenue', 0))
                                        gp = row_fin.get('Gross Profit', None)
                                        op_inc = row_fin.get('Operating Income', None)
                                        ni = row_fin.get('Net Income', None)
                                
                                        gross_m = f"{(gp / rev) * 100:.2f}%" if (gp and rev and rev > 0 and not pd.isna(gp) and not pd.isna(rev)) else 'N/A'
                                        op_m = f"{(op_inc / rev) * 100:.2f}%" if (op_inc and rev and rev > 0 and not pd.isna(op_inc) and not pd.isna(rev)) else 'N/A'
                                        net_m = f"{(ni / rev) * 100:.2f}%" if (ni and rev and rev > 0 and not pd.isna(ni) and not pd.isna(rev)) else 'N/A'
                                
                                        roe = f"{(ni / eq) * 100:.2f}%" if (ni and eq and eq > 0 and not pd.isna(ni) and not pd.isna(eq)) else 'N/A'
                                
                                        ratios_rows.append({
                                            get_label("Year"): yr,
                                            tr("current_ratio"): curr_ratio,
                                            tr("debt_to_equity"): de_ratio,
                                            tr("gross_margin"): gross_m,
                                            tr("operating_margin"): op_m,
                                            get_label("Net Margin"): net_m,
                                            tr("roe"): roe
                                        })
                                    st.table(pd.DataFrame(ratios_rows))
                                else:
                                    st.info(tr("data_not_available_short"))

                        # ==========================================
                        # TAB 4: VALUATION CONSENSUS
                        # ==========================================
                        elif _active_dash_tab == "tab4":
                            st.subheader(tr("analyst_targets"))
                            target_mean = info.get('targetMeanPrice', 0)
                            target_high = info.get('targetHighPrice', 0)
                            target_low = info.get('targetLowPrice', 0)
                            analyst_count = info.get('numberOfAnalystOpinions', 0)
                            recommendation = info.get('recommendationKey', 'N/A').replace('_', ' ').title()
                            recommendation_translated = get_label(recommendation)

                            if target_mean > 0 and current_price > 0:
                                upside_mean = ((target_mean - current_price) / current_price) * 100
                                upside_high = ((target_high - current_price) / current_price) * 100
                                upside_low = ((target_low - current_price) / current_price) * 100

                                metric_col1, metric_col2, metric_col3, metric_col4, metric_col5 = st.columns(5)
                                metric_col1.metric(tr("current_price"), f"{cs()}{current_price:.2f}")
                                metric_col2.metric(tr("mean_target"), f"{cs()}{target_mean:.2f}", f"{upside_mean:.2f}%")
                                metric_col3.metric(tr("high_target"), f"{cs()}{target_high:.2f}", f"{upside_high:.2f}%")
                                metric_col4.metric(tr("low_target"), f"{cs()}{target_low:.2f}", f"{upside_low:.2f}%")
                                metric_col5.metric(tr("consensus"), recommendation_translated, f"{analyst_count} {tr('analysts')}", delta_color="off")
                            else:
                                st.info(tr("analyst_targets_unavailable"))

                            if peg_ratio:
                                st.info(tr("peg_ratio_indicator").format(peg_ratio=fmt_num(peg_ratio, 2)))

                            # --- Analyst Recommendation Trend (Stacked Bar Chart — 4 Months) ---
                            rec_df = None
                            if isinstance(info.get("_yf_rec_trend"), list) and info["_yf_rec_trend"]:
                                rec_df = pd.DataFrame(info["_yf_rec_trend"])
                            if rec_df is None or rec_df.empty:
                                rec_df = _fetch_stockanalysis_rec_trend(ticker_input)
                            if (rec_df is None or rec_df.empty) and not IS_CLOUD_MODE:
                                try:
                                    ticker_obj = yf.Ticker(ticker_input)
                                    rec_df = ticker_obj.recommendations
                                except Exception:
                                    rec_df = None
                            if (rec_df is None or rec_df.empty) and isinstance(info.get("_tv_rec_counts"), dict):
                                rec_df = pd.DataFrame([info["_tv_rec_counts"]])

                            if rec_df is not None and not rec_df.empty:
                                st.markdown("---")
                                _rec_title = tr("analyst_recommendation_trend")
                                if len(rec_df) == 1:
                                    _rec_title = "מגמת המלצות אנליסטים (חודש נוכחי)" if st.session_state.language == "he" else "Analyst Recommendation Consensus (Current Month)"
                                st.subheader(_rec_title)
                        
                                cols_needed = ['strongBuy', 'buy', 'hold', 'sell', 'strongSell']
                                if all(c in rec_df.columns for c in cols_needed):
                                    chart_rec = rec_df.copy()
                            
                                    period_map_en = {"0m": "Current Month", "-1m": "1 Month Ago", "-2m": "2 Months Ago", "-3m": "3 Months Ago"}
                                    period_map_he = {"0m": "חודש נוכחי", "-1m": "לפני חודש", "-2m": "לפני חודשיים", "-3m": "לפני 3 חודשים"}
                            
                                    p_map = period_map_he if st.session_state.language == "he" else period_map_en
                                    chart_rec['PeriodName'] = chart_rec['period'].map(p_map).fillna(chart_rec['period'])
                            
                                    # Explicit breakdown summary above chart so even 1-month or all-Buy consensus is transparent (never an unlabeled green block!)
                                    _lat_rec = chart_rec.iloc[0]
                                    _sb_n = int(_lat_rec.get('strongBuy', 0) or 0)
                                    _b_n  = int(_lat_rec.get('buy', 0) or 0)
                                    _h_n  = int(_lat_rec.get('hold', 0) or 0)
                                    _s_n  = int(_lat_rec.get('sell', 0) or 0)
                                    _ss_n = int(_lat_rec.get('strongSell', 0) or 0)
                                    _tot_an = _sb_n + _b_n + _h_n + _s_n + _ss_n
                                    st.caption(
                                        f"📋 Latest Period ({_lat_rec['PeriodName']} · {_tot_an} Analysts): "
                                        f"🟢 Strong Buy: **{_sb_n}** · Buy: **{_b_n}** · "
                                        f"🟡 Hold: **{_h_n}** · 🟠 Sell: **{_s_n}** · 🔴 Strong Sell: **{_ss_n}**"
                                    )

                                    fig_rec = go.Figure()
                                    _rec_series = [
                                        ("strongBuy",  tr("strong_buy"),  "#059669"),
                                        ("buy",        tr("buy"),         "#34D399"),
                                        ("hold",       tr("hold"),        "#F59E0B"),
                                        ("sell",       tr("sell"),        "#FB923C"),
                                        ("strongSell", tr("strong_sell"), "#EF4444"),
                                    ]
                                    for _rk, _rlbl, _rcol in _rec_series:
                                        _yvals = [int(v or 0) for v in chart_rec[_rk].tolist()]
                                        _txts = [f"{_rlbl}: {v}" if v > 0 else "" for v in _yvals]
                                        fig_rec.add_trace(go.Bar(
                                            x=chart_rec['PeriodName'],
                                            y=_yvals,
                                            name=_rlbl,
                                            marker_color=_rcol,
                                            text=_txts,
                                            textposition="inside",
                                            insidetextanchor="middle",
                                            textfont=dict(color="#ffffff", size=11),
                                        ))

                                    fig_rec.update_layout(
                                        barmode='stack',
                                        showlegend=True,
                                        yaxis_title=tr("analysts_count_label"),
                                        xaxis=dict(title=tr("recommendation_period"), type="category"),
                                        margin=dict(t=40, b=20, l=40, r=40),
                                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                                    )
                                    st.plotly_chart(fig_rec, use_container_width=True)

                            st.markdown("---")
                            st.subheader(tr("growth_estimates"))
                            val_col1, val_col2, val_col3 = st.columns(3)

                            # Extract _meta early so Growth Estimates can fall back cleanly when Yahoo info is sparse/blocked on cloud
                            _ge_meta = valuations.get('_meta', {}) if isinstance(valuations, dict) else {}

                            rev_growth = info.get('revenueGrowth', None)
                            earn_growth = info.get('earningsGrowth', None)

                            # Fallback 1: Latest full-year YoY Revenue / Net Income growth from df_fin_a
                            if rev_growth is None and df_fin_a is not None and not df_fin_a.empty and 'Total Revenue' in df_fin_a.columns:
                                _r_s = pd.to_numeric(df_fin_a['Total Revenue'], errors='coerce').dropna()
                                if len(_r_s) >= 2 and _r_s.iloc[-2] > 0:
                                    rev_growth = float((_r_s.iloc[-1] - _r_s.iloc[-2]) / abs(_r_s.iloc[-2]))
                            if rev_growth is None and _ge_meta.get('rev_growth') is not None:
                                rev_growth = float(_ge_meta['rev_growth']) / 100.0

                            if earn_growth is None and df_fin_a is not None and not df_fin_a.empty:
                                for _ec in ('Diluted EPS', 'Net Income'):
                                    if _ec in df_fin_a.columns:
                                        _e_s = pd.to_numeric(df_fin_a[_ec], errors='coerce').dropna()
                                        if len(_e_s) >= 2 and _e_s.iloc[-2] > 0:
                                            earn_growth = float((_e_s.iloc[-1] - _e_s.iloc[-2]) / abs(_e_s.iloc[-2]))
                                            break
                            if earn_growth is None and _ge_meta.get('eps_growth') is not None:
                                earn_growth = float(_ge_meta['eps_growth']) / 100.0

                            eps_5y_disp = implied_5y_growth
                            if eps_5y_disp is None and _ge_meta.get('eps_growth') is not None:
                                eps_5y_disp = float(_ge_meta['eps_growth'])

                            if rev_growth is not None:
                                val_col1.metric(tr("revenue_growth_next_year"), f"{rev_growth * 100:.2f}%")
                            else:
                                val_col1.metric(tr("revenue_growth_next_year"), tr("na"))

                            if earn_growth is not None:
                                val_col2.metric(tr("earnings_growth_next_year"), f"{earn_growth * 100:.2f}%")
                            else:
                                val_col2.metric(tr("earnings_growth_next_year"), tr("na"))

                            if eps_5y_disp is not None:
                                val_col3.metric(tr("eps_growth_next_5yrs"), f"{eps_5y_disp:.2f}%")
                                st.caption(tr("growth_rate_caption"))
                                _cap_expl = format_dcf_cap_notice(eps_5y_disp, lang=st.session_state.language)
                                if _cap_expl:
                                    st.info(_cap_expl)
                            else:
                                val_col3.metric(tr("eps_growth_next_5yrs"), tr("na"))

                            st.markdown("---")
                            st.subheader(tr("multi_model_consensus"))

                            # Extract _meta and build model-only dict
                            val_meta = valuations.get('_meta', {})
                            val_models = {k: v for k, v in valuations.items() if k != '_meta'}

                            if current_price and current_price > 0 and len(val_models) >= 3:
                                # --- 9-Model Consensus Summary: Average + Median + Min/Max Range + Outlier Flagging ---
                                iv_list = [v['intrinsic_value'] for v in val_models.values()]
                                fp_list = [v.get('future_price_5y', v.get('future_price', 0)) for v in val_models.values()]

                                simple_iv   = sum(iv_list) / len(iv_list)
                                median_iv   = float(np.median(iv_list))
                                min_iv      = float(min(iv_list))
                                max_iv      = float(max(iv_list))
                                _outlier_names = [
                                    m_k for m_k, m_v in val_models.items()
                                    if median_iv > 0 and (m_v['intrinsic_value'] > median_iv * 1.8 or m_v['intrinsic_value'] < median_iv * 0.45)
                                ]
                                _spread_ratio = (max_iv / min_iv) if (min_iv > 0) else 1.0
                                weighted_iv = simple_iv
                                simple_fp   = sum(fp_list) / len(fp_list)
                                weighted_fp = simple_fp
                                margin_of_safety = compute_margin_of_safety(simple_iv, current_price) or 0.0
                                upside_pct = compute_upside_to_fair_value(simple_iv, current_price) or 0.0
                                val_years = val_meta.get('years', 5)
                                consensus_cagr = (((simple_fp / current_price) ** (1 / val_years) - 1) * 100) if (current_price > 0 and simple_fp > 0) else 0.0
                                bullish_count = sum(1 for iv in iv_list if iv >= current_price)
                                is_he_tab4 = (st.session_state.get("language", "en") == "he")

                                # WACC / model assumptions info box
                                _val_fin_curr = val_meta.get('fin_currency', 'USD') if val_meta else 'USD'
                                _val_trade_curr = val_meta.get('trade_currency', 'USD') if val_meta else 'USD'
                                _val_fin_sym = val_meta.get('fin_symbol', cs()) if val_meta else cs()
                                _val_trade_sym = val_meta.get('trade_symbol', cs()) if val_meta else cs()
                                _val_fx = val_meta.get('fx_fin_to_trade', 1.0) if val_meta else 1.0
                                if val_meta:
                                    wacc_val = val_meta.get('wacc', discount_rate)
                                    beta_val = val_meta.get('beta', 1.1)
                                    coe_val  = val_meta.get('cost_of_equity', wacc_val)
                                    eps_g_val = val_meta.get('eps_growth', growth_rate)
                                    eps_g_dcf = val_meta.get('eps_growth_dcf', eps_g_val)
                                    rev_g_val = val_meta.get('rev_growth', growth_rate)
                                    fcf_g_val = val_meta.get('fcf_growth', growth_rate)
                                    fcf_g_dcf = val_meta.get('fcf_growth_dcf', fcf_g_val)
                                    tg_val    = val_meta.get('terminal_growth', 2.5)

                                    def _fmt_cap_g(raw_v, eff_v):
                                        if eff_v is not None and raw_v > eff_v + 0.05:
                                            return f"**{raw_v:.1f}%** *(DCF Capped at {eff_v:.1f}%)*"
                                        return f"**{raw_v:.1f}%**"

                                    st.info(
                                        f"📐 **Model Assumptions** | "
                                        f"WACC: **{wacc_val:.1f}%** (β={beta_val:.2f}, CoE={coe_val:.1f}%) | "
                                        f"EPS Growth: {_fmt_cap_g(eps_g_val, eps_g_dcf)} | "
                                        f"Rev Growth: **{rev_g_val:.1f}%** | "
                                        f"FCF Growth: {_fmt_cap_g(fcf_g_val, fcf_g_dcf)} | "
                                        f"Terminal Growth (Yrs 11–20 & Perp.): **{tg_val:.1f}%** | "
                                        f"Models: **{len(val_models)}**"
                                    )
                                    if _val_fin_curr != _val_trade_curr:
                                        _iv_fin_list = [v.get('intrinsic_value_fin', v['intrinsic_value']) for v in val_models.values()]
                                        _avg_iv_fin = sum(_iv_fin_list) / len(_iv_fin_list)
                                        if is_he_tab4:
                                            st.success(
                                                f"💱 **המרת מטבע אוטומטית:** הדוחות הכספיים מדווחים ב-**{_val_fin_curr}** ← "
                                                f"כל 9 הערכות השווי חושבו ב-**{_val_fin_curr}** (ממוצע: **{_val_fin_sym}{_avg_iv_fin:,.2f}**) "
                                                f"והומרו ל-**{_val_trade_curr}** לפי שער `1 {_val_fin_curr} = {_val_fx:.5f} {_val_trade_curr}` → **{_val_trade_sym}{simple_iv:,.2f}**"
                                            )
                                        else:
                                            st.success(
                                                f"💱 **Currency Conversion:** Financial statements reported in **{_val_fin_curr}** → "
                                                f"all 9 models calculated in **{_val_fin_curr}** (avg: **{_val_fin_sym}{_avg_iv_fin:,.2f}**) "
                                                f"and converted to **{_val_trade_curr}** at `1 {_val_fin_curr} = {_val_fx:.5f} {_val_trade_curr}` → **{_val_trade_sym}{simple_iv:,.2f}**"
                                            )

                                # Main consensus metrics (canonical definitions & tooltips from metrics_registry.py)
                                upside_5y_pct = ((simple_fp - current_price) / current_price) * 100 if current_price > 0 else 0.0
                                _mos_help = METRICS["margin_of_safety"]["help_he" if is_he_tab4 else "help"]
                                _up_help = METRICS["upside_to_fair_value"]["help_he" if is_he_tab4 else "help"]
                                mc1, mc2, mc3, mc4, mc5, mc6 = st.columns(6)
                                site_val_lbl = "💎 Moatlyx Value (היום)" if is_he_tab4 else "💎 Moatlyx Value (Today)"
                                mc1.metric(site_val_lbl, f"{_val_trade_sym}{simple_iv:,.2f}", f"{upside_pct:+.1f}% Upside", help=_up_help)
                                target_5y_lbl = f"🚀 Moatlyx יעד ל-{val_years} שנים" if is_he_tab4 else f"🚀 Moatlyx {val_years}Y Target"
                                mc2.metric(target_5y_lbl, f"{_val_trade_sym}{simple_fp:,.2f}", f"{upside_5y_pct:+.1f}%")
                                mc3.metric(tr("current_market_price"), f"{_val_trade_sym}{current_price:,.2f}")
                                if simple_iv > current_price:
                                    mc4.metric(tr("consensus_margin_safety"), f"{margin_of_safety:+.2f}%", "▲ " + tr("undervalued"), help=_mos_help)
                                else:
                                    mc4.metric(tr("consensus_margin_safety"), f"{margin_of_safety:+.2f}%", "▼ " + tr("overvalued_sign"), delta_color="inverse", help=_mos_help)
                                bull_lbl = "📈 מודלים חיוביים" if is_he_tab4 else "📈 Bullish Models"
                                mc5.metric(bull_lbl, f"{bullish_count} / {len(val_models)}")
                                mc6.metric(tr("consensus_cagr"), f"{consensus_cagr:.2f}%")

                                _ext_mos_msg = describe_extreme_mos(
                                    margin_of_safety, simple_iv, current_price,
                                    currency_sym=_val_trade_sym, lang=st.session_state.language
                                )
                                if _ext_mos_msg:
                                    st.warning(_ext_mos_msg)

                                # Extreme 5Y Target / CAGR warning (e.g. PDD +641% / 49.3% CAGR exceeds 28% guardrail)
                                if consensus_cagr > PROJECTION_GROWTH_CAP_PCT or upside_5y_pct > 250.0:
                                    _ext_cagr_msg = (
                                        f"⚠️ **אזהרת יעד קיצוני ({val_years}Y Target {upside_5y_pct:+.0f}% · CAGR {consensus_cagr:.1f}%):** "
                                        f"התשואה המרומזת חורגת מתקרת השמרנות המוסדית ({PROJECTION_GROWTH_CAP_PCT:.0f}%/שנה) ומושפעת מצמיחה היסטורית חריגה. יש להתייחס לכך כתרחיש קצה עליון."
                                        if is_he_tab4
                                        else f"⚠️ **Extreme Target / CAGR Warning ({val_years}Y Target {upside_5y_pct:+.0f}% · CAGR {consensus_cagr:.1f}%):** "
                                             f"Implied compounding exceeds our {PROJECTION_GROWTH_CAP_PCT:.0f}%/yr institutional guardrail — driven by high historical growth multiples. Treat as an upper-bound scenario, not a base forecast."
                                    )
                                    st.warning(_ext_cagr_msg)

                                # Robust distribution strip: Median + Min–Max Range + Wide Dispersion / Outlier transparency
                                if _outlier_names:
                                    _out_txt = (
                                        f" &nbsp;|&nbsp; ⚠️ <b>{'חריגים (Outliers)' if is_he_tab4 else 'Outliers flagged'} ({_spread_ratio:.1f}× spread):</b> {', '.join(_outlier_names)}"
                                    )
                                elif _spread_ratio >= 2.0:
                                    _out_txt = (
                                        f" &nbsp;|&nbsp; ⚠️ <b>{'פיזור מודלים רחב' if is_he_tab4 else 'Wide Model Dispersion'} ({_spread_ratio:.1f}× Min–Max spread — {'אי-ודאות הערכה גבוהה' if is_he_tab4 else 'high valuation uncertainty'})</b>"
                                    )
                                else:
                                    _out_txt = (
                                        f" &nbsp;|&nbsp; ✅ {'טווח מודלים מכונס' if is_he_tab4 else 'Tight model consensus'} ({_spread_ratio:.1f}× spread)"
                                    )
                                _med_up = ((median_iv - current_price) / current_price * 100.0) if current_price > 0 else 0.0
                                st.markdown(
                                    f'<div style="background:#161b2d;border:1px solid #2a2e39;border-radius:8px;padding:9px 14px;margin-top:8px;font-size:12.5px;color:#cbd5e1;">'
                                    f'⚖️ <b>{"חציון 9 המודלים (Median)" if is_he_tab4 else "9-Model Median"}:</b> '
                                    f'<b style="color:#ffffff;">{_val_trade_sym}{median_iv:,.2f}</b> ({_med_up:+.1f}%) &nbsp;|&nbsp; '
                                    f'📏 <b>{"טווח (מינימום–מקסימום)" if is_he_tab4 else "Range (Min–Max)"}:</b> '
                                    f'{_val_trade_sym}{min_iv:,.2f} – {_val_trade_sym}{max_iv:,.2f}{_out_txt}'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )

                                st.markdown("---")
                                # Full-width Model Table first so ALL columns (Today IV, Upside, 5Y Target, Verdict) are 100% readable without narrow squishing!
                                _tbl_hdr_t4 = (
                                    f"📈 מודלי הערכת שווי — היום מול יעד ל-{val_years} שנים"
                                    if is_he_tab4
                                    else f"📈 Valuation Models — Today vs {val_years}Y Target"
                                )
                                st.subheader(_tbl_hdr_t4)
                                model_rows = []
                                _iv_col_lbl = f"Today IV ({_val_trade_curr})" if _val_fin_curr != _val_trade_curr else "Intrinsic Value (Today)"
                                for name, val_data in val_models.items():
                                    fv = val_data.get('future_price_5y', val_data.get('future_price', 0))
                                    iv = val_data['intrinsic_value']
                                    upside_iv = compute_upside_to_fair_value(iv, current_price) or 0.0
                                    verdict = "✅ Undervalued" if iv >= current_price else "❌ Overvalued"
                                    row_dict = {"Model": name}
                                    if _val_fin_curr != _val_trade_curr:
                                        row_dict[f"Today Native ({_val_fin_curr})"] = f"{_val_fin_sym}{val_data.get('intrinsic_value_fin', iv):,.2f}"
                                    row_dict[_iv_col_lbl] = f"{_val_trade_sym}{iv:,.2f}"
                                    row_dict["Upside to Fair Value"] = f"{'▲' if upside_iv >= 0 else '▼'}{abs(upside_iv):.1f}%"
                                    row_dict[f"{val_years}Y Target"] = f"{_val_trade_sym}{fv:,.2f}"
                                    row_dict["Verdict"] = verdict
                                    model_rows.append(row_dict)
                                avg_upside_iv = compute_upside_to_fair_value(simple_iv, current_price) or 0.0
                                avg_row_name = "⭐ Moatlyx Value (ממוצע)" if is_he_tab4 else "⭐ Moatlyx Value (Average)"
                                avg_row = {"Model": avg_row_name}
                                if _val_fin_curr != _val_trade_curr:
                                    _avg_iv_fin_tbl = sum(v.get('intrinsic_value_fin', v['intrinsic_value']) for v in val_models.values()) / len(val_models)
                                    avg_row[f"Today Native ({_val_fin_curr})"] = f"{_val_fin_sym}{_avg_iv_fin_tbl:,.2f}"
                                avg_row[_iv_col_lbl] = f"{_val_trade_sym}{simple_iv:,.2f}"
                                avg_row["Upside to Fair Value"] = f"{'▲' if avg_upside_iv >= 0 else '▼'}{abs(avg_upside_iv):.1f}%"
                                avg_row[f"{val_years}Y Target"] = f"{_val_trade_sym}{simple_fp:,.2f}"
                                avg_row["Verdict"] = "✅ Undervalued" if simple_iv >= current_price else "❌ Overvalued"
                                model_rows.append(avg_row)
                                st.dataframe(pd.DataFrame(model_rows), use_container_width=True, hide_index=True)

                                st.markdown("---")
                                chart_col, details_col = st.columns([3, 2])
                                with chart_col:
                                    fig_val = create_valuation_chart(valuations, current_price, years=val_years)
                                    if fig_val:
                                        st.plotly_chart(fig_val, use_container_width=True)

                                    fig_val_future = create_future_valuation_chart(valuations, current_price, years=val_years)
                                    if fig_val_future:
                                        st.plotly_chart(fig_val_future, use_container_width=True)

                                    # --- DCF Sensitivity Table ---
                                    with st.expander("🔢 DCF Sensitivity Analysis (Intrinsic Value)"):
                                        growth_scenarios = [-5, 0, +5]
                                        wacc_scenarios   = [-2, 0, +2]
                                        base_fcf = val_meta.get('fcf_growth', growth_rate) if val_meta else growth_rate
                                        base_wacc = val_meta.get('wacc', discount_rate) if val_meta else discount_rate
                                        base_tg   = val_meta.get('terminal_growth', 2.5) if val_meta else 2.5
                                        base_fcf_ps = [v['intrinsic_value'] for k, v in val_models.items() if 'DFCF-Terminal' in k]
                                        base_fcf_ps = base_fcf_ps[0] if base_fcf_ps else simple_iv

                                        # Recompute DCF for each scenario (convert FCF from fin_curr to trade_curr)
                                        fcf_real = None
                                        if df_cf_a is not None and not df_cf_a.empty and 'Free Cash Flow' in df_cf_a.columns:
                                            fcf_s_sens = df_cf_a['Free Cash Flow'].dropna()
                                            if not fcf_s_sens.empty and fcf_s_sens.iloc[-1] > 0:
                                                fcf_real = fcf_s_sens.iloc[-1]
                                        if not fcf_real:
                                            fcf_real = info.get('freeCashflow') or 0
                                        s_out = _get_effective_shares(info)
                                        fcf_ps_base = (fcf_real * _val_fx / s_out) if (fcf_real and fcf_real > 0) else (simple_iv * 0.05)

                                        sens_rows = []
                                        for dg in growth_scenarios:
                                            row = {'Growth Rate': f"{base_fcf + dg:.1f}%"}
                                            for dw in wacc_scenarios:
                                                g = (base_fcf + dg) / 100
                                                w = (base_wacc + dw) / 100
                                                tg_s = base_tg / 100
                                                if w <= tg_s: w = tg_s + 0.01
                                                pv = sum(fcf_ps_base * ((1 + g) ** i) / ((1 + w) ** i) for i in range(1, val_years + 1))
                                                fcf_n = fcf_ps_base * ((1 + g) ** val_years)
                                                tv = fcf_n * (1 + tg_s) / (w - tg_s)
                                                iv_s = pv + tv / ((1 + w) ** val_years)
                                                row[f"WACC {base_wacc + dw:.1f}%"] = f"{_val_trade_sym}{iv_s:.1f}"
                                            sens_rows.append(row)

                                        sens_df = pd.DataFrame(sens_rows).set_index('Growth Rate')
                                        st.caption(f"📌 Base: FCF Growth {base_fcf:.1f}%, WACC {base_wacc:.1f}%, Terminal {base_tg:.1f}%")
                                        st.dataframe(sens_df, use_container_width=True)

                                with details_col:
                                    st.markdown(f"#### {'🔍 פירוט מתודולוגיה לכל מודל' if is_he_tab4 else '🔍 Model Methodology Details'}")
                                    # Individual detail expandable per model
                                    for idx, (name, val_data) in enumerate(val_models.items(), 1):
                                        with st.expander(f"{idx}. {name}"):
                                            desc_translated = translate_text(val_data['description']) if st.session_state.get("language", "en") == "he" else val_data['description']
                                            fv = val_data.get('future_price_5y', val_data.get('future_price', 0))
                                            iv = val_data['intrinsic_value']
                                            upside = ((iv - current_price) / current_price * 100) if current_price > 0 else 0
                                            model_cagr = (((fv / current_price) ** (1 / val_years) - 1) * 100) if (current_price > 0 and fv > 0) else 0.0
                                            st.markdown(f"**Method:** {desc_translated}")
                                            st.markdown(f"**{val_years}-Year Target:** `{_val_trade_sym}{fv:.2f}`")
                                            st.markdown(f"**CAGR:** `{model_cagr:.1f}%`")
                                            st.markdown(f"**Intrinsic Value (PV):** `{_val_trade_sym}{iv:.2f}` ({'▲ Undervalued' if upside >= 0 else '▼ Overvalued'} {abs(upside):.1f}%)")

                            elif current_price and current_price > 0:
                                st.warning(tr("minimum_models_warning").format(num_models=len(val_models)))
                                for idx, (name, val_data) in enumerate(val_models.items(), 1):
                                    st.markdown("### " + tr("valuation_number").format(idx=idx, name=name))
                                    desc_translated = translate_text(val_data['description']) if st.session_state.get("language", "en") == "he" else val_data['description']
                                    st.markdown(desc_translated)
                                    st.markdown(tr("target_price_fv").format(years=5, val=val_data['future_price_5y']))
                                    future_val = val_data.get('future_price_5y', val_data.get('future_price', 0))
                                    model_cagr = (((future_val / current_price) ** (1 / 5) - 1) * 100) if (current_price > 0 and future_val > 0) else 0.0
                                    st.markdown(tr("projected_cagr").format(cagr=model_cagr))
                                    st.markdown(tr("intrinsic_value_pv").format(val=val_data['intrinsic_value']))
                            else:
                                st.warning(tr("valuation_requirements_warning"))


                        # ==========================================
                        # TAB 5: TIME MACHINE (BACKTESTING)
                        # ==========================================
                        elif _active_dash_tab == "tab5":
                            st.subheader(tr("time_machine_title"))
                            st.markdown(tr("time_machine_description"))

                            if df_fin_a is not None and not df_fin_a.empty:
                                _p_meta_t5 = info.get("_partial_year_meta") if info else None
                                _p_yr_t5 = _p_meta_t5.get("year") if (_p_meta_t5 and _p_meta_t5.get("n_quarters", 4) < 4) else None
                                available_years = sorted([y for y in df_fin_a.index.tolist() if y != _p_yr_t5], reverse=True)
                                current_year = pd.Timestamp.now().year
                                valid_years = available_years

                                if valid_years:
                                    # Default to 3 years in the past so Time Machine opens as a genuine historical backtest (not current year!)
                                    _target_def_yr = current_year - 3
                                    _def_yr_idx = 0
                                    _past_only = [y for y in valid_years if int(y) <= _target_def_yr]
                                    if _past_only:
                                        _def_yr_idx = valid_years.index(_past_only[0])
                                    elif len(valid_years) > 1:
                                        _def_yr_idx = len(valid_years) - 1
                                    selected_year = st.selectbox(tr("select_historical_year"), valid_years, index=_def_yr_idx, key=f"tm_selected_year_{ticker_input}")
                                    projection_years = st.slider(tr("select_forecast_horizon"), min_value=1, max_value=5, value=3 if int(selected_year) <= current_year - 3 else 5, step=1, key=f"backtest_horizon_{ticker_input}_{selected_year}")
                                    # Year-switch skeleton slot so changing year never shows prior year's data under new year
                                    _tm_yr_slot = st.empty()
                                    _tm_yr_key = view_key("TimeMachine", ticker_input, f"{selected_year}_{projection_years}")
                                    begin_slot_transition(
                                        _tm_yr_slot,
                                        "_rendered_tm_yr_key",
                                        _tm_yr_key,
                                        f"{ticker_input} ({selected_year} · {projection_years}Y)",
                                        include_header=False,
                                        scroll=False,
                                    )
                                    with slot_container(_tm_yr_slot, slot_container_key("mlx_tm", ticker_input, selected_year, projection_years)):
                                        if selected_year:
                                            target_year = selected_year + projection_years
                                            st.markdown(tr("running_consensus_valuation").format(year=selected_year, years=projection_years, target_year=target_year))

                                            hist_fin = df_fin_a.loc[selected_year]
                                            hist_cf = df_cf_a.loc[selected_year] if (
                                                        df_cf_a is not None and not df_cf_a.empty and selected_year in df_cf_a.index) else pd.Series()

                                            hist_price_slice = history[history.index.year <= selected_year]
                                            if not hist_price_slice.empty:
                                                hist_price = hist_price_slice['Close'].iloc[-1]
                                                hist_date = hist_price_slice.index[-1].strftime('%Y-%m-%d')

                                                st.write(tr("historical_stock_price").format(date=hist_date, price=hist_price))

                                                # --- Fetch Historical Annual Metrics ---
                                                hist_shares = hist_fin.get('Diluted Average Shares',
                                                                           hist_fin.get('Basic Average Shares', shares_out))
                                                if not hist_shares or hist_shares <= 0:
                                                    hist_shares = shares_out

                                                hist_eps = hist_fin.get('Diluted EPS', hist_fin.get('Basic EPS', 0))
                                                if pd.isna(hist_eps) or hist_eps == 0:
                                                    hist_net_income = hist_fin.get('Net Income', 0)
                                                    hist_eps = hist_net_income / hist_shares if hist_shares > 0 else 0

                                                rev_col = 'Total Revenue' if 'Total Revenue' in hist_fin else (
                                                    'Operating Revenue' if 'Operating Revenue' in hist_fin else None)
                                                hist_rev = hist_fin.get(rev_col, 0) if rev_col else 0
                                                hist_rev_per_share = hist_rev / hist_shares if hist_shares > 0 else 0

                                                fcf_col = 'Free Cash Flow'
                                                hist_fcf = hist_cf.get(fcf_col, 0) if (
                                                            not hist_cf.empty and fcf_col in hist_cf) else 0
                                                if pd.isna(hist_fcf) or hist_fcf <= 0:
                                                    hist_fcf = hist_rev * 0.10
                                                hist_fcf_per_share = hist_fcf / hist_shares if hist_shares > 0 else 0

                                                # --- Dynamic Baseline Calculations for Growth ---
                                                auto_growth_rate = 15.0
                                                past_years = [y for y in available_years if y < selected_year]
                                                lookback_years = 0
                                                if past_years:
                                                    oldest_year = min(past_years)
                                                    lookback_years = selected_year - oldest_year
                                                    past_fin = df_fin_a.loc[oldest_year]

                                                    past_eps = past_fin.get('Diluted EPS', past_fin.get('Basic EPS', 0))
                                                    if pd.isna(past_eps) or past_eps == 0:
                                                        p_shares = past_fin.get('Diluted Average Shares',
                                                                                past_fin.get('Basic Average Shares', shares_out))
                                                        p_ni = past_fin.get('Net Income', 0)
                                                        past_eps = p_ni / p_shares if (p_shares and p_shares > 0) else 0

                                                    if past_eps > 0 and hist_eps > 0 and lookback_years > 0:
                                                        auto_growth_rate = ((hist_eps / past_eps) ** (1 / lookback_years) - 1) * 100

                                                auto_growth_rate = min(max(auto_growth_rate, -20.0), 50.0)

                                                # --- OVERRIDE WITH LIVE TTM DATA IF LATEST YEAR IS SELECTED (To Match Tab 4 perfectly) ---
                                                is_latest_year = (selected_year == available_years[0])

                                                tm_trade_curr = _norm_currency_code(info.get("_trade_currency") or info.get("currency", "USD"))
                                                tm_fin_curr = _norm_currency_code(info.get("_financial_currency") or info.get("financialCurrency") or tm_trade_curr)
                                                tm_fx_fin_to_trade, tm_fx_series = get_fx_data(tm_fin_curr, tm_trade_curr)
                                                if not tm_fx_fin_to_trade or tm_fx_fin_to_trade <= 0:
                                                    tm_fx_fin_to_trade = info.get("_fx_fin_to_trade") or 1.0
                                                tm_fx_hist = tm_fx_fin_to_trade
                                                if tm_fx_series is not None and not tm_fx_series.empty:
                                                    _fx_yr = tm_fx_series[tm_fx_series.index.year <= selected_year]
                                                    if not _fx_yr.empty and float(_fx_yr.iloc[-1]) > 0:
                                                        tm_fx_hist = float(_fx_yr.iloc[-1])
                                                hist_price_fin = float(hist_price) / (tm_fx_hist if tm_fx_hist > 0 else 1.0)

                                                if is_latest_year:
                                                    hist_shares = shares_out
                                                    ttm_eps = info.get('trailingEps')
                                                    if ttm_eps:
                                                        hist_eps = float(ttm_eps) / (tm_fx_fin_to_trade if tm_fx_fin_to_trade > 0 else 1.0)

                                                    ttm_rev = info.get('totalRevenue')
                                                    if ttm_rev and shares_out > 0:
                                                        hist_rev_per_share = ttm_rev / shares_out

                                                    ttm_fcf = info.get('freeCashflow')
                                                    if ttm_fcf and shares_out > 0:
                                                        hist_fcf_per_share = ttm_fcf / shares_out

                                                hist_pe = (hist_price_fin / hist_eps) if hist_eps > 0 else 15.0
                                                hist_ps = (hist_price_fin / hist_rev_per_share) if hist_rev_per_share > 0 else 3.0
                                                hist_pfcf = (hist_price_fin / hist_fcf_per_share) if hist_fcf_per_share > 0 else 15.0

                                                default_exit_pe = min(max(avg_pe if is_latest_year else hist_pe, 10.0), 25.0)
                                                target_ps_info = hist_ps if tm_fin_curr != tm_trade_curr else info.get('priceToSalesTrailing12Months', 3.0)
                                                default_exit_ps = min(max(target_ps_info if is_latest_year else hist_ps, 0.5), 10.0)
                                    
                                                target_fcf_info = info.get('priceToFreeCashflow')
                                                if not target_fcf_info or target_fcf_info <= 0:
                                                    target_fcf_info = avg_pe if avg_pe else 18.0
                                                default_exit_pfcf = min(max(target_fcf_info if is_latest_year else hist_pfcf, 12.0),
                                                                        25.0)

                                                def_earn_g = auto_growth_rate
                                                def_rev_g = auto_growth_rate
                                                if is_latest_year:
                                                    def_earn_g = growth_rate
                                                    rg_info = info.get('revenueGrowth')
                                                    if rg_info is not None: def_rev_g = rg_info * 100

                                                st.markdown("---")
                                                if tm_fin_curr != tm_trade_curr:
                                                    st.caption(
                                                        f"💱 Base starting metrics are in company reporting currency ({tm_fin_curr}); "
                                                        f"valuation results are converted to {tm_trade_curr} ({cs()})."
                                                    )
                                                _tm_k = f"{ticker_input}_{selected_year}"
                                                st.markdown(f"**{tr('base_starting_metrics')}**")
                                                col_m1, col_m2, col_m3 = st.columns(3)
                                                user_eps = col_m1.number_input(tr("base_eps"), value=float(hist_eps), step=0.1,
                                                                               format="%.2f", key=f"tm_eps_{_tm_k}")
                                                user_rev_ps = col_m2.number_input(tr("base_rev_share"),
                                                                                  value=float(hist_rev_per_share), step=0.5,
                                                                                  format="%.2f", key=f"tm_revps_{_tm_k}")
                                                user_fcf_ps = col_m3.number_input(tr("base_fcf_share"),
                                                                                  value=float(hist_fcf_per_share), step=0.1,
                                                                                  format="%.2f", key=f"tm_fcfps_{_tm_k}")

                                                st.markdown(f"**{tr('growth_assumptions')}**")
                                                col_g1, col_g2 = st.columns(2)
                                                user_earn_growth = col_g1.number_input(tr("earnings_fcf_growth_cagr"),
                                                                                       value=float(def_earn_g), step=0.5,
                                                                                       format="%.2f", key=f"tm_eg_{_tm_k}")
                                                user_rev_growth = col_g2.number_input(tr("revenue_growth_cagr"),
                                                                                      value=float(def_rev_g), step=0.5,
                                                                                      format="%.2f", key=f"tm_rg_{_tm_k}")
                                                _tm_cap_notice = format_dcf_cap_notice(user_earn_growth, lang=st.session_state.language)
                                                if _tm_cap_notice:
                                                    st.info(_tm_cap_notice)

                                                st.markdown(
                                                    f"**{tr('exit_multiples')}**")
                                                col_e1, col_e2, col_e3 = st.columns(3)
                                                user_exit_pe = col_e1.number_input(tr("target_pe"), value=float(default_exit_pe),
                                                                                   step=1.0, key=f"tm_pe_{_tm_k}")
                                                user_exit_ps = col_e2.number_input(tr("target_ps"), value=float(default_exit_ps),
                                                                                   step=0.5, key=f"tm_ps_{_tm_k}")
                                                user_exit_pfcf = col_e3.number_input(tr("target_pfcf"),
                                                                                     value=float(default_exit_pfcf), step=1.0, key=f"tm_pfcf_{_tm_k}")

                                                # --- Reconstruct the info object to inject into calculate_valuations ---
                                                if is_latest_year:
                                                    # For the most recent year, use the live ticker info directly to guarantee identical inputs.
                                                    hist_info = info.copy()
                                                    # Override only the editable base metrics while keeping original multiples and ratios.
                                                    hist_info['sharesOutstanding'] = hist_shares
                                                    hist_info['impliedSharesOutstanding'] = hist_shares
                                                    hist_info['currentPrice'] = hist_price
                                                    hist_info['trailingEps'] = user_eps
                                                    hist_info['_trailing_eps_currency'] = tm_fin_curr
                                                    # Derive total revenue and free cash flow from per-share values provided by the user.
                                                    hist_info['totalRevenue'] = user_rev_ps * hist_shares
                                                    hist_info['freeCashflow'] = user_fcf_ps * hist_shares
                                                    # Growth rates are taken from the editable fields.
                                                    hist_info['revenueGrowth'] = user_rev_growth / 100.0
                                                    hist_info['earningsGrowth'] = user_earn_growth / 100.0
                                                    # Exit multiples: allow user edits but fall back to live values when not edited.
                                                    hist_info['priceToSalesTrailing12Months'] = user_exit_ps
                                                    hist_info['priceToFreeCashflow'] = user_exit_pfcf
                                                else:
                                                    # Historical year: build a full info dict mirroring the structure used for live calculations.
                                                    hist_bs = df_bs_a.loc[selected_year] if (df_bs_a is not None and not df_bs_a.empty and selected_year in df_bs_a.index) else pd.Series()
                                                    hist_cf = df_cf_a.loc[selected_year] if (df_cf_a is not None and not df_cf_a.empty and selected_year in df_cf_a.index) else pd.Series()

                                                    hist_ebitda = hist_fin.get('EBITDA', hist_fin.get('Operating Income', 0))
                                                    if pd.isna(hist_ebitda) or hist_ebitda <= 0:
                                                        hist_ebitda = (user_rev_ps * hist_shares) * 0.15

                                                    hist_equity = hist_bs.get('Stockholders Equity', hist_bs.get('Total Assets', 0) - hist_bs.get('Total Liabilities Net Minority Interest', 0))
                                                    if pd.isna(hist_equity) or hist_equity <= 0:
                                                        hist_equity = hist_shares * (hist_price_fin / 3.0)

                                                    hist_bv = hist_equity / hist_shares
                                                    hist_roe = (hist_fin.get('Net Income', 0) / hist_equity) if hist_equity > 0 else 0.12
                                                    if pd.isna(hist_roe):
                                                        hist_roe = 0.12

                                                    hist_debt = hist_bs.get('Total Debt', 0)
                                                    if pd.isna(hist_debt):
                                                        hist_debt = 0
                                                    hist_cash = hist_bs.get('Cash And Cash Equivalents', 0)
                                                    if pd.isna(hist_cash):
                                                        hist_cash = 0

                                                    hist_info = {
                                                        'sharesOutstanding': hist_shares,
                                                        'impliedSharesOutstanding': hist_shares,
                                                        'currentPrice': hist_price,
                                                        'currency': tm_trade_curr,
                                                        'financialCurrency': tm_fin_curr,
                                                        '_trade_currency': tm_trade_curr,
                                                        '_financial_currency': tm_fin_curr,
                                                        '_fx_fin_to_trade': tm_fx_hist,
                                                        '_trailing_eps_currency': tm_fin_curr,
                                                        'trailingEps': user_eps,
                                                        'totalRevenue': user_rev_ps * hist_shares,
                                                        'freeCashflow': user_fcf_ps * hist_shares,
                                                        'revenueGrowth': user_rev_growth / 100.0,
                                                        'earningsGrowth': user_earn_growth / 100.0,
                                                        'priceToSalesTrailing12Months': user_exit_ps,
                                                        'priceToFreeCashflow': user_exit_pfcf,
                                                        'ebitda': hist_ebitda,
                                                        'bookValue': hist_bv,
                                                        'returnOnEquity': hist_roe,
                                                        'priceToBook': info.get('priceToBook', user_exit_ps * 2.0),
                                                        'totalDebt': hist_debt,
                                                        'totalCash': hist_cash,
                                                        'enterpriseToEbitda': user_exit_pe,
                                                    }

                                                hist_fin_df = df_fin_a[df_fin_a.index <= selected_year] if (df_fin_a is not None and not df_fin_a.empty) else pd.DataFrame(hist_fin).T
                                                hist_bs_df = df_bs_a[df_bs_a.index <= selected_year] if (df_bs_a is not None and not df_bs_a.empty) else None
                                                hist_cf_df = df_cf_a[df_cf_a.index <= selected_year] if (df_cf_a is not None and not df_cf_a.empty) else None

                                                # Use the exact same valuation engine & WACC as Tab 4 (Valuation Consensus)
                                                _inputs_untouched = (
                                                    is_latest_year
                                                    and abs(user_eps - float(hist_eps)) < 0.02
                                                    and abs(user_rev_ps - float(hist_rev_per_share)) < 0.05
                                                    and abs(user_fcf_ps - float(hist_fcf_per_share)) < 0.05
                                                    and abs(user_earn_growth - float(def_earn_g)) < 0.05
                                                    and abs(user_rev_growth - float(def_rev_g)) < 0.05
                                                )
                                                if _inputs_untouched and valuations:
                                                    if projection_years == 5:
                                                        # Exact penny-for-penny parity with Tab 4 Valuation Consensus!
                                                        hist_valuations = valuations
                                                    else:
                                                        # Exact live inputs for the selected horizon + lock intrinsic_value to Tab 4
                                                        hist_valuations = calculate_valuations(
                                                            info, df_fin_a, avg_pe=float(avg_pe),
                                                            growth_rate=float(growth_rate),
                                                            discount_rate=float(discount_rate),
                                                            years=projection_years,
                                                            use_wacc=True,
                                                            df_bs=df_bs_a,
                                                            df_cf=df_cf_a,
                                                            history=history,
                                                        )
                                                        for _mk, _mv in hist_valuations.items():
                                                            if _mk != "_meta" and _mk in valuations and isinstance(_mv, dict) and isinstance(valuations[_mk], dict):
                                                                _mv["intrinsic_value"] = valuations[_mk].get("intrinsic_value", _mv.get("intrinsic_value"))
                                                else:
                                                    hist_valuations = calculate_valuations(
                                                        hist_info, hist_fin_df, avg_pe=user_exit_pe,
                                                        growth_rate=user_earn_growth,
                                                        discount_rate=discount_rate,
                                                        years=projection_years,
                                                        use_wacc=True,
                                                        df_bs=hist_bs_df,
                                                        df_cf=hist_cf_df,
                                                        history=hist_price_slice,
                                                    )

                                                hist_models = {k: v for k, v in hist_valuations.items() if k != '_meta'}

                                                if hist_models and len(hist_models) >= 2:
                                                    h_ivs = [v['intrinsic_value'] for v in hist_models.values()]
                                                    h_fps = [v['future_price'] for v in hist_models.values()]

                                                    avg_intrinsic = sum(h_ivs) / len(h_ivs)
                                                    avg_target = sum(h_fps) / len(h_fps)

                                                    st.markdown("---")
                                                    st.subheader(tr("backtest_results_header").format(years=projection_years))

                                                    # --- Summary metrics ---
                                                    bm1, bm2, bm3, bm4 = st.columns(4)
                                                    bm1.metric("📍 Starting Price", f"{cs()}{hist_price:.2f}", f"{selected_year}")
                                                    bm2.metric("💎 Average Intrinsic Value", f"{cs()}{avg_intrinsic:.2f}")
                                                    bm3.metric(f"🎯 Average {projection_years}Y Target", f"{cs()}{avg_target:.2f}")
                                                    proj_cagr = ((avg_target / hist_price) ** (1 / projection_years) - 1) * 100 if hist_price > 0 and projection_years > 0 else 0
                                                    bm4.metric("📈 Projected CAGR", f"{proj_cagr:.1f}%")

                                                    st.markdown(
                                                        tr("backtest_target_intrinsic").format(years=projection_years, avg_target=avg_target, avg_intrinsic=avg_intrinsic)
                                                    )

                                                    # Compare historic starting price to calculated intrinsic value
                                                    diff_starting = ((hist_price - avg_intrinsic) / avg_intrinsic) * 100
                                                    if hist_price < avg_intrinsic:
                                                        st.info(tr("historic_price_undervalued_info").format(year=selected_year, price=hist_price, intrinsic=avg_intrinsic, pct=abs(diff_starting)))
                                                    else:
                                                        st.info(tr("historic_price_overvalued_info").format(year=selected_year, price=hist_price, intrinsic=avg_intrinsic, pct=abs(diff_starting)))

                                                    # --- Find actual price at target year ---
                                                    target_price_slice = history[history.index.year == target_year]
                                                    actual_target_price = None
                                                    actual_target_date = None
                                                    if not target_price_slice.empty:
                                                        actual_target_price = target_price_slice['Close'].iloc[-1]
                                                        actual_target_date = target_price_slice.index[-1].strftime('%Y-%m-%d')

                                                    # --- Full model results table ---
                                                    st.markdown("---")
                                                    st.markdown(f"### 📈 All Models — {projection_years}-Year Results")
                                                    if actual_target_price is not None:
                                                        st.caption(
                                                            f"📌 Verdict thresholds: ✅ Accurate (|error| ≤ {TM_ACCURATE_MAX_ERR_PCT:.0f}%) · "
                                                            f"🟡 Rough ({TM_ACCURATE_MAX_ERR_PCT:.0f}%–{TM_ROUGH_MAX_ERR_PCT:.0f}%) · "
                                                            f"❌ Missed (> {TM_ROUGH_MAX_ERR_PCT:.0f}%)"
                                                        )
                                                    result_rows = []
                                                    model_errors = {}  # for accuracy chart
                                                    for mname, mdata in hist_models.items():
                                                        fp = mdata['future_price']
                                                        iv = mdata['intrinsic_value']
                                                        proj_ret = ((fp / hist_price) - 1) * 100 if hist_price > 0 else 0
                                                        row = {
                                                            "Model": mname,
                                                            "Projected Target": f"{cs()}{fp:.2f}",
                                                            "Proj Return": f"{'▲' if proj_ret >= 0 else '▼'}{abs(proj_ret):.1f}%",
                                                            "Intrinsic Value": f"{cs()}{iv:.2f}",
                                                        }
                                                        if actual_target_price is not None:
                                                            err_pct = abs(fp - actual_target_price) / actual_target_price * 100
                                                            accuracy = max(0.0, 100.0 - err_pct)
                                                            verdict = time_machine_verdict(err_pct, lang=st.session_state.language)
                                                            row["Actual Price"] = f"{cs()}{actual_target_price:.2f}"
                                                            row["Error %"] = f"{err_pct:.1f}%"
                                                            row["Accuracy"] = f"{accuracy:.0f}%"
                                                            row["Verdict"] = verdict
                                                            model_errors[mname] = err_pct
                                                        result_rows.append(row)

                                                    result_df = pd.DataFrame(result_rows).set_index("Model")
                                                    st.dataframe(result_df, use_container_width=True)

                                                    # --- Accuracy chart (if actual price available) ---
                                                    if actual_target_price is not None:
                                                        st.markdown("---")
                                                        st.subheader(tr("performance_at_target_year").format(year=target_year, date=actual_target_date))

                                                        # Comparison metrics
                                                        ap1, ap2, ap3, ap4 = st.columns(4)
                                                        ap1.metric(tr("actual_closing_price_in_year").format(year=target_year), f"{cs()}{actual_target_price:.2f}")
                                                        ap2.metric(tr("projected_target_price"), f"{cs()}{avg_target:.2f}")
                                                        actual_cagr = ((actual_target_price / hist_price) ** (1 / projection_years) - 1) * 100 if hist_price > 0 and projection_years > 0 else 0
                                                        ap3.metric("Actual CAGR", f"{actual_cagr:.1f}%")
                                                        _avg_err_all = (sum(model_errors.values()) / len(model_errors)) if model_errors else 100.0
                                                        _mean_acc_all = (sum(max(0.0, 100.0 - e) for e in model_errors.values()) / len(model_errors)) if model_errors else 0.0
                                                        ap4.metric("Mean Model Accuracy", f"{_mean_acc_all:.1f}%", f"Avg Error {_avg_err_all:.1f}%", delta_color="off")

                                                        # Text derived STRICTLY from computed Mean Accuracy % + Avg Error % + declared thresholds
                                                        _acc_sev, _acc_msg = time_machine_accuracy_summary(
                                                            _mean_acc_all,
                                                            avg_error_pct=_avg_err_all,
                                                            model_errors=list(model_errors.values()),
                                                            lang=st.session_state.language,
                                                        )
                                                        if _acc_sev == "success":
                                                            st.success(_acc_msg)
                                                        elif _acc_sev == "warning":
                                                            st.warning(_acc_msg)
                                                        else:
                                                            st.error(_acc_msg)

                                                        # --- Accuracy bar chart ---
                                                        model_names_chart = list(model_errors.keys())
                                                        projected_prices_chart = [hist_models[m]['future_price'] for m in model_names_chart]
                                                        errors_chart = [model_errors[m] for m in model_names_chart]

                                                        fig_accuracy = go.Figure()
                                                        bar_colors_chart = [
                                                            '#10B981' if model_errors[m] <= TM_ACCURATE_MAX_ERR_PCT
                                                            else ('#F59E0B' if model_errors[m] <= TM_ROUGH_MAX_ERR_PCT else '#F87171')
                                                            for m in model_names_chart
                                                        ]
                                                        fig_accuracy.add_trace(go.Bar(
                                                            x=model_names_chart,
                                                            y=projected_prices_chart,
                                                            name=f"Projected {projection_years}Y Price",
                                                            marker_color=bar_colors_chart,
                                                            text=[f"{cs()}{p:.1f}" for p in projected_prices_chart],
                                                            textposition='outside',
                                                            opacity=0.85,
                                                        ))
                                                        fig_accuracy.add_hline(
                                                            y=actual_target_price,
                                                            line_dash="solid",
                                                            line_color="#F59E0B",
                                                            line_width=3,
                                                            annotation_text=f"  Actual ({actual_target_date}): {cs()}{actual_target_price:.2f}",
                                                            annotation_position="top right",
                                                            annotation_font=dict(color="#F59E0B", size=12)
                                                        )
                                                        fig_accuracy.add_hline(
                                                            y=hist_price,
                                                            line_dash="dash",
                                                            line_color="#94A3B8",
                                                            line_width=2,
                                                            annotation_text=f"  Starting Price ({selected_year}): {cs()}{hist_price:.2f}",
                                                            annotation_position="bottom right",
                                                            annotation_font=dict(color="#94A3B8", size=11)
                                                        )
                                                        fig_accuracy.update_layout(
                                                            title=f"<b>Model Accuracy: Projected vs Actual Price ({selected_year}→{target_year})</b>",
                                                            yaxis_title="Price",
                                                            barmode='group',
                                                            margin=dict(t=60, b=80, l=40, r=40),
                                                            xaxis=dict(tickangle=-30),
                                                        )
                                                        st.plotly_chart(fig_accuracy, use_container_width=True)

                                                        # --- Model accuracy ranking ---
                                                        st.markdown("#### 🏆 Model Accuracy Ranking")
                                                        sorted_models = sorted(model_errors.items(), key=lambda x: x[1])
                                                        rank_rows = []
                                                        for rank, (mname, err) in enumerate(sorted_models, 1):
                                                            fp = hist_models[mname]['future_price']
                                                            accuracy = max(0, 100 - err)
                                                            medal = "🥇" if rank == 1 else ("🥈" if rank == 2 else ("🥉" if rank == 3 else f"#{rank}"))
                                                            rank_rows.append({
                                                                "Rank": medal,
                                                                "Model": mname,
                                                                "Projected": f"{cs()}{fp:.2f}",
                                                                "Error %": f"{err:.1f}%",
                                                                "Accuracy Score": f"{accuracy:.0f}/100",
                                                            })
                                                        st.dataframe(pd.DataFrame(rank_rows).set_index("Rank"), use_container_width=True)

                                                        # --- Visual timeline ---
                                                        with st.expander("📈 Visual Timeline: Price Path + Model Targets"):
                                                            hist_range = history[(history.index.year >= selected_year - 1) & (history.index.year <= target_year + 1)]
                                                            if not hist_range.empty:
                                                                fig_timeline = go.Figure()
                                                                fig_timeline.add_trace(go.Scatter(
                                                                    x=hist_range.index,
                                                                    y=hist_range['Close'],
                                                                    mode='lines',
                                                                    name='Actual Price',
                                                                    line=dict(color='#F59E0B', width=2.5),
                                                                    fill='tozeroy',
                                                                    fillcolor='rgba(245, 158, 11, 0.05)'
                                                                ))
                                                                colors_cycle = ['#10B981', '#3B82F6', '#8B5CF6', '#F87171', '#60A5FA', '#34D399', '#FBBF24', '#A78BFA', '#F472B6', '#2DD4BF']
                                                                for i, (mname, mdata) in enumerate(hist_models.items()):
                                                                    fp = mdata['future_price']
                                                                    col = colors_cycle[i % len(colors_cycle)]
                                                                    fig_timeline.add_hline(
                                                                        y=fp,
                                                                        line_dash="dot",
                                                                        line_color=col,
                                                                        line_width=1.2,
                                                                        annotation_text=f" {mname[:15]}: {cs()}{fp:.0f}",
                                                                        annotation_position="right",
                                                                        annotation_font=dict(color=col, size=8)
                                                                    )
                                                                fig_timeline.update_layout(
                                                                    title=f"<b>Price Path: {selected_year} → {target_year}</b>",
                                                                    xaxis_title="Date",
                                                                    yaxis_title="Price",
                                                                    margin=dict(t=50, b=20, l=40, r=200),
                                                                    height=400
                                                                )
                                                                st.plotly_chart(fig_timeline, use_container_width=True)

                                                    else:
                                                        # Target year is in the future relative to historical series
                                                        st.subheader(tr("performance_status_future").format(year=target_year))
                                                        col_perf1, col_perf2 = st.columns(2)
                                                        col_perf1.metric(tr("actual_price_today"), f"{cs()}{current_price:.2f}")
                                                        col_perf2.metric(tr("projected_target_price_for_year").format(year=target_year), f"{cs()}{avg_target:.2f}")

                                                        years_passed = current_year - selected_year
                                                        if years_passed > 0:
                                                            cagr_actual = ((current_price / hist_price) ** (1 / years_passed) - 1) * 100
                                                            st.write(tr("actual_return_to_date").format(year=selected_year, cagr=cagr_actual, years=years_passed))
                                                            diff_pct = ((current_price - avg_target) / avg_target) * 100
                                                            if current_price >= avg_target:
                                                                st.success(tr("note_already_trading_above").format(years=projection_years, pct=diff_pct))
                                                            else:
                                                                st.info(tr("info_below_projected_target").format(years=projection_years, pct=abs(diff_pct)))
                                                        else:
                                                            st.write(tr("selected_year_is_current").format(year=selected_year, years=projection_years))

                                                    # --- Detailed table expander ---
                                                    with st.expander(tr("show_detailed_table")):
                                                        breakdown_data = []
                                                        for name, val_data in hist_models.items():
                                                            name_trans = translate_text(name) if st.session_state.language == "he" else name
                                                            desc_trans = translate_text(val_data['description']) if st.session_state.language == "he" else val_data['description']
                                                            breakdown_data.append({
                                                                tr("valuation_model_column"): name_trans,
                                                                tr("intrinsic_value_pv_column"): f"{cs()}{val_data['intrinsic_value']:.2f}",
                                                                tr("target_price_fv_column").format(years=projection_years): f"{cs()}{val_data['future_price']:.2f}",
                                                                tr("description_column"): desc_trans
                                                            })
                                                        st.table(pd.DataFrame(breakdown_data))

                                                else:
                                                    st.error(tr("error_not_enough_historical_valuation"))
                                            else:
                                                st.error(tr("error_could_not_find_historical_price"))
                                    commit_slot_key("_rendered_tm_yr_key", _tm_yr_key)
                                else:
                                    st.warning(tr("warning_not_enough_historical_data"))
                            else:
                                st.warning(tr("warning_historical_financials_unavailable"))


                        # ==========================================
                        # TAB 6: NEWS & MARKET SENTIMENT
                        # ==========================================
                        elif _active_dash_tab == "tab6":

                            # ── SECTION A: SECTOR INTELLIGENCE ──────────────────────────────
                            raw_sector   = info.get('sector', '')
                            raw_industry = info.get('industry', '')
                            st.markdown(f"## {tr('sector_sentiment_title')}")
                            st.caption(tr('sector_sentiment_subtitle'))

                            has_etf = (raw_industry and raw_industry in INDUSTRY_ETF_MAP) or \
                                      (raw_sector and raw_sector in SECTOR_ETF_MAP)

                            if has_etf:
                                with st.spinner(tr("sector_loading")):
                                    sd = get_sector_sentiment_data(ticker_input, raw_sector, raw_industry)

                                etf_ticker  = sd["etf_ticker"]
                                etf_name    = sd["etf_name"]
                                divergence  = sd["divergence"]
                                signal      = sd["signal"]

                                # ── Signal Banner ──
                                if divergence is not None:
                                    diff_abs = abs(divergence)
                                    if signal == "bullish":
                                        banner_msg = tr("sector_outperforming").format(ticker=ticker_input, etf=etf_ticker, diff=diff_abs)
                                        banner_color = "#0d2b1f"
                                        border_color = "#10b981"
                                        badge_color  = "#10b981"
                                        badge_label  = tr("divergence_bullish")
                                    elif signal == "bearish":
                                        banner_msg = tr("sector_underperforming").format(ticker=ticker_input, etf=etf_ticker, diff=diff_abs)
                                        banner_color = "#2b0f0f"
                                        border_color = "#ef4444"
                                        badge_color  = "#ef4444"
                                        badge_label  = tr("divergence_bearish")
                                    else:
                                        banner_msg = tr("sector_inline").format(ticker=ticker_input, etf=etf_ticker)
                                        banner_color = "#1c2030"
                                        border_color = "#848e9c"
                                        badge_color  = "#848e9c"
                                        badge_label  = tr("divergence_neutral")

                                    st.markdown(f"""
                            <div style="background:{banner_color}; border-left:4px solid {border_color}; border-radius:8px;
                                        padding:14px 18px; margin-bottom:18px; display:flex; align-items:center; gap:14px;">
                                <span style="background:{badge_color}; color:#fff; font-weight:700; font-size:12px;
                                             border-radius:5px; padding:4px 10px; white-space:nowrap;">{badge_label}</span>
                                <span style="color:#d1d4dc; font-size:14px; font-family:'Outfit','Rubik',sans-serif;">{banner_msg}</span>
                            </div>
                            """, unsafe_allow_html=True)

                                # ── Metric Cards ──
                                col_s1, col_s2, col_s3, col_s4, col_s5 = st.columns(5)

                                def _fmt_ret(v):
                                    if v is None: return "N/A"
                                    color = "#10b981" if v >= 0 else "#ef4444"
                                    sign  = "+" if v >= 0 else ""
                                    return f'<span style="color:{color};font-weight:700;">{sign}{v:.2f}%</span>'

                                def _fmt_div(v):
                                    if v is None: return "N/A"
                                    color = "#10b981" if v >= 0 else "#ef4444"
                                    sign  = "+" if v >= 0 else ""
                                    return f'<span style="color:{color};font-weight:800;font-size:22px;">{sign}{v:.2f}%</span>'

                                def _mini_card(col, title, html_val, subtitle=""):
                                    col.markdown(f"""
                            <div style="background:#1c2030;border:1px solid #2a2e39;border-radius:8px;padding:14px 12px;text-align:center;">
                                <div style="color:#848e9c;font-size:11px;font-weight:600;text-transform:uppercase;margin-bottom:6px;font-family:'Outfit','Rubik',sans-serif;">{title}</div>
                                <div style="font-size:20px;font-family:'Outfit','Rubik',sans-serif;">{html_val}</div>
                                {f'<div style="color:#848e9c;font-size:10px;margin-top:4px;">{subtitle}</div>' if subtitle else ''}
                            </div>""", unsafe_allow_html=True)

                                _m1_stock_lbl = "תשואת מניה (1M)" if st.session_state.language == "he" else "Stock 1M Return"
                                _m1_sect_lbl  = "תשואת סקטור (1M)" if st.session_state.language == "he" else "Sector 1M Return"
                                _mini_card(col_s1, tr("stock_momentum"),   _fmt_ret(sd["stock_return_3m"]), "3M")
                                _mini_card(col_s2, tr("sector_momentum"),  _fmt_ret(sd["etf_return_3m"]),   f"{etf_ticker} · 3M")
                                _mini_card(col_s3, tr("divergence_score"), _fmt_div(divergence),             tr("divergence_explanation"))
                                _mini_card(col_s4, _m1_stock_lbl,          _fmt_ret(sd["stock_return_1m"]), "1M")
                                _mini_card(col_s5, _m1_sect_lbl,           _fmt_ret(sd["etf_return_1m"]),   f"{etf_ticker} · 1M")

                                st.markdown("<br>", unsafe_allow_html=True)

                                # ── Charts: Performance + Radar ──
                                col_chart_left, col_chart_right = st.columns([3, 2])

                                with col_chart_left:
                                    st.markdown(f"**{tr('stock_vs_sector_perf')}**")
                                    if sd["stock_hist"] is not None and sd["etf_hist"] is not None:
                                        fig_div = create_sector_divergence_chart(
                                            sd["stock_hist"], sd["etf_hist"], ticker_input, etf_ticker
                                        )
                                        fig_div = apply_tradingview_plotly_style(fig_div)
                                        fig_div.update_layout(title=f"<b>{ticker_input} vs {etf_ticker}</b> · 3M Normalized (Base=100)")
                                        plotly_chart_styled(fig_div)
                                    else:
                                        st.info("Chart data unavailable.")

                                with col_chart_right:
                                    st.markdown(f"**{tr('sector_radar_title')}**")
                                    fig_radar = create_sector_radar_chart(
                                        ticker_input, etf_ticker,
                                        divergence,
                                        sd["stock_vol"], sd["etf_vol"],
                                        sd["stock_return_3m"], sd["etf_return_3m"],
                                        sd["stock_return_1m"], sd["etf_return_1m"]
                                    )
                                    fig_radar = apply_tradingview_plotly_style(fig_radar)
                                    plotly_chart_styled(fig_radar)

                                # ── 6-Month Return Comparison Bar ──
                                if sd["stock_return_6m"] is not None and sd["etf_return_6m"] is not None:
                                    st.markdown("---")
                                    fig_bar = go.Figure()
                                    colors_bar = {
                                        ticker_input: "#2962ff",
                                        f"{etf_ticker} (Sector)": "#f59e0b"
                                    }
                                    for label, val in [(ticker_input, sd["stock_return_6m"]), (f"{etf_ticker} (Sector)", sd["etf_return_6m"])]:
                                        fig_bar.add_trace(go.Bar(
                                            x=["1M Return", "3M Return", "6M Return"],
                                            y=[
                                                sd["stock_return_1m"] if label == ticker_input else sd["etf_return_1m"],
                                                sd["stock_return_3m"] if label == ticker_input else sd["etf_return_3m"],
                                                sd["stock_return_6m"] if label == ticker_input else sd["etf_return_6m"]
                                            ],
                                            name=label,
                                            marker_color=colors_bar[label],
                                            opacity=0.85
                                        ))
                                    fig_bar.update_layout(
                                        title=f"<b>{ticker_input} vs {etf_ticker}</b> — Multi-Period Return Comparison",
                                        barmode="group",
                                        yaxis_title="Return (%)",
                                        yaxis_ticksuffix="%",
                                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                                        margin=dict(t=50, b=20)
                                    )
                                    fig_bar = apply_tradingview_plotly_style(fig_bar)
                                    plotly_chart_styled(fig_bar)

                                # ── ETF Info Footer (shows whether industry or sector matched) ──
                                match_level  = sd.get("match_level", "sector")
                                match_badge  = f'<span style="background:#1e3a5f;color:#60a5fa;font-size:10px;padding:2px 7px;border-radius:4px;font-weight:600;">Matched by Industry</span>' if match_level == "industry" else f'<span style="background:#2a1f4a;color:#a78bfa;font-size:10px;padding:2px 7px;border-radius:4px;font-weight:600;">Matched by Sector</span>'
                                industry_row = f'&nbsp;&nbsp;|&nbsp;&nbsp;<span style="color:#848e9c;font-size:12px;">🏭 {"Industry" if st.session_state.language == "en" else "תעשייה"}: </span><span style="color:#d1d4dc;font-size:13px;">{raw_industry}</span>' if raw_industry else ''
                                st.markdown(f"""
                        <div style="background:#161b2d;border:1px solid #2a2e39;border-radius:8px;padding:12px 16px;margin-top:10px;display:flex;flex-wrap:wrap;align-items:center;gap:8px;">
                            {match_badge}
                            <span style="color:#848e9c;font-size:12px;">🏷️ {tr('sector_etf_label')}: </span>
                            <span style="color:#d1d4dc;font-weight:600;font-size:13px;">{etf_ticker} — {etf_name}</span>
                            &nbsp;&nbsp;|&nbsp;&nbsp;
                            <span style="color:#848e9c;font-size:12px;">📂 {tr('sector')}: </span>
                            <span style="color:#d1d4dc;font-size:13px;">{raw_sector}</span>
                            {industry_row}
                        </div>
                        """, unsafe_allow_html=True)

                            else:
                                st.info(tr("sector_no_etf") if (raw_sector or raw_industry) else "Sector information not available for this ticker.")

                            st.markdown("---")

                            # ── SECTION B: NEWS FEED & HEADLINE SENTIMENT ─────────────────────
                            st.subheader(tr("news_feed"))
                            raw_news_list = fetch_stock_news(ticker_input, limit=16)

                            if raw_news_list:
                                # 1. Rank & filter by direct relevance to ticker or company name
                                _co_tokens = [ticker_input.lower()]
                                _ln_clean = str(info.get("longName") or info.get("shortName") or "").lower()
                                for _w in _ln_clean.replace(",", " ").replace(".", " ").split():
                                    if len(_w) >= 4 and _w not in ("inc", "corp", "corporation", "company", "limited", "group", "holdings", "technologies", "international"):
                                        _co_tokens.append(_w)
                                        break
                                _direct_hits = [it for it in raw_news_list if any(tok in str(it.get("title", "")).lower() for tok in _co_tokens)]
                                _other_hits  = [it for it in raw_news_list if it not in _direct_hits]
                                news_list = (_direct_hits + _other_hits)[:8]

                                # 2. Financial headline sentiment scoring (transparent lexicon-based)
                                _POS_W = ("beat", "beats", "surge", "surges", "soar", "soars", "rally", "rallies", "upgrade", "upgraded", "record", "growth", "strong", "bullish", "buy", "outperform", "profit", "gains", "jumps", "boost", "partnership", "ai", "dividend", "buyback", "raises")
                                _NEG_W = ("miss", "misses", "drop", "drops", "plunge", "plunges", "fall", "falls", "downgrade", "downgraded", "lawsuit", "sues", "investigation", "probe", "cut", "cuts", "decline", "declines", "slump", "layoff", "layoffs", "risk", "warning", "bearish", "sell", "loss", "weak", "antitrust")
                                def _score_headline(txt):
                                    words = [w.strip(".,!?:;\"'()[]") for w in str(txt or "").lower().split()]
                                    pos_c = sum(1 for w in words if w in _POS_W)
                                    neg_c = sum(1 for w in words if w in _NEG_W)
                                    if pos_c > neg_c:
                                        return "bull", ("🟢 חיובי" if st.session_state.language == "he" else "🟢 Bullish"), "#089981"
                                    if neg_c > pos_c:
                                        return "bear", ("🔴 שלילי" if st.session_state.language == "he" else "🔴 Bearish"), "#f23645"
                                    return "neut", ("⚪ ניטרלי" if st.session_state.language == "he" else "⚪ Neutral"), "#94a3b8"

                                _scored_news = [(it, _score_headline(it.get("title", ""))) for it in news_list]
                                _n_bull = sum(1 for _, (k, _, _) in _scored_news if k == "bull")
                                _n_neut = sum(1 for _, (k, _, _) in _scored_news if k == "neut")
                                _n_bear = sum(1 for _, (k, _, _) in _scored_news if k == "bear")
                                _rel_pct = int(round(len([it for it in news_list if it in _direct_hits]) / max(1, len(news_list)) * 100))
                                if (_n_bull + _n_bear) == 0:
                                    _sent_body_html = (
                                        f'<span style="color:#fbbf24;font-weight:700;">N/A — אין מספיק אותות כיווניים ({_n_bull}/{_n_bear}/{_n_neut})</span>'
                                        if st.session_state.language == "he"
                                        else f'<span style="color:#fbbf24;font-weight:700;">N/A — insufficient directional signals (0 Bullish / 0 Bearish out of {len(_scored_news)} headlines)</span>'
                                    )
                                else:
                                    _sent_body_html = (
                                        f'<span style="color:#10b981;font-weight:700;">🟢 {_n_bull} Bullish</span> &nbsp;·&nbsp; '
                                        f'<span style="color:#94a3b8;font-weight:700;">⚪ {_n_neut} Neutral</span> &nbsp;·&nbsp; '
                                        f'<span style="color:#ef4444;font-weight:700;">🔴 {_n_bear} Bearish</span>'
                                    )
                                st.markdown(
                                    f'<div style="background:#161b2d;border:1px solid #2a2e39;border-radius:8px;padding:10px 16px;margin-bottom:14px;font-size:13px;color:#cbd5e1;">'
                                    f'🧭 <b>{"סיכום סנטימנט כותרות" if st.session_state.language == "he" else "Headline Sentiment Summary"}:</b> '
                                    f'{_sent_body_html} &nbsp;|&nbsp; '
                                    f'<span style="color:#60a5fa;">🎯 Direct {ticker_input} Relevance: {_rel_pct}%</span>'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )

                                for item, (_sk, _s_lbl, _s_col) in _scored_news:
                                    title = item.get("title", "")
                                    publisher = item.get("publisher", "Yahoo Finance")
                                    link = item.get("link", "")
                                    date_str = item.get("pub_date", "")

                                    if st.session_state.language == "he":
                                        title = translate_text(title)
                                        publisher = translate_text(publisher)

                                    st.markdown(
                                        f'<div style="background:#1c2030;border:1px solid #2a2e39;border-left:3px solid {_s_col};'
                                        f'border-radius:8px;padding:14px 18px;margin-bottom:12px;">'
                                        f'<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;margin-bottom:6px;">'
                                        f'<div style="font-size:16px;font-weight:700;color:#ffffff;font-family:Outfit,Rubik,sans-serif;">{title}</div>'
                                        f'<span style="background:#131722;border:1px solid {_s_col}55;color:{_s_col};font-size:11px;font-weight:700;padding:2px 8px;border-radius:12px;white-space:nowrap;">{_s_lbl}</span>'
                                        f'</div>'
                                        f'<div style="font-size:12px;color:#848e9c;margin-bottom:8px;">{tr("published_by").format(publisher=publisher, date=date_str)}</div>'
                                        f'<a href="{link}" target="_blank" style="color:#60a5fa;font-weight:700;font-size:13px;text-decoration:none;">🔗 {tr("read_article")} →</a>'
                                        f'</div>',
                                        unsafe_allow_html=True,
                                    )
                            else:
                                st.info(tr("no_news_available"))


                        # ==========================================
                        # TAB 7: DIVIDEND HISTORY
                        # ==========================================
                        elif _active_dash_tab == "tab7":
                            st.subheader(get_label("Dividend History & Yield Analysis"))

                            divs = None
                            if history is not None and not history.empty and "Dividends" in history.columns:
                                _h_divs = pd.to_numeric(history["Dividends"], errors="coerce")
                                _h_divs = _h_divs[_h_divs > 0]
                                if not _h_divs.empty:
                                    divs = _h_divs
                            if divs is None:
                                _fb_divs, _, _ = _fetch_dividends_and_holders(ticker_input)
                                divs = _fb_divs
                    
                            if divs is not None and not divs.empty:
                                divs.index = pd.to_datetime(divs.index).tz_localize(None)
                                div_annual = divs.groupby(divs.index.year).sum()
                        
                                # Single-source-of-truth dividend math: Annual TTM Dividends / Current Price & TTM EPS
                                div_rate_val = None
                                if not divs.empty:
                                    _last_div_dt = divs.index.max()
                                    _ttm_divs = divs[divs.index > (_last_div_dt - pd.Timedelta(days=366))]
                                    if not _ttm_divs.empty:
                                        div_rate_val = float(_ttm_divs.sum())
                                if div_rate_val is None or pd.isna(div_rate_val) or div_rate_val <= 0:
                                    div_rate_val = info.get('dividendRate')

                                div_yield_val = (float(div_rate_val) / float(current_price)) if (div_rate_val and current_price and current_price > 0) else info.get('dividendYield')
                                _t_eps_d = info.get('trailingEps')
                                payout_ratio_val = (float(div_rate_val) / float(_t_eps_d)) if (div_rate_val and _t_eps_d and not pd.isna(_t_eps_d) and float(_t_eps_d) > 0) else info.get('payoutRatio')

                                avg_5y_yield = info.get('fiveYearAvgDividendYield')
                                if (avg_5y_yield is None or pd.isna(avg_5y_yield)) and history is not None and not history.empty and 'Close' in history.columns:
                                    try:
                                        _h_idx_dt = pd.to_datetime(history.index).tz_localize(None)
                                        _px_yr = history['Close'].groupby(_h_idx_dt.year).mean()
                                        _common_yrs = sorted(set(div_annual.index).intersection(set(_px_yr.index)))[-5:]
                                        _yr_yields = [
                                            (float(div_annual.loc[y]) / float(_px_yr.loc[y])) * 100.0
                                            for y in _common_yrs if float(_px_yr.loc[y]) > 0
                                        ]
                                        if _yr_yields:
                                            avg_5y_yield = float(sum(_yr_yields) / len(_yr_yields))
                                    except Exception:
                                        pass

                                dy_str = fmt_pct(div_yield_val, 2)
                                dr_str = fmt_price(div_rate_val, trade_curr)
                                pr_str = fmt_pct(payout_ratio_val, 2)
                                ay_str = fmt_pct_already(avg_5y_yield, 2)
                        
                                col_div1, col_div2, col_div3, col_div4 = st.columns(4)
                                col_div1.metric(get_label("Dividend Yield") + " (TTM)", dy_str)
                                col_div2.metric(get_label("Annual Dividend Rate") + " (TTM)", dr_str)
                                col_div3.metric(get_label("Payout Ratio") + " (TTM)", pr_str)
                                col_div4.metric(get_label("5-Year Average Yield"), ay_str)
                                if div_rate_val and current_price and current_price > 0:
                                    _eps_note = f" | Payout = {dr_str} ÷ EPS (TTM) {fmt_price(_t_eps_d, trade_curr)}" if (_t_eps_d and float(_t_eps_d) > 0) else ""
                                    st.caption(f"📐 Formula: Yield = Annual Dividend ({dr_str}) ÷ Current Price ({fmt_price(current_price, trade_curr)}) = {dy_str}{_eps_note}")
                        
                                st.markdown("---")
                                fig_div = go.Figure()
                                fig_div.add_trace(go.Bar(
                                    x=div_annual.index,
                                    y=div_annual.values,
                                    name=get_label("Annual Dividend"),
                                    marker_color='#10B981',
                                    opacity=0.85
                                ))
                        
                                _div_filt_cnt = 0
                                if len(div_annual) >= 2:
                                    div_growth_raw = div_annual.pct_change() * 100
                                    div_growth, _div_filt_cnt = _filter_series_sanity(div_growth_raw, "dividend_yoy_pct", context=f"{ticker_input}:div_yoy")
                                    fig_div.add_trace(go.Scatter(
                                        x=div_growth.index,
                                        y=div_growth.values,
                                        name=get_label("YoY Growth (%)"),
                                        yaxis="y2",
                                        line=dict(color='#EF4444', width=2.5, shape='spline'),
                                        mode='lines+markers'
                                    ))
                        
                                _div_title_extra = f" ({_div_filt_cnt} split/outlier YoY filtered)" if _div_filt_cnt > 0 else ""
                                fig_div.update_layout(
                                    title=f"<b>{ticker_input} - {get_label('Annual Dividend History & Growth')}{_div_title_extra}</b>",
                                    xaxis_title=tr("year"),
                                    yaxis_title=get_label("Dividends Paid (USD)"),
                                    yaxis2=dict(
                                        title=tr("percentage"),
                                        overlaying="y",
                                        side="right",
                                        ticksuffix="%"
                                    ),
                                    margin=dict(t=50, b=20, l=40, r=40),
                                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                                )
                                st.plotly_chart(fig_div, use_container_width=True)
                        
                                with st.expander(get_label("View Dividend Payments Table")):
                                    div_table = pd.DataFrame({
                                        get_label("Year"): div_annual.index,
                                        get_label("Dividends (USD)"): [f"${val:.3f}" for val in div_annual.values]
                                    }).sort_values(by=get_label("Year"), ascending=False)
                                    st.table(div_table)
                            else:
                                st.info(get_label("This company does not currently pay dividends."))

                        # ==========================================
                        # TAB 8: INSIDER & OWNERSHIP
                        # ==========================================
                        elif _active_dash_tab == "tab8":
                            major_holders = pd.DataFrame(info["_yf_major_holders"]) if isinstance(info.get("_yf_major_holders"), list) and info["_yf_major_holders"] else None
                            insider_trans = pd.DataFrame(info["_yf_insider_trans"]) if isinstance(info.get("_yf_insider_trans"), list) and info["_yf_insider_trans"] else None
                            if major_holders is None or insider_trans is None:
                                _, _fb_mh, _fb_ins = _fetch_dividends_and_holders(ticker_input)
                                if major_holders is None:
                                    major_holders = _fb_mh
                                if insider_trans is None:
                                    insider_trans = _fb_ins
                            if major_holders is None or (hasattr(major_holders, "empty") and major_holders.empty):
                                major_holders = _fetch_nasdaq_institutional_fallback(ticker_input)
                            if insider_trans is None or (hasattr(insider_trans, "empty") and insider_trans.empty):
                                insider_trans = _fetch_openinsider_transactions(ticker_input)

                            _has_ins_tx = (insider_trans is not None and not insider_trans.empty)
                            if _has_ins_tx:
                                st.subheader(tr("insider_trading_title"))
                            else:
                                st.subheader(
                                    "🏛️ אחזקות מוסדיות ומבנה בעלות (אין עסקאות בעלי עניין אחרונות)"
                                    if st.session_state.language == "he"
                                    else "🏛️ Institutional & Shareholder Ownership (No Recent Form 4 Insider Filings)"
                                )
                    
                            # 1. Shareholder Ownership Breakdown
                            st.write(f"### {tr('major_holders_title')}")
                            if major_holders is not None and not major_holders.empty:
                                holders_dict = {}
                                if 'Breakdown' in major_holders.columns and 'Value' in major_holders.columns:
                                    for idx, row in major_holders.iterrows():
                                        holders_dict[row['Breakdown']] = row['Value']
                                else:
                                    for idx, val in major_holders.iloc[:, 0].items():
                                        holders_dict[idx] = val
                        
                                insiders_held_pct = holders_dict.get('insidersPercentHeld', 0.0)
                                inst_held_pct = holders_dict.get('institutionsPercentHeld', 0.0)
                                inst_float_pct = holders_dict.get('institutionsFloatPercentHeld', 0.0)
                                inst_count = holders_dict.get('institutionsCount', 0.0)
                        
                                insiders_pct = insiders_held_pct * 100.0 if insiders_held_pct <= 1.0 else insiders_held_pct
                                inst_pct = inst_held_pct * 100.0 if inst_held_pct <= 1.0 else inst_held_pct
                        
                                retail_pct = max(0.0, 100.0 - (insiders_pct + inst_pct))
                        
                                insiders_pct_str = f"{insiders_pct:.2f}%"
                                inst_pct_str = f"{inst_pct:.2f}%"
                                inst_float_str = f"{inst_float_pct * 100.0 if inst_float_pct <= 1.0 else inst_float_pct:.2f}%"
                                inst_count_str = f"{int(inst_count):,}" if inst_count > 0 else tr("na")
                        
                                col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                                col_m1.metric(tr("insiders_held"), insiders_pct_str)
                                col_m2.metric(tr("institutions_held"), inst_pct_str)
                                col_m3.metric(tr("institutions_float"), inst_float_str)
                                col_m4.metric(tr("num_institutions"), inst_count_str)
                        
                                labels = [tr("insiders_held"), tr("institutions_held"), tr("retail_other")]
                                values = [insiders_pct, inst_pct, retail_pct]
                                colors = ['#EF4444', '#3B82F6', '#10B981']
                        
                                fig_ownership = go.Figure(data=[go.Pie(
                                    labels=labels, 
                                    values=values, 
                                    hole=.4,
                                    marker=dict(colors=colors)
                                )])
                                fig_ownership.update_layout(
                                    title=f"<b>{ticker_input} - {tr('major_holders_title')}</b>",
                                    margin=dict(t=50, b=20, l=40, r=40),
                                    legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5)
                                )
                                st.plotly_chart(fig_ownership, use_container_width=True)
                            else:
                                st.info(tr("no_major_holders_data"))
                        
                            st.markdown("---")
                    
                            # 2. Recent Insider Transactions
                            st.write(f"### {tr('insider_transactions_title')}")
                            if insider_trans is not None and not insider_trans.empty:
                                it_slice = insider_trans.head(20).copy()
                        
                                formatted_rows = []
                                for idx, row in it_slice.iterrows():
                                    d_val = row.get('Start Date')
                                    if isinstance(d_val, pd.Timestamp):
                                        date_str = d_val.strftime('%Y-%m-%d')
                                    else:
                                        date_str = str(d_val)
                                
                                    insider_name = row.get('Insider', 'N/A')
                            
                                    pos = row.get('Position', 'N/A')
                                    pos_translated = translate_text(pos) if st.session_state.language == "he" else pos
                            
                                    shares = row.get('Shares', 0)
                                    shares_str = f"{shares:,}"
                            
                                    val = row.get('Value', 0)
                                    val_str = fmt_money(val, "USD") if (val and float(val) > 0) else tr("na")
                            
                                    details = str(row.get('Text', '') or '')
                                    _dl = details.lower()
                                    if "purchase" in _dl or "buy" in _dl or _dl.startswith("p -"):
                                        tx_type = "🟢 Buy" if st.session_state.language == "en" else "🟢 קנייה"
                                    elif "sale" in _dl or "sell" in _dl or _dl.startswith("s -"):
                                        tx_type = "🔴 Sell" if st.session_state.language == "en" else "🔴 מכירה"
                                    elif "option" in _dl or "exercise" in _dl or "grant" in _dl or "award" in _dl or "conversion" in _dl:
                                        tx_type = "⚪ Exercise / Grant" if st.session_state.language == "en" else "⚪ מימוש / הענקה"
                                    else:
                                        tx_type = "⚪ Other" if st.session_state.language == "en" else "⚪ אחר"
                                    details_translated = translate_text(details) if (st.session_state.language == "he" and details) else details
                            
                                    own = row.get('Ownership', 'D')
                                    own_translated = tr("direct") if own == 'D' else (tr("indirect") if own == 'I' else own)
                            
                                    _type_col = "סוג עסקה" if st.session_state.language == "he" else "Type"
                                    formatted_rows.append({
                                        tr("date_label"): date_str,
                                        _type_col: tx_type,
                                        tr("insider_column"): insider_name,
                                        tr("position_column"): pos_translated,
                                        tr("shares_column"): shares_str,
                                        tr("value_column"): val_str,
                                        tr("ownership_type_column"): own_translated,
                                        tr("details_column"): details_translated
                                    })
                        
                                df_formatted = pd.DataFrame(formatted_rows)
                                st.dataframe(df_formatted, use_container_width=True, hide_index=True)
                            else:
                                render_empty_state(
                                    "Recent Insider Transactions (SEC Form 4)" if st.session_state.language == "en" else "עסקאות בעלי עניין אחרונות (Form 4)",
                                    f"No recent Form 4 insider buy/sell filings were returned by live feeds for {ticker_input} (foreign ADR issuers file Form 6-K/20-F instead of Form 4)."
                                    if st.session_state.language == "en"
                                    else f"לא נמצאו דיווחי Form 4 אחרונים של בעלי עניין עבור {ticker_input} בפיד החי (מנפיקי ADR זרים אינם מדווחים Form 4).",
                                    lang=st.session_state.language,
                                )

                        # ==========================================
                        # TAB 9: FINANCIAL PROJECTIONS
                        # ==========================================
                        elif _active_dash_tab == "tab9":
                            _synced_proj_out = render_financial_forecasting_tab(df_fin_a, fin_curr=fin_curr, info=info, df_fin_q=df_fin_q, ticker_sym=ticker_input)
                            render_manual_valuation_calculator(info, df_fin_a, ticker_input, df_fin_q=df_fin_q, synced_proj=_synced_proj_out)
                    commit_slot_key("_rendered_dash_section_key", _dash_sec_key)

            else:
                with slot_container(_dash_body, slot_container_key("mlx_dash", ticker_input)):
                    st.error(tr("error_failed_retrieve_data"))


    # ==========================================
    # PAGE 3: COMPARE STOCKS
    # ==========================================
    elif st.session_state.page_selector == "Compare":
        st.title(tr("stock_comparison_page"))
    
        primary_ticker = st.session_state.get("_compare_t1_val") or st.session_state.selected_ticker
        _default_t2 = st.session_state.get("_compare_t2_val") or ("AAPL" if primary_ticker.upper() != "AAPL" else "NVDA")
    
        col_input1, col_input2 = st.columns(2)
        t1 = col_input1.text_input(tr("ticker_input_placeholder") + " 1", primary_ticker, key="compare_t1").upper().strip()
        t2 = col_input2.text_input(tr("enter_ticker_compare").format(primary=primary_ticker), _default_t2, key="compare_t2").upper().strip()
        if t1:
            st.session_state._compare_t1_val = t1
        if t2:
            st.session_state._compare_t2_val = t2
        _sync_query_params()
    
        if t1 and t2:
            with st.spinner(tr("pulling_data").format(ticker=f"{t1} & {t2}")):
                df_fin1, df_bs1, df_cf1, _, _, _, history1, info1 = fetch_financial_data(t1)
                df_fin2, df_bs2, df_cf2, _, _, _, history2, info2 = fetch_financial_data(t2)
            
            if info1 and info2 and history1 is not None and not history1.empty and history2 is not None and not history2.empty:
                st.markdown(f"### {tr('comparison_summary').format(ticker1=t1, ticker2=t2)}")
            
                col_card1, col_card2 = st.columns(2)

                with col_card1:
                    name1 = info1.get('longName', t1)
                    sec1 = info1.get('sector', 'N/A')
                    ind1 = info1.get('industry', 'N/A')
                    if st.session_state.language == "he":
                        sec1 = translate_text(sec1)
                        ind1 = translate_text(ind1)
                    st.subheader(f"{name1} ({t1})")
                    st.write(f"**{tr('sector')}:** {sec1}")
                    st.write(f"**{tr('industry')}:** {ind1}")
                
                with col_card2:
                    name2 = info2.get('longName', t2)
                    sec2 = info2.get('sector', 'N/A')
                    ind2 = info2.get('industry', 'N/A')
                    if st.session_state.language == "he":
                        sec2 = translate_text(sec2)
                        ind2 = translate_text(ind2)
                    st.subheader(f"{name2} ({t2})")
                    st.write(f"**{tr('sector')}:** {sec2}")
                    st.write(f"**{tr('industry')}:** {ind2}")
            
                metrics_data = []
            
                def format_val(val, fmt_type, info_dict=None):
                    if val is None or pd.isna(val) or val == 'N/A':
                        return 'N/A'
                    if fmt_type == "pct":
                        # All info percentages (ROE, ROA, margins) are strictly fractions (e.g. 1.179 -> 117.90%)
                        return fmt_pct(val, 2)
                    elif fmt_type == "x":
                        return fmt_ratio(val, 2)
                    elif fmt_type == "money":
                        return fmt_money(val, "USD")
                    elif fmt_type == "currency":
                        curr_code = _norm_currency_code((info_dict or {}).get("_trade_currency") or (info_dict or {}).get("currency", "USD"))
                        return fmt_price(val, curr_code)
                    return fmt_num(val, 2)

                def add_comparison_row(label_en, val1, val2, fmt_type):
                    v1_str = format_val(val1, fmt_type, info1)
                    v2_str = format_val(val2, fmt_type, info2)
                    metrics_data.append({
                        tr("metric_column"): get_label(label_en),
                        t1: v1_str,
                        t2: v2_str
                    })

                add_comparison_row("Current Price", info1.get('currentPrice'), info2.get('currentPrice'), "currency")
            
                mc1 = info1.get('marketCap')
                _mc1_curr = _norm_currency_code(info1.get("_trade_currency") or info1.get("currency", "USD"))
                if mc1 and _mc1_curr != "USD":
                    _fx_mc1, _ = get_fx_data(_mc1_curr, "USD")
                    if _fx_mc1 and _fx_mc1 > 0:
                        mc1 = float(mc1) * float(_fx_mc1)
                mc2 = info2.get('marketCap')
                _mc2_curr = _norm_currency_code(info2.get("_trade_currency") or info2.get("currency", "USD"))
                if mc2 and _mc2_curr != "USD":
                    _fx_mc2, _ = get_fx_data(_mc2_curr, "USD")
                    if _fx_mc2 and _fx_mc2 > 0:
                        mc2 = float(mc2) * float(_fx_mc2)
                add_comparison_row("Market Cap (USD)", mc1, mc2, "money")
                add_comparison_row("Diluted EPS (TTM)", info1.get('trailingEps'), info2.get('trailingEps'), "currency")
                add_comparison_row("P/E Ratio (TTM)", info1.get('trailingPE'), info2.get('trailingPE'), "x")
                add_comparison_row("P/S Ratio (TTM)", info1.get('priceToSalesTrailing12Months'), info2.get('priceToSalesTrailing12Months'), "x")
                add_comparison_row("Price/Book Ratio (MRQ)", info1.get('priceToBook'), info2.get('priceToBook'), "x")
                add_comparison_row("PEG Ratio", info1.get('pegRatio'), info2.get('pegRatio'), "x")
            
                add_comparison_row("Current Ratio (MRQ)", info1.get('currentRatio'), info2.get('currentRatio'), "x")
            
                de1 = normalize_debt_to_equity_ratio(info1.get('debtToEquity'))
                de2 = normalize_debt_to_equity_ratio(info2.get('debtToEquity'))
                add_comparison_row("Debt to Equity Ratio (MRQ)", de1, de2, "x")
            
                add_comparison_row("Gross Margin (TTM)", info1.get('grossMargins'), info2.get('grossMargins'), "pct")
                add_comparison_row("Operating Margin (TTM)", info1.get('operatingMargins'), info2.get('operatingMargins'), "pct")
                add_comparison_row("Return on Equity (ROE, TTM)", info1.get('returnOnEquity'), info2.get('returnOnEquity'), "pct")
                add_comparison_row("Return on Assets (ROA, TTM)", info1.get('returnOnAssets'), info2.get('returnOnAssets'), "pct")
            
                st.markdown("---")
                st.table(pd.DataFrame(metrics_data))
            
                st.markdown("---")
                st.subheader(tr("relative_performance_1y"))
            
                hist1 = history1.tail(252).copy()
                hist2 = history2.tail(252).copy()
            
                if not hist1.empty and not hist2.empty:
                    hist1['Normalized'] = (hist1['Close'] / hist1['Close'].iloc[0] - 1) * 100
                    hist2['Normalized'] = (hist2['Close'] / hist2['Close'].iloc[0] - 1) * 100
                
                    fig_comp = go.Figure()
                    fig_comp.add_trace(go.Scatter(x=hist1.index, y=hist1['Normalized'], name=t1, line=dict(color='#3182CE', width=2.5)))
                    fig_comp.add_trace(go.Scatter(x=hist2.index, y=hist2['Normalized'], name=t2, line=dict(color='#DD6B20', width=2.5)))
                
                    fig_comp.update_layout(
                        xaxis_title=tr("date_label"),
                        yaxis_title=tr("percentage"),
                        hovermode="x unified",
                        margin=dict(t=30, b=20, l=40, r=40),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                    )
                    st.plotly_chart(fig_comp, use_container_width=True)

                # --- Financial Statement Charts Comparison ---
                st.markdown("---")
                st.subheader(get_label("Financial Statements Comparison"))

                _cmp_fc1 = _norm_currency_code(info1.get("_financial_currency") or info1.get("financialCurrency") or "USD")
                _cmp_fc2 = _norm_currency_code(info2.get("_financial_currency") or info2.get("financialCurrency") or "USD")
                df_fin1_usd = _convert_statement_df_to_usd(df_fin1, _cmp_fc1, is_quarterly=False) if _cmp_fc1 != "USD" else df_fin1
                df_fin2_usd = _convert_statement_df_to_usd(df_fin2, _cmp_fc2, is_quarterly=False) if _cmp_fc2 != "USD" else df_fin2
                df_cf1_usd = _convert_statement_df_to_usd(df_cf1, _cmp_fc1, is_quarterly=False) if _cmp_fc1 != "USD" else df_cf1
                df_cf2_usd = _convert_statement_df_to_usd(df_cf2, _cmp_fc2, is_quarterly=False) if _cmp_fc2 != "USD" else df_cf2

                # 1. Revenue Comparison
                st.write(f"##### {get_label('Annual Revenue')}")
                rev_col1 = 'Total Revenue' if (df_fin1_usd is not None and not df_fin1_usd.empty and 'Total Revenue' in df_fin1_usd.columns) else (
                    'Operating Revenue' if (df_fin1_usd is not None and not df_fin1_usd.empty and 'Operating Revenue' in df_fin1_usd.columns) else None)
                rev_col2 = 'Total Revenue' if (df_fin2_usd is not None and not df_fin2_usd.empty and 'Total Revenue' in df_fin2_usd.columns) else (
                    'Operating Revenue' if (df_fin2_usd is not None and not df_fin2_usd.empty and 'Operating Revenue' in df_fin2_usd.columns) else None)
            
                fig_rev = go.Figure()
                if rev_col1 and not df_fin1_usd[rev_col1].dropna().empty:
                    s1 = df_fin1_usd[rev_col1] / 1e9
                    fig_rev.add_trace(go.Bar(x=s1.index, y=s1, name=f"{t1} - {tr('revenue')}", marker_color='#3182CE'))
                if rev_col2 and not df_fin2_usd[rev_col2].dropna().empty:
                    s2 = df_fin2_usd[rev_col2] / 1e9
                    fig_rev.add_trace(go.Bar(x=s2.index, y=s2, name=f"{t2} - {tr('revenue')}", marker_color='#DD6B20'))
                fig_rev.update_layout(
                    barmode='group',
                    yaxis_title=tr("billions_usd"),
                    xaxis=dict(type='category'),
                    margin=dict(t=10, b=20, l=40, r=40),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                st.plotly_chart(fig_rev, use_container_width=True)

                # 2. Net Income Comparison
                st.write(f"##### {get_label('Annual Net Income')}")
                ni_col1 = 'Net Income' if (df_fin1_usd is not None and not df_fin1_usd.empty and 'Net Income' in df_fin1_usd.columns) else None
                ni_col2 = 'Net Income' if (df_fin2_usd is not None and not df_fin2_usd.empty and 'Net Income' in df_fin2_usd.columns) else None
            
                fig_ni = go.Figure()
                if ni_col1 and not df_fin1_usd[ni_col1].dropna().empty:
                    s1 = df_fin1_usd[ni_col1] / 1e9
                    fig_ni.add_trace(go.Bar(x=s1.index, y=s1, name=f"{t1} - {tr('net_income_bottom_line')}", marker_color='#3182CE'))
                if ni_col2 and not df_fin2_usd[ni_col2].dropna().empty:
                    s2 = df_fin2_usd[ni_col2] / 1e9
                    fig_ni.add_trace(go.Bar(x=s2.index, y=s2, name=f"{t2} - {tr('net_income_bottom_line')}", marker_color='#DD6B20'))
                fig_ni.update_layout(
                    barmode='group',
                    yaxis_title=tr("billions_usd"),
                    xaxis=dict(type='category'),
                    margin=dict(t=10, b=20, l=40, r=40),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                st.plotly_chart(fig_ni, use_container_width=True)

                # 3. Free Cash Flow Comparison
                st.write(f"##### {get_label('Annual Free Cash Flow (FCF)')}")
                fcf_col1 = 'Free Cash Flow' if (df_cf1_usd is not None and not df_cf1_usd.empty and 'Free Cash Flow' in df_cf1_usd.columns) else None
                fcf_col2 = 'Free Cash Flow' if (df_cf2_usd is not None and not df_cf2_usd.empty and 'Free Cash Flow' in df_cf2_usd.columns) else None
            
                fig_fcf = go.Figure()
                if fcf_col1 and not df_cf1_usd[fcf_col1].dropna().empty:
                    s1 = df_cf1_usd[fcf_col1] / 1e9
                    fig_fcf.add_trace(go.Bar(x=s1.index, y=s1, name=f"{t1} - {tr('free_cash_flow')}", marker_color='#3182CE'))
                if fcf_col2 and not df_cf2_usd[fcf_col2].dropna().empty:
                    s2 = df_cf2_usd[fcf_col2] / 1e9
                    fig_fcf.add_trace(go.Bar(x=s2.index, y=s2, name=f"{t2} - {tr('free_cash_flow')}", marker_color='#DD6B20'))
                fig_fcf.update_layout(
                    barmode='group',
                    yaxis_title=tr("billions_usd"),
                    xaxis=dict(type='category'),
                    margin=dict(t=10, b=20, l=40, r=40),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                st.plotly_chart(fig_fcf, use_container_width=True)

                # 4. Profit Margin Comparison
                st.write(f"##### {get_label('Profit Margin Comparison')}")
                fig_margin = go.Figure()
                if rev_col1 and ni_col1 and not df_fin1[rev_col1].dropna().empty and not df_fin1[ni_col1].dropna().empty:
                    m1 = (df_fin1[ni_col1] / df_fin1[rev_col1]) * 100
                    fig_margin.add_trace(go.Scatter(x=m1.index, y=m1, name=f"{t1} - {tr('profit_margin')}", line=dict(color='#3182CE', width=2.5)))
                if rev_col2 and ni_col2 and not df_fin2[rev_col2].dropna().empty and not df_fin2[ni_col2].dropna().empty:
                    m2 = (df_fin2[ni_col2] / df_fin2[rev_col2]) * 100
                    fig_margin.add_trace(go.Scatter(x=m2.index, y=m2, name=f"{t2} - {tr('profit_margin')}", line=dict(color='#DD6B20', width=2.5)))
                fig_margin.update_layout(
                    yaxis_title=tr("percentage"),
                    xaxis=dict(type='category'),
                    margin=dict(t=10, b=20, l=40, r=40),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                st.plotly_chart(fig_margin, use_container_width=True)
            else:
                st.error(tr("error_failed_retrieve_data"))


    # ==========================================
    # PAGE 2: WATCHLIST
    # ==========================================
    elif st.session_state.page_selector == "Watchlist":
        st.title(tr("my_stock_watchlist"))
        if IS_CLOUD_MODE:
            st.caption(
                "ℹ️ מצב ענן (Browser Session): שינויים ברשימת המעקב נשמרים למשך הסשן הנוכחי בדפדפן ומתאפסים ברענון מלא."
                if st.session_state.language == "he"
                else "ℹ️ Cloud Session Mode: Watchlist changes persist for your current browser session and reset on a full page reload."
            )
        else:
            st.caption(
                "💾 מצב מקומי: רשימות המעקב נשמרות אוטומטית בקובץ watchlists.json."
                if st.session_state.language == "he"
                else "💾 Local Mode: Watchlist changes are persisted automatically to watchlists.json."
            )

        # Callback function to handle navigation safely
        def navigate_to_dashboard(target_ticker: str):
            st.session_state.selected_ticker = target_ticker
            st.session_state.page_selector = "Dashboard"

        # Multiple watchlist selection and deletion
        col_sel, col_del = st.columns([3, 2], vertical_alignment="bottom")
        watchlist_options = list(st.session_state.watchlists.keys())
        try:
            active_idx = watchlist_options.index(st.session_state.active_watchlist)
        except ValueError:
            active_idx = 0

        selected_wl = col_sel.selectbox(
            tr("select_watchlist"),
            watchlist_options,
            index=active_idx,
            key="active_watchlist_selector"
        )

        if selected_wl != st.session_state.active_watchlist:
            st.session_state.active_watchlist = selected_wl
            st.session_state.watchlist = st.session_state.watchlists[selected_wl]
            st.rerun()

        if col_del.button(tr("delete_watchlist_btn"), key="btn_del_wl", use_container_width=True):
            if len(st.session_state.watchlists) > 1:
                del st.session_state.watchlists[st.session_state.active_watchlist]
                save_watchlists(st.session_state.watchlists)
                st.session_state.active_watchlist = list(st.session_state.watchlists.keys())[0]
                st.session_state.watchlist = st.session_state.watchlists[st.session_state.active_watchlist]
                st.success(tr("watchlist_deleted"))
                st.rerun()
            else:
                st.error(tr("cannot_delete_last_watchlist"))

        # Expanders for Watchlist Creation and Section Creation
        col_exp1, col_exp2 = st.columns(2)
    
        with col_exp1.expander("➕ " + tr("create_watchlist")):
            with st.form(key="create_watchlist_form", clear_on_submit=True):
                new_wl_name = st.text_input(tr("enter_watchlist_name")).strip()
                submit_wl = st.form_submit_button(label=tr("add_watchlist_btn"))
                if submit_wl and new_wl_name:
                    if new_wl_name not in st.session_state.watchlists:
                        # New watchlist starts with a default "General" section
                        st.session_state.watchlists[new_wl_name] = [{"title": "General", "tickers": []}]
                        save_watchlists(st.session_state.watchlists)
                        st.session_state.active_watchlist = new_wl_name
                        st.session_state.watchlist = st.session_state.watchlists[new_wl_name]
                        st.success(tr("watchlist_created").format(name=new_wl_name))
                        st.rerun()
                    else:
                        st.warning(tr("watchlist_exists"))

        with col_exp2.expander("📁 " + tr("create_section")):
            with st.form(key="create_section_form", clear_on_submit=True):
                new_sec_name = st.text_input(tr("enter_section_name")).strip()
                submit_sec = st.form_submit_button(label=tr("add_section_btn"))
                if submit_sec and new_sec_name:
                    # Add section to active watchlist sections
                    existing_titles = [s["title"] for s in st.session_state.watchlist]
                    if new_sec_name not in existing_titles:
                        st.session_state.watchlist.append({"title": new_sec_name, "tickers": []})
                        st.session_state.last_selected_section = new_sec_name
                        save_watchlists(st.session_state.watchlists)
                        st.success(tr("section_created").format(name=new_sec_name))
                        st.rerun()
                    else:
                        st.warning(tr("section_exists"))

        # Drag and Drop Reordering & Moving Tickers between Sections
        if st.session_state.watchlist:
            with st.expander(tr("reorder_drag_drop"), expanded=False):
                try:
                    from streamlit_sortables import sort_items
                    _has_sortables = True
                except ImportError:
                    _has_sortables = False
                if _has_sortables:
                    sortable_data = [
                        {"header": section["title"], "items": section["tickers"]}
                        for section in st.session_state.watchlist
                    ]
                    sort_key = f"sort_wl_{st.session_state.active_watchlist}"
                    sorted_data = sort_items(sortable_data, multi_containers=True, key=sort_key)

                    data_changed = False
                    if sorted_data:
                        for idx, sec in enumerate(st.session_state.watchlist):
                            if idx < len(sorted_data):
                                new_title = sorted_data[idx].get("header", sec["title"])
                                new_tickers = sorted_data[idx].get("items", sec["tickers"])
                                new_tickers = [str(t).upper().strip() for t in new_tickers if t]

                                if sec["title"] != new_title or sec["tickers"] != new_tickers:
                                    sec["title"] = new_title
                                    sec["tickers"] = new_tickers
                                    data_changed = True

                    if data_changed:
                        save_watchlists(st.session_state.watchlists)
                        st.rerun()
                else:
                    st.info("Drag-and-drop sorting requires `streamlit-sortables`. You can still add/remove tickers below.")

        # Add ticker to a specific section of the active watchlist
        with st.form(key="add_ticker_form", clear_on_submit=True):
            col_t1, col_t2 = st.columns(2)
            new_ticker = col_t1.text_input(tr("enter_ticker_to_add")).upper().strip()
        
            # Select target section
            section_options = [s["title"] for s in st.session_state.watchlist] if st.session_state.watchlist else ["General"]
        
            # Get active index for the section selectbox to keep the user on the same section
            default_sec_idx = 0
            if "last_selected_section" in st.session_state and st.session_state.last_selected_section in section_options:
                default_sec_idx = section_options.index(st.session_state.last_selected_section)
            
            target_section_title = col_t2.selectbox(
                tr("select_section_to_add"), 
                section_options,
                index=default_sec_idx
            )
        
            submit_button = st.form_submit_button(label=tr("add_to_watchlist"))

            if submit_button and new_ticker and target_section_title:
                # If the watchlist has no sections (should not happen, but safe fallback)
                if not st.session_state.watchlist:
                    st.session_state.watchlist.append({"title": "General", "tickers": []})
            
                # Find the section and append the ticker
                for section in st.session_state.watchlist:
                    if section["title"] == target_section_title:
                        # Check if ticker already exists in any section of this watchlist
                        ticker_exists = any(new_ticker in s["tickers"] for s in st.session_state.watchlist)
                        if not ticker_exists:
                            section["tickers"].append(new_ticker)
                            st.session_state.last_selected_section = target_section_title
                            save_watchlists(st.session_state.watchlists)
                            st.success(tr("ticker_added_success").format(ticker=new_ticker))
                            st.rerun()
                        else:
                            st.warning(tr("ticker_already_watchlist"))

        # Fetch live price data once per ticker (across all sections) to optimize loading speed
        all_tickers = []
        for section in st.session_state.watchlist:
            all_tickers.extend(section["tickers"])
        all_tickers = list(dict.fromkeys(all_tickers)) # Deduplicate

        price_cache = {}
        if all_tickers:
            with st.spinner(tr("pulling_data").format(ticker="watchlist")):
                for ticker in all_tickers:
                    price, change, symbol = get_live_price_info(ticker)
                    price_cache[ticker] = {"Price": price, "Change (%)": change, "Symbol": symbol}

        # Render overall watchlist performance comparison chart
        valid_wl_data = []
        for ticker, info in price_cache.items():
            if info["Price"] is not None:
                valid_wl_data.append({"Ticker": ticker, "Price": info["Price"], "Change (%)": info["Change (%)"]})

        if valid_wl_data:
            df_wl = pd.DataFrame(valid_wl_data)
            colors = ['#10B981' if c >= 0 else '#EF4444' for c in df_wl["Change (%)"]]
        
            fig_wl = go.Figure()
            fig_wl.add_trace(go.Bar(
                x=df_wl["Ticker"],
                y=df_wl["Change (%)"],
                marker_color=colors,
                text=df_wl["Change (%)"].round(2).astype(str) + '%',
                textposition='auto',
                opacity=0.85
            ))
        
            fig_wl.update_layout(
                title=f"<b>{tr('watchlist_performance')}</b>",
                yaxis_title=tr("percentage"),
                xaxis=dict(type='category'),
                margin=dict(t=50, b=20, l=40, r=40),
                height=320
            )
            st.plotly_chart(fig_wl, use_container_width=True)
            st.markdown("---")

        # Load Screener Fundamental Quality Scores (0-100 + rank) for Watchlist badges (0ms local lookup, Layer A Item 5)
        _wl_score_map = {}
        _wl_snap_ts = ""
        _wl_snap_total = 0
        try:
            _wl_sc_cache = load_screener_cache()
            if _wl_sc_cache and isinstance(_wl_sc_cache.get("all_stocks"), list):
                _wl_all_s = _wl_sc_cache["all_stocks"]
                _wl_snap_total = len(_wl_all_s)
                _wl_snap_ts = str(_wl_sc_cache.get("timestamp") or "")
                for _r_idx, _s_row in enumerate(_wl_all_s, start=1):
                    _stkr = str(_s_row.get("ticker", "")).strip().upper()
                    _sc_v = _s_row.get("composite_score")
                    if _stkr and _sc_v is not None and not pd.isna(_sc_v) and float(_sc_v) > 0:
                        _entry = {"score": float(_sc_v), "rank": _r_idx, "total": _wl_snap_total}
                        _wl_score_map[_stkr] = _entry
                        _wl_score_map[_stkr.replace("-", ".")] = _entry
                        _wl_score_map[_stkr.replace(".", "-")] = _entry
        except Exception:
            pass

        if all_tickers:
            if _wl_score_map:
                _sc_note_en = (
                    f"🏆 **Quality Scores (0–100)** sourced from the S&P 500 & NASDAQ 15-Metric Snapshot "
                    f"(as of **{_wl_snap_ts or 'latest'}** · {_wl_snap_total} ranked stocks). "
                    f"Tickers outside that index show `Score: N/A` — click **Analyze** for live Moat & Forensic scoring."
                )
                _sc_note_he = (
                    f"🏆 **ציוני איכות (0–100)** מתוך תמונת הסקרינר (15 מדדים ל-S&P 500 ו-NASDAQ, "
                    f"נכון ל-**{_wl_snap_ts or 'עדכני'}** · {_wl_snap_total} מניות). "
                    f"מניות מחוץ למדד מציגות `Score: N/A` — לחץ **Analyze** לציון Moat ו-Forensic חי."
                )
                st.caption(_sc_note_he if st.session_state.language == "he" else _sc_note_en)
            else:
                st.info(
                    "ℹ️ ציוני האיכות ל-Watchlist אינם זמינים כרגע (לא נמצאה תמונת סקרינר שמורה). לחץ Analyze בכל מניה לחישוב ציון חי."
                    if st.session_state.language == "he"
                    else "ℹ️ Watchlist quality scores are currently unavailable (no screener snapshot loaded). Click Analyze on any ticker for live Moat & Forensic scoring."
                )

        # Render sections and tickers
        if st.session_state.watchlist:
            for idx, section in enumerate(st.session_state.watchlist):
                col_sec_title, col_sec_del = st.columns([5, 1], vertical_alignment="center")
                col_sec_title.markdown(f"#### 📁 {section['title']}")
            
                # Allow deleting section
                if col_sec_del.button("🗑️ " + tr("delete_section"), key=f"del_sec_{section['title']}_{idx}", use_container_width=True):
                    st.session_state.watchlist.remove(section)
                    save_watchlists(st.session_state.watchlists)
                    st.success(tr("section_deleted"))
                    st.rerun()

                if section["tickers"]:
                    for t_idx, ticker in enumerate(section["tickers"]):
                        cache = price_cache.get(ticker, {"Price": None, "Change (%)": None, "Symbol": "$"})
                        price = cache["Price"]
                        change = cache["Change (%)"]
                        symbol = cache.get("Symbol", "$")
                        _sc_info = _wl_score_map.get(str(ticker).strip().upper()) or _wl_score_map.get(str(ticker).strip().upper().replace(".", "-"))
                        if _sc_info:
                            _sv = _sc_info["score"]
                            _rk = _sc_info["rank"]
                            _sc_col = "#089981" if _sv >= 70.0 else ("#f0b90b" if _sv >= 45.0 else "#f23645")
                            _score_badge_html = (
                                f'<span title="Moatlyx 15-Metric Quality Score (as of {_wl_snap_ts})" '
                                f'style="background:{_sc_col}22;color:{_sc_col};border:1px solid {_sc_col}55;'
                                f'padding:3px 9px;border-radius:5px;font-size:11.5px;font-weight:700;white-space:nowrap;">'
                                f'🏆 {_sv:.1f}/100 (#{_rk})</span>'
                            )
                        else:
                            _score_badge_html = (
                                '<span title="Outside S&P 500 & NASDAQ screener snapshot — click Analyze for live Moat & Forensic score" '
                                'style="background:rgba(148,163,184,0.12);color:#94a3b8;border:1px solid rgba(148,163,184,0.28);'
                                'padding:3px 9px;border-radius:5px;font-size:11px;font-weight:600;white-space:nowrap;">'
                                'Score: N/A</span>'
                            )

                        with st.container(key=slot_container_key("mlx_wl_row", idx, t_idx, ticker)):
                            if price is not None:
                                company_name = get_company_name(ticker)
                                change_color = "#089981" if change >= 0 else "#f23645"
                                change_sign = "+" if change >= 0 else ""

                                align_text = "right" if st.session_state.language == "he" else "left"
                                align_price = "left" if st.session_state.language == "he" else "right"
                                flex_dir = "row-reverse" if st.session_state.language == "he" else "row"

                                col_card, col_btn, col_remove = st.columns([6, 2, 1], vertical_alignment="center")

                                card_html = (
                                    f'<div style="background-color:#1c2030;border:1px solid #2a2e39;border-radius:8px;'
                                    f'padding:10px 15px;display:flex;flex-direction:{flex_dir};justify-content:space-between;'
                                    f'align-items:center;flex-wrap:wrap;gap:8px;font-family:Outfit,Rubik,sans-serif;min-height:52px;">'
                                    f'<div style="display:flex;flex-direction:column;text-align:{align_text};">'
                                    f'<span style="font-size:15px;font-weight:bold;color:#ffffff;">{ticker}</span>'
                                    f'<span style="font-size:10px;color:#848e9c;margin-top:1px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:180px;">{company_name}</span>'
                                    f'</div>'
                                    f'<div style="display:flex;flex-direction:{flex_dir};align-items:center;gap:10px;flex-wrap:wrap;text-align:{align_price};">'
                                    f'{_score_badge_html}'
                                    f'<span style="font-size:14px;font-weight:bold;color:#ffffff;">{symbol}{price:.2f}</span>'
                                    f'<span style="background-color:{change_color}20;color:{change_color};border:1px solid {change_color}40;'
                                    f'padding:3px 8px;border-radius:5px;font-size:12px;font-weight:600;min-width:60px;text-align:center;display:inline-block;">'
                                    f'{change_sign}{change:.2f}%</span>'
                                    f'</div></div>'
                                )
                                col_card.markdown(card_html, unsafe_allow_html=True)

                                col_btn.button(
                                    tr("analyze_ticker").format(ticker=ticker),
                                    key=f"btn_{ticker}_{section['title']}_{idx}",
                                    on_click=navigate_to_dashboard,
                                    args=(ticker,),
                                    use_container_width=True
                                )

                                if col_remove.button("🗑️", key=f"remove_{ticker}_{section['title']}_{idx}", help=tr("remove_from_watchlist"), use_container_width=True):
                                    section["tickers"].remove(ticker)
                                    save_watchlists(st.session_state.watchlists)
                                    st.rerun()
                            else:
                                col_card, col_btn, col_remove = st.columns([6, 2, 1], vertical_alignment="center")
                                col_card.markdown(
                                    f'<div style="background-color:#1c2030;border:1px solid #2a2e39;border-radius:8px;padding:10px 15px;'
                                    f'display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;min-height:52px;">'
                                    f'<span style="font-size:15px;font-weight:700;color:#ffffff;">{ticker}</span>'
                                    f'<div style="display:flex;align-items:center;gap:10px;">{_score_badge_html}'
                                    f'<span style="color:#fbbf24;font-size:12px;font-weight:600;" title="Live quote unavailable from Yahoo feed">N/A — Live quote unavailable</span></div>'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )
                                col_btn.button(
                                    tr("analyze_ticker").format(ticker=ticker),
                                    key=f"btn_na_{ticker}_{section['title']}_{idx}",
                                    on_click=navigate_to_dashboard,
                                    args=(ticker,),
                                    use_container_width=True,
                                )
                                if col_remove.button("🗑️", key=f"remove_na_{ticker}_{section['title']}_{idx}", help=tr("remove_from_watchlist"), use_container_width=True):
                                    section["tickers"].remove(ticker)
                                    save_watchlists(st.session_state.watchlists)
                                    st.rerun()
                else:
                    st.info("This section is currently empty. Add tickers to it above!")
                st.markdown("---")
        else:
            st.info("Watchlist is currently empty. Add a section above first!")


    # ==========================================
    # PAGE 3: PORTFOLIO
    # ==========================================
    elif st.session_state.page_selector == "Portfolio":
        st.title(tr("portfolio"))

        if "portfolio_dict" not in st.session_state:
            st.session_state.portfolio_dict = load_portfolio()
        
        portfolio_options = list(st.session_state.portfolio_dict.keys())
        if "active_portfolio" not in st.session_state or st.session_state.active_portfolio not in portfolio_options:
            st.session_state.active_portfolio = portfolio_options[0] if portfolio_options else "Discount"
        
        if st.session_state.active_portfolio not in st.session_state.portfolio_dict:
            st.session_state.portfolio_dict[st.session_state.active_portfolio] = []
        
        portfolio_data = st.session_state.portfolio_dict[st.session_state.active_portfolio]

        # Clearly flag Demo Portfolio holdings in cloud mode so new visitors never mistake sample holdings for real money
        _has_demo_holdings = any(str(item.get("id", "")).startswith("demo_") for item in portfolio_data)
        if IS_CLOUD_MODE and _has_demo_holdings:
            _demo_msg = (
                "🧪 **תיק דמו להמחשה (Demo Portfolio):** האחזקות המוצגות כאן (`MSFT`, `NVDA`, `V`) הן דוגמה בלבד ואינן הכסף שלך. ניתן לערוך, למחוק או להוסיף עסקאות חופשי (נשמר למשך הסשן הנוכחי)."
                if st.session_state.language == "he"
                else "🧪 **Demo Portfolio — Sample Holdings (Not Your Real Money):** `MSFT`, `NVDA`, and `V` are pre-loaded sample positions for demonstration. Feel free to edit, delete, or add your own holdings (saved for your current browser session)."
            )
            st.warning(_demo_msg)

        # Auto-refresh live prices once per session on Portfolio load so Today's Change is never stuck at $0.00!
        _port_refresh_key = f"_port_live_synced_{st.session_state.active_portfolio}"
        if portfolio_data and not st.session_state.get(_port_refresh_key):
            _syms_to_sync = list({str(item.get("symbol", "")).upper().strip() for item in portfolio_data if item.get("symbol")})
            if _syms_to_sync:
                _p_http = _get_shared_http_session()
                def _fetch_port_quote(sym):
                    try:
                        h, _ = _fetch_direct_yahoo_chart(sym, range_str="5d", http_sess=_p_http)
                        if h is not None and not h.empty and "Close" in h.columns:
                            scale = 0.01 if sym.endswith(".TA") else 1.0
                            c_s = h["Close"].dropna()
                            cur_p = float(c_s.iloc[-1]) * scale
                            prev_p = float(c_s.iloc[-2]) * scale if len(c_s) >= 2 else cur_p
                            return sym, cur_p, prev_p
                    except Exception:
                        pass
                    return sym, None, None
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(_syms_to_sync))) as _pex:
                    _q_map = {s: (cp, pp) for s, cp, pp in _pex.map(_fetch_port_quote, _syms_to_sync) if cp is not None}
                for item in portfolio_data:
                    s_u = str(item.get("symbol", "")).upper().strip()
                    if s_u in _q_map:
                        item["currentPrice"], item["prevClosePrice"] = _q_map[s_u]
                st.session_state[_port_refresh_key] = pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC")
        if st.session_state.get(_port_refresh_key):
            st.caption(f"🕒 {'מחירים עודכנו לאחרונה:' if st.session_state.language == 'he' else 'Live prices updated:'} {st.session_state[_port_refresh_key]}")
    
        # Sort: open positions first (remaining_qty > 0), then by largest current total value
        def get_portfolio_sort_key(item_stock):
            metrics = calculate_stock_metrics(item_stock)
            is_open = 1 if metrics["remaining_qty"] > 0 else 0
            total_val = metrics["current_total_value"]
            return (is_open, total_val)
        
        portfolio_data.sort(key=get_portfolio_sort_key, reverse=True)
    
        if "display_currency" not in st.session_state:
            st.session_state.display_currency = "USD"
        
        if "usd_rate" not in st.session_state:
            with st.spinner("Fetching live exchange rate..."):
                st.session_state.usd_rate = get_usd_ils_rate()

        # Display dynamic toast notifications if set
        if "portfolio_toast" in st.session_state and st.session_state.portfolio_toast:
            st.toast(st.session_state.portfolio_toast, icon="✅")
            st.session_state.portfolio_toast = None

        # Portfolio Selection & Creation UI
        col_sel, col_del = st.columns([3, 2], vertical_alignment="bottom")
        selected_port = col_sel.selectbox(
            tr("portfolio_select"),
            portfolio_options,
            index=portfolio_options.index(st.session_state.active_portfolio) if st.session_state.active_portfolio in portfolio_options else 0,
            key="active_portfolio_selector"
        )
        if selected_port != st.session_state.active_portfolio:
            st.session_state.active_portfolio = selected_port
            st.rerun()
        
        if col_del.button("🗑️ " + tr("portfolio_delete_btn"), key="btn_del_port", use_container_width=True):
            if len(portfolio_options) > 1:
                del st.session_state.portfolio_dict[st.session_state.active_portfolio]
                save_portfolio(st.session_state.portfolio_dict)
                st.session_state.active_portfolio = list(st.session_state.portfolio_dict.keys())[0]
                st.session_state.portfolio_toast = tr("portfolio_deleted")
                st.rerun()
            else:
                st.error(tr("cannot_delete_last_portfolio"))

        with st.expander("📁 " + tr("portfolio_create")):
            with st.form(key="create_portfolio_form", clear_on_submit=True):
                new_port_name = st.text_input(tr("portfolio_enter_name")).strip()
                submit_port = st.form_submit_button(label=tr("portfolio_create_btn"))
                if submit_port and new_port_name:
                    if new_port_name not in st.session_state.portfolio_dict:
                        st.session_state.portfolio_dict[new_port_name] = [
                            {
                                "id": f"{pd.Timestamp.now().timestamp()}_init",
                                "symbol": "TICKER",
                                "currency": "USD",
                                "buys": [{"p": 0.0, "q": 0.0}],
                                "sells": [],
                                "currentPrice": 0.0,
                                "prevClosePrice": 0.0,
                                "locked": False
                            }
                        ]
                        save_portfolio(st.session_state.portfolio_dict)
                        st.session_state.active_portfolio = new_port_name
                        st.session_state.portfolio_toast = f"Portfolio '{new_port_name}' created!"
                        st.rerun()
                    else:
                        st.warning(tr("portfolio_exists"))

        # Header controls: Rate and Display Currency
        col_rate, col_curr = st.columns([1, 1], vertical_alignment="bottom")
    
        with col_rate:
            usd_rate_val = st.number_input(
                tr("portfolio_exchange_rate"),
                value=st.session_state.usd_rate,
                step=0.01,
                format="%.4f"
            )
            if usd_rate_val != st.session_state.usd_rate:
                st.session_state.usd_rate = usd_rate_val
                st.rerun()

        with col_curr:
            display_curr_options = ["USD", "ILS"]
            selected_display_curr = st.radio(
                tr("select_view"),
                display_curr_options,
                index=display_curr_options.index(st.session_state.display_currency),
                horizontal=True
            )
            if selected_display_curr != st.session_state.display_currency:
                st.session_state.display_currency = selected_display_curr
                st.rerun()

        # Toolbar buttons
        st.markdown("### " + tr("portfolio_actions"))
        col_btn1, col_btn2, col_btn3, col_btn4 = st.columns(4)
    
        with col_btn1:
            if st.button("➕ " + tr("portfolio_add_position"), key="add_stock_pos", use_container_width=True):
                import random
                portfolio_data.append({
                    "id": f"{pd.Timestamp.now().timestamp()}_{random.random()}",
                    "symbol": "TICKER",
                    "currency": "USD",
                    "buys": [{"p": 0.0, "q": 0.0}],
                    "sells": [],
                    "currentPrice": 0.0,
                    "prevClosePrice": 0.0,
                    "locked": False
                })
                save_portfolio(st.session_state.portfolio_dict)
                st.session_state.portfolio_toast = "Position added successfully!"
                st.rerun()

        with col_btn2:
            if st.button("🔄 " + tr("portfolio_update_prices"), key="update_stock_prices", use_container_width=True):
                updated_count = 0
                with st.spinner(tr("pulling_data").format(ticker="all")):
                    for s in portfolio_data:
                        if s.get("symbol") and not s.get("locked"):
                            live_price, prev_close = get_portfolio_live_price(s["symbol"], s["currency"])
                            if live_price is not None:
                                s["currentPrice"] = live_price
                                s["prevClosePrice"] = prev_close
                                updated_count += 1
                if updated_count > 0:
                    save_portfolio(st.session_state.portfolio_dict)
                    st.session_state.portfolio_toast = f"Updated {updated_count} stock prices successfully!"
                    st.rerun()

        with col_btn3:
            # Import CSV
            csv_file = st.file_uploader(tr("portfolio_import_csv"), type=["csv"], label_visibility="collapsed")
            if csv_file is not None:
                try:
                    imported_stocks = import_portfolio_csv(csv_file.read())
                    if imported_stocks:
                        st.session_state.portfolio_dict[st.session_state.active_portfolio] = imported_stocks
                        save_portfolio(st.session_state.portfolio_dict)
                        st.session_state.portfolio_toast = "CSV imported successfully!"
                        st.rerun()
                    else:
                        st.error("No valid positions found in CSV.")
                except Exception as ex:
                    st.error(f"Error: {ex}")

        with col_btn4:
            # Export CSV
            try:
                csv_bytes = export_portfolio_csv(portfolio_data)
                st.download_button(
                    label="📥 " + tr("portfolio_export_csv"),
                    data=csv_bytes,
                    file_name="portfolio_backup.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            except Exception as ex:
                st.error(f"Error: {ex}")

        # Calculations
        usd_rate = st.session_state.usd_rate if st.session_state.usd_rate > 0 else 1.0
        total_remaining_cost_usd = 0.0
        total_market_value_usd = 0.0
        total_realized_usd = 0.0
        total_unrealized_usd = 0.0
        total_daily_change_usd = 0.0
        total_prev_market_value_usd = 0.0

        for s in portfolio_data:
            m = calculate_stock_metrics(s)
            factor = 1.0 / usd_rate if s.get("currency") == "ILS" else 1.0
            total_remaining_cost_usd += m["remaining_cost_basis"] * factor
            total_market_value_usd += m["current_total_value"] * factor
            total_realized_usd += m["realized_pl"] * factor
            total_unrealized_usd += m["unrealized_pl"] * factor
        
            # Calculate daily change
            remaining_qty = m["remaining_qty"]
            curr_price = float(s.get("currentPrice", 0.0))
            prev_close = float(s.get("prevClosePrice", curr_price))
            cost_factor = 100.0 if s.get("currency") == "ILS" else 1.0
        
            daily_change_val = (curr_price - prev_close) * remaining_qty / cost_factor
            daily_change_usd = daily_change_val * factor
            total_daily_change_usd += daily_change_usd
        
            prev_val_usd = (prev_close * remaining_qty / cost_factor) * factor
            total_prev_market_value_usd += prev_val_usd

        total_profit_usd = total_realized_usd + total_unrealized_usd
        total_profit_pct = (total_profit_usd / (total_remaining_cost_usd + abs(total_realized_usd))) * 100.0 if (total_remaining_cost_usd + abs(total_realized_usd)) > 0 else 0.0
        open_return_pct = (total_unrealized_usd / total_remaining_cost_usd) * 100.0 if total_remaining_cost_usd > 0 else 0.0
        daily_change_pct = (total_daily_change_usd / total_prev_market_value_usd * 100.0) if total_prev_market_value_usd > 0 else 0.0

        display_factor = usd_rate if st.session_state.display_currency == "ILS" else 1.0
        sym = "₪" if st.session_state.display_currency == "ILS" else "$"

        # Cards layout - Row 1 (4 columns)
        col_card1, col_card2, col_card3, col_card4 = st.columns(4)
        with col_card1:
            st.markdown(render_portfolio_card(tr("portfolio_cost_basis"), f"{sym}{(total_remaining_cost_usd * display_factor):,.2f}", "neutral"), unsafe_allow_html=True)
        with col_card2:
            st.markdown(render_portfolio_card(tr("portfolio_market_value"), f"{sym}{(total_market_value_usd * display_factor):,.2f}", "warning" if total_market_value_usd >= total_remaining_cost_usd else "critical"), unsafe_allow_html=True)
        with col_card3:
            st.markdown(render_portfolio_card(tr("portfolio_realized_pl"), f"{sym}{(total_realized_usd * display_factor):,.2f}", "good" if total_realized_usd >= 0 else "critical"), unsafe_allow_html=True)
        with col_card4:
            st.markdown(render_portfolio_card(tr("portfolio_unrealized_pl"), f"{sym}{(total_unrealized_usd * display_factor):,.2f}", "good" if total_unrealized_usd >= 0 else "critical"), unsafe_allow_html=True)

        # Cards layout - Row 2 (3 columns)
        col_card5, col_card6, col_card7 = st.columns(3)
        with col_card5:
            st.markdown(render_portfolio_card(tr("portfolio_total_return"), f"{total_profit_pct:+.2f}%", "good" if total_profit_usd >= 0 else "critical"), unsafe_allow_html=True)
        with col_card6:
            st.markdown(render_portfolio_card(tr("portfolio_open_return"), f"{open_return_pct:+.2f}%", "good" if total_unrealized_usd >= 0 else "critical"), unsafe_allow_html=True)
        with col_card7:
            daily_change_str = f"{sym}{(total_daily_change_usd * display_factor):+,.2f} ({daily_change_pct:+.2f}%)"
            st.markdown(render_portfolio_card(tr("portfolio_today_change"), daily_change_str, "good" if total_daily_change_usd >= 0 else "critical"), unsafe_allow_html=True)

        # Visualizations section
        if portfolio_data:
            asset_labels = []
            asset_values = []
            for s in portfolio_data:
                m = calculate_stock_metrics(s)
                val_usd = m["current_total_value"] * (1.0 / usd_rate if s.get("currency") == "ILS" else 1.0)
                if val_usd > 0:
                    asset_labels.append(s.get("symbol", "N/A"))
                    asset_values.append(val_usd * display_factor)
                
            curr_labels = ["USD", "ILS"]
            usd_val = sum(calculate_stock_metrics(s)["current_total_value"] for s in portfolio_data if s.get("currency") == "USD")
            ils_val_in_usd = sum(calculate_stock_metrics(s)["current_total_value"] * (1.0 / usd_rate) for s in portfolio_data if s.get("currency") == "ILS")
            curr_values = [usd_val * display_factor, ils_val_in_usd * display_factor]
        
            pl_labels = []
            pl_values = []
            for s in portfolio_data:
                m = calculate_stock_metrics(s)
                pl_usd = (m["realized_pl"] + m["unrealized_pl"]) * (1.0 / usd_rate if s.get("currency") == "ILS" else 1.0)
                pl_labels.append(s.get("symbol", "N/A"))
                pl_values.append(pl_usd * display_factor)

            # Only show visuals if there is either positive market value or non-zero P&L
            has_assets = any(v > 0 for v in asset_values)
            has_pl = any(v != 0 for v in pl_values)
        
            if has_assets or has_pl:
                st.markdown("---")
                st.markdown(f"### 📈 {tr('portfolio_visual_analysis')}")
            
                if has_assets:
                    col_vis1, col_vis2 = st.columns(2)
                    import plotly.graph_objects as go
                
                    with col_vis1:
                        fig_asset = go.Figure(data=[go.Pie(
                            labels=asset_labels,
                            values=asset_values,
                            hole=0.4,
                            hoverinfo="label+percent+value",
                            textinfo="label+percent",
                            marker=dict(line=dict(color="#1c2030", width=2))
                        )])
                        fig_asset.update_layout(
                            title=dict(text=f"<b>{tr('portfolio_asset_allocation')}</b>", x=0.5, font=dict(size=14, color="#ffffff")),
                            margin=dict(t=40, b=10, l=10, r=10),
                            showlegend=True,
                            height=300
                        )
                        st.plotly_chart(fig_asset, use_container_width=True)
                    
                    with col_vis2:
                        filtered_curr_labels = []
                        filtered_curr_values = []
                        for lbl, val in zip(curr_labels, curr_values):
                            if val > 0:
                                filtered_curr_labels.append(lbl)
                                filtered_curr_values.append(val)
                            
                        fig_curr = go.Figure(data=[go.Pie(
                            labels=filtered_curr_labels,
                            values=filtered_curr_values,
                            hole=0.4,
                            hoverinfo="label+percent+value",
                            textinfo="label+percent",
                            marker=dict(colors=["#2962ff", "#089981"], line=dict(color="#1c2030", width=2))
                        )])
                        fig_curr.update_layout(
                            title=dict(text=f"<b>{tr('portfolio_currency_exposure')}</b>", x=0.5, font=dict(size=14, color="#ffffff")),
                            margin=dict(t=40, b=10, l=10, r=10),
                            showlegend=True,
                            height=300
                        )
                        st.plotly_chart(fig_curr, use_container_width=True)
            
                if has_pl:
                    import plotly.graph_objects as go
                    sorted_pl = sorted(zip(pl_labels, pl_values), key=lambda x: x[1])
                    s_labels = [x[0] for x in sorted_pl]
                    s_values = [x[1] for x in sorted_pl]
                
                    bar_colors = ['#089981' if val >= 0 else '#f23645' for val in s_values]
                
                    fig_pl = go.Figure(data=[go.Bar(
                        y=s_labels,
                        x=s_values,
                        orientation='h',
                        marker_color=bar_colors,
                        hoverinfo="y+x",
                        text=[f"{sym}{val:+,.2f}" for val in s_values],
                        textposition='auto'
                    )])
                    fig_pl.update_layout(
                        title=dict(text=f"<b>{tr('portfolio_pl_breakdown')} ({sym})</b>", x=0.5, font=dict(size=14, color="#ffffff")),
                        margin=dict(t=40, b=20, l=20, r=20),
                        xaxis=dict(gridcolor="#2a2e39"),
                        height=max(180, 120 + len(pl_labels) * 35)
                    )
                    st.plotly_chart(fig_pl, use_container_width=True)

        # Detailed Table
        st.markdown("---")
        st.markdown("### " + tr("portfolio"))

        if not portfolio_data:
            st.info(tr("portfolio_empty"))
        else:
            align_text = "right" if st.session_state.language == "he" else "left"
            lang_dir = "rtl" if st.session_state.language == "he" else "ltr"
            _port_hint = (
                "👈 החלק אופקית לצפייה בכל עמודות הרווח/הפסד (עמודת המניה נעוצה)"
                if st.session_state.language == "he"
                else "👉 Swipe horizontally to view all P&L columns (ticker column stays pinned)"
            )
            st.markdown(f'<div class="mlx-mobile-scroll-hint">{_port_hint}</div>', unsafe_allow_html=True)

            table_html = f"""<div class="mlx-scroll-table-wrap" style="overflow-x: auto; font-family: 'Outfit', 'Rubik', sans-serif;" dir="{lang_dir}">
<table style="width: 100%; border-collapse: collapse; text-align: {align_text}; color: #ffffff; background-color: #1c2030; border: 1px solid #2a2e39; border-radius: 8px;">
<thead>
<tr style="border-bottom: 2px solid #2a2e39; background-color: #131722;">
<th class="mlx-hide-mobile-col" style="padding: 12px; border-bottom: 1px solid #2a2e39;">{tr('portfolio_actions')}</th>
<th class="mlx-sticky-col" style="padding: 12px; border-bottom: 1px solid #2a2e39;">{tr('portfolio_currency')} / {tr('ticker_input_placeholder').split()[0]}</th>
<th style="padding: 12px; border-bottom: 1px solid #2a2e39;">{tr('portfolio_average_buy')}</th>
<th style="padding: 12px; border-bottom: 1px solid #2a2e39;">{tr('portfolio_initial_capital')}</th>
<th style="padding: 12px; border-bottom: 1px solid #2a2e39;">{tr('portfolio_remaining_cost')}</th>
<th style="padding: 12px; border-bottom: 1px solid #2a2e39;">{tr('portfolio_market_value')}</th>
<th style="padding: 12px; border-bottom: 1px solid #2a2e39;">{tr('portfolio_market_price')}</th>
<th style="padding: 12px; border-bottom: 1px solid #2a2e39;">{tr('portfolio_realized_pl')}</th>
<th style="padding: 12px; border-bottom: 1px solid #2a2e39;">{tr('portfolio_unrealized_pl')}</th>
</tr>
</thead>
<tbody>"""
        
            for s in portfolio_data:
                m = calculate_stock_metrics(s)
                s_curr_sym = "₪" if s.get("currency") == "ILS" else "$"
                lock_icon = "🔒" if s.get("locked") else "🔓"
            
                raw_buy_p = m["avg_buy_price"]
                curr_mkt_p = s.get("currentPrice", 0.0)
                prev_close_p = s.get("prevClosePrice", curr_mkt_p)
            
                profit_pct = ((curr_mkt_p - raw_buy_p) / raw_buy_p * 100.0) if raw_buy_p > 0 else 0.0
            
                pos_daily_change_val = curr_mkt_p - prev_close_p
                pos_daily_change_pct = ((curr_mkt_p - prev_close_p) / prev_close_p * 100.0) if prev_close_p > 0 else 0.0
            
                realized_color = "#089981" if m["realized_pl"] >= 0 else "#f23645"
                unrealized_color = "#089981" if m["unrealized_pl"] >= 0 else "#f23645"
                pos_daily_change_color = "#089981" if pos_daily_change_val >= 0 else "#f23645"
                pos_daily_change_sign = "+" if pos_daily_change_val >= 0 else ""
            
                initial_cap_str = f"{s_curr_sym}{m['total_initial_capital']:,.2f}"
                remaining_cost_str = f"{s_curr_sym}{m['remaining_cost_basis']:,.2f}"
                curr_val_str = f"{s_curr_sym}{m['current_total_value']:,.2f}"
            
                realized_str = f"{s_curr_sym}{m['realized_pl']:,.2f}"
                unrealized_str = f"{s_curr_sym}{m['unrealized_pl']:,.2f} ({profit_pct:+.2f}%)"
            
                avg_price_display = f"{m['avg_buy_price']:.2f}"
                if s.get("currency") == "ILS":
                    avg_price_display += " (אג')"
                    mkt_price_display = f"{curr_mkt_p:.2f} (אג')"
                    pos_daily_change_val_str = f"{pos_daily_change_sign}{pos_daily_change_val:.2f} (אג')"
                else:
                    mkt_price_display = f"{curr_mkt_p:.2f}"
                    pos_daily_change_val_str = f"{s_curr_sym}{pos_daily_change_sign}{pos_daily_change_val:.2f}"

                table_html += f"""<tr style="border-bottom: 1px solid #2a2e39; hover: background-color: #242936;">
<td class="mlx-hide-mobile-col" style="padding: 10px;">{lock_icon}</td>
<td class="mlx-sticky-col" style="padding: 10px; font-weight: bold; color: #60a5fa;">{s.get('symbol', 'N/A')} <span style="font-size: 11px; color: #94a3b8;">({s.get('currency')})</span></td>
<td style="padding: 10px;">{avg_price_display}</td>
<td style="padding: 10px;">{initial_cap_str}</td>
<td style="padding: 10px;">{remaining_cost_str}</td>
<td style="padding: 10px; font-weight: bold;">{curr_val_str}</td>
<td style="padding: 10px;">
    <div>{mkt_price_display}</div>
    <div style="font-size: 10px; color: {pos_daily_change_color}; font-weight: bold;">
        {pos_daily_change_val_str} ({pos_daily_change_pct:+.2f}%)
    </div>
</td>
<td style="padding: 10px; color: {realized_color}; font-weight: bold;">{realized_str}</td>
<td style="padding: 10px; color: {unrealized_color}; font-weight: bold;">{unrealized_str}</td>
</tr>"""
            
            table_html += """</tbody>
</table>
</div>"""
            st.markdown(table_html, unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
        
            # Position Management Section
            mgmt_title = "ניהול פוזיציות ופרטי קניות/מכירות" if st.session_state.language == "he" else "Manage Positions & Buy/Sell Details"
            st.markdown("### " + mgmt_title)
        
            # Helper tip for Israeli stocks suffix and units
            if st.session_state.language == "he":
                st.info("💡 עבור מניות בישראל, יש להשתמש בסיומת .TA (למשל ICL.TA). מחירים עבור מניות אלו מוזנים ומוצגים באגורות, והחישובים הסופיים מוצגים בשקלים (₪).")
            else:
                st.info("💡 For Israeli stocks, use the .TA suffix (e.g. ICL.TA). Prices for these stocks are entered and shown in Agorot, while final calculations are converted to ILS (₪).")

            for index, s in enumerate(portfolio_data):
                symbol_label = s.get("symbol") if s.get("symbol") else f"Position #{index+1}"
                exp_title = f"{symbol_label} ({s.get('currency')})"
                if s.get("locked"):
                    exp_title += " 🔒 " + tr("portfolio_locked")
            
                with st.expander(exp_title, expanded=False):
                    col_sym, col_cur, col_pr, col_lk, col_del_btn = st.columns([2, 2, 2, 1, 1])
                    is_disabled = s.get("locked", False)
                
                    with col_sym:
                        new_sym = st.text_input(
                            tr("ticker_input_placeholder").split()[0],
                            value=s.get("symbol", ""),
                            key=f"sym_input_{index}_{s['id']}",
                            disabled=is_disabled
                        ).upper().strip()
                        if new_sym != s.get("symbol"):
                            s["symbol"] = new_sym
                            save_portfolio(st.session_state.portfolio_dict)
                            st.rerun()
                
                    with col_cur:
                        cur_opts = ["USD", "ILS"]
                        new_cur = st.selectbox(
                            tr("portfolio_currency"),
                            cur_opts,
                            index=cur_opts.index(s.get("currency", "USD")),
                            key=f"cur_select_{index}_{s['id']}",
                            disabled=is_disabled
                        )
                        if new_cur != s.get("currency"):
                            s["currency"] = new_cur
                            save_portfolio(st.session_state.portfolio_dict)
                            st.rerun()
                        
                    with col_pr:
                        lbl = tr("portfolio_market_price")
                        if s.get("currency") == "ILS":
                            lbl += " (אגורות)"
                        new_price = st.number_input(
                            lbl,
                            value=float(s.get("currentPrice", 0.0)),
                            step=0.01,
                            key=f"price_input_{index}_{s['id']}",
                            disabled=is_disabled
                        )
                        if new_price != s.get("currentPrice"):
                            s["currentPrice"] = new_price
                            save_portfolio(st.session_state.portfolio_dict)
                            st.rerun()
                        
                    with col_lk:
                        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                        new_locked = st.checkbox(
                            "🔒",
                            value=s.get("locked", False),
                            key=f"lock_checkbox_{index}_{s['id']}"
                        )
                        if new_locked != s.get("locked"):
                            s["locked"] = new_locked
                            save_portfolio(st.session_state.portfolio_dict)
                            st.rerun()
                        
                    with col_del_btn:
                        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                        if st.button("🗑️", key=f"del_pos_btn_{index}_{s['id']}", help=tr("portfolio_delete_position"), use_container_width=True):
                            portfolio_data.pop(index)
                            save_portfolio(st.session_state.portfolio_dict)
                            st.session_state.portfolio_toast = "Position deleted!"
                            st.rerun()

                    col_buys, col_sells = st.columns(2)
                
                    with col_buys:
                        st.markdown(f"##### 📥 {tr('portfolio_buys')}")
                        buys_to_remove = []
                        for b_idx, buy in enumerate(s.get("buys", [])):
                            col_bp, col_bq, col_bd = st.columns([3, 3, 1])
                            with col_bp:
                                buy_p = col_bp.number_input(
                                    f"Price {b_idx+1}",
                                    value=float(buy.get("p", 0.0)),
                                    step=0.01,
                                    key=f"buy_p_{index}_{b_idx}_{s['id']}",
                                    disabled=is_disabled,
                                    label_visibility="collapsed"
                                )
                                if buy_p != buy.get("p"):
                                    buy["p"] = buy_p
                                    save_portfolio(st.session_state.portfolio_dict)
                            with col_bq:
                                buy_q = col_bq.number_input(
                                    f"Qty {b_idx+1}",
                                    value=float(buy.get("q", 0.0)),
                                    step=0.01,
                                    key=f"buy_q_{index}_{b_idx}_{s['id']}",
                                    disabled=is_disabled,
                                    label_visibility="collapsed"
                                )
                                if buy_q != buy.get("q"):
                                    buy["q"] = buy_q
                                    save_portfolio(st.session_state.portfolio_dict)
                            with col_bd:
                                if not is_disabled:
                                    if col_bd.button("❌", key=f"del_buy_{index}_{b_idx}_{s['id']}", use_container_width=True):
                                        buys_to_remove.append(b_idx)
                                    
                        if buys_to_remove:
                            for b_idx in sorted(buys_to_remove, reverse=True):
                                s["buys"].pop(b_idx)
                            save_portfolio(st.session_state.portfolio_dict)
                            st.rerun()
                        
                        if not is_disabled:
                            if st.button("➕ " + tr("portfolio_add_buy"), key=f"add_buy_btn_{index}_{s['id']}", use_container_width=True):
                                s["buys"].append({"p": 0.0, "q": 0.0})
                                save_portfolio(st.session_state.portfolio_dict)
                                st.rerun()
                            
                    with col_sells:
                        st.markdown(f"##### 📤 {tr('portfolio_sells')}")
                        sells_to_remove = []
                        for s_idx, sell in enumerate(s.get("sells", [])):
                            col_sp, col_sq, col_sd = st.columns([3, 3, 1])
                            with col_sp:
                                sell_p = col_sp.number_input(
                                    f"Price {s_idx+1}",
                                    value=float(sell.get("p", 0.0)),
                                    step=0.01,
                                    key=f"sell_p_{index}_{s_idx}_{s['id']}",
                                    disabled=is_disabled,
                                    label_visibility="collapsed"
                                )
                                if sell_p != sell.get("p"):
                                    sell["p"] = sell_p
                                    save_portfolio(st.session_state.portfolio_dict)
                            with col_sq:
                                sell_q = col_sq.number_input(
                                    f"Qty {s_idx+1}",
                                    value=float(sell.get("q", 0.0)),
                                    step=0.01,
                                    key=f"sell_q_{index}_{s_idx}_{s['id']}",
                                    disabled=is_disabled,
                                    label_visibility="collapsed"
                                )
                                if sell_q != sell.get("q"):
                                    sell["q"] = sell_q
                                    save_portfolio(st.session_state.portfolio_dict)
                            with col_sd:
                                if not is_disabled:
                                    if col_sd.button("❌", key=f"del_sell_{index}_{s_idx}_{s['id']}", use_container_width=True):
                                        sells_to_remove.append(s_idx)
                                    
                        if sells_to_remove:
                            for s_idx in sorted(sells_to_remove, reverse=True):
                                s["sells"].pop(s_idx)
                            save_portfolio(st.session_state.portfolio_dict)
                            st.rerun()
                        
                        if not is_disabled:
                            if st.button("➕ " + tr("portfolio_add_sell"), key=f"add_sell_btn_{index}_{s['id']}", use_container_width=True):
                                s["sells"].append({"p": 0.0, "q": 0.0})
                                save_portfolio(st.session_state.portfolio_dict)
                                st.rerun()

        # ── FEATURE 2: PORTFOLIO X-RAY & HEDGE-FUND QUANT RISK ENGINE ──
        if portfolio_data:
            render_portfolio_xray(
                portfolio_data=portfolio_data,
                calculate_stock_metrics_fn=calculate_stock_metrics,
                fetch_financial_data_fn=fetch_financial_data,
                calculate_valuations_fn=calculate_valuations,
                usd_rate=usd_rate,
                display_currency=st.session_state.display_currency,
                lang=st.session_state.language,
            )



    # ==========================================
    # PAGE 5: SCREENER — TOP PERFORMERS BY SECTOR (15 FINANCIAL STATEMENT METRICS)
    # ==========================================
    elif st.session_state.page_selector == "Screener":
        st.title(tr("screener_page_title"))
        st.caption(tr("screener_subtitle"))

        # ── Load cached data from disk ─────────────────────────────────────────────
        if "screener_cache" not in st.session_state:
            st.session_state.screener_cache = load_screener_cache()

        cache = st.session_state.screener_cache
        # Auto-upgrade cache if it is from an older schema missing the 15-metric fields
        if cache and cache.get("top_20"):
            first_row = cache["top_20"][0]
            if "income_score" not in first_row or "cost_to_revenue_pct" not in first_row:
                cache = None

        # ── Header row: freshness contract, single consistent count + re-scan button ──
        _scr_fresh = DatasetFreshness(
            as_of=parse_as_of(cache.get("timestamp") if cache else None),
            source="Screener Snapshot",
            max_age_hours=24.0,
            label="Fundamentals",
        )
        hdr_left, hdr_right = st.columns([4, 1], vertical_alignment="center")
        with hdr_left:
            if cache:
                _all_sc = cache.get("all_stocks") or []
                _total_sc = len(_all_sc) or int(cache.get("universe_size") or 0)
                _ranked_sc = sum(1 for s in _all_sc if (s.get("composite_score") or 0) > 0.01) if _all_sc else _total_sc
                _excl_sc = max(0, _total_sc - _ranked_sc)
                _cnt_txt = (
                    f'<strong style="color:#2962ff;">{_ranked_sc}</strong> מניות מדורגות '
                    f'<span style="color:#64748b;">(מתוך {_total_sc} סרוקות · {_excl_sc} הוחרגו עקב חוסר נתונים)</span>'
                    if st.session_state.language == "he"
                    else f'<strong style="color:#2962ff;">{_ranked_sc}</strong> ranked stocks '
                         f'<span style="color:#64748b;">({_total_sc} scanned · {_excl_sc} excluded for insufficient data)</span>'
                )
                st.markdown(
                    f'<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;font-size:13px;color:#848e9c;">'
                    f'{_scr_fresh.format_badge_html(st.session_state.language)}'
                    f'<span>{_cnt_txt}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        with hdr_right:
            btn_label = tr("screener_rescan_btn") if cache else tr("screener_scan_btn")
            do_scan = st.button(btn_label, use_container_width=True, type="primary" if not cache else "secondary")

        # ── Run scan if triggered ──────────────────────────────────────────────────
        if do_scan or not cache:
            scan_container = st.container()
            with scan_container:
                st.markdown("---")
                st.markdown(f"**{tr('screener_scanning')}**")
                prog_bar  = st.progress(0)
                stat_text = st.empty()
                cache = run_screener_scan(progress_bar=prog_bar, status_text=stat_text)
                st.session_state.screener_cache = cache
                prog_bar.empty()
                stat_text.empty()
                st.success(f"✅ Scan complete — {cache['universe_size']} S&P 500 & NASDAQ stocks analyzed!")
                st.rerun()

        if not cache:
            st.markdown("---")
            st.info(tr("screener_no_cache"))
            st.stop()

        top_20    = cache.get("top_20", [])
        by_sector = cache.get("by_sector", {})
        if not top_20:
            st.warning("No results in cache. Please re-scan.")
            st.stop()

        st.markdown("---")

        # ── FEATURE 4: SCREENER 2.0 (INTERACTIVE FINVIZ HEATMAP, LEGEND PRESETS & BARGAIN HUNTER) ──
        render_screener_v2_hub(cache, lang=st.session_state.language)
        st.markdown("---")

        # ── Shared formatting helpers (routed through sanity.py — Stage 4 P0-2) ──
        def _cell(val, suffix="%", good_above=0, invert=False, show_plus=True, metric=None, ctx=""):
            if val is None or pd.isna(val):
                return '<span style="color:#4a5568;">—</span>'
            if metric:
                ok_v, reason = _sanity_check(metric, val, context=ctx)
                if ok_v is None:
                    return f'<span style="color:#fbbf24;font-weight:700;white-space:nowrap;" title="N/A — {reason}">N/A*</span>'
                val = ok_v
            if invert:
                is_good = val <= good_above
            else:
                is_good = val >= good_above
            color = "#10b981" if is_good else "#ef4444"
            sign  = "+" if (show_plus and val > 0) else ""
            return f'<span style="color:{color};font-weight:600;white-space:nowrap;">{sign}{val:.1f}{suffix}</span>'

        def _fmt_b(val, curr_code="USD"):
            if val is None or pd.isna(val):
                return '<span style="color:#4a5568;">N/A</span>'
            return fmt_money(val, curr_code, digits=2, show_code_if_non_usd=True)

        def _fmt_sh(val):
            if val is None or pd.isna(val) or val <= 0:
                return '<span style="color:#4a5568;">N/A</span>'
            if val >= 1e9:
                return f"{val/1e9:.2f}B"
            if val >= 1e6:
                return f"{val/1e6:.1f}M"
            return f"{val:,.0f}"

        def _score_badge(score, small=False):
            if score is None or pd.isna(score) or float(score) <= 0.01:
                fs = "11px" if small else "12px"
                pad = "2px 6px" if small else "3px 8px"
                return (f'<span style="background:#1e293b;color:#94a3b8;font-weight:700;font-size:{fs};'
                        f'padding:{pad};border-radius:6px;" title="Insufficient financial data">N/A</span>')
            score = float(score)
            if score >= 75:
                bg, fg = "#0d3321", "#10b981"
            elif score >= 55:
                bg, fg = "#1a2744", "#60a5fa"
            else:
                bg, fg = "#2b1111", "#ef4444"
            fs = "12px" if small else "14px"
            pad = "2px 7px" if small else "3px 9px"
            return (f'<span style="background:{bg};color:{fg};font-weight:800;font-size:{fs};'
                    f'padding:{pad};border-radius:6px;white-space:nowrap;display:inline-block;">{score:.1f}</span>')

        medals = ["🥇", "🥈", "🥉"]
        _col_widths = [0.48, 0.72, 1.50, 0.80, 0.76, 0.76, 0.74, 0.74, 0.74, 0.74, 0.74, 0.76, 0.74, 0.82]
        _is_he_scr = (st.session_state.language == "he")
        _hdr_labels = [
            tr("screener_rank"),
            "Ticker",
            "Company",
            "ציון (FY)" if _is_he_scr else "Score (FY)",
            "הכנסות (YoY)" if _is_he_scr else "Rev Gr. (YoY)",
            "רווח (YoY*)" if _is_he_scr else "NI Gr. (YoY*)",
            "גולמי (FY)" if _is_he_scr else "Gross M. (FY)",
            "נקי (FY)" if _is_he_scr else "Net M. (FY)",
            "עלות/הכ׳ (FY)" if _is_he_scr else "Cost/Rev (FY)",
            "מניות (YoY)" if _is_he_scr else "Shares (YoY)",
            "FCF (FY)" if _is_he_scr else "FCF M. (FY)",
            "מזומן/חוב (≤10x)" if _is_he_scr else "Cash/Debt (cap 10x)",
            "חוב/נכס (FY)" if _is_he_scr else "Debt/Ast (FY)",
            "",
        ]

        def _render_stock_table(stock_list, max_rows=20, key_prefix="overall"):
            """Render spotlight cards (with live spot prices or explicit stale tag) + leaderboard table + 15-metric breakdown."""
            import html as _html_scr
            # Exclude insufficient-data stocks (composite_score <= 0.01) from ranked spotlight & leaderboards
            valid_ranked = [s for s in stock_list if (s.get("composite_score") or 0) > 0.01]
            display_list = valid_ranked if valid_ranked else stock_list

            # ── SPOTLIGHT CARDS (Live spot price batch refresh so cards match Ticker Tape!) ──
            n_spots = min(5, len(display_list))
            if n_spots:
                _top5_tkrs = tuple(str(s.get("ticker", "")).upper() for s in display_list[:5] if s.get("ticker"))
                _live_spot_map, _live_spot_ts = fetch_live_spot_prices_batch(_top5_tkrs)
                _live_hhmm = _live_spot_ts[11:16] if len(_live_spot_ts) >= 16 else _live_spot_ts
                with st.container(key=slot_container_key("mlx_spot", key_prefix)):
                    spot_cols = st.columns(n_spots)
                    for i, stock in enumerate(display_list[:5]):
                        medal   = medals[i] if i < 3 else f"#{i+1}"
                        score   = stock.get("composite_score")
                        inc_sc  = stock.get("income_score", score)
                        cf_sc   = stock.get("cashflow_score", score)
                        bs_sc   = stock.get("balance_sheet_score", score)
                        ticker  = str(stock.get("ticker", "")).upper()
                        name    = _html_scr.escape(str(stock.get("name", ticker))[:22])
                        sector  = _html_scr.escape(str(stock.get("sector", "N/A")))

                        # Prefer live spot price (matching Ticker Tape); otherwise explicitly tag stale snapshot date
                        _live_hit = _live_spot_map.get(ticker)
                        if _live_hit and _live_hit[0] > 0:
                            price = _live_hit[0]
                            _live_chg = _live_hit[1]
                            _chg_snip = (
                                f' <span style="color:{"#10b981" if _live_chg >= 0 else "#ef4444"};font-weight:700;">({_live_chg:+.1f}%)</span>'
                                if _live_chg is not None else ""
                            )
                            _price_fresh_tag = f'<span style="color:#34d399;font-size:9px;">🟢 Live · {_live_hhmm} UTC</span>'
                        else:
                            price = stock.get("current_price")
                            _chg_snip = ""
                            if _scr_fresh.is_stale():
                                _price_fresh_tag = f'<span style="color:#fbbf24;font-size:9px;font-weight:700;">⏰ Stale · {_scr_fresh.short_date()}</span>'
                            else:
                                _price_fresh_tag = f'<span style="color:#94a3b8;font-size:9px;">As of {_scr_fresh.short_date()}</span>'

                        mcap    = stock.get("market_cap")
                        price_str = fmt_price(price, stock.get("currency", "USD"))
                        mcap_str  = fmt_money(mcap, "USD") if (mcap and mcap > 0) else "N/A"
                        if price_str != "N/A" and mcap_str != "N/A":
                            meta_line = f"{price_str}{_chg_snip} &nbsp;|&nbsp; {mcap_str}"
                        elif price_str != "N/A":
                            meta_line = f"{price_str}{_chg_snip}"
                        elif mcap_str != "N/A":
                            meta_line = f"Mkt Cap: {mcap_str}"
                        else:
                            meta_line = "Price: N/A"
                        score_val = float(score) if (score is not None and not pd.isna(score)) else 0.0
                        score_txt = f"{score_val:.1f}" if score_val > 0.01 else "N/A"
                        border_c = "#10b981" if score_val >= 75 else ("#2962ff" if score_val >= 55 else "#64748b")
                        score_c  = border_c
                        inc_txt = f"{float(inc_sc):.0f}" if (inc_sc is not None and not pd.isna(inc_sc) and float(inc_sc) > 0) else "N/A"
                        cf_txt  = f"{float(cf_sc):.0f}"  if (cf_sc  is not None and not pd.isna(cf_sc)  and float(cf_sc)  > 0) else "N/A"
                        bs_txt  = f"{float(bs_sc):.0f}"  if (bs_sc  is not None and not pd.isna(bs_sc)  and float(bs_sc)  > 0) else "N/A"
                        spot_cols[i].markdown(
                            f'<div style="background:#1c2030;border:1px solid {border_c};border-top:3px solid {border_c};'
                            f'border-radius:10px;padding:14px 12px;text-align:center;min-height:224px;">'
                            f'<div style="font-size:22px;margin-bottom:2px;">{medal}</div>'
                            f'<div style="color:#fff;font-weight:800;font-size:18px;font-family:Outfit,Rubik,sans-serif;">{ticker}</div>'
                            f'<div style="color:#848e9c;font-size:10px;margin-bottom:6px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{name}</div>'
                            f'<div style="color:{score_c};font-weight:800;font-size:26px;line-height:1;">{score_txt}</div>'
                            f'<div style="color:#848e9c;font-size:9px;margin-bottom:6px;">TOTAL SCORE (FY)</div>'
                            f'<div style="display:flex;justify-content:center;gap:4px;margin-bottom:8px;font-size:9px;">'
                            f'<span style="background:#131722;color:#60a5fa;padding:2px 5px;border-radius:4px;" title="Income Statement Score">Inc: {inc_txt}</span>'
                            f'<span style="background:#131722;color:#10b981;padding:2px 5px;border-radius:4px;" title="Cash Flow Score">CF: {cf_txt}</span>'
                            f'<span style="background:#131722;color:#f59e0b;padding:2px 5px;border-radius:4px;" title="Balance Sheet Score">BS: {bs_txt}</span>'
                            f'</div>'
                            f'<div style="color:#d1d4dc;font-size:11px;white-space:nowrap;">{meta_line}</div>'
                            f'<div style="margin-top:3px;">{_price_fresh_tag}</div>'
                            f'<div style="color:#848e9c;font-size:9px;margin-top:3px;">{sector}</div>'
                            f'</div>',
                            unsafe_allow_html=True
                        )

            st.markdown("<br>", unsafe_allow_html=True)

            # ── LEADERBOARD TABLE (Desktop 14-col | Mobile <=640px labeled 2-col cards via mobile_styles.py) ──
            with st.container(key=slot_container_key("mlx_lb_hdr", key_prefix)):
                hdr = st.columns(_col_widths)
                for h, label in zip(hdr, _hdr_labels):
                    h.markdown(f'<span style="color:#848e9c;font-size:10px;font-weight:700;text-transform:uppercase;">{label}</span>', unsafe_allow_html=True)
                st.markdown('<hr style="border-color:#2a2e39;margin:4px 0 6px 0;">', unsafe_allow_html=True)

            for rank_idx, stock in enumerate(display_list[:max_rows], start=1):
                ticker  = str(stock.get("ticker", "")).upper()
                name    = _html_scr.escape(str(stock.get("name", ticker))[:24])
                score   = stock.get("composite_score", 0)
                medal   = medals[rank_idx - 1] if rank_idx <= 3 else f"<strong>#{rank_idx}</strong>"
                row_bg  = "#1c2030" if rank_idx % 2 == 0 else "#161b2d"
                with st.container(key=slot_container_key("mlx_lb_row", key_prefix, rank_idx, ticker)):
                    cols = st.columns(_col_widths)
                    cols[0].markdown(f'<div class="mlx-lb-cell" data-lbl="Rank" style="background:{row_bg};padding:8px 4px;border-radius:4px;text-align:center;font-size:13px;white-space:nowrap;">{medal}</div>', unsafe_allow_html=True)
                    cols[1].markdown(f'<div class="mlx-lb-cell" data-lbl="Ticker" style="background:{row_bg};padding:8px 4px;border-radius:4px;font-weight:700;color:#fff;font-size:13px;white-space:nowrap;">{ticker}</div>', unsafe_allow_html=True)
                    cols[2].markdown(f'<div class="mlx-lb-cell" style="background:{row_bg};padding:8px 4px;border-radius:4px;color:#b8c4d4;font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{name}</div>', unsafe_allow_html=True)
                    cols[3].markdown(f'<div class="mlx-lb-cell" data-lbl="Score" style="background:{row_bg};padding:8px 4px;border-radius:4px;text-align:center;">{_score_badge(score)}</div>', unsafe_allow_html=True)
                    cols[4].markdown(f'<div class="mlx-lb-cell" data-lbl="Rev YoY" style="background:{row_bg};padding:8px 4px;border-radius:4px;text-align:center;font-size:12px;">{_cell(stock.get("revenue_growth"), good_above=5, metric="revenue_growth_pct", ctx=ticker)}</div>', unsafe_allow_html=True)
                    cols[5].markdown(f'<div class="mlx-lb-cell" data-lbl="NI YoY" style="background:{row_bg};padding:8px 4px;border-radius:4px;text-align:center;font-size:12px;">{_cell(stock.get("earnings_growth"), good_above=5, metric="earnings_growth_pct", ctx=ticker)}</div>', unsafe_allow_html=True)
                    cols[6].markdown(f'<div class="mlx-lb-cell" data-lbl="Gross M." style="background:{row_bg};padding:8px 4px;border-radius:4px;text-align:center;font-size:12px;">{_cell(stock.get("gross_margin"), good_above=35, show_plus=False)}</div>', unsafe_allow_html=True)
                    cols[7].markdown(f'<div class="mlx-lb-cell" data-lbl="Net M." style="background:{row_bg};padding:8px 4px;border-radius:4px;text-align:center;font-size:12px;">{_cell(stock.get("net_margin"), good_above=10, show_plus=False)}</div>', unsafe_allow_html=True)
                    cols[8].markdown(f'<div class="mlx-lb-cell mlx-lb-secondary" data-lbl="Cost/Rev" style="background:{row_bg};padding:8px 4px;border-radius:4px;text-align:center;font-size:12px;">{_cell(stock.get("cost_to_revenue_pct"), good_above=60, invert=True, show_plus=False)}</div>', unsafe_allow_html=True)
                    cols[9].markdown(f'<div class="mlx-lb-cell mlx-lb-secondary" data-lbl="Shares" style="background:{row_bg};padding:8px 4px;border-radius:4px;text-align:center;font-size:12px;">{_cell(stock.get("share_change_pct"), good_above=0.5, invert=True, metric="shares_change_pct", ctx=ticker)}</div>', unsafe_allow_html=True)
                    cols[10].markdown(f'<div class="mlx-lb-cell" data-lbl="FCF M." style="background:{row_bg};padding:8px 4px;border-radius:4px;text-align:center;font-size:12px;">{_cell(stock.get("fcf_margin"), good_above=10, show_plus=False)}</div>', unsafe_allow_html=True)
                    cols[11].markdown(f'<div class="mlx-lb-cell mlx-lb-secondary" data-lbl="Cash/Debt" style="background:{row_bg};padding:8px 4px;border-radius:4px;text-align:center;font-size:12px;">{_cell(stock.get("cash_to_debt"), suffix="x", good_above=0.8, show_plus=False)}</div>', unsafe_allow_html=True)
                    cols[12].markdown(f'<div class="mlx-lb-cell" data-lbl="Debt/Ast" style="background:{row_bg};padding:8px 4px;border-radius:4px;text-align:center;font-size:12px;">{_cell(stock.get("debt_ratio"), good_above=35, invert=True, show_plus=False)}</div>', unsafe_allow_html=True)
                    with cols[13]:
                        if st.button(tr("screener_open_dashboard"), key=f"open_{key_prefix}_{ticker}_{rank_idx}", use_container_width=True):
                            st.session_state.selected_ticker = ticker
                            st.session_state.page_selector   = "Dashboard"
                            st.rerun()

            # Transparent cap & period methodology footnote (Stage 3 P0-5)
            st.caption(
                "📌 הערת מתודולוגיה ותקרות: מדדי איכות ורווחיות מבוססים על הדוח השנתי המלא האחרון (FY). יחס Cash/Debt מוגבל לתקרה של 10.0x; מעבר מהפסד לרווח ב-NI Growth מוגבל לתקרה של +60.0% כדי למנוע עיוותי בסיס אפס (צמיחה מבסיס חיובי מוצגת ללא תקרה)."
                if _is_he_scr
                else "📌 Methodology & Declared Caps: Quality & margins reflect latest full fiscal year (FY). Cash/Debt is capped at 10.0x; negative-to-positive earnings turnarounds in NI Growth (*) are capped at +60.0% to prevent zero-base distortion (positive-base YoY growth is uncapped)."
            )

            # ── FULL 15-METRIC FINANCIAL STATEMENTS BREAKDOWN TABLE ────────────────
            st.markdown("<br>", unsafe_allow_html=True)
            with st.expander(tr("screener_full_metrics_expander"), expanded=True):
                _is_he_tbl = st.session_state.language == "he"
                inc_hdr = "📈 מדדי דוח רווח והפסד (Income Statement Metrics — 8 מדדים)" if _is_he_tbl else "📈 Income Statement Metrics (All 8 Metrics)"
                cf_bs_hdr = "💰 מדדי תזרים מזומנים ומאזן (Cash Flow & Balance Sheet Metrics — 7 מדדים)" if _is_he_tbl else "💰 Cash Flow & Balance Sheet Metrics (All 7 Metrics)"

                st.markdown(f"#### {inc_hdr}")
                _scr_sw_hint = "👈 החלק אופקית לצפייה בכל המדדים (עמודת הטיקר נעוצה)" if _is_he_tbl else "👉 Swipe horizontally to view all metrics (ticker stays pinned)"
                st.markdown(f'<div class="mlx-mobile-scroll-hint">{_scr_sw_hint}</div>', unsafe_allow_html=True)
                inc_html = """<div class="mlx-scroll-table-wrap" style="overflow-x:auto;"><table style="width:100%;border-collapse:collapse;font-size:12px;color:#d1d4dc;background:#161b2d;border:1px solid #2a2e39;border-radius:8px;">
            <thead><tr style="background:#131722;color:#848e9c;text-transform:uppercase;font-size:10px;border-bottom:2px solid #2a2e39;">
                <th class="mlx-sticky-col" style="padding:8px;text-align:left;"># / Ticker</th>
                <th style="padding:8px;text-align:center;">Income Score</th>
                <th style="padding:8px;text-align:right;">1. Total Revenue (FY, YoY)</th>
                <th style="padding:8px;text-align:right;">2. Gross Profit (FY, YoY)</th>
                <th style="padding:8px;text-align:right;">3. Op. / Net Income (FY, YoY)</th>
                <th style="padding:8px;text-align:right;">4. Cost of Revenue (Cost/Rev%)</th>
                <th style="padding:8px;text-align:center;">5. Gross Margin % (FY)</th>
                <th style="padding:8px;text-align:center;">6. Op / Net Margin % (FY)</th>
                <th style="padding:8px;text-align:right;">7. Diluted EPS (FY, YoY)</th>
                <th style="padding:8px;text-align:right;">8. Shares Out. (Chg/Yr)</th>
            </tr></thead><tbody>"""
                for idx_s, st_row in enumerate(display_list[:max_rows], start=1):
                    t_sym = st_row.get("ticker", "")
                    _st_curr = st_row.get("fin_currency") or st_row.get("currency") or "USD"
                    inc_s = st_row.get("income_score", st_row.get("composite_score", 0))
                    rev_s = f"{_fmt_b(st_row.get('total_revenue'), _st_curr)} ({_cell(st_row.get('revenue_growth'), good_above=5, metric='revenue_growth_pct', ctx=t_sym)})"
                    gp_s  = f"{_fmt_b(st_row.get('gross_profit'), _st_curr)} ({_cell(st_row.get('gross_profit_growth'), good_above=5, metric='revenue_growth_pct', ctx=t_sym)})"
                    ni_s  = f"{_fmt_b(st_row.get('operating_income'), _st_curr)} / {_fmt_b(st_row.get('net_income'), _st_curr)} ({_cell(st_row.get('earnings_growth'), good_above=5, metric='earnings_growth_pct', ctx=t_sym)})"
                    cr_s  = f"{_fmt_b(st_row.get('cost_of_revenue'), _st_curr)} ({_cell(st_row.get('cost_to_revenue_pct'), good_above=60, invert=True, show_plus=False)})"
                    gm_s  = _cell(st_row.get("gross_margin"), good_above=35, show_plus=False)
                    pm_s  = f"{_cell(st_row.get('operating_margin'), good_above=12, show_plus=False)} / {_cell(st_row.get('net_margin'), good_above=10, show_plus=False)}"
                    eps_v = st_row.get("diluted_eps")
                    eps_str = fmt_price(eps_v, _st_curr) if (eps_v is not None and not pd.isna(eps_v) and eps_v > 0) else (f"{fmt_num(eps_v, 2)}" if (eps_v is not None and not pd.isna(eps_v)) else "N/A")
                    eps_s = f"{eps_str} ({_cell(st_row.get('eps_growth'), good_above=5, metric='eps_yoy_pct', ctx=t_sym)})"
                    sh_s  = f"{_fmt_sh(st_row.get('shares_outstanding'))} ({_cell(st_row.get('share_change_pct'), good_above=0.5, invert=True, metric='shares_change_pct', ctx=t_sym)})"
                    r_bg  = "#1c2030" if idx_s % 2 == 0 else "#161b2d"
                    inc_html += f"""<tr style="background:{r_bg};border-bottom:1px solid #2a2e3960;">
                    <td class="mlx-sticky-col" style="padding:7px 8px;font-weight:700;color:#fff;">#{idx_s} {t_sym}</td>
                    <td style="padding:7px 8px;text-align:center;">{_score_badge(inc_s, small=True)}</td>
                    <td style="padding:7px 8px;text-align:right;">{rev_s}</td>
                    <td style="padding:7px 8px;text-align:right;">{gp_s}</td>
                    <td style="padding:7px 8px;text-align:right;">{ni_s}</td>
                    <td style="padding:7px 8px;text-align:right;">{cr_s}</td>
                    <td style="padding:7px 8px;text-align:center;">{gm_s}</td>
                    <td style="padding:7px 8px;text-align:center;">{pm_s}</td>
                    <td style="padding:7px 8px;text-align:right;">{eps_s}</td>
                    <td style="padding:7px 8px;text-align:right;">{sh_s}</td>
                </tr>"""
                inc_html += "</tbody></table></div>"
                st.markdown(inc_html, unsafe_allow_html=True)

                st.markdown(f"<br><h4>{cf_bs_hdr}</h4>", unsafe_allow_html=True)
                cf_html = """<div style="overflow-x:auto;"><table style="width:100%;border-collapse:collapse;font-size:12px;color:#d1d4dc;background:#161b2d;border:1px solid #2a2e39;border-radius:8px;">
            <thead><tr style="background:#131722;color:#848e9c;text-transform:uppercase;font-size:10px;border-bottom:2px solid #2a2e39;">
                <th style="padding:8px;text-align:left;"># / Ticker</th>
                <th style="padding:8px;text-align:center;">CF / BS Score</th>
                <th style="padding:8px;text-align:right;">9. Free Cash Flow (FCF Margin / YoY)</th>
                <th style="padding:8px;text-align:right;">10. Operating Cash Flow (OCF Margin / YoY)</th>
                <th style="padding:8px;text-align:right;">11. Total Assets (ROA / ROE)</th>
                <th style="padding:8px;text-align:right;">12. Total Liabilities (Assets/Liab)</th>
                <th style="padding:8px;text-align:right;">13. Total Debt (Net Debt)</th>
                <th style="padding:8px;text-align:right;">14. Cash on Hand (Cash/Debt)</th>
                <th style="padding:8px;text-align:center;">15. Leverage Ratios (Debt/Assets | Liab/Assets | D/E)</th>
            </tr></thead><tbody>"""
                for idx_s, st_row in enumerate(display_list[:max_rows], start=1):
                    t_sym = st_row.get("ticker", "")
                    _st_curr = st_row.get("fin_currency") or st_row.get("currency") or "USD"
                    cf_s  = st_row.get("cashflow_score", st_row.get("composite_score", 0))
                    bs_s  = st_row.get("balance_sheet_score", st_row.get("composite_score", 0))
                    fcf_cell = f"{_fmt_b(st_row.get('free_cash_flow'), _st_curr)} ({_cell(st_row.get('fcf_margin'), good_above=10, show_plus=False)} | {_cell(st_row.get('fcf_growth'), good_above=5, metric='fcf_growth_pct', ctx=t_sym)})"
                    ocf_cell = f"{_fmt_b(st_row.get('operating_cash_flow'), _st_curr)} ({_cell(st_row.get('ocf_margin'), good_above=12, show_plus=False)} | {_cell(st_row.get('ocf_growth'), good_above=5, metric='ocf_growth_pct', ctx=t_sym)})"
                    ast_cell = f"{_fmt_b(st_row.get('total_assets'), _st_curr)} ({_cell(st_row.get('roa'), good_above=8, show_plus=False)} / {_cell(st_row.get('roe'), good_above=15, show_plus=False)})"
                    lib_cell = f"{_fmt_b(st_row.get('total_liabilities'), _st_curr)} ({_cell(st_row.get('balance_ratio'), suffix='x', good_above=1.5, show_plus=False)})"
                    dbt_cell = f"{_fmt_b(st_row.get('total_debt'), _st_curr)} ({_fmt_b(st_row.get('net_debt'), _st_curr)})"
                    csh_cell = f"{_fmt_b(st_row.get('total_cash'), _st_curr)} ({_cell(st_row.get('cash_to_debt'), suffix='x', good_above=0.8, show_plus=False)})"
                    lev_cell = (
                        f"{_cell(st_row.get('debt_ratio'), good_above=35, invert=True, show_plus=False)} | "
                        f"{_cell(st_row.get('liab_to_assets_pct'), good_above=60, invert=True, show_plus=False)} | "
                        f"{_cell(st_row.get('debt_to_equity'), suffix='x', good_above=1.0, invert=True, show_plus=False)}"
                    )
                    r_bg  = "#1c2030" if idx_s % 2 == 0 else "#161b2d"
                    cf_html += f"""<tr style="background:{r_bg};border-bottom:1px solid #2a2e3960;">
                    <td style="padding:7px 8px;font-weight:700;color:#fff;">#{idx_s} {t_sym}</td>
                    <td style="padding:7px 8px;text-align:center;">{_score_badge(cf_s, small=True)} / {_score_badge(bs_s, small=True)}</td>
                    <td style="padding:7px 8px;text-align:right;">{fcf_cell}</td>
                    <td style="padding:7px 8px;text-align:right;">{ocf_cell}</td>
                    <td style="padding:7px 8px;text-align:right;">{ast_cell}</td>
                    <td style="padding:7px 8px;text-align:right;">{lib_cell}</td>
                    <td style="padding:7px 8px;text-align:right;">{dbt_cell}</td>
                    <td style="padding:7px 8px;text-align:right;">{csh_cell}</td>
                    <td style="padding:7px 8px;text-align:center;">{lev_cell}</td>
                </tr>"""
                cf_html += "</tbody></table></div>"
                st.markdown(cf_html, unsafe_allow_html=True)

        # ── Build tab labels ───────────────────────────────────────────────────────
        _is_he = st.session_state.language == "he"
        _overall_label = "🏆 Top 20 כללי (S&P 500 & NASDAQ)" if _is_he else "🏆 Overall Top 20 (S&P 500 & NASDAQ)"

        # Sector emoji map
        _sector_emoji = {
            "Technology": "💻", "Financial Services": "🏦", "Healthcare": "🏥",
            "Consumer Cyclical": "🛍️", "Consumer Defensive": "🛒", "Industrials": "🏭",
            "Communication Services": "📡", "Energy": "⛽", "Real Estate": "🏢",
            "Basic Materials": "⚙️", "Utilities": "💡",
        }
        _sector_names = sorted(by_sector.keys())
        _tab_labels   = [_overall_label] + [
            f"{_sector_emoji.get(s, '📈')} {s}"
            for s in _sector_names
        ]

        # ── Lazy Sector Selector (renders only the chosen sector instead of 12 tables at once!) ──
        _sec_choice_idx = st.selectbox(
            "בחר תצוגה / סקטור:" if _is_he else "Select Ranking View / Sector:",
            options=list(range(len(_tab_labels))),
            format_func=lambda i: _tab_labels[i],
            key="screener_sector_selector",
        )

        if _sec_choice_idx == 0:
            st.markdown(f"### {tr('screener_spotlight')}")
            _render_stock_table(top_20, max_rows=20, key_prefix="overall")
        else:
            sec_name = _sector_names[_sec_choice_idx - 1]
            sec_stocks = by_sector.get(sec_name, [])
            _top_label = "Top 10 בסקטור" if _is_he else "Top 10 in Sector"
            st.markdown(
                f'<div style="font-size:13px;color:#848e9c;margin-bottom:12px;">'
                f'{_top_label}: <strong style="color:#d1d4dc;">{sec_name}</strong> '
                f'&nbsp;|&nbsp; {len(sec_stocks)} companies shown</div>',
                unsafe_allow_html=True
            )
            if sec_stocks:
                _render_stock_table(sec_stocks, max_rows=10, key_prefix=f"sec_{sec_name}")
            else:
                st.info("No data for this sector in current scan.")

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Score methodology explainer ────────────────────────────────────────────
        with st.expander("ℹ️ כיצד מחושב הציון הפיננסי (15 מדדי Financial Statements)" if _is_he else "ℹ️ How the 15-Metric Financial Statements Score is Calculated", expanded=False):
            st.markdown("""
        **הציון המשוקלל (0–100)** מדרג את כל מניות ה-**S&P 500** וה-**NASDAQ** לפי אחוזונים (Percentile Ranking) על פני **כל 15 המדדים של 📈 Financial Statements**:

        #### 📈 קבוצה א': מדדי דוח רווח והפסד (Income Statement Metrics — 55% מהציון)
        | # | מדד פיננסי | משקל | שיטת דירוג |
        |---|---|---|---|
        | 1 | **הכנסות (Total Revenue)** | **9%** | צמיחה שנתית (YoY) + קצב צמיחה רב-שנתי (CAGR) ועקביות צמיחה |
        | 2 | **רווח גולמי (Gross Profit)** | **7%** | צמיחת הרווח הגולמי (YoY + CAGR) והתרחבות רב-שנתית |
        | 3 | **רווח נקי ותפעולי (Net / Operating Income)** | **10%** | צמיחת רווח תפעולי ורווח נקי ורציפות רווחיות |
        | 4 | **עלות ההכנסות (Cost of Revenue)** | **5%** | יחס עלות להכנסות (`Cost / Revenue %`) — **נמוך יותר = יעיל יותר (ציון גבוה יותר)** |
        | 5 | **מרווח גולמי (Gross Margin %)** | **7%** | `Gross Profit / Total Revenue` |
        | 6 | **שולי רווח (Profit Margin %)** | **8%** | שילוב מרווח תפעולי (`Operating Margin %`) ומרווח נקי (`Net Profit Margin %`) |
        | 7 | **רווח למניה (Diluted EPS)** | **5%** | צמיחת ה-EPS המדולל ועקביות רב-שנתית |
        | 8 | **כמות מניות (Shares Outstanding)** | **4%** | שינוי שנתי בכמות המניות — **קיטון במניות (Buybacks) מעניק ציון גבוה, דילול מוריד ציון** |

        #### 💰 קבוצה ב': מדדי תזרים מזומנים ומאזן (Cash Flow & Balance Sheet Metrics — 45% מהציון)
        | # | מדד פיננסי | משקל | שיטת דירוג |
        |---|---|---|---|
        | 9 | **תזרים מזומנים חופשי (Free Cash Flow)** | **10%** | מרווח תזרים חופשי (`FCF Margin %`) + צמיחת FCF ועקביות רב-שנתית |
        | 10 | **תזרים תפעולי (Operating Cash Flow)** | **8%** | מרווח תזרים תפעולי (`OCF Margin %`) + צמיחת OCF |
        | 11 | **סך נכסים (Total Assets)** | **6%** | תשואה על הנכסים (`ROA %`), תשואה על ההון (`ROE %`) וצמיחת נכסים |
        | 12 | **סך התחייבויות (Total Liabilities)** | **5%** | יחס כיסוי נכסים להתחייבויות (`Total Assets / Total Liabilities`) |
        | 13 | **סך חוב (Total Debt)** | **5%** | כושר פירעון חוב מתזרים חופשי (`FCF / Total Debt`) וחוב נטו שלילי |
        | 14 | **יתרת מזומנים (Cash on Hand)** | **5%** | יחס מזומנים לחוב (`Cash / Debt`) ושיעור המזומנים מסך הנכסים |
        | 15 | **יחסי מינוף (Leverage Ratios)** | **6%** | יחס חוב לנכסים (`Debt / Assets %`) והתחייבויות לנכסים (`Liabilities / Assets %`) — **נמוך יותר = ציון גבוה יותר** |
        """)


    # ==========================================
    # PAGE 6: MARKET PULSE COMMAND CENTER & SMART WATCHLIST ALERTS
    # ==========================================
    elif st.session_state.page_selector == "Market Pulse":
        render_market_pulse_page(
            watchlists_dict=st.session_state.get("watchlists", {}),
            active_watchlist=st.session_state.get("active_watchlist", "Main Watchlist"),
            fetch_financial_data_fn=fetch_financial_data,
            calculate_valuations_fn=calculate_valuations,
            fetch_earnings_fn=fetch_earnings_surprise_data,
            lang=st.session_state.language,
        )


    # --- Execution Wrapper ---
    if __name__ == "__main__":
        import sys
        from streamlit.web import cli as stcli
        from streamlit.runtime import exists

        if not exists():
            sys.argv = ["streamlit", "run", __file__]
            sys.exit(stcli.main())
    commit_slot_key("_rendered_page_key", _active_top_key)
