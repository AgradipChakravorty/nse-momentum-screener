from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
import io
import threading
from typing import Callable, Dict, List, Optional
import pandas as pd
import requests
import yfinance as yf

from src.analytics import calc_period_return, calc_scaled_volatility

NSE_EQUITY_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
MIN_MCAP_INR = 200_000_000_000.0  # ₹20,000 Cr
MAX_MCAP_INR = 350_000_000_000.0  # ₹35,000 Cr
EXCLUDED_KEYWORDS = ("REIT", "INVIT", "NIFTY")
ALLOWED_SERIES = {"EQ", "BE"}

try:
    from jugaad_data.nse import NSELive, stock_df as jugaad_stock_df
    JUGAAD_AVAILABLE = True
except Exception:
    NSELive = None
    jugaad_stock_df = None
    JUGAAD_AVAILABLE = False

_thread_local = threading.local()


def _get_thread_nse_live() -> Optional["NSELive"]:
    if not JUGAAD_AVAILABLE or NSELive is None:
        return None
    if not hasattr(_thread_local, "nse_live"):
        try:
            _thread_local.nse_live = NSELive()
        except Exception:
            _thread_local.nse_live = None
    return _thread_local.nse_live


def fetch_nse_filtered_universe(limit: Optional[int] = None) -> pd.DataFrame:
    """
    Download NSE EQUITY_L.csv and keep only EQ and BE series,
    excluding names or symbols containing REIT, INVIT, or NIFTY.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "text/csv,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Referer": "https://www.nseindia.com/",
    }
    resp = requests.get(NSE_EQUITY_URL, headers=headers, timeout=25)
    resp.raise_for_status()

    df = pd.read_csv(io.StringIO(resp.text))
    df.columns = [c.strip().upper() for c in df.columns]

    symbol_col = "SYMBOL" if "SYMBOL" in df.columns else df.columns[0]
    name_col = "NAME OF COMPANY" if "NAME OF COMPANY" in df.columns else df.columns[1]
    series_col = "SERIES" if "SERIES" in df.columns else " SERIES"

    df[symbol_col] = df[symbol_col].astype(str).str.strip().str.upper()
    df[name_col] = df[name_col].astype(str).str.strip()
    df[series_col] = df[series_col].astype(str).str.strip().str.upper()

    mask_series = df[series_col].isin(ALLOWED_SERIES)
    combined_upper = (df[symbol_col] + " " + df[name_col]).str.upper()
    mask_excluded = pd.Series(False, index=df.index)
    for kw in EXCLUDED_KEYWORDS:
        mask_excluded = mask_excluded | combined_upper.str.contains(kw, regex=False)

    filtered = df[mask_series & (~mask_excluded)][[symbol_col, name_col, series_col]].drop_duplicates(subset=[symbol_col])
    filtered = filtered.rename(
        columns={symbol_col: "symbol", name_col: "company_name", series_col: "series"}
    ).reset_index(drop=True)

    if limit is not None and limit > 0:
        filtered = filtered.head(limit)
    return filtered


def _fetch_jugaad_history(symbol: str, series: str) -> Optional[pd.Series]:
    """Fetch ~2 years of close prices via jugaad-data stock_df."""
    if not JUGAAD_AVAILABLE or jugaad_stock_df is None:
        return None
    to_dt = date.today()
    from_dt = to_dt - timedelta(days=730)
    try:
        hist = jugaad_stock_df(symbol=symbol, from_date=from_dt, to_date=to_dt, series=series)
        if hist is None or hist.empty:
            return None
        close_col = None
        for candidate in ("CLOSE", "LTP", "Close", "close"):
            if candidate in hist.columns:
                close_col = candidate
                break
        if close_col is None:
            return None
        if "DATE" in hist.columns:
            hist = hist.sort_values("DATE")
        s = pd.to_numeric(hist[close_col], errors="coerce").dropna()
        return s if not s.empty else None
    except Exception:
        return None


def _get_market_cap_inr(symbol: str, nse_live: Optional["NSELive"] = None) -> Optional[float]:
    """
    Fetch market cap from NSELive tradeInfo (totalMarketCap in Lakhs) if available,
    falling back to yfinance fast_info / info.
    """
    if nse_live is not None:
        try:
            q = nse_live.stock_quote(symbol)
            if isinstance(q, dict):
                trade_info = q.get("tradeInfo") or q.get("securityInfo") or {}
                for key in ("totalMarketCap", "marketCap", "ffm"):
                    val = trade_info.get(key)
                    if val is not None and pd.notna(val):
                        num = float(val)
                        if key == "totalMarketCap" and num > 0:
                            return num * 100_000.0
                        if num >= MIN_MCAP_INR * 0.1:
                            return num
        except Exception:
            pass

    try:
        ticker_obj = yf.Ticker(f"{symbol}.NS")
        fast_cap = ticker_obj.fast_info.get("marketCap")
        if fast_cap is not None and pd.notna(fast_cap) and float(fast_cap) > 0:
            return float(fast_cap)
    except Exception:
        pass

    try:
        info = yf.Ticker(f"{symbol}.NS").info or {}
        cap = info.get("marketCap")
        if cap is not None and pd.notna(cap) and float(cap) > 0:
            return float(cap)
    except Exception:
        pass

    return None


def _fetch_yf_fallback_history(symbol: str) -> Optional[pd.Series]:
    """Fallback 2y close series via yfinance only if jugaad-data returns insufficient bars."""
    try:
        hist = yf.download(
            tickers=f"{symbol}.NS",
            period="2y",
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
        if hist is None or hist.empty or "Close" not in hist.columns:
            return None
        s = pd.to_numeric(hist["Close"].squeeze(), errors="coerce").dropna()
        return s if not s.empty else None
    except Exception:
        return None


def _process_single_stock(row: Dict) -> Optional[Dict]:
    sym = row["symbol"]
    series = row["series"]
    nse_live = _get_thread_nse_live()

    try:
        close_series = _fetch_jugaad_history(sym, series)
        if close_series is None or len(close_series) < 250:
            yf_series = _fetch_yf_fallback_history(sym)
            if yf_series is not None and len(yf_series) >= len(close_series or []):
                close_series = yf_series

        if close_series is None:
            return None

        trading_days = len(close_series)
        if trading_days < 250 or len(close_series) < 64:
            return None

        mcap = _get_market_cap_inr(sym, nse_live=nse_live)
        if mcap is None or not (MIN_MCAP_INR < mcap < MAX_MCAP_INR):
            return None

        ret_1m = calc_period_return(close_series, 22)
        ret_3m = calc_period_return(close_series, 64)
        vol_1m = calc_scaled_volatility(close_series, 22)
        vol_3m = calc_scaled_volatility(close_series, 64)

        if pd.isna(ret_1m) or pd.isna(ret_3m) or pd.isna(vol_1m) or pd.isna(vol_3m):
            return None

        return {
            "symbol": sym,
            "company_name": row["company_name"],
            "series": series,
            "market_cap_inr": mcap,
            "market_cap_cr": mcap / 1e7,
            "last_price": float(close_series.iloc[-1]),
            "trading_days": int(trading_days),
            "ret_1m": float(ret_1m),
            "ret_3m": float(ret_3m),
            "vol_1m": float(vol_1m),
            "vol_3m": float(vol_3m),
        }
    except Exception:
        return None


def fetch_filtered_stocks_data(
    universe_df: pd.DataFrame,
    max_workers: int = 8,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> List[Dict]:
    """
    Concurrently fetch ~2y history and market cap for candidate NSE symbols
    using a bounded ThreadPoolExecutor.
    """
    results: List[Dict] = []
    if universe_df.empty:
        return results

    records = universe_df.to_dict(orient="records")
    total = len(records)
    completed = 0
    workers = max(1, min(int(max_workers), total))

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_process_single_stock, rec) for rec in records]
        for fut in as_completed(futures):
            completed += 1
            try:
                item = fut.result()
                if item is not None:
                    results.append(item)
            except Exception:
                pass
            if progress_callback is not None:
                progress_callback(completed, total)

    return results
