"""
PSX stock data scanner — fetches market data via yfinance with fallback logic.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from indicators import compute_all_indicators, latest_snapshot

logger = logging.getLogger(__name__)

# Common PSX tickers for reference / sector mapping
PSX_SECTORS: dict[str, str] = {
    "OGDC": "Oil & Gas Exploration",
    "PPL": "Oil & Gas Exploration",
    "POL": "Oil & Gas Exploration",
    "MARI": "Oil & Gas Exploration",
    "HBL": "Commercial Banks",
    "UBL": "Commercial Banks",
    "MCB": "Commercial Banks",
    "BAFL": "Commercial Banks",
    "LUCK": "Cement",
    "DGKC": "Cement",
    "MLCF": "Cement",
    "ENGRO": "Fertilizer",
    "FFC": "Fertilizer",
    "EFERT": "Fertilizer",
    "PSO": "Oil & Gas Marketing",
    "SHEL": "Oil & Gas Marketing",
    "LCI": "Chemicals",
    "SYS": "Technology",
    "TRG": "Technology",
    "NETSOL": "Technology",
    "HUBC": "Power Generation",
    "KAPCO": "Power Generation",
    "MEBL": "Commercial Banks",
    "FABL": "Commercial Banks",
    "ATRL": "Refinery",
    "NRL": "Refinery",
}

# yfinance suffixes commonly used for PSX listings
PSX_SUFFIXES = [".KA", ".IS", ""]


@dataclass
class ScanResult:
    """Container for a completed stock scan."""

    symbol: str
    yf_ticker: str
    data: pd.DataFrame
    snapshot: dict
    info: dict = field(default_factory=dict)
    is_mock: bool = False
    sector: str = "Unknown"
    fetch_message: str = ""


def normalize_symbol(symbol: str) -> str:
    """Strip whitespace and uppercase; remove exchange suffix if user typed it."""
    sym = symbol.strip().upper()
    for suffix in PSX_SUFFIXES:
        if suffix and sym.endswith(suffix.lstrip(".")):
            sym = sym[: -len(suffix.lstrip("."))]
            break
    return sym


def _resolve_yf_ticker(symbol: str) -> tuple[str, pd.DataFrame]:
    """Try multiple PSX ticker formats until data is found."""
    sym = normalize_symbol(symbol)

    candidates = []
    for suffix in PSX_SUFFIXES:
        candidates.append(f"{sym}{suffix}")
    # Also try raw symbol as-is (user may pass full yfinance ticker)
    if symbol.strip().upper() not in candidates:
        candidates.insert(0, symbol.strip().upper())

    for ticker_str in candidates:
        try:
            ticker = yf.Ticker(ticker_str)
            hist = ticker.history(period="2y", interval="1d", auto_adjust=True)
            if hist is not None and not hist.empty and len(hist) >= 30:
                hist.index = pd.to_datetime(hist.index).tz_localize(None)
                return ticker_str, hist
        except Exception as exc:
            logger.debug("Ticker %s failed: %s", ticker_str, exc)

    return candidates[0], pd.DataFrame()


def _generate_mock_data(symbol: str, days: int = 504) -> pd.DataFrame:
    """
    Generate realistic synthetic OHLCV when live PSX data is_dir unavailable.
    Uses a random walk with sector-typical volatility.
    """
    rng = np.random.default_rng(abs(hash(symbol)) % (2**32))
    dates = pd.bdate_range(end=datetime.now(), periods=days)

    base_price = 100 + (abs(hash(symbol)) % 500)
    returns = rng.normal(0.0003, 0.018, size=days)
    close = base_price * np.cumprod(1 + returns)

    open_ = close * (1 + rng.normal(0, 0.005, days))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.015, days))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.015, days))
    volume = rng.integers(500_000, 5_000_000, size=days).astype(float)

    df = pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        },
        index=dates,
    )
    return df


def _flatten_yf_info(info: dict) -> dict:
    """Extract useful fundamental fields from yfinance info dict."""
    keys = [
        "shortName",
        "longName",
        "sector",
        "industry",
        "trailingPE",
        "forwardPE",
        "priceToBook",
        "dividendYield",
        "beta",
        "fiftyTwoWeekHigh",
        "fiftyTwoWeekLow",
        "averageVolume",
        "marketCap",
        "profitMargins",
        "returnOnEquity",
        "debtToEquity",
        "currentRatio",
        "revenueGrowth",
        "earningsGrowth",
    ]
    return {k: info.get(k) for k in keys if info.get(k) is not None}


def fetch_stock(symbol: str) -> ScanResult:
    """
    Fetch and enrich PSX stock data.
    Falls back to synthetic data if yfinance returns nothing.
    """
    sym = normalize_symbol(symbol)
    yf_ticker, hist = _resolve_yf_ticker(sym)
    is_mock = False
    fetch_message = ""
    info: dict[str, Any] = {}

    if hist.empty:
        hist = _generate_mock_data(sym)
        is_mock = True
        fetch_message = (
            f"Live data unavailable for '{sym}'. "
            "Displaying simulated data for demo purposes — verify prices on PSX before trading."
        )
    else:
        fetch_message = f"Data loaded from yfinance ({yf_ticker})."

    # Attempt to pull fundamentals
    if not is_mock:
        try:
            raw_info = yf.Ticker(yf_ticker).info or {}
            info = _flatten_yf_info(raw_info)
        except Exception as exc:
            logger.debug("Could not fetch info for %s: %s", yf_ticker, exc)

    enriched = compute_all_indicators(hist)
    snapshot = latest_snapshot(enriched)

    sector = (
        info.get("sector")
        or PSX_SECTORS.get(sym, "Unknown")
    )
    if sector == "Unknown" and sym in PSX_SECTORS:
        sector = PSX_SECTORS[sym].strip()

    return ScanResult(
        symbol=sym,
        yf_ticker=yf_ticker,
        data=enriched,
        snapshot=snapshot,
        info=info,
        is_mock=is_mock,
        sector=str(sector),
        fetch_message=fetch_message,
    )


def position_size(
    capital: float,
    entry: float,
    stop_loss: float,
    risk_pct: float = 0.02,
) -> dict:
    """
    Calculate position sizing based on fixed fractional risk.
    risk_pct: fraction of capital to risk per trade (default 2%).
    """
    if entry <= 0 or stop_loss <= 0 or entry == stop_loss:
        return {"shares": 0, "position_value": 0, "risk_amount": 0, "advice": "Invalid levels."}

    risk_per_share = abs(entry - stop_loss)
    risk_amount = capital * risk_pct
    shares = int(risk_amount / risk_per_share) if risk_per_share > 0 else 0
    position_value = shares * entry

    advice = (
        f"Risk {risk_pct*100:.1f}% of capital (PKR {risk_amount:,.0f}). "
        f"Buy ~{shares:,} shares (~PKR {position_value:,.0f} exposure)."
    )
    if position_value > capital:
        advice += " Position exceeds capital — reduce size or widen stop."

    return {
        "shares": shares,
        "position_value": position_value,
        "risk_amount": risk_amount,
        "advice": advice,
    }
