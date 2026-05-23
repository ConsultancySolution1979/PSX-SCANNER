"""
Technical indicators for PSX stock analysis.
Pure pandas/numpy — no external TA libraries required.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple moving average."""
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential moving average."""
    return series.ewm(span=period, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder smoothing)."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD line, signal line, and histogram."""
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def bollinger_bands(
    close: pd.Series, period: int = 20, std_dev: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Upper, middle, and lower Bollinger Bands."""
    middle = sma(close, period)
    rolling_std = close.rolling(window=period, min_periods=period).std()
    upper = middle + (rolling_std * std_dev)
    lower = middle - (rolling_std * std_dev)
    return upper, middle, lower


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range for volatility-based stops."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=period, min_periods=period).mean()


def volume_ratio(volume: pd.Series, period: int = 20) -> pd.Series:
    """Current volume vs N-day average volume."""
    avg_vol = volume.rolling(window=period, min_periods=period).mean()
    return volume / avg_vol.replace(0, np.nan)


def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enrich OHLCV dataframe with all indicators used by the scanner.
    Expects columns: Open, High, Low, Close, Volume (case-insensitive).
    """
    out = df.copy()
    out.columns = [c.title() for c in out.columns]

    close = out["Close"]
    high = out["High"]
    low = out["Low"]
    volume = out["Volume"]

    out["SMA_20"] = sma(close, 20)
    out["SMA_50"] = sma(close, 50)
    out["SMA_200"] = sma(close, 200)
    out["EMA_12"] = ema(close, 12)
    out["EMA_26"] = ema(close, 26)
    out["RSI"] = rsi(close, 14)

    macd_line, signal_line, histogram = macd(close)
    out["MACD"] = macd_line
    out["MACD_Signal"] = signal_line
    out["MACD_Hist"] = histogram

    bb_upper, bb_mid, bb_lower = bollinger_bands(close)
    out["BB_Upper"] = bb_upper
    out["BB_Mid"] = bb_mid
    out["BB_Lower"] = bb_lower

    out["ATR"] = atr(high, low, close)
    out["Vol_Ratio"] = volume_ratio(volume)

    # Daily returns and rolling volatility (annualized proxy)
    out["Returns"] = close.pct_change()
    out["Volatility_20"] = out["Returns"].rolling(20).std() * np.sqrt(252)

    return out


def latest_snapshot(df: pd.DataFrame) -> dict:
    """Extract the most recent indicator values as a flat dict."""
    if df.empty:
        return {}

    row = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else row

    def _safe(key: str, default=None):
        val = row.get(key, default)
        if pd.isna(val):
            return default
        return float(val) if isinstance(val, (np.floating, float, int, np.integer)) else val

    return {
        "close": _safe("Close"),
        "open": _safe("Open"),
        "high": _safe("High"),
        "low": _safe("Low"),
        "volume": _safe("Volume"),
        "prev_close": float(prev["Close"]) if not pd.isna(prev["Close"]) else None,
        "sma_20": _safe("SMA_20"),
        "sma_50": _safe("SMA_50"),
        "sma_200": _safe("SMA_200"),
        "rsi": _safe("RSI"),
        "macd": _safe("MACD"),
        "macd_signal": _safe("MACD_Signal"),
        "macd_hist": _safe("MACD_Hist"),
        "bb_upper": _safe("BB_Upper"),
        "bb_lower": _safe("BB_Lower"),
        "atr": _safe("ATR"),
        "vol_ratio": _safe("Vol_Ratio"),
        "volatility_20": _safe("Volatility_20"),
        "daily_change_pct": (
            ((row["Close"] - prev["Close"]) / prev["Close"] * 100)
            if len(df) > 1 and prev["Close"] and not pd.isna(prev["Close"])
            else 0.0
        ),
    }
