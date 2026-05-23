"""
AI analysis engine — rule-based scoring, classification, and signal generation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from scanner import ScanResult

RECOMMENDATIONS = [
    (75, "BUY", "Strong Buy — favorable setup across multiple factors."),
    (60, "BUY", "Buy / Watch — positive bias with manageable risk."),
    (40, "HOLD", "Hold — mixed signals; wait for clearer direction."),
    (25, "AVOID", "Weak / Avoid — unfavorable risk/reward."),
    (0, "AVOID", "Avoid — high risk, poor technical and fundamental profile."),
]

RISK_MULTIPLIERS = {"Low": 1.0, "Medium": 1.5, "High": 2.0}


@dataclass
class ScoreBreakdown:
    technical: float
    momentum: float
    risk: float
    fundamental: float
    final: float
    weights: dict = field(default_factory=dict)


@dataclass
class StrategySuitability:
    day_trade: float
    swing_trade: float
    long_term: float
    best_strategy: str


@dataclass
class TradingSignals:
    day_trade: dict
    swing_trade: dict
    long_term: dict


@dataclass
class AnalysisResult:
    scores: ScoreBreakdown
    recommendation: str
    recommendation_detail: str
    risk_level: str
    suitability: StrategySuitability
    signals: TradingSignals
    technical_analysis: dict
    fundamental_analysis: dict
    sentiment_analysis: dict
    risk_analysis: dict
    sector_analysis: dict
    warnings: list[str] = field(default_factory=list)


def _clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, value))


def _trend_score(snapshot: dict) -> float:
    close = snapshot.get("close") or 0
    sma20 = snapshot.get("sma_20")
    sma50 = snapshot.get("sma_50")
    sma200 = snapshot.get("sma_200")

    score = 50.0
    if close and sma20:
        score += 15 if close > sma20 else -15
    if close and sma50:
        score += 10 if close > sma50 else -10
    if close and sma200:
        score += 15 if close > sma200 else -15
    if sma20 and sma50 and sma200:
        if sma20 > sma50 > sma200:
            score += 20
        elif sma20 < sma50 < sma200:
            score -= 20
    return _clamp(score)


def _rsi_score(rsi_val: float | None) -> float:
    if rsi_val is None:
        return 50.0
    if rsi_val >= 70:
        return 35.0
    if rsi_val >= 55:
        return 75.0
    if rsi_val >= 45:
        return 55.0
    if rsi_val >= 30:
        return 40.0
    return 60.0


def _macd_score(snapshot: dict) -> float:
    macd = snapshot.get("macd")
    signal = snapshot.get("macd_signal")
    hist = snapshot.get("macd_hist")
    if macd is None or signal is None:
        return 50.0
    score = 50.0
    if macd > signal:
        score += 25
    else:
        score -= 25
    if hist is not None:
        score += 10 if hist > 0 else -10
    return _clamp(score)


def _ma_alignment_score(snapshot: dict) -> float:
    sma20 = snapshot.get("sma_20")
    sma50 = snapshot.get("sma_50")
    sma200 = snapshot.get("sma_200")
    if not all(v is not None for v in (sma20, sma50, sma200)):
        return 50.0
    if sma20 > sma50 > sma200:
        return 90.0
    if sma20 > sma50:
        return 70.0
    if sma20 < sma50 < sma200:
        return 20.0
    if sma20 < sma50:
        return 35.0
    return 50.0


def _technical_summary(snapshot: dict, trend: float, macd_s: float) -> str:
    rsi_val = snapshot.get("rsi")
    parts = []
    if trend >= 65:
        parts.append("Price is in an uptrend with bullish MA structure.")
    elif trend <= 35:
        parts.append("Price is in a downtrend — caution advised.")
    else:
        parts.append("Trend is mixed / consolidating.")

    if rsi_val is not None:
        if rsi_val > 70:
            parts.append(f"RSI at {rsi_val:.1f} indicates overbought conditions.")
        elif rsi_val < 30:
            parts.append(f"RSI at {rsi_val:.1f} suggests oversold — potential bounce.")
        else:
            parts.append(f"RSI at {rsi_val:.1f} is in neutral territory.")

    if macd_s >= 60:
        parts.append("MACD confirms bullish momentum.")
    elif macd_s <= 40:
        parts.append("MACD shows bearish momentum.")

    return " ".join(parts)


def compute_technical_score(snapshot: dict) -> tuple[float, dict]:
    trend = _trend_score(snapshot)
    rsi_s = _rsi_score(snapshot.get("rsi"))
    macd_s = _macd_score(snapshot)
    ma_s = _ma_alignment_score(snapshot)

    score = trend * 0.30 + rsi_s * 0.25 + macd_s * 0.25 + ma_s * 0.20
    details = {
        "trend": round(trend, 1),
        "rsi_position": round(rsi_s, 1),
        "macd_signal": round(macd_s, 1),
        "ma_alignment": round(ma_s, 1),
        "summary": _technical_summary(snapshot, trend, macd_s),
    }
    return _clamp(score), details


def compute_momentum_score(snapshot: dict, df) -> tuple[float, dict]:
    vol_ratio = snapshot.get("vol_ratio") or 1.0
    close = snapshot.get("close") or 0
    sma20 = snapshot.get("sma_20") or close
    bb_upper = snapshot.get("bb_upper") or close

    if vol_ratio >= 2.0:
        vol_score = 85.0
    elif vol_ratio >= 1.5:
        vol_score = 70.0
    elif vol_ratio >= 1.0:
        vol_score = 55.0
    else:
        vol_score = 35.0

    breakout_score = 50.0
    if close and bb_upper and close >= bb_upper * 0.98:
        breakout_score = 80.0
    elif close and sma20 and close > sma20 * 1.03:
        breakout_score = 70.0
    elif close and sma20 and close < sma20 * 0.97:
        breakout_score = 30.0

    rs_score = 50.0
    if len(df) >= 21:
        ret_20 = (close / float(df["Close"].iloc[-21]) - 1) * 100
        if ret_20 > 10:
            rs_score = 80.0
        elif ret_20 > 3:
            rs_score = 65.0
        elif ret_20 < -10:
            rs_score = 25.0
        elif ret_20 < -3:
            rs_score = 35.0

    score = vol_score * 0.35 + breakout_score * 0.35 + rs_score * 0.30
    details = {
        "volume_surge": round(vol_score, 1),
        "breakout_potential": round(breakout_score, 1),
        "relative_strength": round(rs_score, 1),
        "volume_ratio": round(vol_ratio, 2),
        "summary": (
            f"Volume is {vol_ratio:.1f}x the 20-day average. "
            + ("Strong breakout potential." if breakout_score >= 70 else "No clear breakout yet.")
        ),
    }
    return _clamp(score), details


def compute_risk_score(snapshot: dict) -> tuple[float, dict]:
    vol = snapshot.get("volatility_20") or 0.25
    atr = snapshot.get("atr") or 0
    close = snapshot.get("close") or 1
    rsi_val = snapshot.get("rsi") or 50

    if vol < 0.15:
        vol_score = 85.0
    elif vol < 0.25:
        vol_score = 65.0
    elif vol < 0.40:
        vol_score = 45.0
    else:
        vol_score = 25.0

    atr_pct = (atr / close * 100) if close else 0
    if atr_pct < 2:
        atr_score = 80.0
    elif atr_pct < 4:
        atr_score = 60.0
    elif atr_pct < 6:
        atr_score = 40.0
    else:
        atr_score = 20.0

    downtrend_risk = 50.0
    if rsi_val < 35:
        downtrend_risk = 25.0
    elif rsi_val > 55:
        downtrend_risk = 70.0

    score = vol_score * 0.40 + atr_score * 0.35 + downtrend_risk * 0.25
    risk_level = "Low" if score >= 65 else ("Medium" if score >= 45 else "High")

    details = {
        "volatility_score": round(vol_score, 1),
        "atr_score": round(atr_score, 1),
        "downtrend_risk": round(downtrend_risk, 1),
        "annualized_volatility": round(vol * 100, 1),
        "atr_percent": round(atr_pct, 2),
        "risk_level": risk_level,
        "summary": f"Volatility is {risk_level.lower()}. ATR is {atr_pct:.1f}% of price.",
    }
    return _clamp(score), details


def compute_fundamental_score(info: dict, is_mock: bool) -> tuple[float, dict]:
    if is_mock or not info:
        return 50.0, {
            "profit_trend": 50.0,
            "stability": 50.0,
            "dividend": 50.0,
            "summary": (
                "Limited fundamental data — score uses neutral baseline. "
                "Verify on PSX/KSE filings before investing."
            ),
            "data_available": False,
        }

    score_parts: list[float] = []
    details: dict[str, Any] = {"data_available": True}

    pe = info.get("trailingPE")
    if pe is not None:
        if 5 <= pe <= 15:
            pe_score = 75.0
        elif 15 < pe <= 25:
            pe_score = 60.0
        elif pe > 25:
            pe_score = 40.0
        else:
            pe_score = 45.0
        score_parts.append(pe_score)
        details["pe_ratio"] = pe

    roe = info.get("returnOnEquity")
    if roe is not None:
        roe_pct = roe * 100 if abs(roe) < 1 else roe
        roe_score = 75.0 if roe_pct > 15 else (55.0 if roe_pct > 8 else 35.0)
        score_parts.append(roe_score)
        details["return_on_equity"] = round(roe_pct, 2)

    div = info.get("dividendYield")
    if div is not None:
        div_pct = div * 100 if div < 1 else div
        div_score = 70.0 if div_pct > 5 else (55.0 if div_pct > 2 else 45.0)
        score_parts.append(div_score)
        details["dividend_yield"] = round(div_pct, 2)

    beta = info.get("beta")
    if beta is not None:
        stab_score = 70.0 if beta < 1 else (50.0 if beta < 1.5 else 35.0)
        score_parts.append(stab_score)
        details["beta"] = beta

    rev_growth = info.get("revenueGrowth")
    if rev_growth is not None:
        rg_pct = rev_growth * 100 if abs(rev_growth) < 1 else rev_growth
        profit_score = 75.0 if rg_pct > 10 else (55.0 if rg_pct > 0 else 35.0)
        score_parts.append(profit_score)
        details["revenue_growth"] = round(rg_pct, 2)

    score = sum(score_parts) / len(score_parts) if score_parts else 50.0
    details["profit_trend"] = round(score, 1)
    details["summary"] = (
        f"Fundamentals score {score:.0f}/100 based on "
        f"{len(score_parts)} available metric(s) from yfinance."
    )
    return _clamp(score), details


def get_recommendation(final_score: float) -> tuple[str, str]:
    for threshold, label, detail in RECOMMENDATIONS:
        if final_score >= threshold:
            return label, detail
    return "AVOID", "Avoid"


def generate_day_signals(snapshot: dict, risk_mult: float) -> dict:
    close = snapshot.get("close") or 0
    atr = snapshot.get("atr") or close * 0.02

    entry = close
    stop = round(close - atr * risk_mult, 2)
    target = round(close + atr * risk_mult * 2, 2)
    risk = abs(entry - stop)
    reward = abs(target - entry)
    rr = round(reward / risk, 2) if risk > 0 else 0

    vol_ratio = snapshot.get("vol_ratio") or 1
    rsi = snapshot.get("rsi") or 50
    strength = _clamp(50 + (vol_ratio - 1) * 20 + (10 if 45 < rsi < 70 else -10))

    return {
        "entry_price": round(entry, 2),
        "stop_loss": stop,
        "target": target,
        "risk_reward": rr,
        "signal_strength": round(strength, 1),
        "notes": "Intraday to 1–3 day setup based on ATR stops.",
    }


def generate_swing_signals(snapshot: dict) -> dict:
    close = snapshot.get("close") or 0
    sma20 = snapshot.get("sma_20") or close
    sma50 = snapshot.get("sma_50") or close
    atr = snapshot.get("atr") or close * 0.03
    bb_upper = snapshot.get("bb_upper") or close * 1.05

    breakout = round(bb_upper, 2)
    entry_low = round(min(sma20, close * 0.98), 2)
    entry_high = round(close, 2)
    stop = round(min(sma50, close - atr * 2), 2)
    target = round(close + atr * 4, 2)

    return {
        "breakout_level": breakout,
        "entry_zone": f"PKR {entry_low:,.2f} – {entry_high:,.2f}",
        "target": target,
        "stop_loss": stop,
        "expected_duration": "7–30 trading days",
        "notes": "Swing setup uses 20/50 MA and Bollinger breakout context.",
    }


def generate_long_term_signals(snapshot: dict, info: dict, final_score: float) -> dict:
    close = snapshot.get("close") or 0
    sma200 = snapshot.get("sma_200") or close * 0.9
    low_52 = info.get("fiftyTwoWeekLow") or close * 0.75
    high_52 = info.get("fiftyTwoWeekHigh") or close * 1.35

    accum_low = round(min(sma200, low_52 * 1.05), 2)
    accum_high = round(close * 1.02, 2)
    fair_value = round((close + high_52) / 2 * (final_score / 100 + 0.5), 2)
    lt_target = round(high_52 * 1.15, 2)

    if final_score >= 65:
        thesis = (
            "Strong long-term profile: price above key averages with supportive fundamentals. "
            "Suitable for phased accumulation on dips."
        )
    elif final_score >= 45:
        thesis = (
            "Moderate long-term hold — accumulate in defined zones; "
            "monitor earnings and sector policy risks."
        )
    else:
        thesis = (
            "Weak long-term case — prefer capital preservation or "
            "wait for trend reversal before building a position."
        )

    return {
        "accumulation_zone": f"PKR {accum_low:,.2f} – {accum_high:,.2f}",
        "fair_value_estimate": fair_value,
        "long_term_target": lt_target,
        "investment_thesis": thesis,
    }


def compute_suitability(
    tech: float, mom: float, risk: float, fund: float, snapshot: dict
) -> StrategySuitability:
    vol_ratio = snapshot.get("vol_ratio") or 1
    rsi = snapshot.get("rsi") or 50
    close = snapshot.get("close") or 1
    atr_pct = (snapshot.get("atr") or 0) / close * 100

    day = _clamp(mom * 0.5 + tech * 0.3 + (100 - risk) * 0.2)
    if vol_ratio < 0.8 or atr_pct > 6:
        day *= 0.7
    if rsi > 75 or rsi < 25:
        day *= 0.85

    swing = _clamp(tech * 0.45 + mom * 0.35 + fund * 0.2)
    long_term = _clamp(fund * 0.45 + tech * 0.35 + risk * 0.2)

    scores = {"Day Trade": day, "Swing Trade": swing, "Long-Term": long_term}
    best = max(scores, key=scores.get)

    return StrategySuitability(
        day_trade=round(day, 1),
        swing_trade=round(swing, 1),
        long_term=round(long_term, 1),
        best_strategy=best,
    )


def compute_sentiment(snapshot: dict, tech: float, mom: float) -> dict:
    rsi = snapshot.get("rsi") or 50
    vol_ratio = snapshot.get("vol_ratio") or 1
    change = snapshot.get("daily_change_pct") or 0

    if change > 2 and vol_ratio > 1.5 and rsi < 70:
        mood = "Bullish"
        score = 75.0
        summary = "Strong buying interest with volume confirmation."
    elif change < -2 and rsi < 40:
        mood = "Bearish"
        score = 30.0
        summary = "Selling pressure dominates; sentiment is negative."
    elif tech > 60 and mom > 55:
        mood = "Moderately Bullish"
        score = 65.0
        summary = "Technical momentum supports positive sentiment."
    elif tech < 40:
        mood = "Cautious"
        score = 40.0
        summary = "Market participants appear cautious amid weak technicals."
    else:
        mood = "Neutral"
        score = 50.0
        summary = "No strong directional sentiment — range-bound expectations."

    return {"mood": mood, "score": round(score, 1), "summary": summary}


def compute_sector_analysis(sector: str, tech: float, fund: float) -> dict:
    sector_strength = _clamp((tech + fund) / 2)
    if sector_strength >= 65:
        outlook = "Sector tailwinds likely supporting the stock."
    elif sector_strength >= 45:
        outlook = "Sector is neutral — stock-specific factors matter more."
    else:
        outlook = "Sector headwinds may limit upside."

    return {
        "sector": sector,
        "sector_strength_score": round(sector_strength, 1),
        "outlook": outlook,
        "summary": f"{sector}: strength score {sector_strength:.0f}/100. {outlook}",
    }


def run_analysis(
    scan: ScanResult,
    strategy: str = "Swing Trade",
    user_risk: str = "Medium",
    capital: float = 500_000,
) -> AnalysisResult:
    """Run full AI analysis pipeline on a scan result."""
    snapshot = scan.snapshot
    df = scan.data

    tech, tech_details = compute_technical_score(snapshot)
    mom, mom_details = compute_momentum_score(snapshot, df)
    risk, risk_details = compute_risk_score(snapshot)
    fund, fund_details = compute_fundamental_score(scan.info, scan.is_mock)

    weights = {
        "technical": 0.30,
        "momentum": 0.25,
        "risk": 0.20,
        "fundamental": 0.25,
    }
    final = _clamp(
        tech * weights["technical"]
        + mom * weights["momentum"]
        + risk * weights["risk"]
        + fund * weights["fundamental"]
    )

    recommendation, rec_detail = get_recommendation(final)
    risk_level = risk_details["risk_level"]
    risk_mult = RISK_MULTIPLIERS.get(user_risk, 1.5)

    suitability = compute_suitability(tech, mom, risk, fund, snapshot)
    signals = TradingSignals(
        day_trade=generate_day_signals(snapshot, risk_mult),
        swing_trade=generate_swing_signals(snapshot),
        long_term=generate_long_term_signals(snapshot, scan.info, final),
    )

    sentiment = compute_sentiment(snapshot, tech, mom)
    sector = compute_sector_analysis(scan.sector, tech, fund)

    warnings: list[str] = []
    if scan.is_mock:
        warnings.append("Using simulated data — verify live PSX prices before trading.")
    if (snapshot.get("vol_ratio") or 1) < 0.5:
        warnings.append("Low liquidity — wide spreads and slippage risk.")
    if risk_level == "High":
        warnings.append("High volatility — reduce position size and tighten risk controls.")
    if snapshot.get("rsi") and snapshot["rsi"] > 75:
        warnings.append("RSI overbought — short-term pullback possible.")

    risk_analysis = {
        **risk_details,
        "user_risk_preference": user_risk,
        "position_sizing_note": (
            f"With PKR {capital:,.0f} capital and {user_risk} risk tolerance, "
            f"limit single-trade risk to {2 if user_risk == 'Low' else 3 if user_risk == 'Medium' else 5}%."
        ),
    }

    return AnalysisResult(
        scores=ScoreBreakdown(
            technical=round(tech, 1),
            momentum=round(mom, 1),
            risk=round(risk, 1),
            fundamental=round(fund, 1),
            final=round(final, 1),
            weights=weights,
        ),
        recommendation=recommendation,
        recommendation_detail=rec_detail,
        risk_level=risk_level,
        suitability=suitability,
        signals=signals,
        technical_analysis=tech_details,
        fundamental_analysis=fund_details,
        sentiment_analysis=sentiment,
        risk_analysis=risk_analysis,
        sector_analysis=sector,
        warnings=warnings,
    )
