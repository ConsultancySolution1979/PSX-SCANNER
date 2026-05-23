"""
PSX AI Stock Analyzer — Main Streamlit Dashboard
Run: streamlit run app.py
"""

from __future__ import annotations

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from analysis import run_analysis
from scanner import fetch_stock, position_size

# ---------------------------------------------------------------------------
# Page config & styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PSX AI Stock Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header { font-size: 2rem; font-weight: 700; color: #1e3a5f; margin-bottom: 0; }
    .sub-header { color: #64748b; font-size: 1rem; margin-top: 0; }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%);
        padding: 12px 16px;
        border-radius: 10px;
        border: 1px solid #cbd5e1;
    }
    .rec-buy { color: #16a34a; font-weight: 700; font-size: 1.4rem; }
    .rec-hold { color: #ca8a04; font-weight: 700; font-size: 1.4rem; }
    .rec-avoid { color: #dc2626; font-weight: 700; font-size: 1.4rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

REC_COLORS = {"BUY": "rec-buy", "HOLD": "rec-hold", "SELL": "rec-avoid", "AVOID": "rec-avoid"}


def rec_class(rec: str) -> str:
    return REC_COLORS.get(rec, "rec-hold")


def build_candlestick_chart(df, symbol: str) -> go.Figure:
    """Candlestick with SMA 20/50/200 overlays."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.7, 0.3])

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Price",
            increasing_line_color="#16a34a",
            decreasing_line_color="#dc2626",
        ),
        row=1,
        col=1,
    )

    for col, name, color in [
        ("SMA_20", "SMA 20", "#3b82f6"),
        ("SMA_50", "SMA 50", "#f59e0b"),
        ("SMA_200", "SMA 200", "#8b5cf6"),
    ]:
        if col in df.columns and df[col].notna().any():
            fig.add_trace(
                go.Scatter(x=df.index, y=df[col], name=name, line=dict(color=color, width=1.5)),
                row=1,
                col=1,
            )

    colors = ["#16a34a" if c >= o else "#dc2626" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(
        go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color=colors, opacity=0.6),
        row=2,
        col=1,
    )

    fig.update_layout(
        title=f"{symbol} — Price & Volume",
        xaxis_rangeslider_visible=False,
        height=500,
        template="plotly_white",
        legend=dict(orientation="h", y=1.02),
        margin=dict(l=40, r=40, t=60, b=40),
    )
    fig.update_yaxes(title_text="Price (PKR)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    return fig


def build_rsi_chart(df) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI", line=dict(color="#6366f1", width=2)))
    fig.add_hline(y=70, line_dash="dash", line_color="#dc2626", annotation_text="Overbought")
    fig.add_hline(y=30, line_dash="dash", line_color="#16a34a", annotation_text="Oversold")
    fig.add_hline(y=50, line_dash="dot", line_color="#94a3b8")
    fig.update_layout(title="RSI (14)", height=280, template="plotly_white", yaxis_range=[0, 100])
    return fig


def build_macd_chart(df) -> go.Figure:
    fig = go.Figure()
    colors = ["#16a34a" if v >= 0 else "#dc2626" for v in df["MACD_Hist"].fillna(0)]
    fig.add_trace(go.Bar(x=df.index, y=df["MACD_Hist"], name="Histogram", marker_color=colors, opacity=0.5))
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD", line=dict(color="#3b82f6", width=1.5)))
    fig.add_trace(
        go.Scatter(x=df.index, y=df["MACD_Signal"], name="Signal", line=dict(color="#f59e0b", width=1.5))
    )
    fig.update_layout(title="MACD", height=280, template="plotly_white")
    return fig


def render_signal_card(title: str, data: dict, keys: list[tuple[str, str]]):
    """Render a trading signal block."""
    st.markdown(f"#### {title}")
    cols = st.columns(min(len(keys), 3))
    for i, (label, key) in enumerate(keys):
        val = data.get(key, "—")
        if isinstance(val, float):
            val = f"{val:,.2f}"
        cols[i % 3].metric(label, val)
    if data.get("notes"):
        st.caption(data["notes"])
    if data.get("investment_thesis"):
        st.info(data["investment_thesis"])


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/stocks.png", width=64)
    st.title("PSX Scanner")
    st.caption("Pakistan Stock Exchange AI Analyst")

    symbol = st.text_input("Stock Symbol", value="OGDC", help="e.g. OGDC, HBL, MARI, PPL")
    strategy = st.selectbox(
        "Primary Strategy",
        ["Day Trade", "Swing Trade", "Long-Term"],
        index=1,
    )
    capital = st.number_input("Capital (PKR)", min_value=10_000, value=500_000, step=50_000)
    risk_level = st.selectbox("Risk Tolerance", ["Low", "Medium", "High"], index=1)
    scan_btn = st.button("🔍 Scan Stock", type="primary", use_container_width=True)

    st.divider()
    st.markdown("**Quick picks**")
    for quick in ["OGDC", "HBL", "MARI", "LUCK", "ENGRO"]:
        if st.button(quick, use_container_width=True):
            symbol = quick
            scan_btn = True

# ---------------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------------
st.markdown('<p class="main-header">📊 PSX AI Stock Analyzer</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Institutional-style dashboard · Day · Swing · Long-Term signals</p>',
    unsafe_allow_html=True,
)
st.divider()

if not scan_btn and "last_scan" not in st.session_state:
    st.info("Enter a PSX symbol in the sidebar and click **Scan Stock** to begin analysis.")
    st.markdown(
        """
        ### How to use
        1. Enter a PSX ticker (e.g. **OGDC**, **HBL**, **MARI**)
        2. Select your strategy focus and risk level
        3. Click **Scan Stock** for AI-powered analysis

        The engine scores stocks 0–100 across technical, momentum, risk, and fundamental factors.
        """
    )
    st.stop()

# ---------------------------------------------------------------------------
# Run scan
# ---------------------------------------------------------------------------
if scan_btn:
    with st.spinner(f"Analyzing {symbol.upper()}..."):
        try:
            scan = fetch_stock(symbol)
            analysis = run_analysis(scan, strategy=strategy, user_risk=risk_level, capital=capital)
            st.session_state["last_scan"] = scan
            st.session_state["last_analysis"] = analysis
            st.session_state["last_symbol"] = symbol.upper()
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            st.stop()

scan = st.session_state.get("last_scan")
analysis = st.session_state.get("last_analysis")
symbol_display = st.session_state.get("last_symbol", symbol.upper())

if not scan or not analysis:
    st.stop()

snap = scan.snapshot

# Data source banner
if scan.is_mock:
    st.warning(scan.fetch_message)
else:
    st.success(scan.fetch_message)

# ---------------------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------------------
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Price", f"PKR {snap.get('close', 0):,.2f}")
change = snap.get("daily_change_pct", 0)
k2.metric("Daily Change", f"{change:+.2f}%", delta=f"{change:.2f}%")
k3.metric("Volume", f"{snap.get('volume', 0):,.0f}")
k4.metric("Sector", scan.sector)
k5.metric("AI Score", f"{analysis.scores.final}/100")
k6.markdown(
    f'<p style="margin:0;font-size:0.85rem;color:#64748b;">Recommendation</p>'
    f'<p class="{rec_class(analysis.recommendation)}">{analysis.recommendation}</p>',
    unsafe_allow_html=True,
)

st.caption(analysis.recommendation_detail)

# Score breakdown
sc1, sc2, sc3, sc4 = st.columns(4)
sc1.metric("Technical", f"{analysis.scores.technical}/100")
sc2.metric("Momentum", f"{analysis.scores.momentum}/100")
sc3.metric("Risk (safety)", f"{analysis.scores.risk}/100")
sc4.metric("Fundamental", f"{analysis.scores.fundamental}/100")

# Warnings
for w in analysis.warnings:
    st.warning(w)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_charts, tab_ai, tab_signals, tab_risk = st.tabs(
    ["Overview", "Charts", "AI Analysis", "Trading Signals", "Risk Management"]
)

with tab_overview:
    o1, o2 = st.columns(2)
    with o1:
        st.subheader("Strategy Suitability")
        st.progress(analysis.suitability.day_trade / 100, text=f"Day Trade: {analysis.suitability.day_trade}/100")
        st.progress(analysis.suitability.swing_trade / 100, text=f"Swing Trade: {analysis.suitability.swing_trade}/100")
        st.progress(analysis.suitability.long_term / 100, text=f"Long-Term: {analysis.suitability.long_term}/100")
        st.info(f"**Best fit:** {analysis.suitability.best_strategy}")
    with o2:
        st.subheader("Quick Summary")
        st.markdown(f"- **Ticker:** {scan.symbol} ({scan.yf_ticker})")
        st.markdown(f"- **Risk Level:** {analysis.risk_level}")
        st.markdown(f"- **Sentiment:** {analysis.sentiment_analysis['mood']}")
        st.markdown(f"- **Sector Strength:** {analysis.sector_analysis['sector_strength_score']}/100")
        if scan.info.get("trailingPE"):
            st.markdown(f"- **P/E Ratio:** {scan.info['trailingPE']:.1f}")

with tab_charts:
    df = scan.data.dropna(subset=["Close"])
    st.plotly_chart(build_candlestick_chart(df, symbol_display), use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(build_rsi_chart(df), use_container_width=True)
    with c2:
        st.plotly_chart(build_macd_chart(df), use_container_width=True)

with tab_ai:
    with st.expander("📈 Technical Analysis", expanded=True):
        ta = analysis.technical_analysis
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Trend", ta["trend"])
        t2.metric("RSI Score", ta["rsi_position"])
        t3.metric("MACD Score", ta["macd_signal"])
        t4.metric("MA Alignment", ta["ma_alignment"])
        st.write(ta["summary"])

    with st.expander("📋 Fundamental Analysis"):
        fa = analysis.fundamental_analysis
        st.write(fa["summary"])
        if fa.get("data_available"):
            fcols = st.columns(4)
            for i, key in enumerate(["pe_ratio", "return_on_equity", "dividend_yield", "beta"]):
                if key in fa:
                    fcols[i].metric(key.replace("_", " ").title(), fa[key])

    with st.expander("💬 Market Sentiment"):
        sa = analysis.sentiment_analysis
        st.metric("Sentiment Score", f"{sa['score']}/100")
        st.write(f"**Mood:** {sa['mood']}")
        st.write(sa["summary"])

    with st.expander("⚠️ Risk Analysis"):
        ra = analysis.risk_analysis
        st.write(ra["summary"])
        st.write(ra["position_sizing_note"])

    with st.expander("🏭 Sector Strength"):
        sec = analysis.sector_analysis
        st.metric("Sector Score", f"{sec['sector_strength_score']}/100")
        st.write(sec["summary"])

with tab_signals:
    st.subheader("Trading Signals by Horizon")
    sig = analysis.signals

    with st.container(border=True):
        render_signal_card(
            "⚡ Day Trade (1–3 days)",
            sig.day_trade,
            [
                ("Entry", "entry_price"),
                ("Stop Loss", "stop_loss"),
                ("Target", "target"),
                ("R:R", "risk_reward"),
                ("Strength", "signal_strength"),
            ],
        )

    with st.container(border=True):
        render_signal_card(
            "📅 Swing Trade (7–30 days)",
            sig.swing_trade,
            [
                ("Breakout", "breakout_level"),
                ("Target", "target"),
                ("Stop Loss", "stop_loss"),
            ],
        )
        st.write(f"**Entry Zone:** {sig.swing_trade['entry_zone']}")
        st.write(f"**Duration:** {sig.swing_trade['expected_duration']}")

    with st.container(border=True):
        render_signal_card(
            "🏦 Long-Term (1–3 years)",
            sig.long_term,
            [
                ("Fair Value", "fair_value_estimate"),
                ("LT Target", "long_term_target"),
            ],
        )
        st.write(f"**Accumulation Zone:** {sig.long_term['accumulation_zone']}")

with tab_risk:
    st.subheader("Risk Management")
    r1, r2, r3 = st.columns(3)
    r1.metric("Risk Level", analysis.risk_level)
    r2.metric("ATR %", f"{analysis.risk_analysis.get('atr_percent', 0):.2f}%")
    r3.metric("Annualized Vol", f"{analysis.risk_analysis.get('annualized_volatility', 0):.1f}%")

    day = sig.day_trade
    risk_pct = 0.02 if risk_level == "Low" else (0.03 if risk_level == "Medium" else 0.05)
    sizing = position_size(capital, day["entry_price"], day["stop_loss"], risk_pct)

    st.markdown("### Position Sizing")
    st.write(sizing["advice"])

    s1, s2, s3 = st.columns(3)
    s1.metric("Suggested Shares", f"{sizing['shares']:,}")
    s2.metric("Position Value", f"PKR {sizing['position_value']:,.0f}")
    s3.metric("Risk Amount", f"PKR {sizing['risk_amount']:,.0f}")

    st.markdown("### Stop Loss Guidance")
    st.markdown(
        f"""
        | Strategy | Stop Loss |
        |----------|-----------|
        | Day Trade | PKR {day['stop_loss']:,.2f} |
        | Swing Trade | PKR {sig.swing_trade['stop_loss']:,.2f} |
        """
    )

st.divider()
st.caption(
    "Disclaimer: This tool is for educational purposes only. Not financial advice. "
    "Always verify data on PSX and consult a licensed advisor before trading."
)
