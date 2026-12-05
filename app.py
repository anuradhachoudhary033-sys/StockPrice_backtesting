"""
Interactive Streamlit Dashboard (`app.py`) for the
Algorithmic Trading Strategy Backtester Using Machine Learning.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from engine import (
    CUSTOM_TICKER_OPTION,
    FEATURE_COLS,
    LISTED_COMPANIES,
    PALETTE,
    REPORT_DEFAULTS,
    fig_to_png_bytes,
    load_csv_data,
    load_synthetic_data,
    load_yfinance_data,
    plot_equity_and_drawdown,
    plot_feature_importances,
    plot_leakage_audit_bars,
    plot_recent_signals,
    plot_walk_forward_splits,
    run_full_pipeline,
    run_integrity_checks,
    serialize_results_json,
)

import matplotlib.pyplot as plt
import streamlit as st


# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ML Algorithmic Strategy Backtester",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Custom Presentation CSS
# ---------------------------------------------------------------------------
CUSTOM_CSS = f"""
<style>
    /* Base App & Typography */
    .stApp {{
        background-color: {PALETTE["bg_main"]};
        color: {PALETTE["white"]};
    }}
    .block-container {{
        padding-top: 1.6rem !important;
        padding-bottom: 2.8rem !important;
        max-width: 1440px !important;
    }}

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {{
        background-color: {PALETTE["bg_card"]} !important;
        border-right: 1px solid rgba(203, 213, 225, 0.14);
    }}
    section[data-testid="stSidebar"] .block-container {{
        padding-top: 1.2rem !important;
    }}
    .sidebar-section-label {{
        font-size: 0.73rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: {PALETTE["amber"]};
        margin: 0.9rem 0 0.45rem 0;
        padding-bottom: 0.3rem;
        border-bottom: 1px solid rgba(203, 213, 225, 0.14);
    }}

    /* Hero Header Card */
    .hero-banner {{
        background: linear-gradient(145deg, {PALETTE["bg_card"]} 0%, #2E323A 100%);
        border: 1px solid rgba(203, 213, 225, 0.14);
        border-top: 3px solid {PALETTE["blue"]};
        border-radius: 12px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
    }}
    .hero-header-row {{
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: flex-start;
        gap: 1rem;
    }}
    .hero-eyebrow {{
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: {PALETTE["amber"]};
        margin-bottom: 0.25rem;
    }}
    .hero-title {{
        font-size: 1.62rem;
        font-weight: 800;
        color: {PALETTE["white"]};
        margin: 0;
        line-height: 1.22;
        letter-spacing: -0.015em;
    }}
    .hero-subtitle {{
        font-size: 0.95rem;
        color: {PALETTE["muted"]};
        margin-top: 0.3rem;
        margin-bottom: 0;
    }}
    .badge-cluster {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.85rem;
    }}
    .meta-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.38rem;
        background-color: rgba(40, 40, 40, 0.75);
        border: 1px solid rgba(203, 213, 225, 0.18);
        border-radius: 999px;
        padding: 0.28rem 0.78rem;
        font-size: 0.79rem;
        color: {PALETTE["muted"]};
    }}
    .meta-badge strong {{
        color: {PALETTE["white"]};
        font-weight: 700;
    }}
    .meta-badge.accent-blue {{
        border-color: rgba(110, 139, 178, 0.65);
        background-color: rgba(110, 139, 178, 0.16);
    }}
    .meta-badge.accent-amber {{
        border-color: rgba(226, 164, 109, 0.55);
        background-color: rgba(226, 164, 109, 0.13);
    }}

    /* Top KPI 5-Card Grid */
    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 0.85rem;
        margin-bottom: 1.25rem;
    }}
    @media (max-width: 1200px) {{
        .kpi-grid {{
            grid-template-columns: repeat(3, minmax(0, 1fr));
        }}
    }}
    @media (max-width: 768px) {{
        .kpi-grid {{
            grid-template-columns: repeat(1, minmax(0, 1fr));
        }}
    }}
    .kpi-card {{
        background-color: {PALETTE["bg_card"]};
        border: 1px solid rgba(203, 213, 225, 0.13);
        border-radius: 10px;
        padding: 1rem 1.05rem;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22);
        transition: transform 0.15s ease, border-color 0.15s ease;
    }}
    .kpi-card:hover {{
        transform: translateY(-2px);
        border-color: rgba(203, 213, 225, 0.28);
    }}
    .kpi-card.blue-top {{ border-top: 3px solid {PALETTE["blue"]}; }}
    .kpi-card.red-top {{ border-top: 3px solid {PALETTE["red"]}; }}
    .kpi-card.amber-top {{ border-top: 3px solid {PALETTE["amber"]}; }}

    .kpi-label {{
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: {PALETTE["muted"]};
        margin-bottom: 0.42rem;
    }}
    .kpi-value {{
        font-size: 1.68rem;
        font-weight: 800;
        color: {PALETTE["white"]};
        line-height: 1.15;
        letter-spacing: -0.02em;
        margin-bottom: 0.52rem;
    }}
    .kpi-delta {{
        display: inline-block;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.2rem 0.52rem;
        border-radius: 6px;
        width: fit-content;
    }}
    .delta-pos {{
        background-color: rgba(91, 168, 130, 0.18);
        color: #8CE0B5;
        border: 1px solid rgba(91, 168, 130, 0.4);
    }}
    .delta-neg {{
        background-color: rgba(200, 85, 69, 0.20);
        color: #F59B8F;
        border: 1px solid rgba(200, 85, 69, 0.45);
    }}
    .delta-warn {{
        background-color: rgba(200, 85, 69, 0.24);
        color: #FFB4A9;
        border: 1px solid rgba(200, 85, 69, 0.55);
    }}
    .delta-neutral {{
        background-color: rgba(226, 164, 109, 0.18);
        color: {PALETTE["amber"]};
        border: 1px solid rgba(226, 164, 109, 0.42);
    }}

    /* Section Surface Cards & Callouts */
    .surface-card {{
        background-color: {PALETTE["bg_card"]};
        border: 1px solid rgba(203, 213, 225, 0.13);
        border-radius: 10px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 1rem;
    }}
    .surface-title {{
        font-size: 1.02rem;
        font-weight: 700;
        color: {PALETTE["white"]};
        margin: 0 0 0.25rem 0;
    }}
    .surface-caption {{
        font-size: 0.83rem;
        color: {PALETTE["muted"]};
        margin: 0 0 0.85rem 0;
    }}
    .leakage-callout {{
        background: linear-gradient(90deg, rgba(200, 85, 69, 0.16) 0%, rgba(52, 56, 64, 0.95) 100%);
        border: 1px solid rgba(200, 85, 69, 0.45);
        border-left: 4px solid {PALETTE["red"]};
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin: 0.75rem 0 1rem 0;
    }}
    .leakage-callout h4 {{
        margin: 0 0 0.35rem 0;
        font-size: 0.96rem;
        color: {PALETTE["white"]};
    }}
    .leakage-callout p {{
        margin: 0;
        font-size: 0.86rem;
        color: {PALETTE["muted"]};
        line-height: 1.5;
    }}
    .insight-callout {{
        background: linear-gradient(90deg, rgba(110, 139, 178, 0.16) 0%, rgba(52, 56, 64, 0.95) 100%);
        border: 1px solid rgba(110, 139, 178, 0.42);
        border-left: 4px solid {PALETTE["blue"]};
        border-radius: 10px;
        padding: 0.95rem 1.2rem;
        margin-top: 0.65rem;
    }}
    .insight-callout p {{
        margin: 0;
        font-size: 0.85rem;
        color: {PALETTE["muted"]};
        line-height: 1.5;
    }}

    /* Styled Quantitative HTML Tables */
    .quant-table-wrap {{
        overflow-x: auto;
        border-radius: 8px;
        border: 1px solid rgba(203, 213, 225, 0.14);
    }}
    table.quant-table {{
        width: 100%;
        border-collapse: collapse;
        background-color: {PALETTE["bg_card"]};
        font-size: 0.85rem;
    }}
    table.quant-table thead tr {{
        background-color: #2C3038;
        border-bottom: 2px solid rgba(110, 139, 178, 0.45);
    }}
    table.quant-table th {{
        text-align: left;
        padding: 0.68rem 0.85rem;
        color: {PALETTE["muted"]};
        font-weight: 700;
        font-size: 0.77rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }}
    table.quant-table td {{
        padding: 0.62rem 0.85rem;
        border-bottom: 1px solid rgba(203, 213, 225, 0.09);
        color: {PALETTE["white"]};
    }}
    table.quant-table tbody tr:hover {{
        background-color: rgba(110, 139, 178, 0.09);
    }}

    /* Tabs Styling */
    div[data-baseweb="tab-list"] {{
        gap: 0.45rem;
        background-color: {PALETTE["bg_card"]};
        padding: 0.38rem;
        border-radius: 10px;
        border: 1px solid rgba(203, 213, 225, 0.12);
        margin-bottom: 0.85rem;
    }}
    button[data-baseweb="tab"] {{
        border-radius: 7px !important;
        padding: 0.5rem 1.05rem !important;
        color: {PALETTE["muted"]} !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        background-color: rgba(110, 139, 178, 0.24) !important;
        color: {PALETTE["white"]} !important;
        border: 1px solid rgba(110, 139, 178, 0.55) !important;
    }}
    div[data-baseweb="tab-highlight"] {{
        display: none !important;
    }}

    /* Verification Test Result Rows */
    .test-row {{
        background-color: {PALETTE["bg_card"]};
        border: 1px solid rgba(203, 213, 225, 0.14);
        border-radius: 9px;
        padding: 0.82rem 1.05rem;
        margin-bottom: 0.6rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
    }}
    .test-badge-pass {{
        background-color: rgba(91, 168, 130, 0.22);
        color: #8CE0B5;
        border: 1px solid rgba(91, 168, 130, 0.55);
        font-weight: 800;
        font-size: 0.76rem;
        padding: 0.24rem 0.68rem;
        border-radius: 999px;
        letter-spacing: 0.06em;
        white-space: nowrap;
    }}
    .test-badge-fail {{
        background-color: rgba(200, 85, 69, 0.25);
        color: #FFA89C;
        border: 1px solid rgba(200, 85, 69, 0.6);
        font-weight: 800;
        font-size: 0.76rem;
        padding: 0.24rem 0.68rem;
        border-radius: 999px;
        letter-spacing: 0.06em;
        white-space: nowrap;
    }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session State Initialization & Reset Callback
# ---------------------------------------------------------------------------
STATE_DEFAULTS: dict[str, Any] = {
    "p_n_splits": REPORT_DEFAULTS["n_splits"],
    "p_gap": REPORT_DEFAULTS["gap"],
    "p_tc_pct": REPORT_DEFAULTS["transaction_cost"] * 100.0,  # 0.10%
    "p_show_sma": False,
    "p_show_sma_tab": False,
    "p_n_estimators": REPORT_DEFAULTS["n_estimators"],
    "p_max_depth": REPORT_DEFAULTS["max_depth"],
    "p_min_samples_leaf": REPORT_DEFAULTS["min_samples_leaf"],
}

for key, default_val in STATE_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default_val


def _sync_sma_from_sidebar() -> None:
    st.session_state["p_show_sma_tab"] = st.session_state["p_show_sma"]


def _sync_sma_from_tab() -> None:
    st.session_state["p_show_sma"] = st.session_state["p_show_sma_tab"]


def _reset_to_report_defaults() -> None:
    for k, v in STATE_DEFAULTS.items():
        st.session_state[k] = v


def _switch_to_synthetic_demo() -> None:
    st.session_state["p_data_mode"] = "Synthetic Demo (Report Benchmark)"


if "p_data_mode" not in st.session_state:
    st.session_state["p_data_mode"] = "Listed Company (Live Market Data)"


# ---------------------------------------------------------------------------
# Cached Data & Pipeline Helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _cached_synthetic_close() -> pd.Series:
    return load_synthetic_data(n=2500, seed=42)


@st.cache_data(ttl=900, show_spinner=False)
def _cached_yfinance_close(symbol: str, period: str) -> pd.Series:
    return load_yfinance_data(symbol=symbol, period=period)


@st.cache_data(show_spinner=False)
def _cached_pipeline(
    close: pd.Series,
    n_splits: int,
    gap: int,
    transaction_cost: float,
    n_estimators: int,
    max_depth: int,
    min_samples_leaf: int,
) -> dict[str, Any]:
    return run_full_pipeline(
        close=close,
        n_splits=n_splits,
        gap=gap,
        transaction_cost=transaction_cost,
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=42,
        n_jobs=-1,
    )


def _sample_csv_bytes() -> bytes:
    demo = _cached_synthetic_close().reset_index()
    demo.columns = ["Date", "Close"]
    demo["Date"] = demo["Date"].dt.strftime("%Y-%m-%d")
    demo["Close"] = demo["Close"].round(4)
    return demo.to_csv(index=False).encode("utf-8")


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f"""
        <div style="padding-bottom: 0.4rem;">
            <div style="font-size: 0.72rem; font-weight: 700; letter-spacing: 0.1em; color: {PALETTE['blue']}; text-transform: uppercase;">
                Quant ML Control Panel
            </div>
            <div style="font-size: 1.15rem; font-weight: 800; color: {PALETTE['white']}; margin-top: 0.15rem;">
                Strategy Configuration
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-section-label">1. Data Source</div>', unsafe_allow_html=True)
    data_mode = st.radio(
        "Data Source",
        options=[
            "Listed Company (Live Market Data)",
            "Synthetic Demo (Report Benchmark)",
            "Upload CSV",
        ],
        key="p_data_mode",
        label_visibility="collapsed",
    )

    selected_company_name = "Reliance Industries"
    ticker_symbol = "RELIANCE.NS"
    period_input = "5y"
    uploaded_csv = None

    if data_mode == "Listed Company (Live Market Data)":
        company_choice = st.selectbox(
            "Listed Company (Yahoo Finance)",
            options=[*LISTED_COMPANIES.keys(), CUSTOM_TICKER_OPTION],
            index=0,
            help="Type to search Indian (NSE) & US listed companies, NIFTY 50, or pick Custom Ticker...",
        )
        if company_choice == CUSTOM_TICKER_OPTION:
            custom_raw = st.text_input(
                "Custom Yahoo Finance Symbol",
                value="AAPL",
                placeholder="e.g., ITC.NS, BAJFINANCE.NS, META, ^GSPC",
            ).strip().upper()
            ticker_symbol = custom_raw
            selected_company_name = f"Custom Security ({custom_raw})" if custom_raw else "Custom Security"
        else:
            selected_company_name, ticker_symbol = LISTED_COMPANIES[company_choice]

        period_input = st.selectbox(
            "Historical Period",
            options=["2y", "5y", "10y", "max"],
            index=1,  # Default: 5y
            help="Historical daily lookback fetched via yf.Ticker(symbol).history(period=period) (cached 15 min).",
        )
        st.caption(f"Active ticker: `{ticker_symbol or '—'}` &bull; Period: `{period_input}`")
    elif data_mode == "Upload CSV":
        uploaded_csv = st.file_uploader(
            "Upload CSV (`Date` and `Close` columns)",
            type=["csv"],
            help="Case-insensitive Date and Close columns; automatically sorted chronologically.",
        )
        st.download_button(
            label="⬇ Download Sample Template CSV",
            data=_sample_csv_bytes(),
            file_name="sample_price_series.csv",
            mime="text/csv",
            width="stretch",
        )

    st.markdown('<div class="sidebar-section-label">2. Walk-Forward & Cost Params</div>', unsafe_allow_html=True)
    n_splits = st.slider(
        "Walk-Forward Folds",
        min_value=3,
        max_value=8,
        step=1,
        key="p_n_splits",
        help="Number of chronological expanding-window out-of-sample folds.",
    )
    gap_days = st.slider(
        "Leakage Gap in Days",
        min_value=0,
        max_value=5,
        step=1,
        key="p_gap",
        help="Purge gap between end of training window and start of out-of-sample test window.",
    )
    tc_pct = st.slider(
        "Transaction Cost (%)",
        min_value=0.0,
        max_value=0.5,
        step=0.05,
        format="%.2f%%",
        key="p_tc_pct",
        help="One-way execution & slippage cost applied on every position change (0.10% = 10 bps).",
    )
    st.toggle(
        "Overlay 10d/50d SMA Crossover",
        key="p_show_sma",
        on_change=_sync_sma_from_sidebar,
        help="Overlay a past-only 10d/50d Moving Average Crossover benchmark (with the same transaction cost) on Equity & Drawdown.",
    )

    st.markdown('<div class="sidebar-section-label">3. Random Forest Hyperparameters</div>', unsafe_allow_html=True)
    n_estimators = st.slider(
        "Random Forest Trees",
        min_value=50,
        max_value=500,
        step=25,
        key="p_n_estimators",
    )
    max_depth = st.slider(
        "Max Tree Depth",
        min_value=2,
        max_value=15,
        step=1,
        key="p_max_depth",
    )
    min_samples_leaf = st.slider(
        "Min Samples per Leaf",
        min_value=5,
        max_value=50,
        step=5,
        key="p_min_samples_leaf",
    )

    st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
    st.button(
        "↺ Reset to Report Defaults",
        on_click=_reset_to_report_defaults,
        width="stretch",
    )


# ---------------------------------------------------------------------------
# Load Active Price Series Gracefully
# ---------------------------------------------------------------------------
close_series: pd.Series | None = None
source_label = "Synthetic Sticky-Regime Benchmark (seed=42)"
header_entity_badge = ""

try:
    if data_mode == "Listed Company (Live Market Data)":
        with st.spinner(f"Fetching live Yahoo Finance history for {selected_company_name} ({ticker_symbol}, {period_input})..."):
            close_series = _cached_yfinance_close(ticker_symbol, period_input)
        raw_start = close_series.index[0].strftime("%Y-%m-%d")
        raw_end = close_series.index[-1].strftime("%Y-%m-%d")
        source_label = f"{selected_company_name} ({ticker_symbol}) [{raw_start} to {raw_end}]"
        header_entity_badge = (
            f'<span class="meta-badge accent-blue">🏢 Company: <strong>{selected_company_name}</strong> '
            f'(<strong>{ticker_symbol}</strong>)</span>'
            f'<span class="meta-badge">📅 Market Date Range: <strong>{raw_start} &rarr; {raw_end}</strong> '
            f'({len(close_series):,} trading days, {period_input})</span>'
        )
    elif data_mode == "Synthetic Demo (Report Benchmark)":
        close_series = _cached_synthetic_close()
        raw_start = close_series.index[0].strftime("%Y-%m-%d")
        raw_end = close_series.index[-1].strftime("%Y-%m-%d")
        source_label = "Synthetic Demo (seed=42, 2-State Regime)"
        header_entity_badge = (
            f'<span class="meta-badge accent-blue">📊 Dataset: <strong>Synthetic Sticky-Regime Benchmark</strong> '
            f'(<strong>SYNTH-42</strong>)</span>'
            f'<span class="meta-badge">📅 Date Range: <strong>{raw_start} &rarr; {raw_end}</strong> '
            f'({len(close_series):,} business days)</span>'
        )
    elif data_mode == "Upload CSV":
        if uploaded_csv is None:
            st.info(
                "📂 **Upload a CSV file in the sidebar** containing `Date` and `Close` columns "
                "(or download the sample template CSV from the sidebar to test immediately)."
            )
            st.stop()
        close_series = load_csv_data(uploaded_csv)
        raw_start = close_series.index[0].strftime("%Y-%m-%d")
        raw_end = close_series.index[-1].strftime("%Y-%m-%d")
        source_label = f"Uploaded CSV: {uploaded_csv.name}"
        header_entity_badge = (
            f'<span class="meta-badge accent-blue">📂 CSV Dataset: <strong>{uploaded_csv.name}</strong></span>'
            f'<span class="meta-badge">📅 Date Range: <strong>{raw_start} &rarr; {raw_end}</strong> '
            f'({len(close_series):,} rows)</span>'
        )
except ValueError as err:
    st.error(f"**Market Data Validation Error:** {err}")
    if data_mode == "Listed Company (Live Market Data)":
        st.button(
            "↺ Switch to Synthetic Demo (Report Benchmark)",
            on_click=_switch_to_synthetic_demo,
        )
    st.stop()
except Exception as err:
    st.error(f"**Unexpected Error Loading Market Data:** {err}")
    if data_mode == "Listed Company (Live Market Data)":
        st.button(
            "↺ Switch to Synthetic Demo (Report Benchmark)",
            on_click=_switch_to_synthetic_demo,
        )
    st.stop()


# ---------------------------------------------------------------------------
# Run Leakage-Free Backtest Pipeline
# ---------------------------------------------------------------------------
with st.spinner("Running walk-forward ML cross-validation and vectorized OOS backtest..."):
    res = _cached_pipeline(
        close=close_series,
        n_splits=int(n_splits),
        gap=int(gap_days),
        transaction_cost=float(tc_pct) / 100.0,
        n_estimators=int(n_estimators),
        max_depth=int(max_depth),
        min_samples_leaf=int(min_samples_leaf),
    )


# ---------------------------------------------------------------------------
# 1. Main Header & Dataset Summary Badges
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-header-row">
            <div>
                <div class="hero-eyebrow">Quantitative Machine Learning Research Suite</div>
                <h1 class="hero-title">Algorithmic Trading Strategy Backtester Using Machine Learning</h1>
                <p class="hero-subtitle">Leakage-Free Walk-Forward ML Backtester &bull; Expanding-Window Random Forest vs. Shuffled K-Fold Control</p>
            </div>
        </div>
        <div class="badge-cluster">
            {header_entity_badge}
            <span class="meta-badge">🧮 Usable Days: <strong>{res['n_obs']:,}</strong> ({res['data_start']} &rarr; {res['data_end']})</span>
            <span class="meta-badge accent-amber">🎯 OOS Backtest: <strong>{res['oos_days']:,}</strong> ({res['oos_start']} &rarr; {res['oos_end']})</span>
            <span class="meta-badge">🛡️ Gap: <strong>{res['params']['gap']}d</strong> &bull; Folds: <strong>{res['params']['n_splits']}</strong> &bull; Cost: <strong>{tc_pct:.2f}%</strong></span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 2. Top KPI Row (5 Custom Metric Cards)
# ---------------------------------------------------------------------------
wf_prec = res["wf_precision_mean"] * 100.0
base_up = res["base_up_rate"] * 100.0
prec_delta = wf_prec - base_up

leaky_prec = res["leaky_precision_mean"] * 100.0
leaky_lift = leaky_prec - wf_prec

ml_cum = res["ml_metrics"]["cum_return"] * 100.0
bh_cum = res["bh_metrics"]["cum_return"] * 100.0
cum_delta = ml_cum - bh_cum

ml_sharpe = res["ml_metrics"]["sharpe"]
bh_sharpe = res["bh_metrics"]["sharpe"]
sharpe_delta = ml_sharpe - bh_sharpe

ml_mdd = res["ml_metrics"]["max_drawdown"] * 100.0
trades_count = res["trades"]
exposure_pct = res["exposure_rate"] * 100.0

prec_cls = "delta-pos" if prec_delta >= 0 else "delta-neg"
cum_cls = "delta-pos" if cum_delta >= 0 else "delta-neg"
sharpe_cls = "delta-pos" if sharpe_delta >= 0 else "delta-neg"

st.markdown(
    f"""
    <div class="kpi-grid">
        <div class="kpi-card blue-top">
            <div class="kpi-label">Walk-Forward Buy Precision</div>
            <div class="kpi-value">{wf_prec:.2f}%</div>
            <div class="kpi-delta {prec_cls}">
                {prec_delta:+.2f}% vs. {base_up:.1f}% Base Up-Rate
            </div>
        </div>
        <div class="kpi-card red-top">
            <div class="kpi-label">Leaky K-Fold Precision</div>
            <div class="kpi-value" style="color: #FFABA0;">{leaky_prec:.2f}%</div>
            <div class="kpi-delta delta-warn">
                ⚠ Inflated via Look-Ahead Bias ({leaky_lift:+.2f}%)
            </div>
        </div>
        <div class="kpi-card blue-top">
            <div class="kpi-label">ML Net Cumulative Return</div>
            <div class="kpi-value">{ml_cum:+.2f}%</div>
            <div class="kpi-delta {cum_cls}">
                {cum_delta:+.2f}% vs. Buy &amp; Hold ({bh_cum:+.1f}%)
            </div>
        </div>
        <div class="kpi-card blue-top">
            <div class="kpi-label">ML Annualized Sharpe</div>
            <div class="kpi-value">{ml_sharpe:+.2f}</div>
            <div class="kpi-delta {sharpe_cls}">
                {sharpe_delta:+.2f} vs. Buy &amp; Hold ({bh_sharpe:+.2f})
            </div>
        </div>
        <div class="kpi-card amber-top">
            <div class="kpi-label">Max Drawdown &amp; Turnover</div>
            <div class="kpi-value">{ml_mdd:.2f}%</div>
            <div class="kpi-delta delta-neutral">
                {trades_count:,} Position Changes &bull; {exposure_pct:.1f}% Invested
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Pre-build Charts Once per Run (Shared by Tabs & PNG Exports)
# ---------------------------------------------------------------------------
show_sma_overlay = bool(st.session_state["p_show_sma"])
fig_eq_dd = plot_equity_and_drawdown(res, show_sma_crossover=show_sma_overlay)
fig_wf_splits = plot_walk_forward_splits(res)
fig_leakage_bars = plot_leakage_audit_bars(res)
fig_feat_imp = plot_feature_importances(res)
fig_recent_sig = plot_recent_signals(res, window=252)

png_eq_dd = fig_to_png_bytes(fig_eq_dd, dpi=200)
png_wf_splits = fig_to_png_bytes(fig_wf_splits, dpi=200)
png_feat_imp = fig_to_png_bytes(fig_feat_imp, dpi=200)


# ---------------------------------------------------------------------------
# 3. Interactive Tabs
# ---------------------------------------------------------------------------
tab_eq, tab_cv, tab_feat, tab_export = st.tabs(
    [
        "📈 Tab 1 — Equity & Drawdown",
        "🛡️ Tab 2 — Walk-Forward CV & Leakage Audit",
        "🧬 Tab 3 — Features & Signals",
        "📦 Tab 4 — Export & Verification",
    ]
)

# ========================== TAB 1: EQUITY & DRAWDOWN ==========================
with tab_eq:
    ctrl_col1, ctrl_col2 = st.columns([2.2, 1.0], gap="small")
    with ctrl_col1:
        st.toggle(
            f"Overlay 10d/50d Moving Average Crossover Benchmark (Net of {tc_pct:.2f}% Cost)",
            key="p_show_sma_tab",
            on_change=_sync_sma_from_tab,
        )
    with ctrl_col2:
        if show_sma_overlay:
            sma_cum_badge = res["sma_metrics"]["cum_return"] * 100.0
            st.markdown(
                f"<div style='text-align: right; padding-top: 0.25rem;'>"
                f"<span class='meta-badge' style='border-color: rgba(104, 196, 175, 0.6); background-color: rgba(104, 196, 175, 0.14);'>"
                f"📐 10d/50d SMA Net: <strong style='color: {PALETTE['teal']};'>{sma_cum_badge:+.2f}%</strong> ({res['sma_trades']:,} switches)"
                f"</span></div>",
                unsafe_allow_html=True,
            )

    st.pyplot(fig_eq_dd, width="stretch")

    st.markdown(
        """
        <div class="surface-card" style="margin-top: 0.65rem;">
            <div class="surface-title">Side-by-Side Out-of-Sample Performance Comparison</div>
            <div class="surface-caption">
                Evaluated strictly over identical out-of-sample dates with zero training overlap.
            </div>
        """,
        unsafe_allow_html=True,
    )

    ml_m = res["ml_metrics"]
    gr_m = res["gross_metrics"]
    sma_m = res["sma_metrics"]
    bh_m = res["bh_metrics"]
    cost_drag = (gr_m["cum_return"] - ml_m["cum_return"]) * 100.0
    sma_exp_pct = res["sma_exposure_rate"] * 100.0
    sma_trades_cnt = res["sma_trades"]

    sma_th = (
        f'<th style="color: {PALETTE["teal"]};">10d/50d SMA Crossover (Net)</th>'
        if show_sma_overlay
        else ""
    )
    sma_td_cum = f"<td><strong>{sma_m['cum_return'] * 100:+.2f}%</strong></td>" if show_sma_overlay else ""
    sma_td_tw = f"<td>{1.0 + sma_m['cum_return']:.3f}x</td>" if show_sma_overlay else ""
    sma_td_cagr = f"<td>{sma_m['ann_return'] * 100:+.2f}%</td>" if show_sma_overlay else ""
    sma_td_vol = f"<td>{sma_m['ann_vol'] * 100:.2f}%</td>" if show_sma_overlay else ""
    sma_td_sh = f"<td><strong>{sma_m['sharpe']:+.3f}</strong></td>" if show_sma_overlay else ""
    sma_td_dd = f"<td>{sma_m['max_drawdown'] * 100:.2f}%</td>" if show_sma_overlay else ""
    sma_td_turn = (
        f"<td>{sma_exp_pct:.1f}% invested ({sma_trades_cnt:,} switches)</td>"
        if show_sma_overlay
        else ""
    )
    sma_takeaway = (
        f" By contrast, the lower-frequency <strong>10d/50d SMA Crossover</strong> switched positions only "
        f"<strong>{sma_trades_cnt:,} times</strong>, achieving <strong>{sma_m['cum_return'] * 100:+.2f}%</strong> net cumulative return "
        f"(Sharpe <strong>{sma_m['sharpe']:+.2f}</strong>) under the identical {tc_pct:.2f}% transaction cost."
        if show_sma_overlay
        else ""
    )

    perf_html = f"""
        <div class="quant-table-wrap">
            <table class="quant-table">
                <thead>
                    <tr>
                        <th>Performance Metric</th>
                        <th style="color: {PALETTE['blue']};">ML Strategy (Net of Costs)</th>
                        <th style="color: {PALETTE['blue_light']};">ML Strategy (Gross Pre-Cost)</th>
                        {sma_th}
                        <th style="color: {PALETTE['amber']};">Buy &amp; Hold Benchmark</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>Cumulative Return</strong></td>
                        <td><strong>{ml_m['cum_return'] * 100:+.2f}%</strong></td>
                        <td>{gr_m['cum_return'] * 100:+.2f}%</td>
                        {sma_td_cum}
                        <td><strong>{bh_m['cum_return'] * 100:+.2f}%</strong></td>
                    </tr>
                    <tr>
                        <td><strong>Terminal Wealth (1.00 Unit)</strong></td>
                        <td>{1.0 + ml_m['cum_return']:.3f}x</td>
                        <td>{1.0 + gr_m['cum_return']:.3f}x</td>
                        {sma_td_tw}
                        <td>{1.0 + bh_m['cum_return']:.3f}x</td>
                    </tr>
                    <tr>
                        <td><strong>Annualized Return (CAGR)</strong></td>
                        <td>{ml_m['ann_return'] * 100:+.2f}%</td>
                        <td>{gr_m['ann_return'] * 100:+.2f}%</td>
                        {sma_td_cagr}
                        <td>{bh_m['ann_return'] * 100:+.2f}%</td>
                    </tr>
                    <tr>
                        <td><strong>Annualized Volatility</strong></td>
                        <td>{ml_m['ann_vol'] * 100:.2f}%</td>
                        <td>{gr_m['ann_vol'] * 100:.2f}%</td>
                        {sma_td_vol}
                        <td>{bh_m['ann_vol'] * 100:.2f}%</td>
                    </tr>
                    <tr>
                        <td><strong>Annualized Sharpe Ratio</strong></td>
                        <td><strong>{ml_m['sharpe']:+.3f}</strong></td>
                        <td>{gr_m['sharpe']:+.3f}</td>
                        {sma_td_sh}
                        <td><strong>{bh_m['sharpe']:+.3f}</strong></td>
                    </tr>
                    <tr>
                        <td><strong>Maximum Drawdown</strong></td>
                        <td style="color: #F59B8F;"><strong>{ml_m['max_drawdown'] * 100:.2f}%</strong></td>
                        <td>{gr_m['max_drawdown'] * 100:.2f}%</td>
                        {sma_td_dd}
                        <td>{bh_m['max_drawdown'] * 100:.2f}%</td>
                    </tr>
                    <tr>
                        <td><strong>Time in Market / Turnover</strong></td>
                        <td>{exposure_pct:.1f}% invested ({trades_count:,} switches)</td>
                        <td>{exposure_pct:.1f}% invested ({trades_count:,} switches)</td>
                        {sma_td_turn}
                        <td>100.0% invested (1 initial entry)</td>
                    </tr>
                </tbody>
            </table>
        </div>
        <div class="insight-callout">
            <p>
                <strong>Quantitative Takeaway:</strong> Over {res['oos_days']:,} strictly out-of-sample trading days,
                the ML classifier switched positions <strong>{trades_count:,} times</strong> at {tc_pct:.2f}% per switch,
                creating a cumulative execution cost drag of <strong>{cost_drag:.2f} percentage points</strong> between
                gross ({gr_m['cum_return'] * 100:+.2f}%) and net ({ml_m['cum_return'] * 100:+.2f}%) performance.{sma_takeaway}
            </p>
        </div>
    </div>
    """
    st.markdown(perf_html, unsafe_allow_html=True)


# ================== TAB 2: WALK-FORWARD CV & LEAKAGE AUDIT ===================
with tab_cv:
    st.pyplot(fig_wf_splits, width="stretch")

    st.markdown(
        f"""
        <div class="leakage-callout">
            <h4>🔍 Look-Ahead Bias Audit: Walk-Forward CV ({wf_prec:.2f}%) vs. Leaky Shuffled K-Fold ({leaky_prec:.2f}%)</h4>
            <p>
                Randomly shuffling daily financial observations (`KFold(shuffle=True)`) places <strong>future observations (`t+1, t+5`)</strong>
                inside the training set right beside overlapping rolling features (`sma_ratio`, `mom_20`, `vol_10`, `rsi_14`) at `t`.
                Tree ensembles memorize local volatility and regime clusters across adjacent days, inflating apparent Buy precision by
                <strong>{leaky_lift:+.2f} percentage points ({leaky_lift * 100:+.0f} bps)</strong>. Walk-Forward `TimeSeriesSplit(gap={res['params']['gap']})`
                eliminates this look-ahead bias completely.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.pyplot(fig_leakage_bars, width="stretch")

    fold_rows_html = ""
    for idx_f, row in res["fold_df"].iterrows():
        kf_fold_p = res["leaky_fold_precisions"][idx_f] * 100.0
        wf_fold_p = float(row["buy_precision"]) * 100.0
        fold_rows_html += f"""
            <tr>
                <td><strong>Fold {int(row['fold'])}</strong></td>
                <td>{row['train_start'].strftime('%Y-%m-%d')} &rarr; {row['train_end'].strftime('%Y-%m-%d')}</td>
                <td>{int(row['train_days']):,}</td>
                <td>{int(row['gap_days'])}d</td>
                <td>{row['test_start'].strftime('%Y-%m-%d')} &rarr; {row['test_end'].strftime('%Y-%m-%d')}</td>
                <td>{int(row['test_days']):,}</td>
                <td>{float(row['base_up_rate']) * 100:.2f}%</td>
                <td>{float(row['buy_rate']) * 100:.2f}%</td>
                <td style="color: {PALETTE['blue_light']}; font-weight: 700;">{wf_fold_p:.2f}%</td>
                <td style="color: #FFA89C;">{kf_fold_p:.2f}%</td>
            </tr>
        """

    mean_buy_rate = float(res["fold_df"]["buy_rate"].mean()) * 100.0
    mean_base_rate = float(res["fold_df"]["base_up_rate"].mean()) * 100.0
    fold_rows_html += f"""
        <tr style="background-color: #2B2F37; border-top: 2px solid rgba(110, 139, 178, 0.45);">
            <td colspan="2"><strong>Expanding-Window Mean / Summary</strong></td>
            <td><strong>—</strong></td>
            <td><strong>{res['params']['gap']}d</strong></td>
            <td><strong>{res['oos_start']} &rarr; {res['oos_end']}</strong></td>
            <td><strong>{res['oos_days']:,} total</strong></td>
            <td><strong>{mean_base_rate:.2f}%</strong></td>
            <td><strong>{mean_buy_rate:.2f}%</strong></td>
            <td style="color: {PALETTE['blue_light']}; font-weight: 800;">{wf_prec:.2f}%</td>
            <td style="color: #FFA89C; font-weight: 800;">{leaky_prec:.2f}%</td>
        </tr>
    """

    st.markdown(
        f"""
        <div class="surface-card">
            <div class="surface-title">Fold-by-Fold Walk-Forward Precision &amp; Signal Rate Audit</div>
            <div class="surface-caption">
                Every test fold strictly satisfies <code>min(test_idx) &gt; max(train_idx) + gap</code>.
            </div>
            <div class="quant-table-wrap">
                <table class="quant-table">
                    <thead>
                        <tr>
                            <th>Fold</th>
                            <th>Train Window</th>
                            <th>Train Days</th>
                            <th>Gap</th>
                            <th>OOS Test Window</th>
                            <th>Test Days</th>
                            <th>OOS Up-Rate</th>
                            <th>Buy Signal Rate</th>
                            <th>WF Precision</th>
                            <th>Leaky K-Fold</th>
                        </tr>
                    </thead>
                    <tbody>
                        {fold_rows_html}
                    </tbody>
                </table>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ======================== TAB 3: FEATURES & SIGNALS ==========================
with tab_feat:
    col_imp, col_spec = st.columns([1.25, 1.0], gap="medium")

    with col_imp:
        st.pyplot(fig_feat_imp, width="stretch")

    with col_spec:
        st.markdown(
            f"""
            <div class="surface-card" style="height: 100%;">
                <div class="surface-title">7 Strictly Past-Only Technical Features</div>
                <div class="surface-caption">
                    Engineered at market close <code>t</code> using only historical prices up to <code>t</code>; paired with target <code>y[t] = 1(ret[t+1] &gt; 0)</code>.
                </div>
                <div class="quant-table-wrap">
                    <table class="quant-table">
                        <thead>
                            <tr>
                                <th>Feature</th>
                                <th>Mathematical Specification</th>
                                <th>Lookback</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr><td><code>ret_1</code></td><td><code>close.pct_change(1)</code></td><td>1d</td></tr>
                            <tr><td><code>ret_5</code></td><td><code>close.pct_change(5)</code></td><td>5d</td></tr>
                            <tr><td><code>ret_10</code></td><td><code>close.pct_change(10)</code></td><td>10d</td></tr>
                            <tr><td><code>sma_ratio</code></td><td><code>SMA(10) / SMA(50) - 1</code></td><td>50d</td></tr>
                            <tr><td><code>mom_20</code></td><td><code>close.pct_change(20)</code></td><td>20d</td></tr>
                            <tr><td><code>vol_10</code></td><td><code>ret.rolling(10).std()</code></td><td>10d</td></tr>
                            <tr><td><code>rsi_14</code></td><td><code>100 - 100 / (1 + avg_gain_14 / avg_loss_14)</code></td><td>14d</td></tr>
                        </tbody>
                    </table>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.pyplot(fig_recent_sig, width="stretch")

    col_fprev, col_slog = st.columns([1.05, 1.05], gap="medium")

    with col_fprev:
        st.markdown(
            """
            <div class="surface-card">
                <div class="surface-title">Engineered Feature Matrix Preview (Latest 15 Usable Days)</div>
                <div class="surface-caption">Exact past-only feature vectors fed into the Random Forest classifier.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        feat_preview = res["dataset"][FEATURE_COLS].tail(15).copy()
        feat_preview.index = feat_preview.index.strftime("%Y-%m-%d")
        st.dataframe(
            feat_preview.style.format(
                {
                    "ret_1": "{:+.4f}",
                    "ret_5": "{:+.4f}",
                    "ret_10": "{:+.4f}",
                    "sma_ratio": "{:+.4f}",
                    "mom_20": "{:+.4f}",
                    "vol_10": "{:.4f}",
                    "rsi_14": "{:.2f}",
                }
            ),
            width="stretch",
            height=390,
        )

    with col_slog:
        st.markdown(
            """
            <div class="surface-card">
                <div class="surface-title">Recent Out-of-Sample Buy / Cash Signal Log (Latest 15 Days)</div>
                <div class="surface-caption">Chronological trade execution, turnover flag, and daily net return attribution.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        oos_tail = res["oos_index"][-15:]
        sig_log = pd.DataFrame(
            {
                "Close": res["close"].loc[oos_tail].round(2),
                "Position": res["sig"].loc[oos_tail].map({1: "BUY (1)", 0: "CASH (0)"}),
                "Trade": res["trades_series"].loc[oos_tail].astype(int).map({1: "SWITCH", 0: "HOLD"}),
                "Fwd Mkt %": (res["bh_returns"].loc[oos_tail] * 100.0).round(3),
                "Cost %": (res["cost_series"].loc[oos_tail] * 100.0).round(3),
                "ML Net %": (res["net_returns"].loc[oos_tail] * 100.0).round(3),
            },
            index=oos_tail.strftime("%Y-%m-%d"),
        )
        sig_log.index.name = "Date"
        st.dataframe(sig_log, width="stretch", height=390)


# ====================== TAB 4: EXPORT & VERIFICATION =========================
with tab_export:
    export_payload = serialize_results_json(res, source_label=source_label)
    json_bytes = json.dumps(export_payload, indent=2).encode("utf-8")

    st.markdown(
        """
        <div class="surface-card">
            <div class="surface-title">Export Research Artifacts (JSON &amp; High-DPI PNG Charts)</div>
            <div class="surface-caption">
                Download machine-readable backtest metrics (`results.json`) and 200-DPI publication-ready figures.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    dl_c1, dl_c2, dl_c3, dl_c4 = st.columns(4, gap="small")
    with dl_c1:
        st.download_button(
            label="📄 Download results.json",
            data=json_bytes,
            file_name="results.json",
            mime="application/json",
            width="stretch",
        )
    with dl_c2:
        st.download_button(
            label="🖼️ Equity & Drawdown PNG",
            data=png_eq_dd,
            file_name="equity_and_drawdown.png",
            mime="image/png",
            width="stretch",
        )
    with dl_c3:
        st.download_button(
            label="🖼️ Walk-Forward Splits PNG",
            data=png_wf_splits,
            file_name="walk_forward_cv_splits.png",
            mime="image/png",
            width="stretch",
        )
    with dl_c4:
        st.download_button(
            label="🖼️ Feature Importance PNG",
            data=png_feat_imp,
            file_name="feature_importances.png",
            mime="image/png",
            width="stretch",
        )

    with st.expander("🔍 Inspect `results.json` Payload Preview", expanded=False):
        st.json(export_payload)

    st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="surface-card">
            <div class="surface-title">Automated Integrity Verification Suite (TC-01 to TC-05)</div>
            <div class="surface-caption">
                Run all 5 built-in methodology &amp; reproducibility checks directly against the active pipeline and synthetic benchmark.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    run_checks_clicked = st.button(
        "▶ Run Built-In Integrity Checks (TC-01 to TC-05)",
        type="primary",
        width="stretch",
    )

    if run_checks_clicked:
        with st.spinner("Executing TC-01 through TC-05 verification checks..."):
            st.session_state["integrity_results"] = run_integrity_checks(active_res=res)

    if "integrity_results" in st.session_state:
        checks = st.session_state["integrity_results"]
        passed_cnt = sum(1 for c in checks if c["passed"])
        total_cnt = len(checks)

        if passed_cnt == total_cnt:
            st.success(f"All {passed_cnt}/{total_cnt} integrity checks passed with zero methodological violations.")
        else:
            st.warning(f"{passed_cnt}/{total_cnt} integrity checks passed. Inspect details below.")

        for item in checks:
            badge_cls = "test-badge-pass" if item["passed"] else "test-badge-fail"
            badge_txt = "✓ PASS" if item["passed"] else "✕ FAIL"
            st.markdown(
                f"""
                <div class="test-row">
                    <div>
                        <div style="font-weight: 700; color: {PALETTE['white']}; font-size: 0.92rem;">
                            <span style="color: {PALETTE['amber']}; margin-right: 0.4rem;">{item['id']}</span>
                            {item['name']}
                        </div>
                        <div style="color: {PALETTE['muted']}; font-size: 0.82rem; margin-top: 0.2rem;">
                            {item['detail']}
                        </div>
                    </div>
                    <span class="{badge_cls}">{badge_txt}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


# Close figures to prevent memory accumulation across reruns
plt.close(fig_eq_dd)
plt.close(fig_wf_splits)
plt.close(fig_leakage_bars)
plt.close(fig_feat_imp)
plt.close(fig_recent_sig)
