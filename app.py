"""
Minimalist, Beginner-Friendly Streamlit Fintech Dashboard (`app.py`)
for the Algorithmic Trading Strategy Backtester & Live Signal Generator.
"""

from __future__ import annotations

import json
import os
from typing import Any

import pandas as pd

from engine import (
    DEMO_DATASET_OPTION,
    PALETTE,
    REPORT_DEFAULTS,
    STARTER_STOCK_CATALOG,
    fetch_twelvedata_prices,
    format_stock_option,
    generate_live_signal,
    infer_currency_symbol,
    load_synthetic_data,
    load_yfinance_data,
    plot_simple_growth_chart,
    plot_walk_forward_splits,
    run_full_pipeline,
    run_integrity_checks,
    search_companies,
    serialize_results_json,
)

import matplotlib.pyplot as plt
import streamlit as st


# ---------------------------------------------------------------------------
# Page Configuration (Clean Wide Fintech Layout, No Sidebar Clutter)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ML Stock Signal & Strategy Backtester",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# Minimalist White-and-Navy Fintech CSS
# ---------------------------------------------------------------------------
CUSTOM_CSS = f"""
<style>
    .stApp {{
        background-color: {PALETTE["bg_main"]};
        color: {PALETTE["text"]};
    }}
    .block-container {{
        max-width: 1120px !important;
        padding-top: 1.8rem !important;
        padding-bottom: 3rem !important;
    }}

    /* Clean App Header */
    .app-header {{
        margin-bottom: 1.1rem;
    }}
    .app-eyebrow {{
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: {PALETTE["navy"]};
        margin-bottom: 0.2rem;
    }}
    .app-title {{
        font-size: 1.75rem;
        font-weight: 800;
        color: {PALETTE["text"]};
        letter-spacing: -0.02em;
        margin: 0;
        line-height: 1.2;
    }}
    .app-subtitle {{
        font-size: 0.96rem;
        color: {PALETTE["muted"]};
        margin: 0.28rem 0 0 0;
    }}

    /* Hero Live Signal Card */
    .signal-card {{
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        margin: 0.9rem 0 1.35rem 0;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.05);
    }}
    .signal-buy {{
        background: linear-gradient(135deg, #F0FDF4 0%, #FFFFFF 65%);
        border: 1px solid #BBF7D0;
        border-left: 6px solid {PALETTE["green"]};
    }}
    .signal-sell {{
        background: linear-gradient(135deg, #FEF2F2 0%, #FFFFFF 65%);
        border: 1px solid #FECACA;
        border-left: 6px solid {PALETTE["red"]};
    }}
    .signal-top-row {{
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
    }}
    .signal-asset-label {{
        font-size: 0.84rem;
        font-weight: 600;
        color: {PALETTE["muted"]};
        margin-bottom: 0.3rem;
    }}
    .signal-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: -0.01em;
    }}
    .signal-badge.buy-text {{ color: #15803D; }}
    .signal-badge.sell-text {{ color: #B91C1C; }}

    .signal-stats-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 1.75rem;
        align-items: center;
    }}
    .signal-stat-label {{
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: {PALETTE["muted"]};
    }}
    .signal-stat-val {{
        font-size: 1.32rem;
        font-weight: 800;
        color: {PALETTE["text"]};
        margin-top: 0.1rem;
    }}
    .signal-explanation {{
        margin: 0.95rem 0 0 0;
        padding-top: 0.85rem;
        border-top: 1px solid rgba(15, 23, 42, 0.08);
        font-size: 0.95rem;
        color: #1E293B;
        line-height: 1.5;
    }}
    .demo-note-pill {{
        display: inline-block;
        margin-top: 0.55rem;
        background-color: #FEF3C7;
        color: #92400E;
        border: 1px solid #FDE68A;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
    }}
    .disclaimer-text {{
        margin: 0.55rem 0 0 0;
        font-size: 0.76rem;
        color: #94A3B8;
    }}

    /* 4-Number KPI Summary Grid */
    .kpi-grid-4 {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.95rem;
        margin-bottom: 1.45rem;
    }}
    @media (max-width: 900px) {{
        .kpi-grid-4 {{
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
    }}
    @media (max-width: 540px) {{
        .kpi-grid-4 {{
            grid-template-columns: repeat(1, minmax(0, 1fr));
        }}
    }}
    .kpi-box {{
        background-color: {PALETTE["bg_card"]};
        border: 1px solid #E2E8F0;
        border-top: 3px solid {PALETTE["navy"]};
        border-radius: 12px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }}
    .kpi-box-label {{
        font-size: 0.8rem;
        font-weight: 600;
        color: {PALETTE["muted"]};
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.35rem;
    }}
    .kpi-tooltip-icon {{
        color: #94A3B8;
        cursor: help;
        font-size: 0.82rem;
    }}
    .kpi-box-value {{
        font-size: 1.65rem;
        font-weight: 800;
        color: {PALETTE["text"]};
        letter-spacing: -0.02em;
        line-height: 1.18;
    }}
    .kpi-box-caption {{
        font-size: 0.77rem;
        color: {PALETTE["muted"]};
        margin-top: 0.35rem;
    }}

    /* Clean Content Cards & Plain-English Takeaway */
    .white-card {{
        background-color: {PALETTE["bg_card"]};
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.2rem 1.35rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }}
    .takeaway-box {{
        background-color: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-left: 4px solid {PALETTE["navy"]};
        border-radius: 10px;
        padding: 0.95rem 1.2rem;
        margin-top: 0.75rem;
        color: #1E293B;
        font-size: 0.92rem;
        line-height: 1.55;
    }}

    /* 2-Number Leakage Comparison Box */
    .leakage-compare-grid {{
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 1rem;
        margin-top: 0.85rem;
    }}
    @media (max-width: 680px) {{
        .leakage-compare-grid {{
            grid-template-columns: repeat(1, minmax(0, 1fr));
        }}
    }}
    .leak-card-honest {{
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-top: 4px solid {PALETTE["navy"]};
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
    }}
    .leak-card-cheat {{
        background-color: #FEF2F2;
        border: 1px solid #FECACA;
        border-top: 4px solid {PALETTE["red"]};
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
    }}

    /* Clean Fintech Tables */
    table.clean-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.89rem;
        background-color: #FFFFFF;
    }}
    table.clean-table th {{
        text-align: left;
        padding: 0.7rem 0.85rem;
        background-color: #F8FAFC;
        color: {PALETTE["muted"]};
        font-weight: 700;
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        border-bottom: 1px solid #E2E8F0;
    }}
    table.clean-table td {{
        padding: 0.7rem 0.85rem;
        border-bottom: 1px solid #F1F5F9;
        color: {PALETTE["text"]};
    }}

    /* Tabs Styling */
    div[data-baseweb="tab-list"] {{
        gap: 0.5rem;
        background-color: #F1F5F9;
        padding: 0.32rem;
        border-radius: 10px;
        margin-bottom: 0.9rem;
    }}
    button[data-baseweb="tab"] {{
        border-radius: 8px !important;
        padding: 0.48rem 1.1rem !important;
        font-weight: 600 !important;
        color: {PALETTE["muted"]} !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        background-color: #FFFFFF !important;
        color: {PALETTE["navy"]} !important;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08) !important;
    }}
    div[data-baseweb="tab-highlight"] {{
        display: none !important;
    }}

    /* Integrity Check Rows */
    .check-pass-row {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
    }}
    .pass-pill {{
        background-color: #DCFCE7;
        color: #15803D;
        border: 1px solid #86EFAC;
        font-weight: 700;
        font-size: 0.76rem;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        white-space: nowrap;
    }}
    .fail-pill {{
        background-color: #FEE2E2;
        color: #B91C1C;
        border: 1px solid #FCA5A5;
        font-weight: 700;
        font-size: 0.76rem;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        white-space: nowrap;
    }}
</style>
"""
def _render_html(raw_html: str) -> None:
    """
    Strip leading indentation and blank lines before passing HTML to `st.markdown`
    so CommonMark never treats indented lines or optional empty placeholders as `<pre><code>` blocks.
    """
    compact = "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


_render_html(CUSTOM_CSS)


# ---------------------------------------------------------------------------
# Session State & Callbacks
# ---------------------------------------------------------------------------
PROVIDER_YAHOO = "Yahoo Finance (No Key Needed)"
PROVIDER_TWELVEDATA = "Twelve Data (API Key)"


def _get_default_twelvedata_key() -> str:
    env_val = os.environ.get("TWELVE_DATA_API_KEY", "").strip()
    if env_val:
        return env_val
    try:
        sec_val = st.secrets.get("TWELVE_DATA_API_KEY", "")
        return str(sec_val).strip() if sec_val else ""
    except Exception:
        return ""


ADV_DEFAULTS: dict[str, Any] = {
    "p_n_splits": REPORT_DEFAULTS["n_splits"],
    "p_gap": REPORT_DEFAULTS["gap"],
    "p_tc_pct": REPORT_DEFAULTS["transaction_cost"] * 100.0,  # 0.10%
    "p_n_estimators": REPORT_DEFAULTS["n_estimators"],
    "p_max_depth": REPORT_DEFAULTS["max_depth"],
    "p_min_samples_leaf": REPORT_DEFAULTS["min_samples_leaf"],
    "p_show_sma": False,
    "p_provider": PROVIDER_YAHOO,
}

for k, v in ADV_DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

if "p_td_api_key" not in st.session_state:
    st.session_state["p_td_api_key"] = _get_default_twelvedata_key()

if "p_search_query" not in st.session_state:
    st.session_state["p_search_query"] = ""


def _reset_report_defaults() -> None:
    for key, val in ADV_DEFAULTS.items():
        st.session_state[key] = val


def _switch_to_demo() -> None:
    st.session_state["p_search_query"] = ""
    st.session_state["p_selected_stock"] = DEMO_DATASET_OPTION


# ---------------------------------------------------------------------------
# Cached Search, Data & Backtest Runners
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def _cached_search_companies(query: str) -> list[dict[str, str]]:
    return search_companies(query=query, max_results=10)


@st.cache_data(show_spinner=False)
def _get_synthetic_close() -> pd.Series:
    return load_synthetic_data(n=2500, seed=42)


@st.cache_data(ttl=900, show_spinner=False)
def _get_live_close(symbol: str, period: str) -> pd.Series:
    return load_yfinance_data(symbol=symbol, period=period)


@st.cache_data(ttl=900, show_spinner=False)
def _get_twelvedata_close(symbol: str, api_key: str, outputsize: int) -> pd.Series:
    return fetch_twelvedata_prices(symbol=symbol, api_key=api_key, outputsize=outputsize)


@st.cache_data(show_spinner=False)
def _get_backtest_and_signal(
    close: pd.Series,
    n_splits: int,
    gap: int,
    transaction_cost: float,
    n_estimators: int,
    max_depth: int,
    min_samples_leaf: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    bt = run_full_pipeline(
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
    live = generate_live_signal(
        close=close,
        model_params={
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "random_state": 42,
            "n_jobs": -1,
        },
    )
    return bt, live


# ---------------------------------------------------------------------------
# App Title & 3-Column Top Control Bar
# ---------------------------------------------------------------------------
_render_html(
    """
    <div class="app-header">
        <div class="app-eyebrow">Machine Learning Stock Strategy Lab</div>
        <h1 class="app-title">AI Stock Signal &amp; Honest Strategy Backtester</h1>
        <p class="app-subtitle">
            Pick a stock to see today's ML signal and how the strategy performed on unseen historical data (after trading fees).
        </p>
    </div>
    """
)

PERIOD_MAP = {
    "2 Years": ("2y", 520),
    "5 Years": ("5y", 1300),
    "10 Years": ("10y", 2500),
}

# Part A: Global / India Company Search Input
search_query = st.text_input(
    "🔍 Search Any Company (India NSE/BSE or Global)",
    placeholder="Type any company name or ticker (e.g., Tata Motors, Zomato, Apple, Infosys)...",
    key="p_search_query",
).strip()

# Build dynamic stock options from live search (or starter list when empty)
option_lookup: dict[str, dict[str, str]] = {}
if search_query:
    with st.spinner(f"Searching global exchanges for '{search_query}'..."):
        live_matches = _cached_search_companies(search_query)
    if live_matches:
        for item in live_matches:
            option_lookup[format_stock_option(item)] = item
    else:
        direct_sym = search_query.upper()
        fallback_item = {"symbol": direct_sym, "shortname": direct_sym, "exchange": "Direct Symbol"}
        option_lookup[format_stock_option(fallback_item)] = fallback_item
else:
    for item in STARTER_STOCK_CATALOG:
        option_lookup[format_stock_option(item)] = item

matching_options = [*option_lookup.keys(), DEMO_DATASET_OPTION]
if st.session_state.get("p_selected_stock") not in matching_options:
    st.session_state["p_selected_stock"] = matching_options[0]

c_stock, c_range, c_btn = st.columns([2.25, 1.05, 1.0], gap="small")

with c_stock:
    stock_choice = st.selectbox(
        "Select Matching Stock",
        options=matching_options,
        key="p_selected_stock",
    )

is_demo_mode = stock_choice == DEMO_DATASET_OPTION

period_code = "5y"
td_outputsize = 1300
with c_range:
    if not is_demo_mode:
        period_label = st.selectbox(
            "History Range",
            options=list(PERIOD_MAP.keys()),
            index=1,  # Default: 5 Years
        )
        period_code, td_outputsize = PERIOD_MAP[period_label]
    else:
        _render_html(
            "<div style='padding-top: 1.85rem; font-size: 0.84rem; color: #64748B;'>"
            "📅 Fixed 10-Yr Report Benchmark (2,500 days)</div>"
        )

with c_btn:
    _render_html("<div style='height: 1.72rem;'></div>")
    refresh_clicked = st.button(
        "🔄 Refresh Live Signal",
        type="primary",
        width="stretch",
    )
    if refresh_clicked:
        st.cache_data.clear()

# Collapsed Advanced Settings (Zero Slider Clutter on Main Screen)
with st.expander("⚙️ Advanced Model Settings (Report Defaults)", expanded=False):
    prov_c1, prov_c2 = st.columns([1.2, 1.8], gap="medium")
    with prov_c1:
        data_provider = st.selectbox(
            "Market Data Provider",
            options=[PROVIDER_YAHOO, PROVIDER_TWELVEDATA],
            key="p_provider",
            help="Yahoo Finance works immediately with zero setup. Twelve Data is an optional API-key fallback.",
        )
    with prov_c2:
        if data_provider == PROVIDER_TWELVEDATA:
            td_api_key = st.text_input(
                "Twelve Data API Key",
                type="password",
                key="p_td_api_key",
                placeholder="Paste your Twelve Data API key (or set TWELVE_DATA_API_KEY in secrets/env)",
            ).strip()
        else:
            td_api_key = st.session_state.get("p_td_api_key", "")
            _render_html(
                "<div style='padding-top: 1.85rem; font-size: 0.83rem; color: #64748B;'>"
                "✅ Zero-setup live feed active via Yahoo Finance (NSE, BSE, NASDAQ, NYSE &amp; global indices).</div>"
            )

    adv1, adv2, adv3 = st.columns(3, gap="medium")
    with adv1:
        n_splits = st.slider("Walk-Forward Rounds (Folds)", 3, 8, step=1, key="p_n_splits")
        gap_days = st.slider("Safety Gap Between Past & Future (Days)", 0, 5, step=1, key="p_gap")
    with adv2:
        tc_pct = st.slider("Trading Fee per Switch (%)", 0.0, 0.5, step=0.05, format="%.2f%%", key="p_tc_pct")
        n_estimators = st.slider("Random Forest Trees", 50, 500, step=25, key="p_n_estimators")
    with adv3:
        max_depth = st.slider("Max Tree Depth", 2, 15, step=1, key="p_max_depth")
        min_samples_leaf = st.slider("Min Days per Leaf", 5, 50, step=5, key="p_min_samples_leaf")

    foot_c1, foot_c2 = st.columns([2.0, 1.0])
    with foot_c1:
        show_sma = st.checkbox(
            "Also show 10d/50d Moving Average Crossover line on Performance Chart",
            key="p_show_sma",
        )
    with foot_c2:
        st.button("↺ Reset to Report Defaults", on_click=_reset_report_defaults, width="stretch")


# ---------------------------------------------------------------------------
# Load Market Data & Compute Live Signal + Backtest
# ---------------------------------------------------------------------------
display_name = "Report Demo Dataset"
ticker_symbol = "SYNTH-DEMO"
exchange_name = ""

try:
    if is_demo_mode:
        close_series = _get_synthetic_close()
        display_name = "Report Demo Dataset (Synthetic)"
        ticker_symbol = "SYNTHETIC"
    else:
        selected_meta = option_lookup[stock_choice]
        display_name = selected_meta["shortname"]
        ticker_symbol = selected_meta["symbol"]
        exchange_name = selected_meta["exchange"]

        if data_provider == PROVIDER_TWELVEDATA:
            with st.spinner(f"Fetching daily prices from Twelve Data for {display_name} ({ticker_symbol})..."):
                close_series = _get_twelvedata_close(ticker_symbol, td_api_key, td_outputsize)
        else:
            with st.spinner(f"Fetching latest market prices for {display_name} ({ticker_symbol})..."):
                close_series = _get_live_close(ticker_symbol, period_code)
except ValueError as err:
    st.error(f"**Could not load stock data:** {err}")
    st.button("Switch to Report Demo Dataset (Synthetic)", on_click=_switch_to_demo)
    st.stop()
except Exception as err:
    st.error(f"**Unexpected error fetching market data:** {err}")
    st.button("Switch to Report Demo Dataset (Synthetic)", on_click=_switch_to_demo)
    st.stop()

with st.spinner("Generating live signal and running honest walk-forward backtest..."):
    res, live = _get_backtest_and_signal(
        close=close_series,
        n_splits=int(n_splits),
        gap=int(gap_days),
        transaction_cost=float(tc_pct) / 100.0,
        n_estimators=int(n_estimators),
        max_depth=int(max_depth),
        min_samples_leaf=int(min_samples_leaf),
    )

currency_sym = infer_currency_symbol(
    None if is_demo_mode else ticker_symbol,
    is_demo=is_demo_mode,
    exchange=exchange_name,
)


# ---------------------------------------------------------------------------
# Section 1 — Hero Live Signal Card (Top of Page)
# ---------------------------------------------------------------------------
is_buy = live["signal"] == "BUY"
card_cls = "signal-buy" if is_buy else "signal-sell"
badge_cls = "buy-text" if is_buy else "sell-text"
signal_headline = "🟢 BUY" if is_buy else "🔴 SELL / STAY IN CASH"

price_formatted = (
    f"{live['latest_price']:,.2f} Units"
    if is_demo_mode
    else f"{currency_sym}{live['latest_price']:,.2f}"
)

plain_sentence = (
    f"Based on the last 50 trading days, the model sees a <strong>{live['prob_up']:.1f}% chance</strong> "
    f"of an upward move next session — suggesting <strong>{'entering / holding the stock' if is_buy else 'staying safely in cash'}</strong>."
)

demo_pill_html = (
    f'<div class="demo-note-pill">📌 Synthetic Demo Mode — reflects the final day ({live["latest_date"]}) of the report benchmark dataset.</div>'
    if is_demo_mode
    else ""
)

asset_sub = (
    f"{display_name} &bull; <strong>{ticker_symbol}</strong> &bull; {exchange_name}"
    if exchange_name
    else f"{display_name} &bull; <strong>{ticker_symbol}</strong>"
)

_render_html(
    f"""
    <div class="signal-card {card_cls}">
        <div class="signal-top-row">
            <div>
                <div class="signal-asset-label">{asset_sub}</div>
                <div class="signal-badge {badge_cls}">{signal_headline}</div>
                {demo_pill_html}
            </div>
            <div class="signal-stats-row">
                <div>
                    <div class="signal-stat-label">Latest Price</div>
                    <div class="signal-stat-val">{price_formatted}</div>
                </div>
                <div>
                    <div class="signal-stat-label">Model Confidence</div>
                    <div class="signal-stat-val">{live['confidence']:.1f}%</div>
                </div>
                <div>
                    <div class="signal-stat-label">Last Updated</div>
                    <div class="signal-stat-val" style="font-size: 1.05rem;">{live['as_of']}</div>
                </div>
            </div>
        </div>
        <p class="signal-explanation">{plain_sentence}</p>
        <p class="disclaimer-text">Educational backtesting tool only — not financial advice.</p>
    </div>
    """
)


# ---------------------------------------------------------------------------
# Section 2 — Simple 4-Number Performance Summary
# ---------------------------------------------------------------------------
wf_acc = res["wf_precision_mean"] * 100.0
leaky_acc = res["leaky_precision_mean"] * 100.0
strat_ret = res["ml_metrics"]["cum_return"] * 100.0
bh_ret = res["bh_metrics"]["cum_return"] * 100.0
sharpe_val = res["ml_metrics"]["sharpe"]

strat_color = PALETTE["green"] if strat_ret >= 0 else PALETTE["red"]
bh_color = PALETTE["green"] if bh_ret >= 0 else PALETTE["red"]

_render_html(
    f"""
    <div class="kpi-grid-4">
        <div class="kpi-box" title="Out of all days the model said BUY during future walk-forward testing, what percentage actually went up the next day.">
            <div class="kpi-box-label">
                <span>Buy Signal Accuracy (Precision)</span>
                <span class="kpi-tooltip-icon">ⓘ</span>
            </div>
            <div class="kpi-box-value">{wf_acc:.1f}%</div>
            <div class="kpi-box-caption">vs. {leaky_acc:.1f}% if data leaks</div>
        </div>
        <div class="kpi-box" title="Total compounding return of following the ML Buy/Cash signals over the unseen test period, after deducting trading fees on every switch.">
            <div class="kpi-box-label">
                <span>Strategy Return (After {tc_pct:.1f}% Fees)</span>
                <span class="kpi-tooltip-icon">ⓘ</span>
            </div>
            <div class="kpi-box-value" style="color: {strat_color};">{strat_ret:+.1f}%</div>
            <div class="kpi-box-caption">Across {res['trades']:,} buy/sell switches</div>
        </div>
        <div class="kpi-box" title="Total return if you simply bought on the first test day and held through the entire test period without trading.">
            <div class="kpi-box-label">
                <span>Buy &amp; Hold Return</span>
                <span class="kpi-tooltip-icon">ⓘ</span>
            </div>
            <div class="kpi-box-value" style="color: {bh_color};">{bh_ret:+.1f}%</div>
            <div class="kpi-box-caption">Same {res['oos_days']:,} test days ({res['oos_start']} to {res['oos_end']})</div>
        </div>
        <div class="kpi-box" title="Annualized Sharpe Ratio: measures return earned per unit of daily risk. Above 1.0 is strong; below 0 means negative return.">
            <div class="kpi-box-label">
                <span>Risk-Adjusted Score (Sharpe)</span>
                <span class="kpi-tooltip-icon">ⓘ</span>
            </div>
            <div class="kpi-box-value">{sharpe_val:+.2f}</div>
            <div class="kpi-box-caption">Buy &amp; Hold Sharpe: {res['bh_metrics']['sharpe']:+.2f}</div>
        </div>
    </div>
    """
)


# ---------------------------------------------------------------------------
# Section 3 — Only 3 Clean Tabs
# ---------------------------------------------------------------------------
tab_chart, tab_leakage, tab_details = st.tabs(
    [
        "📈 Performance Chart",
        "🛡️ Leakage Check (How It Was Tested)",
        "🔍 Details & Verification",
    ]
)

# ======================== TAB 1: PERFORMANCE CHART ===========================
with tab_chart:
    fig_growth = plot_simple_growth_chart(
        res=res,
        currency_symbol=currency_sym,
        initial_capital=10000.0,
        is_demo=is_demo_mode,
        show_sma_crossover=bool(show_sma),
    )
    st.pyplot(fig_growth, width="stretch")
    plt.close(fig_growth)

    if is_demo_mode:
        ml_end_str = f"{1.0 + res['ml_metrics']['cum_return']:.2f} units"
        bh_end_str = f"{1.0 + res['bh_metrics']['cum_return']:.2f} units"
        start_str = "1.00 unit"
    else:
        ml_end_str = f"{currency_sym}{10000.0 * (1.0 + res['ml_metrics']['cum_return']):,.0f}"
        bh_end_str = f"{currency_sym}{10000.0 * (1.0 + res['bh_metrics']['cum_return']):,.0f}"
        start_str = f"{currency_sym}10,000"

    beat_or_trailed = (
        "outperformed" if res["ml_metrics"]["cum_return"] >= res["bh_metrics"]["cum_return"] else "trailed"
    )
    _render_html(
        f"""
        <div class="takeaway-box">
            <strong>Plain-English Summary:</strong> Starting with <strong>{start_str}</strong> on {res['oos_start']},
            <strong>Your ML Strategy</strong> finished at <strong>{ml_end_str} ({strat_ret:+.1f}%)</strong> while
            <strong>Simple Buy &amp; Hold</strong> finished at <strong>{bh_end_str} ({bh_ret:+.1f}%)</strong>.<br>
            The ML model {beat_or_trailed} Buy &amp; Hold over {res['oos_days']:,} unseen trading days after paying a
            {tc_pct:.2f}% fee across {res['trades']:,} position switches.
        </div>
        """
    )


# ================= TAB 2: LEAKAGE CHECK (HOW IT WAS TESTED) ==================
with tab_leakage:
    fig_splits = plot_walk_forward_splits(res)
    st.pyplot(fig_splits, width="stretch")
    plt.close(fig_splits)

    inflation_pts = leaky_acc - wf_acc
    _render_html(
        f"""
        <div class="leakage-compare-grid">
            <div class="leak-card-honest">
                <div style="font-size: 0.78rem; font-weight: 700; text-transform: uppercase; color: {PALETTE['navy']};">
                    ✅ Honest Walk-Forward Accuracy
                </div>
                <div style="font-size: 1.9rem; font-weight: 800; color: {PALETTE['text']}; margin: 0.25rem 0;">
                    {wf_acc:.1f}%
                </div>
                <div style="font-size: 0.86rem; color: {PALETTE['muted']};">
                    Trained strictly on past days and tested only on future unseen days (zero peeking).
                </div>
            </div>
            <div class="leak-card-cheat">
                <div style="font-size: 0.78rem; font-weight: 700; text-transform: uppercase; color: {PALETTE['red']};">
                    ⚠️ Cheating (Shuffled) K-Fold Accuracy
                </div>
                <div style="font-size: 1.9rem; font-weight: 800; color: #B91C1C; margin: 0.25rem 0;">
                    {leaky_acc:.1f}%
                </div>
                <div style="font-size: 0.86rem; color: #7F1D1D;">
                    Randomly mixes future and past days together ({inflation_pts:+.1f}% artificial accuracy boost from look-ahead bias).
                </div>
            </div>
        </div>
        """
    )


# ==================== TAB 3: DETAILS & VERIFICATION ==========================
with tab_details:
    rows_html = ""
    for item in live["indicator_rows"]:
        rows_html += (
            f"<tr>"
            f"<td><strong>{item['Indicator']}</strong></td>"
            f"<td><span style='font-family: monospace; font-weight: 600;'>{item['Current Reading']}</span></td>"
            f"<td>{item['Plain-English Meaning']}</td>"
            f"</tr>"
        )

    _render_html(
        f"""
        <div class="white-card">
            <div style="font-size: 1.05rem; font-weight: 700; color: {PALETTE['text']}; margin-bottom: 0.2rem;">
                7 Past-Only Indicators Behind Today's Signal ({live['as_of']})
            </div>
            <div style="font-size: 0.84rem; color: {PALETTE['muted']}; margin-bottom: 0.85rem;">
                Every indicator below uses only historical prices up to {live['as_of']} — zero future data.
            </div>
            <table class="clean-table">
                <thead>
                    <tr>
                        <th>Indicator</th>
                        <th>Latest Reading</th>
                        <th>Plain-English Meaning</th>
                    </tr>
                </thead>
                <tbody>
                    {rows_html}
                </tbody>
            </table>
        </div>
        """
    )

    btn_col1, btn_col2 = st.columns([1.4, 1.0], gap="medium")
    with btn_col1:
        run_checks = st.button(
            "✅ Run 5 Integrity Checks (TC-01 to TC-05)",
            type="primary",
            width="stretch",
        )
    with btn_col2:
        export_json = json.dumps(
            serialize_results_json(res, source_label=f"{display_name} ({ticker_symbol})", live_signal=live),
            indent=2,
        ).encode("utf-8")
        st.download_button(
            label="⬇ Download results.json",
            data=export_json,
            file_name="results.json",
            mime="application/json",
            width="stretch",
        )

    if run_checks:
        with st.spinner("Running all 5 integrity checks..."):
            st.session_state["ui_checks"] = run_integrity_checks(active_res=res)

    if "ui_checks" in st.session_state:
        checks = st.session_state["ui_checks"]
        all_ok = all(c["passed"] for c in checks)
        if all_ok:
            st.success("All 5/5 integrity checks passed — zero look-ahead leakage and exact benchmark reproduction confirmed.")
        for c in checks:
            pill_cls = "pass-pill" if c["passed"] else "fail-pill"
            pill_txt = "✅ PASS" if c["passed"] else "❌ FAIL"
            _render_html(
                f"""
                <div class="check-pass-row">
                    <div>
                        <div style="font-weight: 700; color: {PALETTE['text']}; font-size: 0.9rem;">
                            {c['id']} — {c['name']}
                        </div>
                        <div style="color: {PALETTE['muted']}; font-size: 0.81rem; margin-top: 0.15rem;">
                            {c['detail']}
                        </div>
                    </div>
                    <span class="{pill_cls}">{pill_txt}</span>
                </div>
                """
            )
