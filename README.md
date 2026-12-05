# Algorithmic Trading Strategy Backtester Using Machine Learning

A leakage-free, walk-forward Machine Learning algorithmic trading backtester built with **Python**, **scikit-learn**, **Matplotlib**, **yfinance**, and **Streamlit**.

## Key Features
- **3 Market Data Modes:**
  1. **Listed Company (Live Market Data):** Searchable dropdown for NSE & US blue-chips (`RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`, `SBIN.NS`, `^NSEI`, `AAPL`, `MSFT`, `NVDA`, `GOOGL`, `TSLA`) plus custom Yahoo Finance tickers via `yfinance`.
  2. **Synthetic Demo (Report Benchmark):** Reproducible two-state sticky-regime benchmark (`n = 2500`, `seed = 42`).
  3. **CSV Upload:** Supports custom daily `Date` and `Close` CSV files.
- **Strictly Past-Only Feature Engineering (7 Features):** `ret_1`, `ret_5`, `ret_10`, `sma_ratio`, `mom_20`, `vol_10`, and `rsi_14`.
- **Leakage-Free Walk-Forward CV vs. Shuffled K-Fold Audit:** Uses `TimeSeriesSplit(n_splits=5, gap=1)` alongside a shuffled `KFold` control to quantify look-ahead bias inflation.
- **Vectorized Out-of-Sample Backtesting:** Long-only execution net of position-switch transaction costs (`0.10%` default), benchmarked against **Buy & Hold** and an optional **10d/50d Moving Average Crossover** overlay.
- **Automated Verification Suite (`pytest` + In-UI Runner):** Built-in integrity checks (`TC-01` through `TC-07`).

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Run Automated Tests

```bash
pytest -v
```
