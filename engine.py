"""
Core Leakage-Free Machine Learning Backtesting & Live Signal Engine (`engine.py`).

Implements:
- Data loaders (Yahoo Finance live market history, Synthetic report benchmark, CSV upload)
- Strictly past-only 7-feature engineering pipeline
- Live Buy/Sell Signal Generator (`generate_live_signal`) with zero look-ahead leakage
- Expanding-window Walk-Forward Cross-Validation (`TimeSeriesSplit` with purge gap)
- Educational Leaky Shuffled K-Fold control benchmark
- Vectorized long-only backtest engine with turnover-based transaction costs
- Minimalist White-and-Navy fintech Matplotlib chart generators
- Automated TC-01 to TC-05 integrity checks
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score
from sklearn.model_selection import KFold, TimeSeriesSplit

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch


# ---------------------------------------------------------------------------
# Fintech White-and-Navy Presentation Palette
# ---------------------------------------------------------------------------
PALETTE = {
    "bg_main": "#F8FAFC",
    "bg_card": "#FFFFFF",
    "navy": "#1E3A8A",        # Primary Accent: ML Strategy / Past Training
    "navy_soft": "#3B82F6",   # Soft Blue fill / Gross reference
    "amber": "#D97706",       # Benchmark Accent: Simple Buy & Hold
    "teal": "#0D9488",        # Optional 10d/50d SMA Crossover
    "green": "#16A34A",       # BUY / Pass accent
    "red": "#DC2626",         # SELL / Future Test / Drawdown accent
    "text": "#0F172A",        # Deep Navy-Slate primary text
    "muted": "#64748B",       # Muted slate captions & axis labels
    "grid": "#E2E8F0",        # Soft light gridlines
    "spine": "#CBD5E1",       # Subtle axis border
}

FEATURE_COLS: list[str] = [
    "ret_1",
    "ret_5",
    "ret_10",
    "sma_ratio",
    "mom_20",
    "vol_10",
    "rsi_14",
]

FEATURE_LABELS: dict[str, str] = {
    "ret_1": "1-Day Return (ret_1)",
    "ret_5": "5-Day Return (ret_5)",
    "ret_10": "10-Day Return (ret_10)",
    "sma_ratio": "SMA 10/50 Ratio (sma_ratio)",
    "mom_20": "20-Day Momentum (mom_20)",
    "vol_10": "10-Day Realized Vol (vol_10)",
    "rsi_14": "14-Day RSI (rsi_14)",
}

REPORT_DEFAULTS: dict[str, Any] = {
    "n_splits": 5,
    "gap": 1,
    "transaction_cost": 0.001,  # 0.1% per position change
    "n_estimators": 200,
    "max_depth": 5,
    "min_samples_leaf": 20,
    "random_state": 42,
}

# Preserved catalog for backward compatibility and unit tests
LISTED_COMPANIES: dict[str, tuple[str, str]] = {
    "Reliance Industries (RELIANCE.NS)": ("Reliance Industries", "RELIANCE.NS"),
    "TCS (TCS.NS)": ("TCS", "TCS.NS"),
    "Infosys (INFY.NS)": ("Infosys", "INFY.NS"),
    "HDFC Bank (HDFCBANK.NS)": ("HDFC Bank", "HDFCBANK.NS"),
    "State Bank of India (SBIN.NS)": ("State Bank of India", "SBIN.NS"),
    "NIFTY 50 Index (^NSEI)": ("NIFTY 50 Index", "^NSEI"),
    "Apple Inc. (AAPL)": ("Apple Inc.", "AAPL"),
    "Microsoft Corp. (MSFT)": ("Microsoft Corp.", "MSFT"),
    "NVIDIA Corp. (NVDA)": ("NVIDIA Corp.", "NVDA"),
    "Alphabet Inc. (GOOGL)": ("Alphabet Inc.", "GOOGL"),
    "Tesla Inc. (TSLA)": ("Tesla Inc.", "TSLA"),
}

CUSTOM_TICKER_OPTION = "Custom Ticker..."
DEMO_DATASET_OPTION = "Report Demo Dataset (Synthetic)"

# Streamlined top-bar stock / mode selector options
SIMPLE_STOCK_OPTIONS: dict[str, tuple[str, str]] = {
    "Reliance Industries - RELIANCE.NS": ("Reliance Industries", "RELIANCE.NS"),
    "TCS - TCS.NS": ("TCS", "TCS.NS"),
    "Infosys - INFY.NS": ("Infosys", "INFY.NS"),
    "HDFC Bank - HDFCBANK.NS": ("HDFC Bank", "HDFCBANK.NS"),
    "NIFTY 50 - ^NSEI": ("NIFTY 50", "^NSEI"),
    "Apple - AAPL": ("Apple", "AAPL"),
    "Microsoft - MSFT": ("Microsoft", "MSFT"),
    "NVIDIA - NVDA": ("NVIDIA", "NVDA"),
}

# Default starter stocks when the live search box is empty ("Company Name (TICKER) — Exchange")
STARTER_STOCK_CATALOG: list[dict[str, str]] = [
    {"symbol": "RELIANCE.NS", "shortname": "Reliance Industries", "exchange": "NSE"},
    {"symbol": "TCS.NS", "shortname": "Tata Consultancy Services", "exchange": "NSE"},
    {"symbol": "INFY.NS", "shortname": "Infosys", "exchange": "NSE"},
    {"symbol": "HDFCBANK.NS", "shortname": "HDFC Bank", "exchange": "NSE"},
    {"symbol": "SBIN.NS", "shortname": "State Bank of India", "exchange": "NSE"},
    {"symbol": "^NSEI", "shortname": "NIFTY 50 Index", "exchange": "NSE"},
    {"symbol": "AAPL", "shortname": "Apple Inc.", "exchange": "NASDAQ"},
    {"symbol": "MSFT", "shortname": "Microsoft Corp.", "exchange": "NASDAQ"},
    {"symbol": "NVDA", "shortname": "NVIDIA Corp.", "exchange": "NASDAQ"},
]

_EXCHANGE_DISPLAY_MAP: dict[str, str] = {
    "NSI": "NSE",
    "BOM": "BSE",
    "NMS": "NASDAQ",
    "NGM": "NASDAQ",
    "NYQ": "NYSE",
}


def format_stock_option(item: dict[str, str]) -> str:
    """Format a stock dict as 'Company Name (TICKER) — Exchange'."""
    return f"{item['shortname']} ({item['symbol']}) — {item['exchange']}"


def infer_currency_symbol(
    symbol: str | None,
    is_demo: bool = False,
    exchange: str | None = None,
) -> str:
    """Return '₹' for Indian (NSE/BSE) tickers, '$' for US/global tickers, or '' for synthetic demo."""
    if is_demo or not symbol:
        return ""
    s = symbol.strip().upper()
    ex = (exchange or "").strip().upper()
    if (
        s.endswith(".NS")
        or s.endswith(".BO")
        or s in {"^NSEI", "^BSESN", "^NSEBANK"}
        or ex in {"NSE", "BSE", "NSI", "BOM"}
    ):
        return "₹"
    return "$"


def search_companies(query: str, max_results: int = 10) -> list[dict[str, str]]:
    """
    Search global & Indian (NSE/BSE) listed companies and indices via
    `yfinance.Search(query, max_results=max_results).quotes`.

    Filters strictly to `quoteType` in `{"EQUITY", "INDEX"}` and returns a
    clean list of dicts with `symbol`, `shortname` (fallback to `longname`),
    and `exchange`.
    """
    clean_q = (query or "").strip()
    if not clean_q:
        return []

    try:
        import yfinance as yf

        quotes = yf.Search(clean_q, max_results=int(max_results)).quotes or []
    except Exception:
        return []

    results: list[dict[str, str]] = []
    seen_symbols: set[str] = set()

    for q in quotes:
        if not isinstance(q, dict):
            continue
        q_type = str(q.get("quoteType") or "").strip().upper()
        if q_type not in {"EQUITY", "INDEX"}:
            continue

        sym = str(q.get("symbol") or "").strip().upper()
        if not sym or sym in seen_symbols:
            continue

        name = (
            q.get("shortname")
            or q.get("shortName")
            or q.get("longname")
            or q.get("longName")
            or sym
        )
        raw_exch = str(q.get("exchDisp") or q.get("exchange") or "Global").strip()
        exch = _EXCHANGE_DISPLAY_MAP.get(raw_exch.upper(), raw_exch)

        seen_symbols.add(sym)
        results.append(
            {
                "symbol": sym,
                "shortname": str(name).strip(),
                "exchange": exch,
            }
        )
        if len(results) >= int(max_results):
            break

    return results


# ---------------------------------------------------------------------------
# A. Data Sources
# ---------------------------------------------------------------------------
def load_synthetic_data(n: int = 2500, seed: int = 42) -> pd.Series:
    """
    Generate the exact two-state sticky-regime synthetic closing price series.
    """
    rng = np.random.default_rng(seed)
    regime = np.zeros(n, dtype=int)
    for t in range(1, n):
        regime[t] = regime[t - 1] if rng.random() > 0.02 else 1 - regime[t - 1]

    mu = np.where(regime == 1, 0.0008, -0.0003)
    r = np.zeros(n, dtype=float)
    for t in range(1, n):
        r[t] = mu[t] + 0.06 * r[t - 1] + rng.normal(0.0, 0.011)

    idx = pd.bdate_range("2014-01-01", periods=n)
    close = pd.Series(100.0 * np.exp(np.cumsum(r)), index=idx, name="close")
    close.index.name = "Date"
    close.attrs["as_of"] = f"{idx[-1].strftime('%d %b %Y')} (Demo Dataset Final Bar)"
    return close


def load_yfinance_data(symbol: str, period: str = "5y") -> pd.Series:
    """
    Fetch daily prices (including the latest intraday/current session bar) via
    `yf.Ticker(symbol).history(period=period)`, drop NaNs, normalize the index
    to timezone-naive midnight dates, and validate >= 200 trading days.
    """
    if not symbol or not str(symbol).strip():
        raise ValueError(
            "Please enter a valid Yahoo Finance ticker symbol (e.g., RELIANCE.NS, TCS.NS, AAPL, ^NSEI)."
        )

    clean_symbol = str(symbol).strip().upper()
    valid_periods = {"2y", "5y", "10y", "max"}
    if period not in valid_periods:
        raise ValueError(f"Unsupported period '{period}'. Choose one of {sorted(valid_periods)}.")

    try:
        import yfinance as yf

        raw = yf.Ticker(clean_symbol).history(period=period)
    except Exception as exc:
        raise ValueError(
            f"Unable to fetch Yahoo Finance market data for '{clean_symbol}': {exc}"
        ) from exc

    if raw is None or raw.empty:
        raise ValueError(
            f"No market data returned for ticker '{clean_symbol}'. "
            "Verify that the Yahoo Finance symbol is valid (e.g., RELIANCE.NS, AAPL, ^NSEI) and that internet access is available."
        )

    lower_map = {str(c).strip().lower(): c for c in raw.columns}
    if "close" not in lower_map:
        raise ValueError(f"Market history for '{clean_symbol}' does not contain a 'Close' column.")

    close_obj = raw[lower_map["close"]]
    if isinstance(close_obj, pd.DataFrame):
        close_obj = close_obj.iloc[:, 0]

    close = pd.to_numeric(close_obj, errors="coerce").dropna()
    close = close[close > 0]

    raw_last_ts = pd.to_datetime(close.index[-1]) if len(close) > 0 else None

    close.index = pd.to_datetime(close.index)
    close.index = close.index.tz_localize(None).normalize()
    close = close[~close.index.isna()]
    close = close.sort_index()
    close = close[~close.index.duplicated(keep="last")]

    if len(close) < 200:
        raise ValueError(
            f"Ticker '{clean_symbol}' returned only {len(close)} valid trading days for period '{period}'. "
            "At least 200 daily observations are required for 50-day rolling features and walk-forward CV."
        )

    close.name = "close"
    close.index.name = "Date"
    if raw_last_ts is not None:
        if raw_last_ts.hour == 0 and raw_last_ts.minute == 0:
            close.attrs["as_of"] = raw_last_ts.strftime("%d %b %Y")
        else:
            close.attrs["as_of"] = raw_last_ts.strftime("%d %b %Y, %H:%M")
    else:
        close.attrs["as_of"] = close.index[-1].strftime("%d %b %Y")
    return close


def fetch_twelvedata_prices(
    symbol: str,
    api_key: str,
    outputsize: int = 2500,
) -> pd.Series:
    """
    Fetch daily closing prices from Twelve Data (`https://api.twelvedata.com/time_series`),
    sorted chronologically ascending, returning a timezone-naive Pandas `Close` Series.

    Automatically maps Yahoo-style `.NS` / `.BO` Indian suffixes to Twelve Data's
    `exchange=NSE` / `exchange=BSE` parameters.
    """
    if not symbol or not str(symbol).strip():
        raise ValueError("Please provide a valid stock ticker symbol.")
    if not api_key or not str(api_key).strip():
        raise ValueError(
            "A Twelve Data API key is required when Twelve Data is selected (or switch back to Yahoo Finance — No Key Needed)."
        )

    import requests

    raw_sym = str(symbol).strip().upper()
    params: dict[str, Any] = {
        "interval": "1day",
        "outputsize": int(outputsize),
        "apikey": str(api_key).strip(),
        "format": "JSON",
    }
    if raw_sym.endswith(".NS"):
        params["symbol"] = raw_sym[:-3]
        params["exchange"] = "NSE"
    elif raw_sym.endswith(".BO"):
        params["symbol"] = raw_sym[:-3]
        params["exchange"] = "BSE"
    else:
        params["symbol"] = raw_sym

    try:
        resp = requests.get(
            "https://api.twelvedata.com/time_series",
            params=params,
            timeout=15,
        )
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        raise ValueError(f"Unable to reach Twelve Data API for '{raw_sym}': {exc}") from exc

    if not isinstance(payload, dict) or payload.get("status") == "error" or "values" not in payload:
        msg = payload.get("message", "No daily time_series values returned.") if isinstance(payload, dict) else "Invalid response."
        raise ValueError(f"Twelve Data error for '{raw_sym}': {msg}")

    records = payload.get("values") or []
    if not records:
        raise ValueError(f"Twelve Data returned 0 price bars for '{raw_sym}'.")

    raw_df = pd.DataFrame(records)
    if "datetime" not in raw_df.columns or "close" not in raw_df.columns:
        raise ValueError(f"Twelve Data response for '{raw_sym}' is missing 'datetime' or 'close' fields.")

    dt_idx = pd.to_datetime(raw_df["datetime"], errors="coerce")
    if getattr(dt_idx.dt, "tz", None) is not None:
        dt_idx = dt_idx.dt.tz_localize(None)
    dt_idx = dt_idx.dt.normalize()

    prices = pd.to_numeric(raw_df["close"], errors="coerce")
    clean = (
        pd.DataFrame({"Date": dt_idx, "close": prices})
        .dropna(subset=["Date", "close"])
        .loc[lambda d: d["close"] > 0]
        .sort_values("Date", kind="mergesort")
        .drop_duplicates(subset=["Date"], keep="last")
        .set_index("Date")["close"]
    )

    if len(clean) < 200:
        raise ValueError(
            f"Twelve Data returned only {len(clean)} valid trading days for '{raw_sym}'. "
            "At least 200 daily observations are required for 50-day rolling features and walk-forward CV."
        )

    clean.name = "close"
    clean.index.name = "Date"
    clean.attrs["as_of"] = f"{clean.index[-1].strftime('%d %b %Y')} (Twelve Data)"
    return clean


def load_csv_data(file_or_buffer: Any) -> pd.Series:
    """
    Parse an uploaded CSV containing `Date` and `Close` columns (case-insensitive),
    sort chronologically, and return a clean `close` Series indexed by `Date`.
    """
    try:
        raw = pd.read_csv(file_or_buffer)
    except Exception as exc:
        raise ValueError(f"Could not parse CSV file: {exc}") from exc

    if raw is None or raw.empty:
        raise ValueError("The uploaded CSV file is empty.")

    col_lookup = {str(c).strip().lower(): c for c in raw.columns}
    if "date" not in col_lookup or "close" not in col_lookup:
        found = ", ".join(map(str, raw.columns))
        raise ValueError(
            f"CSV must contain both 'Date' and 'Close' columns (case-insensitive). Found columns: [{found}]."
        )

    date_col = col_lookup["date"]
    close_col = col_lookup["close"]

    dates = pd.to_datetime(raw[date_col], errors="coerce")
    if getattr(dates.dt, "tz", None) is not None:
        dates = dates.dt.tz_localize(None)
    prices = pd.to_numeric(raw[close_col], errors="coerce")

    clean = (
        pd.DataFrame({"Date": dates, "close": prices})
        .dropna(subset=["Date", "close"])
        .loc[lambda d: d["close"] > 0]
        .sort_values("Date", kind="mergesort")
        .drop_duplicates(subset=["Date"], keep="last")
        .set_index("Date")["close"]
    )

    if len(clean) < 120:
        raise ValueError(
            f"CSV contains only {len(clean)} valid positive rows after parsing. "
            "Please upload at least 120 daily rows to support rolling features and walk-forward CV."
        )

    clean.name = "close"
    clean.index.name = "Date"
    clean.attrs["as_of"] = clean.index[-1].strftime("%d %b %Y")
    return clean


# ---------------------------------------------------------------------------
# B. Feature Engineering (Strictly Past-Only — 7 Features)
# ---------------------------------------------------------------------------
def compute_features(close: pd.Series) -> pd.DataFrame:
    """
    Compute the 7 strictly past-only technical features from `close`.

    Features at timestamp `t` depend strictly on `close.iloc[:t+1]` with zero
    reference to future prices (`t+1` onward).
    """
    s = close.astype(float)
    ret = s.pct_change()

    d = s.diff()
    g = d.clip(lower=0.0).rolling(14).mean()
    l = (-d.clip(upper=0.0)).rolling(14).mean()
    rsi_14 = 100.0 - 100.0 / (1.0 + g / l)

    X = pd.DataFrame(
        {
            "ret_1": s.pct_change(1),
            "ret_5": s.pct_change(5),
            "ret_10": s.pct_change(10),
            "sma_ratio": s.rolling(10).mean() / s.rolling(50).mean() - 1.0,
            "mom_20": s.pct_change(20),
            "vol_10": ret.rolling(10).std(),
            "rsi_14": rsi_14,
        },
        index=s.index,
    )
    return X


def build_dataset(close: pd.Series) -> pd.DataFrame:
    """
    Construct the modeling DataFrame joining the 7 past-only features `X`,
    binary next-day direction label `y`, and next-day forward return `fwd`,
    dropping rows with NaNs.

    In Synthetic Demo Mode (`n=2500`), produces exactly 2,450 usable rows.
    """
    s = close.astype(float)
    ret = s.pct_change()
    X = compute_features(s)
    y = (ret.shift(-1) > 0.0).astype(int).rename("y")
    fwd = ret.shift(-1).rename("fwd")

    df = pd.concat([X, y, fwd], axis=1).dropna()
    df["y"] = df["y"].astype(int)
    return df


# ---------------------------------------------------------------------------
# B2. Live Buy / Sell Signal Generator (Zero Leakage)
# ---------------------------------------------------------------------------
def generate_live_signal(
    close: pd.Series,
    model_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Generate a live next-session Buy / Sell-Cash signal on the most recent
    price bar without dropping the final unlabelled row.

    - Computes the 7 past-only features up to the latest bar `T`.
    - Trains `RandomForestClassifier` strictly on completed historical bars `< T`
      where the next-day outcome is already realized (zero look-ahead leakage).
    - Predicts class and probability on `X.loc[[T]]`.
    """
    if len(close) < 60:
        raise ValueError("At least 60 daily price bars are required to compute the 50-day trend and train the model.")

    params = {
        "n_estimators": REPORT_DEFAULTS["n_estimators"],
        "max_depth": REPORT_DEFAULTS["max_depth"],
        "min_samples_leaf": REPORT_DEFAULTS["min_samples_leaf"],
        "random_state": REPORT_DEFAULTS["random_state"],
        "n_jobs": -1,
    }
    if model_params:
        for key in ("n_estimators", "max_depth", "min_samples_leaf", "random_state", "n_jobs"):
            if key in model_params and model_params[key] is not None:
                params[key] = model_params[key]

    X_all = compute_features(close).dropna()
    latest_ts = X_all.index[-1]
    X_latest = X_all.loc[[latest_ts], FEATURE_COLS]

    # Completed historical days strictly prior to latest_ts (next-day return already known)
    completed_df = build_dataset(close)
    completed_df = completed_df.loc[completed_df.index < latest_ts]
    if completed_df.empty:
        raise ValueError("Insufficient completed historical rows to train the live signal classifier.")

    model = make_model(
        n_estimators=int(params["n_estimators"]),
        max_depth=int(params["max_depth"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        random_state=int(params["random_state"]),
        n_jobs=int(params["n_jobs"]),
    )
    model.fit(completed_df[FEATURE_COLS], completed_df["y"])

    pred_class = int(model.predict(X_latest)[0])
    proba_vec = model.predict_proba(X_latest)[0]
    classes = list(model.classes_)

    prob_up = float(proba_vec[classes.index(1)] * 100.0) if 1 in classes else 0.0
    prob_cash = float(proba_vec[classes.index(0)] * 100.0) if 0 in classes else 0.0
    confidence = prob_up if pred_class == 1 else prob_cash
    signal_label = "BUY" if pred_class == 1 else "SELL / STAY IN CASH"

    row = X_latest.iloc[0]
    r1 = float(row["ret_1"]) * 100.0
    r5 = float(row["ret_5"]) * 100.0
    r10 = float(row["ret_10"]) * 100.0
    sma = float(row["sma_ratio"]) * 100.0
    m20 = float(row["mom_20"]) * 100.0
    v10 = float(row["vol_10"]) * 100.0
    rsi = float(row["rsi_14"])

    trend_text = (
        f"Uptrend (+{sma:.2f}% above 50-day avg)"
        if sma >= 0.0
        else f"Downtrend ({sma:.2f}% below 50-day avg)"
    )
    if rsi >= 70.0:
        rsi_state = "Overbought (stretched high)"
    elif rsi <= 30.0:
        rsi_state = "Oversold (stretched low)"
    else:
        rsi_state = "Neutral / Balanced range"

    if v10 < 0.9:
        vol_state = "Calm daily swings"
    elif v10 <= 1.8:
        vol_state = "Normal daily swings"
    else:
        vol_state = "Elevated daily swings"

    feature_snapshot: dict[str, str] = {
        "14-Day RSI": f"{rsi:.1f} ({rsi_state})",
        "10d vs 50d Trend": trend_text,
        "10-Day Volatility": f"{v10:.2f}% ({vol_state})",
        "1-Day Move": f"{r1:+.2f}%",
        "5-Day Momentum": f"{r5:+.2f}%",
        "10-Day Momentum": f"{r10:+.2f}%",
        "20-Day Momentum": f"{m20:+.2f}%",
    }

    indicator_rows: list[dict[str, str]] = [
        {
            "Indicator": "Latest 1-Day Move",
            "Current Reading": f"{r1:+.2f}%",
            "Plain-English Meaning": "Gain in the latest session" if r1 >= 0 else "Pullback in the latest session",
        },
        {
            "Indicator": "1-Week Momentum (5 Days)",
            "Current Reading": f"{r5:+.2f}%",
            "Plain-English Meaning": "Positive short-term momentum" if r5 >= 0 else "Soft short-term momentum",
        },
        {
            "Indicator": "2-Week Momentum (10 Days)",
            "Current Reading": f"{r10:+.2f}%",
            "Plain-English Meaning": "Higher than 2 weeks ago" if r10 >= 0 else "Lower than 2 weeks ago",
        },
        {
            "Indicator": "Trend Direction (10d vs 50d Avg)",
            "Current Reading": f"{sma:+.2f}%",
            "Plain-English Meaning": "Short-term trend is above 50-day average (Bullish)" if sma >= 0 else "Short-term trend is below 50-day average (Cautious)",
        },
        {
            "Indicator": "1-Month Momentum (20 Days)",
            "Current Reading": f"{m20:+.2f}%",
            "Plain-English Meaning": "Positive monthly drift" if m20 >= 0 else "Negative monthly drift",
        },
        {
            "Indicator": "Daily Price Volatility (10 Days)",
            "Current Reading": f"{v10:.2f}%",
            "Plain-English Meaning": vol_state,
        },
        {
            "Indicator": "14-Day RSI (Strength Meter)",
            "Current Reading": f"{rsi:.1f} / 100",
            "Plain-English Meaning": rsi_state,
        },
    ]

    as_of_str = str(close.attrs.get("as_of") or latest_ts.strftime("%d %b %Y"))

    return {
        "signal": signal_label,
        "pred_class": pred_class,
        "confidence": round(confidence, 1),
        "prob_up": round(prob_up, 1),
        "latest_price": float(close.loc[latest_ts]),
        "as_of": as_of_str,
        "latest_date": latest_ts.strftime("%Y-%m-%d"),
        "train_days_used": int(len(completed_df)),
        "feature_snapshot": feature_snapshot,
        "indicator_rows": indicator_rows,
    }


# ---------------------------------------------------------------------------
# C. Model Factory, Walk-Forward CV & Leaky Shuffled K-Fold Control
# ---------------------------------------------------------------------------
def make_model(
    n_estimators: int = 200,
    max_depth: int = 5,
    min_samples_leaf: int = 20,
    random_state: int = 42,
    n_jobs: int = -1,
) -> RandomForestClassifier:
    """Instantiate a configured RandomForestClassifier."""
    return RandomForestClassifier(
        n_estimators=int(n_estimators),
        max_depth=int(max_depth),
        min_samples_leaf=int(min_samples_leaf),
        random_state=int(random_state),
        n_jobs=int(n_jobs),
    )


def run_walk_forward_cv(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    gap: int = 1,
    n_estimators: int = 200,
    max_depth: int = 5,
    min_samples_leaf: int = 20,
    random_state: int = 42,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """
    Execute leakage-free expanding-window Walk-Forward CV via `TimeSeriesSplit`.
    """
    tscv = TimeSeriesSplit(n_splits=int(n_splits), gap=int(gap))
    pred = pd.Series(np.nan, index=X.index, name="pred", dtype=float)

    fold_records: list[dict[str, Any]] = []
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    importances_accum: list[np.ndarray] = []

    for fold_num, (tr, te) in enumerate(tscv.split(X), start=1):
        splits.append((tr, te))
        model = make_model(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        model.fit(X.iloc[tr], y.iloc[tr])
        p = model.predict(X.iloc[te])
        pred.iloc[te] = p

        prec = float(precision_score(y.iloc[te], p, zero_division=0))
        buy_rate = float(np.mean(p))
        base_rate = float(y.iloc[te].mean())
        importances_accum.append(model.feature_importances_.copy())

        fold_records.append(
            {
                "fold": fold_num,
                "train_days": int(len(tr)),
                "test_days": int(len(te)),
                "gap_days": int(te[0] - tr[-1] - 1),
                "train_start": X.index[tr[0]],
                "train_end": X.index[tr[-1]],
                "test_start": X.index[te[0]],
                "test_end": X.index[te[-1]],
                "train_start_idx": int(tr[0]),
                "train_end_idx": int(tr[-1]),
                "test_start_idx": int(te[0]),
                "test_end_idx": int(te[-1]),
                "buy_precision": prec,
                "buy_rate": buy_rate,
                "base_up_rate": base_rate,
            }
        )

    fold_df = pd.DataFrame(fold_records)
    mean_imp = pd.Series(
        np.mean(importances_accum, axis=0),
        index=list(X.columns),
        name="importance",
    )
    last_imp = pd.Series(
        importances_accum[-1],
        index=list(X.columns),
        name="last_fold_importance",
    )

    return {
        "pred": pred,
        "fold_df": fold_df,
        "splits": splits,
        "wf_precision_mean": float(fold_df["buy_precision"].mean()),
        "feature_importances": mean_imp,
        "last_fold_importances": last_imp,
    }


def run_leaky_kfold_cv(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    n_estimators: int = 200,
    max_depth: int = 5,
    min_samples_leaf: int = 20,
    random_state: int = 42,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """
    Educational control: run shuffled `KFold(shuffle=True, random_state=42)`
    on the same `X, y` to quantify precision inflation from look-ahead leakage.
    """
    kf = KFold(n_splits=int(n_splits), shuffle=True, random_state=42)
    fold_precisions: list[float] = []

    for tr, te in kf.split(X):
        model = make_model(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        model.fit(X.iloc[tr], y.iloc[tr])
        p = model.predict(X.iloc[te])
        fold_precisions.append(float(precision_score(y.iloc[te], p, zero_division=0)))

    return {
        "leaky_fold_precisions": fold_precisions,
        "leaky_precision_mean": float(np.mean(fold_precisions)),
    }


# ---------------------------------------------------------------------------
# D. Vectorized Backtesting Engine & Performance Metrics
# ---------------------------------------------------------------------------
def compute_strategy_metrics(strat: pd.Series) -> dict[str, float]:
    """
    Compute Cumulative Return, Annualized Sharpe Ratio, Maximum Drawdown,
    Annualized Return (CAGR), and Annualized Volatility for a daily return series.
    """
    equity = (1.0 + strat).cumprod()
    cum_return = float(equity.iloc[-1] - 1.0)

    std = float(strat.std())
    sharpe = float(np.sqrt(252.0) * strat.mean() / std) if std > 0.0 else 0.0

    drawdown = equity / equity.cummax() - 1.0
    max_drawdown = float(drawdown.min())

    n_days = max(len(strat), 1)
    terminal = float(equity.iloc[-1])
    ann_return = float(terminal ** (252.0 / n_days) - 1.0) if terminal > 0.0 else -1.0
    ann_vol = float(std * np.sqrt(252.0))

    return {
        "cum_return": cum_return,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
    }


def run_vectorized_backtest(
    df: pd.DataFrame,
    pred: pd.Series,
    transaction_cost: float = 0.001,
) -> dict[str, Any]:
    """
    Run strictly out-of-sample long-only vectorized backtest against Buy & Hold
    and a 10d/50d Moving Average Crossover benchmark.
    """
    oos = pred.dropna().index
    sig = pred.loc[oos].astype(int)

    fwd_oos = df.loc[oos, "fwd"]
    y_oos = df.loc[oos, "y"]

    gross = sig * fwd_oos
    trades_series = sig.diff().abs().fillna(sig.abs())
    cost = trades_series * float(transaction_cost)
    net = gross - cost
    bh = fwd_oos.copy()

    ml_equity = (1.0 + net).cumprod()
    gross_equity = (1.0 + gross).cumprod()
    bh_equity = (1.0 + bh).cumprod()

    ml_drawdown = ml_equity / ml_equity.cummax() - 1.0
    bh_drawdown = bh_equity / bh_equity.cummax() - 1.0

    ml_metrics = compute_strategy_metrics(net)
    gross_metrics = compute_strategy_metrics(gross)
    bh_metrics = compute_strategy_metrics(bh)

    # 10d/50d Moving Average Crossover benchmark (past-only SMA10 > SMA50 at t, same transaction cost)
    sma_sig = (df.loc[oos, "sma_ratio"] > 0.0).astype(int)
    sma_gross = sma_sig * fwd_oos
    sma_trades_series = sma_sig.diff().abs().fillna(sma_sig.abs())
    sma_cost = sma_trades_series * float(transaction_cost)
    sma_net = sma_gross - sma_cost
    sma_equity = (1.0 + sma_net).cumprod()
    sma_drawdown = sma_equity / sma_equity.cummax() - 1.0
    sma_metrics = compute_strategy_metrics(sma_net)

    oos_precision = float(precision_score(y_oos, sig, zero_division=0))
    base_up_rate = float(y_oos.mean())

    return {
        "oos_index": oos,
        "oos_days": int(len(oos)),
        "oos_start": str(oos[0].date()),
        "oos_end": str(oos[-1].date()),
        "sig": sig,
        "trades_series": trades_series,
        "cost_series": cost,
        "gross_returns": gross,
        "net_returns": net,
        "bh_returns": bh,
        "ml_equity": ml_equity,
        "gross_equity": gross_equity,
        "bh_equity": bh_equity,
        "ml_drawdown": ml_drawdown,
        "bh_drawdown": bh_drawdown,
        "ml_metrics": ml_metrics,
        "gross_metrics": gross_metrics,
        "bh_metrics": bh_metrics,
        "sma_sig": sma_sig,
        "sma_trades_series": sma_trades_series,
        "sma_cost_series": sma_cost,
        "sma_gross_returns": sma_gross,
        "sma_net_returns": sma_net,
        "sma_equity": sma_equity,
        "sma_drawdown": sma_drawdown,
        "sma_metrics": sma_metrics,
        "sma_trades": int(sma_trades_series.sum()),
        "sma_exposure_rate": float(sma_sig.mean()),
        "oos_precision_overall": oos_precision,
        "base_up_rate": base_up_rate,
        "trades": int(trades_series.sum()),
        "exposure_rate": float(sig.mean()),
    }


def run_full_pipeline(
    close: pd.Series,
    n_splits: int = 5,
    gap: int = 1,
    transaction_cost: float = 0.001,
    n_estimators: int = 200,
    max_depth: int = 5,
    min_samples_leaf: int = 20,
    random_state: int = 42,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """
    End-to-end orchestration of feature engineering, walk-forward CV,
    leaky K-Fold control, and vectorized OOS backtesting.
    """
    df = build_dataset(close)
    X = df[FEATURE_COLS]
    y = df["y"]

    wf_res = run_walk_forward_cv(
        X=X,
        y=y,
        n_splits=n_splits,
        gap=gap,
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    leaky_res = run_leaky_kfold_cv(
        X=X,
        y=y,
        n_splits=n_splits,
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    bt_res = run_vectorized_backtest(
        df=df,
        pred=wf_res["pred"],
        transaction_cost=transaction_cost,
    )

    return {
        "close": close,
        "dataset": df,
        "n_obs": int(len(df)),
        "data_start": str(df.index[0].date()),
        "data_end": str(df.index[-1].date()),
        "params": {
            "n_splits": int(n_splits),
            "gap": int(gap),
            "transaction_cost": float(transaction_cost),
            "n_estimators": int(n_estimators),
            "max_depth": int(max_depth),
            "min_samples_leaf": int(min_samples_leaf),
            "random_state": int(random_state),
        },
        **wf_res,
        **leaky_res,
        **bt_res,
    }


def serialize_results_json(
    res: dict[str, Any],
    source_label: str = "Synthetic Demo",
    live_signal: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a clean JSON-serializable summary payload for export (`results.json`)."""
    folds_out = []
    for _, row in res["fold_df"].iterrows():
        folds_out.append(
            {
                "fold": int(row["fold"]),
                "train_days": int(row["train_days"]),
                "test_days": int(row["test_days"]),
                "gap_days": int(row["gap_days"]),
                "train_span": f"{row['train_start'].date()} to {row['train_end'].date()}",
                "test_span": f"{row['test_start'].date()} to {row['test_end'].date()}",
                "buy_precision": round(float(row["buy_precision"]), 6),
                "buy_rate": round(float(row["buy_rate"]), 6),
                "base_up_rate": round(float(row["base_up_rate"]), 6),
            }
        )

    payload: dict[str, Any] = {
        "dataset": {
            "source": source_label,
            "usable_days": res["n_obs"],
            "usable_span": f"{res['data_start']} to {res['data_end']}",
            "oos_days": res["oos_days"],
            "oos_span": f"{res['oos_start']} to {res['oos_end']}",
        },
        "parameters": res["params"],
        "classification_audit": {
            "walk_forward_precision_mean": round(res["wf_precision_mean"], 6),
            "walk_forward_precision_overall_oos": round(res["oos_precision_overall"], 6),
            "leaky_shuffled_kfold_precision_mean": round(res["leaky_precision_mean"], 6),
            "lookahead_inflation_bps": round(
                (res["leaky_precision_mean"] - res["wf_precision_mean"]) * 10000.0, 2
            ),
            "baseline_oos_up_rate": round(res["base_up_rate"], 6),
        },
        "performance": {
            "ml_strategy_net": {k: round(v, 6) for k, v in res["ml_metrics"].items()},
            "ml_strategy_gross": {k: round(v, 6) for k, v in res["gross_metrics"].items()},
            "sma_10_50_crossover_net": {k: round(v, 6) for k, v in res["sma_metrics"].items()},
            "buy_and_hold": {k: round(v, 6) for k, v in res["bh_metrics"].items()},
            "total_position_changes": res["trades"],
            "market_exposure_rate": round(res["exposure_rate"], 6),
            "sma_position_changes": res["sma_trades"],
            "sma_exposure_rate": round(res["sma_exposure_rate"], 6),
        },
        "feature_importances": {
            k: round(float(v), 6) for k, v in res["feature_importances"].items()
        },
        "walk_forward_folds": folds_out,
    }
    if live_signal is not None:
        payload["live_signal"] = {
            "signal": live_signal["signal"],
            "confidence_pct": live_signal["confidence"],
            "prob_up_pct": live_signal["prob_up"],
            "latest_price": round(live_signal["latest_price"], 4),
            "as_of": live_signal["as_of"],
            "feature_snapshot": live_signal["feature_snapshot"],
        }
    return payload


# ---------------------------------------------------------------------------
# E. Built-in Integrity Verification Suite (TC-01 to TC-05)
# ---------------------------------------------------------------------------
def run_integrity_checks(active_res: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """
    Execute all 5 report verification test cases (TC-01 to TC-05) and return
    structured Pass/Fail results for display inside the Streamlit UI.
    """
    results: list[dict[str, Any]] = []

    # TC-01: No Look-Ahead Bias in Feature Engineering
    try:
        close_orig = load_synthetic_data() if active_res is None else active_res["close"].copy()
        t_idx = min(200, len(close_orig) - 10)
        feat_orig = compute_features(close_orig)

        close_mut = close_orig.copy()
        close_mut.iloc[t_idx + 1 :] = close_mut.iloc[t_idx + 1 :] * 3.75 + 250.0
        feat_mut = compute_features(close_mut)

        row_orig = feat_orig.iloc[t_idx]
        row_mut = feat_mut.iloc[t_idx]
        identical = bool(np.array_equal(row_orig.to_numpy(), row_mut.to_numpy()))
        results.append(
            {
                "id": "TC-01",
                "name": "No Future Peeking in the 7 Indicators",
                "passed": identical,
                "detail": (
                    f"Changed all prices after day {t_idx} ({close_orig.index[t_idx].date()}); "
                    "all 7 indicators on that day stayed 100% identical."
                ),
            }
        )
    except Exception as exc:
        results.append(
            {"id": "TC-01", "name": "No Future Peeking in the 7 Indicators", "passed": False, "detail": str(exc)}
        )

    demo_res = run_full_pipeline(load_synthetic_data())
    target_res = active_res if active_res is not None else demo_res

    # TC-02: Strict Chronological Split + Purge Gap
    try:
        gap_val = int(target_res["params"]["gap"])
        split_ok = True
        for tr, te in target_res["splits"]:
            if not np.all(te > (np.max(tr) + gap_val)):
                split_ok = False
        results.append(
            {
                "id": "TC-02",
                "name": "Past-Before-Future Walk-Forward Testing",
                "passed": split_ok,
                "detail": (
                    f"Verified across all {len(target_res['splits'])} folds (gap = {gap_val} day): "
                    "every test day occurs strictly after the training window."
                ),
            }
        )
    except Exception as exc:
        results.append(
            {"id": "TC-02", "name": "Past-Before-Future Walk-Forward Testing", "passed": False, "detail": str(exc)}
        )

    # TC-03: Binary Out-of-Sample Signals Without NaNs
    try:
        oos_sig = target_res["pred"].loc[target_res["oos_index"]]
        no_nans = not bool(oos_sig.isna().any())
        unique_vals = set(oos_sig.unique().tolist())
        binary_ok = no_nans and unique_vals.issubset({0.0, 1.0, 0, 1})
        results.append(
            {
                "id": "TC-03",
                "name": "Clean Buy (1) / Cash (0) Decisions Only",
                "passed": binary_ok,
                "detail": (
                    f"Checked {len(oos_sig):,} out-of-sample days: 0 missing values, "
                    f"signals strictly in {sorted(int(v) for v in unique_vals)}."
                ),
            }
        )
    except Exception as exc:
        results.append(
            {"id": "TC-03", "name": "Clean Buy (1) / Cash (0) Decisions Only", "passed": False, "detail": str(exc)}
        )

    # TC-04: Transaction Costs Charged Strictly on Position Changes
    try:
        sig = target_res["sig"]
        cost = target_res["cost_series"]
        tc_rate = float(target_res["params"]["transaction_cost"])
        prev_sig = sig.shift(1, fill_value=0)
        changed = sig != prev_sig
        if tc_rate > 0.0:
            cost_ok = bool(
                np.all(cost[changed] > 0.0)
                and np.allclose(cost[changed], tc_rate)
                and np.all(cost[~changed] == 0.0)
            )
        else:
            cost_ok = bool(np.all(cost == 0.0))
        results.append(
            {
                "id": "TC-04",
                "name": "Trading Fees Charged Only When Switching Position",
                "passed": cost_ok,
                "detail": (
                    f"Switched position on {int(changed.sum()):,} of {len(sig):,} test days; "
                    f"fees charged on {int((cost > 0).sum()):,} days ({tc_rate * 100:.2f}% per switch)."
                ),
            }
        )
    except Exception as exc:
        results.append(
            {"id": "TC-04", "name": "Trading Fees Charged Only When Switching Position", "passed": False, "detail": str(exc)}
        )

    # TC-05: Benchmark Report Reproducibility
    try:
        n_obs = demo_res["n_obs"]
        oos_days = demo_res["oos_days"]
        trades = demo_res["trades"]
        wf_p = demo_res["wf_precision_mean"]
        kf_p = demo_res["leaky_precision_mean"]
        ml_c = demo_res["ml_metrics"]["cum_return"]
        bh_c = demo_res["bh_metrics"]["cum_return"]

        repro_ok = bool(
            n_obs == 2450
            and oos_days == 2040
            and trades == 517
            and abs(wf_p - 0.5072) < 0.005
            and abs(kf_p - 0.5206) < 0.005
            and abs(ml_c - (-0.2686)) < 0.01
            and abs(bh_c - 0.4357) < 0.01
        )
        results.append(
            {
                "id": "TC-05",
                "name": "Exact Report Benchmark Reproducibility",
                "passed": repro_ok,
                "detail": (
                    f"2,450 usable days, 2,040 test days, 517 trades, "
                    f"50.7% accuracy, -26.9% ML return vs. +43.6% Buy & Hold."
                ),
            }
        )
    except Exception as exc:
        results.append(
            {"id": "TC-05", "name": "Exact Report Benchmark Reproducibility", "passed": False, "detail": str(exc)}
        )

    return results


# ---------------------------------------------------------------------------
# F. Clean Minimalist White-and-Navy Fintech Charts
# ---------------------------------------------------------------------------
def _style_fintech_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply clean white-and-navy fintech styling to a Matplotlib Axes."""
    ax.set_facecolor(PALETTE["bg_card"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["spine"])
    ax.spines["bottom"].set_color(PALETTE["spine"])
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.tick_params(colors=PALETTE["muted"], labelsize=9.5)
    ax.set_axisbelow(True)
    if grid_axis in ("both", "x", "y"):
        ax.grid(
            True,
            axis=grid_axis,
            color=PALETTE["grid"],
            linestyle="-",
            linewidth=0.8,
            alpha=0.85,
        )


def _format_date_axis(ax: plt.Axes) -> None:
    locator = mdates.AutoDateLocator(minticks=3, maxticks=10)
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)


def fig_to_png_bytes(fig: plt.Figure, dpi: int = 180) -> bytes:
    """Render a Matplotlib figure into high-DPI PNG bytes."""
    buf = io.BytesIO()
    fig.savefig(
        buf,
        format="png",
        dpi=dpi,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
        edgecolor="none",
    )
    buf.seek(0)
    return buf.getvalue()


def plot_simple_growth_chart(
    res: dict[str, Any],
    currency_symbol: str = "₹",
    initial_capital: float = 10000.0,
    is_demo: bool = False,
    show_sma_crossover: bool = False,
) -> plt.Figure:
    """
    Single clean, beginner-friendly chart comparing:
      - Your ML Strategy (After Fees)
      - Simple Buy & Hold
      - Optional 10d/50d Moving Average Crossover
    Scaled to ₹10,000 / $10,000 for live stocks or 1.00 Unit in Synthetic Demo mode.
    """
    scale = 1.0 if is_demo else float(initial_capital)
    oos = res["oos_index"]
    ml_curve = res["ml_equity"] * scale
    bh_curve = res["bh_equity"] * scale

    fig, ax = plt.subplots(figsize=(10.8, 4.5), dpi=160)
    fig.patch.set_facecolor(PALETTE["bg_card"])
    _style_fintech_axis(ax, grid_axis="y")

    ax.axhline(scale, color=PALETTE["muted"], linestyle="--", linewidth=0.9, alpha=0.55)

    ax.plot(
        oos,
        bh_curve,
        color=PALETTE["amber"],
        linewidth=2.15,
        label=f"Simple Buy & Hold ({res['bh_metrics']['cum_return'] * 100:+.1f}%)",
        zorder=3,
    )
    if show_sma_crossover:
        sma_curve = res["sma_equity"] * scale
        ax.plot(
            oos,
            sma_curve,
            color=PALETTE["teal"],
            linewidth=1.9,
            linestyle="-.",
            label=f"10d/50d SMA Crossover ({res['sma_metrics']['cum_return'] * 100:+.1f}%)",
            zorder=3.5,
        )
    ax.plot(
        oos,
        ml_curve,
        color=PALETTE["navy"],
        linewidth=2.5,
        label=f"Your ML Strategy ({res['ml_metrics']['cum_return'] * 100:+.1f}%)",
        zorder=4,
    )
    ax.fill_between(oos, scale, ml_curve, color=PALETTE["navy_soft"], alpha=0.08, zorder=2)

    def _fmt_val(v: float) -> str:
        if is_demo:
            return f"{v:.2f}"
        return f"{currency_symbol}{v:,.0f}"

    terminal_items: list[tuple[pd.Series, str]] = [(ml_curve, PALETTE["navy"]), (bh_curve, PALETTE["amber"])]
    if show_sma_crossover:
        terminal_items.append((res["sma_equity"] * scale, PALETTE["teal"]))

    placed_y: list[float] = []
    y_span = max(float(max(s.max() for s, _ in terminal_items) - min(s.min() for s, _ in terminal_items)), 0.1 * scale)
    for series, color in sorted(terminal_items, key=lambda item: float(item[0].iloc[-1])):
        end_val = float(series.iloc[-1])
        y_offset = 0
        if placed_y and abs(end_val - placed_y[-1]) < 0.055 * y_span:
            y_offset = 10
        placed_y.append(end_val)
        ax.scatter([oos[-1]], [end_val], color=color, s=34, zorder=5)
        ax.annotate(
            f" {_fmt_val(end_val)}",
            xy=(oos[-1], end_val),
            xytext=(4, y_offset),
            textcoords="offset points",
            color=color,
            fontsize=9.2,
            fontweight="bold",
            va="center",
        )

    if is_demo:
        title_str = "Growth of 1.00 Unit Over Out-of-Sample Test Period"
        ax.set_ylabel("Portfolio Value (Units)", color=PALETTE["muted"], fontsize=9.8)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    else:
        title_str = f"If You Invested {currency_symbol}{initial_capital:,.0f}: Your ML Strategy vs. Buy & Hold"
        ax.set_ylabel(f"Portfolio Value ({currency_symbol})", color=PALETTE["muted"], fontsize=9.8)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{currency_symbol}{x:,.0f}"))

    ax.set_title(
        title_str,
        color=PALETTE["text"],
        fontsize=12.2,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    _format_date_axis(ax)

    leg = ax.legend(
        loc="upper left",
        frameon=True,
        facecolor=PALETTE["bg_card"],
        edgecolor=PALETTE["grid"],
        fontsize=9.2,
        labelcolor=PALETTE["text"],
    )
    leg.get_frame().set_alpha(0.95)

    span_days = max((oos[-1] - oos[0]).days, 30)
    ax.set_xlim(
        oos[0] - pd.Timedelta(days=int(span_days * 0.01)),
        oos[-1] + pd.Timedelta(days=int(span_days * 0.075)),
    )
    fig.tight_layout()
    return fig


def plot_equity_and_drawdown(res: dict[str, Any], show_sma_crossover: bool = False) -> plt.Figure:
    """
    Two-panel Equity & Underwater Drawdown tear-sheet chart (white-and-navy palette).
    Preserved for analytical inspection and unit test compatibility.
    """
    fig, (ax_eq, ax_dd) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(10.8, 6.2),
        dpi=150,
        sharex=True,
        gridspec_kw={"height_ratios": [2.1, 1.1], "hspace": 0.15},
    )
    fig.patch.set_facecolor(PALETTE["bg_card"])

    oos = res["oos_index"]
    ml_eq = res["ml_equity"]
    bh_eq = res["bh_equity"]
    ml_dd = res["ml_drawdown"] * 100.0
    bh_dd = res["bh_drawdown"] * 100.0

    _style_fintech_axis(ax_eq, grid_axis="y")
    ax_eq.axhline(1.0, color=PALETTE["muted"], linestyle="--", linewidth=0.85, alpha=0.5)
    ax_eq.plot(oos, bh_eq, color=PALETTE["amber"], linewidth=2.0, label=f"Buy & Hold ({res['bh_metrics']['cum_return'] * 100:+.1f}%)")
    if show_sma_crossover:
        ax_eq.plot(
            oos,
            res["sma_equity"],
            color=PALETTE["teal"],
            linewidth=1.9,
            linestyle="-.",
            label=f"10d/50d SMA Crossover ({res['sma_metrics']['cum_return'] * 100:+.1f}%)",
        )
    ax_eq.plot(oos, ml_eq, color=PALETTE["navy"], linewidth=2.3, label=f"ML Strategy ({res['ml_metrics']['cum_return'] * 100:+.1f}%)")
    ax_eq.set_ylabel("Growth of 1 Unit", color=PALETTE["muted"])
    ax_eq.legend(loc="upper left", frameon=True, facecolor=PALETTE["bg_card"], edgecolor=PALETTE["grid"])

    _style_fintech_axis(ax_dd, grid_axis="y")
    ax_dd.fill_between(oos, ml_dd, 0.0, color=PALETTE["red"], alpha=0.18)
    ax_dd.plot(oos, ml_dd, color=PALETTE["red"], linewidth=1.5, label="ML Drawdown (%)")
    ax_dd.plot(oos, bh_dd, color=PALETTE["amber"], linewidth=1.1, linestyle="--", alpha=0.75, label="Buy & Hold Drawdown (%)")
    ax_dd.set_ylabel("Drawdown (%)", color=PALETTE["muted"])
    ax_dd.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    _format_date_axis(ax_dd)
    ax_dd.legend(loc="lower left", frameon=True, facecolor=PALETTE["bg_card"], edgecolor=PALETTE["grid"])
    return fig


def plot_walk_forward_splits(res: dict[str, Any]) -> plt.Figure:
    """
    Beginner-friendly Walk-Forward visual bar chart showing:
      - Past Data (Model Learns) in Navy
      - Future Unseen Data (Honest Test) in Coral-Red
    """
    fold_df = res["fold_df"]
    n_folds = len(fold_df)
    gap_days = int(res["params"]["gap"])

    fig, ax = plt.subplots(figsize=(10.8, max(3.5, 0.65 * n_folds + 1.2)), dpi=160)
    fig.patch.set_facecolor(PALETTE["bg_card"])
    _style_fintech_axis(ax, grid_axis="x")

    y_positions = np.arange(n_folds)

    for idx_row, row in fold_df.iterrows():
        y_pos = y_positions[idx_row]
        tr_start = mdates.date2num(row["train_start"])
        tr_end = mdates.date2num(row["train_end"])
        te_start = mdates.date2num(row["test_start"])
        te_end = mdates.date2num(row["test_end"])

        ax.barh(
            y_pos,
            width=max(tr_end - tr_start, 1.0),
            left=tr_start,
            height=0.52,
            color=PALETTE["navy"],
            alpha=0.9,
            zorder=3,
        )
        ax.barh(
            y_pos,
            width=max(te_end - te_start, 1.0),
            left=te_start,
            height=0.52,
            color=PALETTE["red"],
            alpha=0.88,
            zorder=3,
        )

        ax.text(
            tr_start + (tr_end - tr_start) * 0.5,
            y_pos,
            f"Past Training ({int(row['train_days']):,}d)",
            color="#FFFFFF",
            fontsize=8.4,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=5,
        )
        ax.text(
            te_start + (te_end - te_start) * 0.5,
            y_pos,
            f"Future Test ({row['buy_precision'] * 100:.1f}%)",
            color="#FFFFFF",
            fontsize=8.1,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=5,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"Round {int(f)}" for f in fold_df["fold"]], color=PALETTE["text"], fontweight="bold")
    ax.invert_yaxis()
    ax.xaxis_date()
    _format_date_axis(ax)

    ax.set_title(
        f"How Walk-Forward Testing Works ({n_folds} Chronological Rounds, {gap_days}-Day Safety Gap)",
        color=PALETTE["text"],
        fontsize=11.8,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    ax.set_xlabel("Timeline (Model Always Learns on Past Before Predicting Future)", color=PALETTE["muted"], fontsize=9.4)

    handles = [
        Patch(facecolor=PALETTE["navy"], label="Past Data (Model Learns)"),
        Patch(facecolor=PALETTE["red"], label="Future Unseen Data (Honest Test)"),
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        frameon=True,
        facecolor=PALETTE["bg_card"],
        edgecolor=PALETTE["grid"],
        fontsize=9.0,
        labelcolor=PALETTE["text"],
    )

    fig.tight_layout()
    return fig
