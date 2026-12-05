"""
Core Leakage-Free Machine Learning Backtesting Engine (`engine.py`).

Implements:
- Data loaders (Synthetic sticky-regime benchmark, Yahoo Finance live ticker, CSV upload)
- Strictly past-only 7-feature engineering pipeline
- Expanding-window Walk-Forward Cross-Validation (`TimeSeriesSplit` with purge gap)
- Educational Leaky Shuffled K-Fold control benchmark
- Vectorized long-only backtest engine with turnover-based transaction costs
- Publication-grade dark-themed Matplotlib chart generators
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
# Presentation Palette Constants
# ---------------------------------------------------------------------------
PALETTE = {
    "bg_main": "#282828",
    "bg_card": "#343840",
    "bg_elevated": "#3D424C",
    "blue": "#6E8BB2",       # Primary Accent: Train / ML Strategy
    "blue_light": "#93AECB",
    "red": "#C85545",        # Highlight Accent: Test / Drawdown / Warning
    "amber": "#E2A46D",      # Secondary Warm Accent: Buy & Hold
    "teal": "#68C4AF",       # Benchmark Accent: 10d/50d SMA Crossover
    "green": "#5BA882",      # Positive / Pass badge
    "white": "#FFFFFF",      # Crisp primary text
    "muted": "#CBD5E1",      # Muted slate text
    "grid": "#484E59",       # Subtle chart gridlines
    "spine": "#565D6A",      # Chart axis spines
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


# ---------------------------------------------------------------------------
# A. Data Sources (3 Modes)
# ---------------------------------------------------------------------------
def load_synthetic_data(n: int = 2500, seed: int = 42) -> pd.Series:
    """
    Generate the exact two-state sticky-regime synthetic closing price series.

    Parameters
    ----------
    n : int, default 2500
        Number of business days to simulate starting 2014-01-01.
    seed : int, default 42
        Seed passed to ``np.random.default_rng(seed)``.

    Returns
    -------
    pd.Series
        Daily closing price series named ``"close"`` indexed by business dates.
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
    return close


def load_yfinance_data(symbol: str, period: str = "5y") -> pd.Series:
    """
    Fetch daily closing prices via `yf.Ticker(symbol).history(period=period)`.

    Extracts the `Close` Series, drops NaNs, normalizes the DatetimeIndex to
    timezone-naive midnight dates (`tz_localize(None)`), and validates that at
    least 200 trading days were returned.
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
    return close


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
    Run strictly out-of-sample long-only vectorized backtest against Buy & Hold.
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


def serialize_results_json(res: dict[str, Any], source_label: str = "Synthetic Demo") -> dict[str, Any]:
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

    return {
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
                "name": "Zero Look-Ahead in 7 Technical Features",
                "passed": identical,
                "detail": (
                    f"Mutated all prices strictly after index t={t_idx} ({close_orig.index[t_idx].date()}); "
                    "all 7 features at index t remained bit-for-bit identical."
                ),
            }
        )
    except Exception as exc:
        results.append(
            {"id": "TC-01", "name": "Zero Look-Ahead in 7 Technical Features", "passed": False, "detail": str(exc)}
        )

    # Ensure we have an active pipeline run for TC-02..TC-04, plus canonical benchmark for TC-05
    demo_res = run_full_pipeline(load_synthetic_data())
    target_res = active_res if active_res is not None else demo_res

    # TC-02: Strict Chronological Split + Purge Gap
    try:
        gap_val = int(target_res["params"]["gap"])
        split_ok = True
        min_margin = None
        for tr, te in target_res["splits"]:
            margin = int(np.min(te) - (np.max(tr) + gap_val))
            if min_margin is None or margin < min_margin:
                min_margin = margin
            if not np.all(te > (np.max(tr) + gap_val)):
                split_ok = False
        results.append(
            {
                "id": "TC-02",
                "name": "Chronological Walk-Forward Split & Purge Gap",
                "passed": split_ok,
                "detail": (
                    f"Verified across {len(target_res['splits'])} folds with gap={gap_val}: "
                    f"every test_idx > max(train_idx) + {gap_val} (min index margin = +{min_margin})."
                ),
            }
        )
    except Exception as exc:
        results.append(
            {"id": "TC-02", "name": "Chronological Walk-Forward Split & Purge Gap", "passed": False, "detail": str(exc)}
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
                "name": "Binary Out-of-Sample Signals ({0, 1}, Zero NaNs)",
                "passed": binary_ok,
                "detail": (
                    f"Checked {len(oos_sig):,} OOS predictions: NaNs={int(oos_sig.isna().sum())}, "
                    f"unique values={sorted(int(v) for v in unique_vals)}."
                ),
            }
        )
    except Exception as exc:
        results.append(
            {"id": "TC-03", "name": "Binary Out-of-Sample Signals ({0, 1}, Zero NaNs)", "passed": False, "detail": str(exc)}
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
                "name": "Turnover-Only Transaction Cost Accounting",
                "passed": cost_ok,
                "detail": (
                    f"Position changed on {int(changed.sum()):,} of {len(sig):,} OOS days; "
                    f"non-zero cost days = {int((cost > 0).sum()):,} (rate = {tc_rate * 100:.2f}%)."
                ),
            }
        )
    except Exception as exc:
        results.append(
            {"id": "TC-04", "name": "Turnover-Only Transaction Cost Accounting", "passed": False, "detail": str(exc)}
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
                "name": "Synthetic Report Benchmark Reproducibility",
                "passed": repro_ok,
                "detail": (
                    f"n_obs={n_obs}, oos_days={oos_days}, trades={trades}, "
                    f"WF Prec={wf_p * 100:.2f}%, Leaky K-Fold={kf_p * 100:.2f}%, "
                    f"ML Net={ml_c * 100:.2f}%, Buy & Hold={bh_c * 100:.2f}%."
                ),
            }
        )
    except Exception as exc:
        results.append(
            {"id": "TC-05", "name": "Synthetic Report Benchmark Reproducibility", "passed": False, "detail": str(exc)}
        )

    return results


# ---------------------------------------------------------------------------
# F. High-DPI Dark-Theme Matplotlib Chart Generators
# ---------------------------------------------------------------------------
def _style_axis(ax: plt.Axes, grid_axis: str = "both") -> None:
    """Apply consistent dark presentation styling to a Matplotlib Axes."""
    ax.set_facecolor(PALETTE["bg_card"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["spine"])
    ax.spines["bottom"].set_color(PALETTE["spine"])
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(colors=PALETTE["muted"], labelsize=9.5)
    ax.set_axisbelow(True)
    if grid_axis in ("both", "x", "y"):
        ax.grid(
            True,
            axis=grid_axis,
            color=PALETTE["grid"],
            linestyle="--",
            linewidth=0.65,
            alpha=0.55,
        )


def _format_date_axis(ax: plt.Axes) -> None:
    locator = mdates.AutoDateLocator(minticks=5, maxticks=10)
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)


def fig_to_png_bytes(fig: plt.Figure, dpi: int = 200) -> bytes:
    """Render a Matplotlib figure into high-DPI PNG bytes for Streamlit downloads."""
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


def plot_equity_and_drawdown(res: dict[str, Any], show_sma_crossover: bool = False) -> plt.Figure:
    """
    Create the two-panel Equity & Underwater Drawdown tear-sheet chart:
      (a) Cumulative Growth of 1 Unit: ML Strategy (Net & Gross), Buy & Hold,
          and optional 10d/50d SMA Crossover (Net of Cost)
      (b) ML Strategy Drawdown (%) shaded Coral Red area with benchmark references
    """
    fig, (ax_eq, ax_dd) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(11.5, 6.8),
        dpi=160,
        sharex=True,
        gridspec_kw={"height_ratios": [2.15, 1.15], "hspace": 0.14},
    )
    fig.patch.set_facecolor(PALETTE["bg_main"])

    oos = res["oos_index"]
    ml_eq = res["ml_equity"]
    gr_eq = res["gross_equity"]
    bh_eq = res["bh_equity"]
    ml_dd = res["ml_drawdown"] * 100.0
    bh_dd = res["bh_drawdown"] * 100.0

    # --- Panel A: Cumulative Equity ---
    _style_axis(ax_eq)
    ax_eq.axhline(1.0, color=PALETTE["muted"], linestyle="--", linewidth=0.85, alpha=0.4)

    # Subtle Walk-Forward fold boundaries
    for idx_pos, (_, row) in enumerate(res["fold_df"].iterrows()):
        if idx_pos > 0:
            ax_eq.axvline(row["test_start"], color=PALETTE["muted"], linestyle=":", linewidth=0.75, alpha=0.25)
            ax_dd.axvline(row["test_start"], color=PALETTE["muted"], linestyle=":", linewidth=0.75, alpha=0.25)

    ax_eq.plot(
        oos,
        bh_eq,
        color=PALETTE["amber"],
        linewidth=2.05,
        label=f"Buy & Hold ({res['bh_metrics']['cum_return'] * 100:+.1f}%)",
        zorder=3,
    )
    if show_sma_crossover:
        sma_eq = res["sma_equity"]
        ax_eq.plot(
            oos,
            sma_eq,
            color=PALETTE["teal"],
            linewidth=2.0,
            linestyle="-.",
            label=f"10d/50d SMA Crossover Net ({res['sma_metrics']['cum_return'] * 100:+.1f}%)",
            zorder=3.5,
        )
    ax_eq.plot(
        oos,
        gr_eq,
        color=PALETTE["blue_light"],
        linewidth=1.15,
        linestyle=":",
        alpha=0.7,
        label=f"ML Gross Pre-Cost ({res['gross_metrics']['cum_return'] * 100:+.1f}%)",
        zorder=3,
    )
    ax_eq.plot(
        oos,
        ml_eq,
        color=PALETTE["blue"],
        linewidth=2.35,
        label=f"ML Strategy Net ({res['ml_metrics']['cum_return'] * 100:+.1f}%)",
        zorder=4,
    )
    ax_eq.fill_between(oos, 1.0, ml_eq, color=PALETTE["blue"], alpha=0.08, zorder=2)

    # Terminal value callout tags with vertical collision avoidance
    terminal_items: list[tuple[pd.Series, str]] = [(ml_eq, PALETTE["blue"]), (bh_eq, PALETTE["amber"])]
    if show_sma_crossover:
        terminal_items.append((res["sma_equity"], PALETTE["teal"]))

    placed_y: list[float] = []
    y_span = max(float(max(s.max() for s, _ in terminal_items) - min(s.min() for s, _ in terminal_items)), 0.1)
    for series, color in sorted(terminal_items, key=lambda item: float(item[0].iloc[-1])):
        end_val = float(series.iloc[-1])
        y_offset_pts = 0
        if placed_y and abs(end_val - placed_y[-1]) < 0.045 * y_span:
            y_offset_pts = 9
        placed_y.append(end_val)
        ax_eq.scatter([oos[-1]], [end_val], color=color, s=28, zorder=5)
        ax_eq.annotate(
            f" {end_val:.2f}x",
            xy=(oos[-1], end_val),
            xytext=(4, y_offset_pts),
            textcoords="offset points",
            color=color,
            fontsize=8.8,
            fontweight="bold",
            va="center",
        )

    ax_eq.set_title(
        "Out-of-Sample Cumulative Growth of 1.00 Unit & Underwater Drawdown",
        color=PALETTE["white"],
        fontsize=12.5,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    ax_eq.set_ylabel("Growth of 1 Unit (x)", color=PALETTE["muted"], fontsize=9.8)
    ax_eq.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2fx"))
    leg_eq = ax_eq.legend(
        loc="upper left",
        frameon=True,
        facecolor=PALETTE["bg_main"],
        edgecolor=PALETTE["spine"],
        fontsize=8.6,
        labelcolor=PALETTE["white"],
    )
    leg_eq.get_frame().set_alpha(0.88)

    # --- Panel B: Underwater Drawdown (%) ---
    _style_axis(ax_dd)
    ax_dd.axhline(0.0, color=PALETTE["muted"], linewidth=0.75, alpha=0.45)
    ax_dd.fill_between(oos, ml_dd, 0.0, color=PALETTE["red"], alpha=0.34, zorder=2)
    ax_dd.plot(
        oos,
        ml_dd,
        color=PALETTE["red"],
        linewidth=1.55,
        label=f"ML Strategy Drawdown (Max: {res['ml_metrics']['max_drawdown'] * 100:.1f}%)",
        zorder=3,
    )
    if show_sma_crossover:
        sma_dd = res["sma_drawdown"] * 100.0
        ax_dd.plot(
            oos,
            sma_dd,
            color=PALETTE["teal"],
            linewidth=1.15,
            linestyle="-.",
            alpha=0.82,
            label=f"10d/50d SMA Drawdown (Max: {res['sma_metrics']['max_drawdown'] * 100:.1f}%)",
            zorder=2.5,
        )
    ax_dd.plot(
        oos,
        bh_dd,
        color=PALETTE["amber"],
        linewidth=1.1,
        linestyle="--",
        alpha=0.7,
        label=f"Buy & Hold Drawdown (Max: {res['bh_metrics']['max_drawdown'] * 100:.1f}%)",
        zorder=2,
    )

    # Highlight maximum drawdown trough
    trough_idx = ml_dd.idxmin()
    trough_val = float(ml_dd.loc[trough_idx])
    ax_dd.scatter([trough_idx], [trough_val], color=PALETTE["red"], edgecolor=PALETTE["white"], s=36, zorder=5)
    ax_dd.annotate(
        f"Max DD: {trough_val:.1f}% ({trough_idx.strftime('%Y-%m-%d')})",
        xy=(trough_idx, trough_val),
        xytext=(8, 8),
        textcoords="offset points",
        color=PALETTE["white"],
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": PALETTE["bg_main"], "edgecolor": PALETTE["red"], "alpha": 0.9},
    )

    ax_dd.set_ylabel("Drawdown (%)", color=PALETTE["muted"], fontsize=9.8)
    ax_dd.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    _format_date_axis(ax_dd)

    leg_dd = ax_dd.legend(
        loc="lower left",
        frameon=True,
        facecolor=PALETTE["bg_main"],
        edgecolor=PALETTE["spine"],
        fontsize=8.5,
        labelcolor=PALETTE["white"],
    )
    leg_dd.get_frame().set_alpha(0.88)

    # Add modest right margin for terminal callouts
    span_days = max((oos[-1] - oos[0]).days, 30)
    ax_dd.set_xlim(oos[0] - pd.Timedelta(days=int(span_days * 0.01)), oos[-1] + pd.Timedelta(days=int(span_days * 0.055)))

    return fig


def plot_walk_forward_splits(res: dict[str, Any]) -> plt.Figure:
    """
    Horizontal expanding-window bar chart showing Training blocks, Purge Gap,
    and Out-of-Sample Test blocks across all Walk-Forward folds.
    """
    fold_df = res["fold_df"]
    n_folds = len(fold_df)
    gap_days = int(res["params"]["gap"])

    fig, ax = plt.subplots(figsize=(11.5, max(3.8, 0.72 * n_folds + 1.4)), dpi=160)
    fig.patch.set_facecolor(PALETTE["bg_main"])
    _style_axis(ax, grid_axis="x")

    y_positions = np.arange(n_folds)

    for idx_row, row in fold_df.iterrows():
        y_pos = y_positions[idx_row]
        tr_start = mdates.date2num(row["train_start"])
        tr_end = mdates.date2num(row["train_end"])
        te_start = mdates.date2num(row["test_start"])
        te_end = mdates.date2num(row["test_end"])

        # Training block
        ax.barh(
            y_pos,
            width=max(tr_end - tr_start, 1.0),
            left=tr_start,
            height=0.52,
            color=PALETTE["blue"],
            edgecolor=PALETTE["white"],
            linewidth=0.45,
            alpha=0.92,
            zorder=3,
        )
        # Gap indicator
        if gap_days > 0 and te_start > tr_end:
            ax.barh(
                y_pos,
                width=max(te_start - tr_end, 1.5),
                left=tr_end,
                height=0.52,
                color=PALETTE["amber"],
                alpha=0.95,
                zorder=4,
            )
        # Test block
        ax.barh(
            y_pos,
            width=max(te_end - te_start, 1.0),
            left=te_start,
            height=0.52,
            color=PALETTE["red"],
            edgecolor=PALETTE["white"],
            linewidth=0.45,
            alpha=0.92,
            zorder=3,
        )

        # Inline label inside training block & precision badge on test block
        ax.text(
            tr_start + (tr_end - tr_start) * 0.5,
            y_pos,
            f"Train ({int(row['train_days']):,}d)",
            color=PALETTE["white"],
            fontsize=8.3,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=5,
        )
        ax.text(
            te_start + (te_end - te_start) * 0.5,
            y_pos,
            f"OOS ({int(row['test_days']):,}d) | {row['buy_precision'] * 100:.1f}%",
            color=PALETTE["white"],
            fontsize=8.0,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=5,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"Fold {int(f)}" for f in fold_df["fold"]], color=PALETTE["white"], fontweight="bold")
    ax.invert_yaxis()
    ax.xaxis_date()
    _format_date_axis(ax)

    ax.set_title(
        f"Walk-Forward Expanding Window Architecture ({n_folds} Folds, Purge Gap = {gap_days} Day{'s' if gap_days != 1 else ''})",
        color=PALETTE["white"],
        fontsize=12.0,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    ax.set_xlabel("Chronological Market Timeline", color=PALETTE["muted"], fontsize=9.5)

    handles = [
        Patch(facecolor=PALETTE["blue"], edgecolor=PALETTE["white"], label="In-Sample Training Window"),
        Patch(facecolor=PALETTE["amber"], label=f"Purge Gap ({gap_days}d)"),
        Patch(facecolor=PALETTE["red"], edgecolor=PALETTE["white"], label="Out-of-Sample Test Window (Prec %)"),
    ]
    leg = ax.legend(
        handles=handles,
        loc="lower right",
        frameon=True,
        facecolor=PALETTE["bg_main"],
        edgecolor=PALETTE["spine"],
        fontsize=8.6,
        labelcolor=PALETTE["white"],
    )
    leg.get_frame().set_alpha(0.9)

    fig.tight_layout()
    return fig


def plot_leakage_audit_bars(res: dict[str, Any]) -> plt.Figure:
    """
    Side-by-side fold & mean comparison contrasting Leakage-Free Walk-Forward CV
    against Leaky Shuffled K-Fold precision and the Baseline Up-Day Rate.
    """
    fold_df = res["fold_df"]
    wf_vals = (fold_df["buy_precision"].to_numpy() * 100.0).tolist()
    kf_vals = [v * 100.0 for v in res["leaky_fold_precisions"]]
    base_pct = res["base_up_rate"] * 100.0

    labels = [f"Fold {i}" for i in fold_df["fold"]] + ["Mean CV"]
    wf_all = wf_vals + [res["wf_precision_mean"] * 100.0]
    kf_all = kf_vals + [res["leaky_precision_mean"] * 100.0]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11.5, 4.1), dpi=160)
    fig.patch.set_facecolor(PALETTE["bg_main"])
    _style_axis(ax, grid_axis="y")

    bars_wf = ax.bar(
        x - width / 2,
        wf_all,
        width=width,
        color=PALETTE["blue"],
        edgecolor=PALETTE["white"],
        linewidth=0.45,
        label="Walk-Forward CV (Leakage-Free)",
        zorder=3,
    )
    bars_kf = ax.bar(
        x + width / 2,
        kf_all,
        width=width,
        color=PALETTE["red"],
        edgecolor=PALETTE["white"],
        linewidth=0.45,
        label="Shuffled K-Fold (Leaky — Look-Ahead Bias)",
        zorder=3,
    )
    ax.axhline(
        base_pct,
        color=PALETTE["amber"],
        linestyle="--",
        linewidth=1.35,
        label=f"OOS Baseline Up-Day Rate ({base_pct:.1f}%)",
        zorder=4,
    )

    # Divider before Mean summary column
    ax.axvline(len(labels) - 1.5, color=PALETTE["muted"], linestyle=":", linewidth=0.9, alpha=0.5)

    for b in list(bars_wf) + list(bars_kf):
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            h + 0.35,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            color=PALETTE["white"],
            fontsize=8.0,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, color=PALETTE["white"], fontweight="bold")
    y_min = max(0.0, min(wf_all + kf_all + [base_pct]) - 6.0)
    y_max = min(100.0, max(wf_all + kf_all + [base_pct]) + 5.5)
    ax.set_ylim(y_min, y_max)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.set_ylabel("Buy Signal Precision (%)", color=PALETTE["muted"], fontsize=9.5)
    ax.set_title(
        "Look-Ahead Leakage Audit: Walk-Forward CV vs. Shuffled K-Fold Precision",
        color=PALETTE["white"],
        fontsize=12.0,
        fontweight="bold",
        loc="left",
        pad=12,
    )

    leg = ax.legend(
        loc="upper left",
        ncol=3,
        frameon=True,
        facecolor=PALETTE["bg_main"],
        edgecolor=PALETTE["spine"],
        fontsize=8.5,
        labelcolor=PALETTE["white"],
    )
    leg.get_frame().set_alpha(0.9)

    fig.tight_layout()
    return fig


def plot_feature_importances(res: dict[str, Any]) -> plt.Figure:
    """
    Horizontal ranked bar chart of Random Forest feature importances across the
    7 strictly past-only features.
    """
    imp = res["feature_importances"].sort_values(ascending=True) * 100.0
    pretty_names = [FEATURE_LABELS.get(col, col) for col in imp.index]

    fig, ax = plt.subplots(figsize=(8.2, 4.3), dpi=160)
    fig.patch.set_facecolor(PALETTE["bg_main"])
    _style_axis(ax, grid_axis="x")

    colors = [PALETTE["blue"]] * len(imp)
    if len(colors) > 0:
        colors[-1] = PALETTE["amber"]  # Accent top-ranked feature

    bars = ax.barh(
        pretty_names,
        imp.to_numpy(),
        height=0.56,
        color=colors,
        edgecolor=PALETTE["white"],
        linewidth=0.45,
        zorder=3,
    )

    equal_wt = 100.0 / len(imp)
    ax.axvline(
        equal_wt,
        color=PALETTE["muted"],
        linestyle="--",
        linewidth=1.0,
        alpha=0.65,
        label=f"Uniform Baseline ({equal_wt:.1f}%)",
    )

    for b in bars:
        w = b.get_width()
        ax.text(
            w + 0.35,
            b.get_y() + b.get_height() / 2.0,
            f"{w:.1f}%",
            va="center",
            ha="left",
            color=PALETTE["white"],
            fontsize=8.6,
            fontweight="bold",
        )

    ax.set_xlim(0.0, float(imp.max()) * 1.18)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.set_xlabel("Mean Walk-Forward Gini Importance (%)", color=PALETTE["muted"], fontsize=9.5)
    ax.set_title(
        "Random Forest Feature Importance Ranking (7 Past-Only Features)",
        color=PALETTE["white"],
        fontsize=11.8,
        fontweight="bold",
        loc="left",
        pad=11,
    )
    ax.tick_params(axis="y", colors=PALETTE["white"], labelsize=9.2)

    leg = ax.legend(
        loc="lower right",
        frameon=True,
        facecolor=PALETTE["bg_main"],
        edgecolor=PALETTE["spine"],
        fontsize=8.4,
        labelcolor=PALETTE["white"],
    )
    leg.get_frame().set_alpha(0.9)

    fig.tight_layout()
    return fig


def plot_recent_signals(res: dict[str, Any], window: int = 252) -> plt.Figure:
    """
    Plot closing price over the most recent `window` OOS trading days with shaded
    Buy/Invested regime bands and entry/exit markers.
    """
    oos = res["oos_index"]
    tail_idx = oos[-min(window, len(oos)) :]
    close_tail = res["close"].loc[tail_idx]
    sig_tail = res["sig"].loc[tail_idx]
    diff_tail = sig_tail.diff().fillna(0)

    fig, ax = plt.subplots(figsize=(11.5, 3.6), dpi=160)
    fig.patch.set_facecolor(PALETTE["bg_main"])
    _style_axis(ax)

    ax.plot(tail_idx, close_tail, color=PALETTE["white"], linewidth=1.55, label="Close Price", zorder=3)

    # Shade invested intervals (sig == 1)
    y_low = float(close_tail.min()) * 0.985
    y_high = float(close_tail.max()) * 1.015
    ax.fill_between(
        tail_idx,
        y_low,
        y_high,
        where=(sig_tail == 1).to_numpy(),
        color=PALETTE["blue"],
        alpha=0.22,
        step="post",
        label="Invested Regime (Signal = 1)",
        zorder=1,
    )

    entries = tail_idx[diff_tail == 1]
    exits = tail_idx[diff_tail == -1]
    if len(entries) > 0:
        ax.scatter(
            entries,
            close_tail.loc[entries],
            marker="^",
            color=PALETTE["amber"],
            edgecolor=PALETTE["bg_main"],
            s=46,
            zorder=5,
            label="Enter Long (0 -> 1)",
        )
    if len(exits) > 0:
        ax.scatter(
            exits,
            close_tail.loc[exits],
            marker="v",
            color=PALETTE["red"],
            edgecolor=PALETTE["bg_main"],
            s=46,
            zorder=5,
            label="Exit to Cash (1 -> 0)",
        )

    ax.set_ylim(y_low, y_high)
    _format_date_axis(ax)
    ax.set_ylabel("Close Price", color=PALETTE["muted"], fontsize=9.5)
    ax.set_title(
        f"Recent Out-of-Sample Signal Positioning (Last {len(tail_idx)} Trading Days)",
        color=PALETTE["white"],
        fontsize=11.8,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    leg = ax.legend(
        loc="upper left",
        ncol=4,
        frameon=True,
        facecolor=PALETTE["bg_main"],
        edgecolor=PALETTE["spine"],
        fontsize=8.4,
        labelcolor=PALETTE["white"],
    )
    leg.get_frame().set_alpha(0.9)

    fig.tight_layout()
    return fig
