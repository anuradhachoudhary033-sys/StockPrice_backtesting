"""
Automated pytest verification suite (`test_backtester.py`) covering report
integrity test cases TC-01 through TC-05.
"""

from __future__ import annotations

import numpy as np
import pytest

from engine import (
    CUSTOM_TICKER_OPTION,
    FEATURE_COLS,
    LISTED_COMPANIES,
    build_dataset,
    compute_features,
    fetch_twelvedata_prices,
    generate_live_signal,
    load_synthetic_data,
    load_yfinance_data,
    plot_equity_and_drawdown,
    run_full_pipeline,
    run_integrity_checks,
    run_walk_forward_cv,
    search_companies,
)

import matplotlib.pyplot as plt
import pandas as pd


@pytest.fixture(scope="module")
def synthetic_close():
    return load_synthetic_data(n=2500, seed=42)


@pytest.fixture(scope="module")
def benchmark_results(synthetic_close):
    return run_full_pipeline(close=synthetic_close)


def test_tc01_no_lookahead_in_features(synthetic_close):
    """
    TC-01: Alter prices strictly after index `t` and assert all 7 features
    at index `t` remain bit-for-bit identical.
    """
    orig_features = compute_features(synthetic_close)
    orig_dataset = build_dataset(synthetic_close)
    assert list(orig_features.columns) == FEATURE_COLS
    assert len(FEATURE_COLS) == 7

    for t in (75, 500, 1500):
        mutated_close = synthetic_close.copy()
        # Aggressively shock every future price strictly after index t
        mutated_close.iloc[t + 1 :] = mutated_close.iloc[t + 1 :] * 4.5 + 999.0

        mut_features = compute_features(mutated_close)
        mut_dataset = build_dataset(mutated_close)

        ts = synthetic_close.index[t]
        assert np.array_equal(
            orig_features.loc[ts, FEATURE_COLS].to_numpy(),
            mut_features.loc[ts, FEATURE_COLS].to_numpy(),
        ), f"Feature look-ahead detected in compute_features at index t={t} ({ts})"

        assert np.array_equal(
            orig_dataset.loc[ts, FEATURE_COLS].to_numpy(),
            mut_dataset.loc[ts, FEATURE_COLS].to_numpy(),
        ), f"Feature look-ahead detected in build_dataset at index t={t} ({ts})"


def test_tc02_chronological_split(synthetic_close):
    """
    TC-02: Assert every test index is strictly greater than `max(train_idx) + gap`
    for every fold.
    """
    df = build_dataset(synthetic_close)
    X = df[FEATURE_COLS]
    y = df["y"]

    for gap in (0, 1, 3, 5):
        wf = run_walk_forward_cv(X=X, y=y, n_splits=5, gap=gap, n_estimators=50)
        assert len(wf["splits"]) == 5
        for fold_idx, (train_idx, test_idx) in enumerate(wf["splits"], start=1):
            max_train = int(np.max(train_idx))
            assert np.all(test_idx > max_train + gap), (
                f"Fold {fold_idx} violated chronological purge gap={gap}: "
                f"min(test_idx)={np.min(test_idx)} vs max(train_idx)+gap={max_train + gap}"
            )


def test_tc03_binary_signals(benchmark_results):
    """
    TC-03: Assert out-of-sample predictions contain only `{0, 1}` with no NaNs.
    """
    oos_idx = benchmark_results["oos_index"]
    oos_pred = benchmark_results["pred"].loc[oos_idx]
    sig = benchmark_results["sig"]

    assert not oos_pred.isna().any(), "Out-of-sample predictions contain NaN values."
    assert not sig.isna().any(), "Signal series contains NaN values."
    assert set(oos_pred.unique().tolist()).issubset({0.0, 1.0, 0, 1})
    assert set(sig.unique().tolist()).issubset({0, 1})
    assert sig.dtype in (np.int64, np.int32, int)


def test_tc04_transaction_costs_on_change_only(benchmark_results):
    """
    TC-04: Assert transaction cost is non-zero strictly on days where position changes.
    """
    sig = benchmark_results["sig"]
    cost = benchmark_results["cost_series"]
    tc_rate = benchmark_results["params"]["transaction_cost"]

    prev_position = sig.shift(1, fill_value=0)
    position_changed = sig != prev_position

    assert np.all(cost[position_changed] > 0.0)
    assert np.allclose(cost[position_changed], tc_rate)
    assert np.all(cost[~position_changed] == 0.0)


def test_tc05_metrics_and_report_reproducibility(benchmark_results):
    """
    TC-05: Run default synthetic demo and verify exact sample counts, trade count,
    OOS date span, and benchmark precision/return figures.
    """
    assert benchmark_results["n_obs"] == 2450
    assert benchmark_results["oos_days"] == 2040
    assert benchmark_results["oos_start"] == "2015-10-06"
    assert benchmark_results["oos_end"] == "2023-07-31"
    assert benchmark_results["trades"] == 517

    assert benchmark_results["wf_precision_mean"] == pytest.approx(0.5072, abs=0.002)
    assert benchmark_results["leaky_precision_mean"] == pytest.approx(0.5206, abs=0.002)
    assert benchmark_results["ml_metrics"]["cum_return"] == pytest.approx(-0.2686, abs=0.002)
    assert benchmark_results["bh_metrics"]["cum_return"] == pytest.approx(0.4357, abs=0.002)

    # Verify UI integrity runner agrees across all 5 checks
    ui_checks = run_integrity_checks(active_res=benchmark_results)
    assert len(ui_checks) == 5
    assert all(item["passed"] for item in ui_checks)


def test_tc06_sma_crossover_benchmark_and_overlay(benchmark_results):
    """
    Verify the 10d/50d Moving Average Crossover benchmark uses strictly past-only
    SMA(10) > SMA(50) signals on the identical OOS span with identical 0.1%
    position-change transaction costs, and renders cleanly when toggled on/off.
    """
    oos_idx = benchmark_results["oos_index"]
    sma_sig = benchmark_results["sma_sig"]
    sma_cost = benchmark_results["sma_cost_series"]
    tc_rate = benchmark_results["params"]["transaction_cost"]

    assert sma_sig.index.equals(oos_idx)
    assert set(sma_sig.unique().tolist()).issubset({0, 1})

    expected_sig = (benchmark_results["dataset"].loc[oos_idx, "sma_ratio"] > 0.0).astype(int)
    assert np.array_equal(sma_sig.to_numpy(), expected_sig.to_numpy())

    prev_sma = sma_sig.shift(1, fill_value=0)
    sma_changed = sma_sig != prev_sma
    assert np.all(sma_cost[sma_changed] > 0.0)
    assert np.allclose(sma_cost[sma_changed], tc_rate)
    assert np.all(sma_cost[~sma_changed] == 0.0)

    fig_off = plot_equity_and_drawdown(benchmark_results, show_sma_crossover=False)
    labels_off = [t.get_text() for t in fig_off.axes[0].get_legend().get_texts()]
    assert not any("10d/50d SMA Crossover" in lbl for lbl in labels_off)
    plt.close(fig_off)

    fig_on = plot_equity_and_drawdown(benchmark_results, show_sma_crossover=True)
    labels_on = [t.get_text() for t in fig_on.axes[0].get_legend().get_texts()]
    assert any("10d/50d SMA Crossover" in lbl for lbl in labels_on)
    plt.close(fig_on)


def test_tc07_listed_companies_and_yfinance_loader(monkeypatch):
    """
    Verify the 11 listed companies catalog, timezone-naive normalization via
    `yf.Ticker(symbol).history(period=period)`, and < 200-row / invalid validation.
    """
    import yfinance as yf

    expected_keys = [
        "Reliance Industries (RELIANCE.NS)",
        "TCS (TCS.NS)",
        "Infosys (INFY.NS)",
        "HDFC Bank (HDFCBANK.NS)",
        "State Bank of India (SBIN.NS)",
        "NIFTY 50 Index (^NSEI)",
        "Apple Inc. (AAPL)",
        "Microsoft Corp. (MSFT)",
        "NVIDIA Corp. (NVDA)",
        "Alphabet Inc. (GOOGL)",
        "Tesla Inc. (TSLA)",
    ]
    assert list(LISTED_COMPANIES.keys()) == expected_keys
    assert CUSTOM_TICKER_OPTION == "Custom Ticker..."

    calls: list[tuple[str, str]] = []

    class DummyTicker:
        def __init__(self, symbol: str):
            self.symbol = symbol

        def history(self, period: str = "5y"):
            calls.append((self.symbol, period))
            if self.symbol == "INVALID_XYZ":
                return pd.DataFrame()
            if self.symbol == "SHORT_IPO":
                idx = pd.date_range("2025-01-01", periods=120, tz="Asia/Kolkata")
                return pd.DataFrame({"Close": np.linspace(100.0, 120.0, 120)}, index=idx)
            idx = pd.date_range("2020-01-01", periods=300, tz="Asia/Kolkata")
            vals = np.linspace(1000.0, 1450.0, 300)
            vals[10] = np.nan  # Ensure NaNs are dropped cleanly
            return pd.DataFrame({"Close": vals}, index=idx)

    monkeypatch.setattr(yf, "Ticker", DummyTicker)

    s = load_yfinance_data("reliance.ns", period="5y")
    assert calls[-1] == ("RELIANCE.NS", "5y")
    assert len(s) == 299
    assert s.index.tz is None
    assert not s.isna().any()

    with pytest.raises(ValueError, match="No market data"):
        load_yfinance_data("INVALID_XYZ", period="5y")

    with pytest.raises(ValueError, match="At least 200"):
        load_yfinance_data("SHORT_IPO", period="5y")


def test_tc08_generate_live_signal_zero_leakage(synthetic_close):
    """
    Verify `generate_live_signal` predicts on the final unlabelled bar without
    dropping it, trains strictly on completed past days, and returns all required fields.
    """
    live = generate_live_signal(synthetic_close)

    assert live["signal"] in {"BUY", "SELL / STAY IN CASH"}
    assert 50.0 <= live["confidence"] <= 100.0
    assert 0.0 <= live["prob_up"] <= 100.0
    assert live["latest_price"] == pytest.approx(float(synthetic_close.iloc[-1]))
    assert live["latest_date"] == synthetic_close.index[-1].strftime("%Y-%m-%d")
    assert live["train_days_used"] == 2450
    assert isinstance(live["as_of"], str) and len(live["as_of"]) > 0

    snap = live["feature_snapshot"]
    assert "14-Day RSI" in snap
    assert "10d vs 50d Trend" in snap
    assert "10-Day Volatility" in snap
    assert len(live["indicator_rows"]) == 7


def test_tc09_search_companies_and_twelvedata_loader(monkeypatch):
    """
    Verify `search_companies` filters to EQUITY/INDEX with shortname->longname
    fallback, and `fetch_twelvedata_prices` parses reverse-chronological daily
    bars into an ascending timezone-naive Close Series.
    """
    import requests
    import yfinance as yf

    class DummySearch:
        def __init__(self, query: str, max_results: int = 10):
            self.quotes = [
                {
                    "symbol": "INFY.NS",
                    "shortname": "Infosys Ltd",
                    "quoteType": "EQUITY",
                    "exchDisp": "NSE",
                },
                {
                    "symbol": "SOME_ETF",
                    "shortname": "Ignored ETF",
                    "quoteType": "ETF",
                    "exchDisp": "NYSE",
                },
                {
                    "symbol": "^NSEI",
                    "longname": "NIFTY 50",
                    "quoteType": "INDEX",
                    "exchange": "NSI",
                },
            ]

    monkeypatch.setattr(yf, "Search", DummySearch)
    hits = search_companies("Infosys", max_results=10)
    assert hits == [
        {"symbol": "INFY.NS", "shortname": "Infosys Ltd", "exchange": "NSE"},
        {"symbol": "^NSEI", "shortname": "NIFTY 50", "exchange": "NSE"},
    ]

    captured_params: dict = {}

    class DummyResponse:
        def raise_for_status(self):
            return None

        def json(self):
            # Reverse-chronological order, just like Twelve Data's live API
            dates = pd.bdate_range("2022-01-03", periods=260)[::-1]
            return {
                "status": "ok",
                "values": [
                    {"datetime": d.strftime("%Y-%m-%d"), "close": str(1500.0 + i)}
                    for i, d in enumerate(dates)
                ],
            }

    def dummy_get(url, params=None, timeout=15):
        assert url == "https://api.twelvedata.com/time_series"
        captured_params.update(params or {})
        return DummyResponse()

    monkeypatch.setattr(requests, "get", dummy_get)
    s = fetch_twelvedata_prices("INFY.NS", api_key="test_key_123", outputsize=2500)
    assert captured_params["symbol"] == "INFY"
    assert captured_params["exchange"] == "NSE"
    assert captured_params["interval"] == "1day"
    assert len(s) == 260
    assert s.index.is_monotonic_increasing
    assert s.index.tz is None
