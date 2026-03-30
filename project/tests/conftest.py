"""
Shared test fixtures for the investment analytics test suite.

Provides reusable DataFrames and mock data used across multiple
test modules. Fixtures use deterministic data to ensure reproducibility.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture
def sample_price_df() -> pd.DataFrame:
    """Multi-asset daily price data for testing."""
    np.random.seed(42)
    dates = pd.bdate_range("2022-01-03", periods=504)
    tickers = ["SPY", "AGG", "GLD"]
    frames = []
    for i, ticker in enumerate(tickers):
        rng = np.random.RandomState(42 + i)
        returns = rng.normal(0.0003, 0.01, len(dates))
        prices = 100.0 * np.exp(np.cumsum(returns))
        frames.append(pd.DataFrame({
            "date": dates,
            "ticker": ticker,
            "close": np.round(prices, 4),
        }))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def sample_returns() -> pd.Series:
    """Daily portfolio return series for testing."""
    np.random.seed(42)
    dates = pd.bdate_range("2022-01-03", periods=504)
    returns = np.random.normal(0.0003, 0.01, len(dates))
    return pd.Series(returns, index=dates, name="portfolio")


@pytest.fixture
def sample_benchmark_returns() -> pd.Series:
    """Benchmark return series for testing."""
    np.random.seed(99)
    dates = pd.bdate_range("2022-01-03", periods=504)
    returns = np.random.normal(0.0002, 0.012, len(dates))
    return pd.Series(returns, index=dates, name="benchmark")


@pytest.fixture
def sample_return_matrix() -> pd.DataFrame:
    """Wide-format return matrix (date × ticker)."""
    np.random.seed(42)
    dates = pd.bdate_range("2022-01-03", periods=252)
    data = {}
    for i, ticker in enumerate(["SPY", "AGG", "GLD"]):
        rng = np.random.RandomState(42 + i)
        data[ticker] = rng.normal(0.0003, 0.01, len(dates))
    return pd.DataFrame(data, index=dates)


@pytest.fixture
def sample_weight_df(sample_price_df) -> pd.DataFrame:
    """Equal weight schedule matching sample_price_df dates."""
    tickers = sample_price_df["ticker"].unique()
    dates = sample_price_df["date"].unique()
    n = len(tickers)
    frames = []
    for ticker in tickers:
        frames.append(pd.DataFrame({
            "date": dates,
            "ticker": ticker,
            "weight": 1.0 / n,
        }))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def sample_holdings() -> pd.DataFrame:
    """Mock portfolio holdings."""
    return pd.DataFrame({
        "ticker": ["SPY", "AGG", "GLD"],
        "quantity": [100.0, 200.0, 50.0],
        "asset_class": ["US Equity", "US Fixed Income", "Commodities"],
        "currency": ["USD", "USD", "USD"],
    })


@pytest.fixture
def tmp_config(tmp_path) -> Path:
    """Create a temporary config file for workflow tests."""
    config = {
        "data": {
            "source": "mock",
            "tickers": ["SPY", "AGG", "GLD"],
            "start_date": "2022-01-01",
            "end_date": "2023-12-31",
        },
        "portfolio": {
            "benchmark": "SPY",
            "risk_free_rate": 0.03,
        },
        "backtest": {
            "transaction_cost_bps": 5,
            "strategies": ["momentum", "moving_average"],
        },
        "reporting": {
            "report_title": "Test Report",
        },
    }
    import yaml
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.dump(config), encoding="utf-8")
    return config_path
