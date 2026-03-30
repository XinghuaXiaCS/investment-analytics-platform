"""
Dashboard data provider.

Loads pre-computed outputs for the Streamlit dashboard. Decouples
the dashboard from the computation pipeline so it can start instantly
from cached results.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_EXPORT_DIR = Path("data/exports")


def load_portfolio_summary(export_dir: Path = DEFAULT_EXPORT_DIR) -> pd.DataFrame:
    """Load the latest portfolio summary."""
    path = export_dir / "portfolio_summary.csv"
    if not path.exists():
        raise FileNotFoundError(f"Portfolio summary not found at {path}. Run the workflow first.")
    return pd.read_csv(path)


def load_backtest_results(export_dir: Path = DEFAULT_EXPORT_DIR) -> pd.DataFrame:
    """Load the consolidated backtest comparison summary."""
    path = export_dir / "backtest_summary.csv"
    if not path.exists():
        raise FileNotFoundError(f"Backtest summary not found at {path}. Run the workflow first.")
    return pd.read_csv(path)


def load_strategy_timeseries(
    strategy: str,
    export_dir: Path = DEFAULT_EXPORT_DIR,
) -> pd.DataFrame:
    """Load the daily backtest results for a specific strategy."""
    path = export_dir / f"{strategy}_backtest_results.csv"
    if not path.exists():
        raise FileNotFoundError(f"Strategy results not found at {path}.")
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def load_weights(
    strategy: str,
    export_dir: Path = DEFAULT_EXPORT_DIR,
) -> pd.DataFrame:
    """Load the weight schedule for a specific strategy."""
    path = export_dir / f"{strategy}_weights.csv"
    if not path.exists():
        raise FileNotFoundError(f"Strategy weights not found at {path}.")
    return pd.read_csv(path, parse_dates=["date"])


def load_price_data(export_dir: Path = DEFAULT_EXPORT_DIR) -> pd.DataFrame:
    """Load processed price data."""
    path = export_dir / "processed_prices.csv"
    if not path.exists():
        raise FileNotFoundError(f"Price data not found at {path}.")
    return pd.read_csv(path, parse_dates=["date"])


def load_allocation(export_dir: Path = DEFAULT_EXPORT_DIR) -> pd.DataFrame:
    """Load asset class allocation."""
    path = export_dir / "allocation.csv"
    if not path.exists():
        return pd.DataFrame(columns=["asset_class", "weight", "count"])
    return pd.read_csv(path)


def get_available_strategies(export_dir: Path = DEFAULT_EXPORT_DIR) -> list[str]:
    """List strategies that have backtest results available."""
    files = list(export_dir.glob("*_backtest_results.csv"))
    return sorted(f.stem.replace("_backtest_results", "") for f in files)
