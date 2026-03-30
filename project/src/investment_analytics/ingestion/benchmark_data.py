"""
Benchmark data provider.

Extracts benchmark return series from the same price dataset.
In a production system this would pull from a separate benchmark index source.
"""

from __future__ import annotations

import pandas as pd

from investment_analytics.analytics.returns import compute_returns


def extract_benchmark_returns(
    price_df: pd.DataFrame,
    benchmark_ticker: str = "SPY",
) -> pd.Series:
    """Extract daily return series for a benchmark ticker.

    Parameters
    ----------
    price_df : pd.DataFrame
        Full price dataset (long format).
    benchmark_ticker : str
        Ticker symbol to use as benchmark.

    Returns
    -------
    pd.Series
        Indexed by date, containing daily returns.
    """
    bm = price_df[price_df["ticker"] == benchmark_ticker.upper()].copy()
    if bm.empty:
        raise ValueError(f"Benchmark ticker '{benchmark_ticker}' not found in price data.")
    bm = bm.sort_values("date").set_index("date")
    returns = bm["close"].pct_change().fillna(0.0)
    returns.name = benchmark_ticker
    return returns


def compute_excess_returns(
    returns: pd.Series,
    benchmark_returns: pd.Series,
) -> pd.Series:
    """Compute active (excess) returns vs benchmark."""
    aligned_bm = benchmark_returns.reindex(returns.index).fillna(0.0)
    excess = returns - aligned_bm
    excess.name = "excess_return"
    return excess
