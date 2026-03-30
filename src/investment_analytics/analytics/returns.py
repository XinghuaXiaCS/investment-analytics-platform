"""
Return calculation engine.

Computes simple, log, cumulative, and excess returns from price data.
Supports both long-format (date, ticker, close) and wide-format
(date × ticker) inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from investment_analytics.core.constants import TRADING_DAYS_PER_YEAR


def compute_returns(price_df: pd.DataFrame, method: str = "simple") -> pd.DataFrame:
    """Compute daily returns from long-format price data.

    Parameters
    ----------
    price_df : pd.DataFrame
        Columns: date, ticker, close.
    method : str
        ``"simple"`` for arithmetic returns, ``"log"`` for log returns.

    Returns
    -------
    pd.DataFrame
        Original columns plus a ``return`` column.
    """
    out = price_df.sort_values(["ticker", "date"]).copy()
    if method == "log":
        out["return"] = out.groupby("ticker")["close"].transform(
            lambda s: np.log(s / s.shift(1))
        )
    else:
        out["return"] = out.groupby("ticker")["close"].pct_change()
    out["return"] = out["return"].fillna(0.0)
    return out


def cumulative_returns(returns: pd.Series) -> pd.Series:
    """Compute cumulative wealth index (1 + r).cumprod()."""
    return (1.0 + returns.fillna(0.0)).cumprod()


def total_return(returns: pd.Series) -> float:
    """Total compounded return over the full period."""
    return float((1.0 + returns.fillna(0.0)).prod() - 1.0)


def annualized_return(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Annualized geometric return."""
    n = len(returns)
    if n == 0:
        return 0.0
    cum = (1.0 + returns.fillna(0.0)).prod()
    if cum <= 0:
        return -1.0
    years = n / periods_per_year
    return float(cum ** (1.0 / years) - 1.0)


def rolling_returns(returns: pd.Series, window: int = 21) -> pd.Series:
    """Rolling compounded return over a window."""
    return (1.0 + returns.fillna(0.0)).rolling(window).apply(np.prod, raw=True) - 1.0


def excess_returns(
    returns: pd.Series,
    benchmark_returns: pd.Series,
) -> pd.Series:
    """Arithmetic excess (active) returns versus benchmark."""
    bm = benchmark_returns.reindex(returns.index).fillna(0.0)
    return returns - bm


def compute_return_matrix(price_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot long-format returns into a wide matrix (date × ticker)."""
    ret_df = compute_returns(price_df)
    return ret_df.pivot(index="date", columns="ticker", values="return").fillna(0.0)


def monthly_returns(daily_returns: pd.Series) -> pd.Series:
    """Aggregate daily returns to monthly compounded returns."""
    monthly = (1.0 + daily_returns.fillna(0.0)).resample("ME").prod() - 1.0
    return monthly


def calendar_year_returns(daily_returns: pd.Series) -> pd.Series:
    """Aggregate daily returns to calendar year compounded returns."""
    annual = (1.0 + daily_returns.fillna(0.0)).resample("YE").prod() - 1.0
    return annual
