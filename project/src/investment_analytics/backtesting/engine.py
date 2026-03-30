"""
Backtesting engine.

Simulates portfolio returns from a weight schedule and price data,
accounting for transaction costs, slippage, and rebalancing rules.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from investment_analytics.core.constants import (
    DEFAULT_EQUITY_COST_BPS,
    DEFAULT_SLIPPAGE_BPS,
)
from investment_analytics.core.utils import pivot_prices

logger = logging.getLogger(__name__)


def backtest_weight_strategy(
    price_df: pd.DataFrame,
    weight_df: pd.DataFrame,
    transaction_cost_bps: float = DEFAULT_EQUITY_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    max_position_size: float | None = None,
) -> pd.DataFrame:
    """Run a backtest from price data and a weight schedule.

    Parameters
    ----------
    price_df : pd.DataFrame
        Long-format prices (date, ticker, close).
    weight_df : pd.DataFrame
        Long-format target weights (date, ticker, weight).
    transaction_cost_bps : float
        One-way transaction cost in basis points.
    slippage_bps : float
        Market impact / slippage estimate in basis points.
    max_position_size : float, optional
        If set, cap any single position at this weight.

    Returns
    -------
    pd.DataFrame
        Columns: date, gross_return, turnover, cost, strategy_return, nav.
    """
    prices = pivot_prices(price_df)
    asset_returns = prices.pct_change().fillna(0.0)

    # Pivot weights and align to asset returns
    weights = (
        weight_df.copy()
        .assign(date=lambda df: pd.to_datetime(df["date"]))
        .pivot(index="date", columns="ticker", values="weight")
        .reindex(asset_returns.index)
        .reindex(columns=asset_returns.columns)
        .ffill()
        .fillna(0.0)
    )

    # Apply position size limits
    if max_position_size is not None:
        weights = weights.clip(-max_position_size, max_position_size)
        # Renormalize
        row_sums = weights.abs().sum(axis=1).replace(0, 1.0)
        weights = weights.div(row_sums, axis=0)

    # Shift weights by one day: today's weights determine tomorrow's returns
    shifted_weights = weights.shift(1).fillna(0.0)

    # Calculate returns
    gross_returns = (shifted_weights * asset_returns).sum(axis=1)

    # Turnover: sum of absolute weight changes
    turnover = weights.diff().abs().sum(axis=1)
    # First day: entering all positions
    turnover.iloc[0] = weights.iloc[0].abs().sum()

    # Transaction costs: turnover × (cost + slippage)
    total_cost_rate = (transaction_cost_bps + slippage_bps) / 10_000.0
    costs = turnover * total_cost_rate

    strategy_returns = gross_returns - costs
    nav = (1.0 + strategy_returns).cumprod()

    result = pd.DataFrame({
        "date": asset_returns.index,
        "gross_return": gross_returns.values,
        "turnover": turnover.values,
        "cost": costs.values,
        "strategy_return": strategy_returns.values,
        "nav": nav.values,
    })

    logger.info(
        "Backtest: %d days, final NAV=%.4f, total turnover=%.1f, total cost=%.4f",
        len(result),
        nav.iloc[-1],
        turnover.sum(),
        costs.sum(),
    )
    return result


def backtest_with_leverage(
    price_df: pd.DataFrame,
    weight_df: pd.DataFrame,
    leverage: float = 1.0,
    financing_rate: float = 0.04,
    **kwargs,
) -> pd.DataFrame:
    """Backtest with leverage and financing costs.

    Parameters
    ----------
    leverage : float
        Target gross leverage (e.g. 1.5 = 150%).
    financing_rate : float
        Annualized borrowing cost for the leveraged portion.
    """
    # Scale weights by leverage
    scaled = weight_df.copy()
    scaled["weight"] = scaled["weight"] * leverage

    result = backtest_weight_strategy(price_df, scaled, **kwargs)

    # Subtract financing cost for the leveraged portion
    if leverage > 1.0:
        daily_financing = (leverage - 1.0) * financing_rate / 252.0
        result["financing_cost"] = daily_financing
        result["strategy_return"] = result["strategy_return"] - daily_financing
        result["nav"] = (1.0 + result["strategy_return"]).cumprod()

    return result


def compute_portfolio_returns_from_weights(
    returns_matrix: pd.DataFrame,
    weights: pd.Series,
) -> pd.Series:
    """Compute portfolio returns from a static weight vector.

    Parameters
    ----------
    returns_matrix : pd.DataFrame
        Wide-format (date × ticker) return matrix.
    weights : pd.Series
        Static weights indexed by ticker.
    """
    aligned_w = weights.reindex(returns_matrix.columns).fillna(0.0)
    return returns_matrix.dot(aligned_w)
