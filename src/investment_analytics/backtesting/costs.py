"""
Transaction cost models.

Provides various cost estimation approaches from simple flat-fee
to market-impact models used in institutional settings.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from investment_analytics.core.constants import (
    ASSET_CLASS_MAP,
    DEFAULT_EQUITY_COST_BPS,
    DEFAULT_BOND_COST_BPS,
    DEFAULT_COMMODITY_COST_BPS,
    DEFAULT_SLIPPAGE_BPS,
)


def flat_cost(turnover: float, cost_bps: float = DEFAULT_EQUITY_COST_BPS) -> float:
    """Simple flat basis-point cost model."""
    return turnover * cost_bps / 10_000.0


def asset_class_cost(
    turnover_by_ticker: pd.Series,
    ticker_col: str = "ticker",
) -> float:
    """Asset-class-aware transaction cost.

    Applies different cost rates depending on whether the asset
    is equity, fixed income, or commodity.
    """
    total_cost = 0.0
    for ticker, to in turnover_by_ticker.items():
        ac = ASSET_CLASS_MAP.get(ticker, "Other")
        if "Fixed Income" in ac or "Credit" in ac:
            rate = DEFAULT_BOND_COST_BPS
        elif "Commodities" in ac:
            rate = DEFAULT_COMMODITY_COST_BPS
        else:
            rate = DEFAULT_EQUITY_COST_BPS
        total_cost += to * (rate + DEFAULT_SLIPPAGE_BPS) / 10_000.0
    return total_cost


def square_root_impact(
    trade_value: float,
    adv: float,
    sigma: float,
    impact_coeff: float = 0.1,
) -> float:
    """Square-root market impact model.

    Impact = impact_coeff * sigma * sqrt(trade_value / ADV)

    Parameters
    ----------
    trade_value : float
        Dollar value of the trade.
    adv : float
        Average daily volume in dollars.
    sigma : float
        Daily volatility of the asset.
    impact_coeff : float
        Calibrated impact coefficient (typical: 0.05–0.15).
    """
    if adv <= 0 or trade_value <= 0:
        return 0.0
    participation = trade_value / adv
    return impact_coeff * sigma * np.sqrt(participation)


def estimate_total_cost(
    weight_changes: pd.Series,
    prices: pd.Series,
    volumes: pd.Series | None = None,
    portfolio_value: float = 10_000_000.0,
) -> pd.DataFrame:
    """Estimate total execution cost for a rebalance.

    Returns per-asset cost breakdown.
    """
    records = []
    for ticker in weight_changes.index:
        dw = abs(weight_changes.get(ticker, 0.0))
        trade_value = dw * portfolio_value
        price = prices.get(ticker, 100.0)

        # Flat component
        ac = ASSET_CLASS_MAP.get(ticker, "Other")
        if "Fixed Income" in ac or "Credit" in ac:
            flat_bps = DEFAULT_BOND_COST_BPS
        elif "Commodities" in ac:
            flat_bps = DEFAULT_COMMODITY_COST_BPS
        else:
            flat_bps = DEFAULT_EQUITY_COST_BPS

        flat = trade_value * (flat_bps + DEFAULT_SLIPPAGE_BPS) / 10_000.0

        records.append({
            "ticker": ticker,
            "weight_change": dw,
            "trade_value": trade_value,
            "flat_cost": flat,
            "total_cost": flat,
        })

    return pd.DataFrame(records)
