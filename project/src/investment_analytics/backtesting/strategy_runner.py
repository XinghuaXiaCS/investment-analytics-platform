"""
Strategy runner.

Orchestrates signal generation and backtesting for a named strategy.
Serves as the main entry point for running systematic strategy evaluations.
"""

from __future__ import annotations

import logging

import pandas as pd

from investment_analytics.backtesting.engine import backtest_weight_strategy
from investment_analytics.core.constants import DEFAULT_EQUITY_COST_BPS, DEFAULT_SLIPPAGE_BPS
from investment_analytics.research.signals import (
    momentum_signal,
    moving_average_signal,
    mean_reversion_signal,
    risk_parity_signal,
    combine_signals,
)

logger = logging.getLogger(__name__)

STRATEGY_REGISTRY = {
    "momentum": momentum_signal,
    "moving_average": moving_average_signal,
    "ma": moving_average_signal,
    "mean_reversion": mean_reversion_signal,
    "mr": mean_reversion_signal,
    "risk_parity": risk_parity_signal,
    "rp": risk_parity_signal,
}


def run_strategy(
    price_df: pd.DataFrame,
    strategy: str = "momentum",
    transaction_cost_bps: float = DEFAULT_EQUITY_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    **kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate signals and run backtest for a named strategy.

    Parameters
    ----------
    price_df : pd.DataFrame
        Long-format price data.
    strategy : str
        Strategy name (must be in STRATEGY_REGISTRY).
    transaction_cost_bps : float
        One-way cost in bps.
    slippage_bps : float
        Slippage estimate in bps.
    **kwargs
        Strategy-specific parameters passed to the signal function.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (weight_df, backtest_results_df)
    """
    strategy_lower = strategy.lower()
    if strategy_lower not in STRATEGY_REGISTRY:
        available = sorted(STRATEGY_REGISTRY.keys())
        raise ValueError(
            f"Unknown strategy '{strategy}'. Available: {available}"
        )

    signal_func = STRATEGY_REGISTRY[strategy_lower]
    logger.info("Running strategy '%s' with params: %s", strategy, kwargs)

    weights = signal_func(price_df, **kwargs)
    results = backtest_weight_strategy(
        price_df=price_df,
        weight_df=weights,
        transaction_cost_bps=transaction_cost_bps,
        slippage_bps=slippage_bps,
    )
    results["strategy"] = strategy_lower

    logger.info(
        "Strategy '%s': final NAV=%.4f, total return=%.2f%%",
        strategy,
        results["nav"].iloc[-1],
        (results["nav"].iloc[-1] - 1) * 100,
    )
    return weights, results


def run_blended_strategy(
    price_df: pd.DataFrame,
    strategies: dict[str, dict],
    blend_weights: dict[str, float] | None = None,
    **backtest_kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run multiple strategies and blend their weights.

    Parameters
    ----------
    strategies : dict[str, dict]
        Mapping of strategy name → strategy-specific kwargs.
        e.g. {"momentum": {"lookback": 126}, "risk_parity": {"vol_window": 63}}
    blend_weights : dict[str, float], optional
        Blend allocation per strategy. If None, equal weight.
    """
    signal_frames = {}
    for name, params in strategies.items():
        signal_func = STRATEGY_REGISTRY.get(name.lower())
        if signal_func is None:
            logger.warning("Skipping unknown strategy: %s", name)
            continue
        signal_frames[name] = signal_func(price_df, **params)

    blended = combine_signals(signal_frames, blend_weights)
    results = backtest_weight_strategy(price_df, blended, **backtest_kwargs)
    results["strategy"] = "blended"

    return blended, results


def run_parameter_sweep(
    price_df: pd.DataFrame,
    strategy: str,
    param_name: str,
    param_values: list,
    **fixed_kwargs,
) -> pd.DataFrame:
    """Sweep a single parameter and collect summary metrics.

    Useful for understanding parameter sensitivity.
    """
    from investment_analytics.backtesting.performance import summarize_backtest

    rows = []
    for val in param_values:
        kwargs = {**fixed_kwargs, param_name: val}
        try:
            _, results = run_strategy(price_df, strategy=strategy, **kwargs)
            summary = summarize_backtest(results).iloc[0].to_dict()
            summary["param_name"] = param_name
            summary["param_value"] = val
            rows.append(summary)
        except Exception as e:
            logger.warning("Sweep failed for %s=%s: %s", param_name, val, e)

    return pd.DataFrame(rows)
