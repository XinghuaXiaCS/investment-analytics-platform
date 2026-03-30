"""
Strategy evaluation and walk-forward testing.

Provides tools for assessing signal quality, parameter robustness,
and out-of-sample performance through walk-forward validation.
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np
import pandas as pd

from investment_analytics.analytics.risk import sharpe_ratio, annualized_volatility
from investment_analytics.analytics.drawdown import max_drawdown
from investment_analytics.analytics.returns import total_return, annualized_return
from investment_analytics.core.constants import TRADING_DAYS_PER_YEAR

logger = logging.getLogger(__name__)


def hit_rate(predicted: pd.Series, actual: pd.Series) -> float:
    """Fraction of correct directional predictions."""
    if len(predicted) == 0:
        return 0.0
    return float(((predicted > 0) == (actual > 0)).mean())


def profit_factor(returns: pd.Series) -> float:
    """Ratio of gross profits to gross losses."""
    gains = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return float(gains / losses)


def win_loss_ratio(returns: pd.Series) -> float:
    """Average winning trade / average losing trade."""
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    if len(losses) == 0 or len(wins) == 0:
        return 0.0
    return float(wins.mean() / abs(losses.mean()))


def signal_decay(
    signal: pd.Series,
    forward_returns: pd.Series,
    max_lag: int = 20,
) -> pd.DataFrame:
    """Measure information coefficient (IC) decay over forward horizons.

    Returns a DataFrame showing IC at each lag from 1 to max_lag days.
    """
    results = []
    for lag in range(1, max_lag + 1):
        fwd = forward_returns.shift(-lag)
        aligned = pd.DataFrame({"signal": signal, "fwd_return": fwd}).dropna()
        if len(aligned) < 20:
            ic = np.nan
        else:
            ic = aligned["signal"].corr(aligned["fwd_return"])
        results.append({"lag_days": lag, "ic": ic})
    return pd.DataFrame(results)


def turnover_analysis(weights_df: pd.DataFrame) -> pd.DataFrame:
    """Compute turnover metrics from a weight time series.

    Parameters
    ----------
    weights_df : pd.DataFrame
        Long format with date, ticker, weight columns.
    """
    wide = weights_df.pivot(index="date", columns="ticker", values="weight").fillna(0.0)
    changes = wide.diff().abs()
    daily_turnover = changes.sum(axis=1)

    return pd.DataFrame({
        "date": wide.index,
        "daily_turnover": daily_turnover.values,
        "cumulative_turnover": daily_turnover.cumsum().values,
    })


def walk_forward_test(
    price_df: pd.DataFrame,
    signal_func: Callable,
    backtest_func: Callable,
    train_window: int = 504,
    test_window: int = 126,
    step_size: int = 63,
    **signal_kwargs,
) -> pd.DataFrame:
    """Walk-forward out-of-sample evaluation.

    Splits data into expanding or rolling train/test windows,
    generates signals on train data, and evaluates on test data.

    Parameters
    ----------
    signal_func : Callable
        Takes price_df → weight_df.
    backtest_func : Callable
        Takes (price_df, weight_df) → backtest_results_df.
    train_window : int
        Number of trading days for training.
    test_window : int
        Number of trading days for testing.
    step_size : int
        Step forward between windows (in trading days).

    Returns
    -------
    pd.DataFrame
        Out-of-sample results for each fold with performance metrics.
    """
    dates = sorted(price_df["date"].unique())
    n_dates = len(dates)
    fold_results = []

    fold_num = 0
    start = 0

    while start + train_window + test_window <= n_dates:
        train_end = start + train_window
        test_end = min(train_end + test_window, n_dates)

        train_dates = dates[start:train_end]
        test_dates = dates[train_end:test_end]

        train_data = price_df[price_df["date"].isin(train_dates)]
        test_data = price_df[price_df["date"].isin(test_dates)]

        # Generate signals from training data
        weights = signal_func(train_data, **signal_kwargs)

        # Evaluate on test data
        # Extend last training weights to test period
        last_weights = weights[weights["date"] == weights["date"].max()].copy()
        test_weight_frames = []
        for d in test_dates:
            frame = last_weights.copy()
            frame["date"] = d
            test_weight_frames.append(frame)
        test_weights = pd.concat(test_weight_frames, ignore_index=True)

        try:
            results = backtest_func(test_data, test_weights)
            ret_series = results["strategy_return"].fillna(0.0)
            fold_results.append({
                "fold": fold_num,
                "train_start": train_dates[0],
                "train_end": train_dates[-1],
                "test_start": test_dates[0],
                "test_end": test_dates[-1],
                "total_return": total_return(ret_series),
                "annualized_return": annualized_return(ret_series),
                "volatility": annualized_volatility(ret_series),
                "sharpe": sharpe_ratio(ret_series, risk_free_rate=0.03),
                "max_drawdown": max_drawdown(ret_series),
                "n_days": len(test_dates),
            })
        except Exception as e:
            logger.warning("Walk-forward fold %d failed: %s", fold_num, e)

        fold_num += 1
        start += step_size

    return pd.DataFrame(fold_results)
