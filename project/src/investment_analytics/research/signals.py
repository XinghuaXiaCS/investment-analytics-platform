"""
Systematic strategy signal generators.

Each signal function takes long-format price data and produces
a weight DataFrame. Signals are designed to be composable and
parameter-configurable for walk-forward optimisation.

All signals follow the convention:
    Input:  pd.DataFrame with columns (date, ticker, close)
    Output: pd.DataFrame with columns (date, ticker, weight)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from investment_analytics.core.constants import MIN_HISTORY_DAYS
from investment_analytics.core.utils import pivot_prices, wide_to_long


# ── Momentum ─────────────────────────────────────────────────────


def momentum_signal(
    price_df: pd.DataFrame,
    lookback: int = 126,
    skip: int = 21,
    top_n: int = 3,
    vol_adjust: bool = False,
) -> pd.DataFrame:
    """Cross-sectional momentum: go long the top N performers.

    Parameters
    ----------
    lookback : int
        Return calculation window in trading days.
    skip : int
        Recent days to skip (avoid short-term reversal).
    top_n : int
        Number of assets to hold.
    vol_adjust : bool
        If True, scale weights inversely by trailing volatility.
    """
    prices = pivot_prices(price_df)
    momentum = prices.shift(skip) / prices.shift(lookback + skip) - 1

    if vol_adjust:
        daily_ret = prices.pct_change()
        trailing_vol = daily_ret.rolling(lookback, min_periods=lookback // 2).std()
        # inverse vol weighting among selected assets
        inv_vol = 1.0 / trailing_vol.replace(0, np.nan)
    else:
        inv_vol = None

    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)

    for dt in prices.index:
        row = momentum.loc[dt].dropna()
        if len(row) < top_n:
            continue
        selected = row.nlargest(min(top_n, len(row))).index

        if vol_adjust and inv_vol is not None:
            vol_row = inv_vol.loc[dt, selected].dropna()
            if vol_row.sum() > 0:
                w = vol_row / vol_row.sum()
                weights.loc[dt, w.index] = w.values
                continue

        weights.loc[dt, selected] = 1.0 / len(selected)

    return wide_to_long(weights)


# ── Moving Average Crossover ─────────────────────────────────────


def moving_average_signal(
    price_df: pd.DataFrame,
    short_window: int = 20,
    long_window: int = 60,
    use_ema: bool = False,
) -> pd.DataFrame:
    """Trend-following signal based on moving average crossover.

    Long when short MA > long MA, flat otherwise.
    Equal weight across all assets where signal is positive.

    Parameters
    ----------
    use_ema : bool
        If True, use exponential moving averages instead of simple.
    """
    prices = pivot_prices(price_df)

    if use_ema:
        short_ma = prices.ewm(span=short_window, min_periods=short_window).mean()
        long_ma = prices.ewm(span=long_window, min_periods=long_window).mean()
    else:
        short_ma = prices.rolling(short_window, min_periods=short_window).mean()
        long_ma = prices.rolling(long_window, min_periods=long_window).mean()

    binary = (short_ma > long_ma).astype(float)
    row_sums = binary.sum(axis=1).replace(0.0, np.nan)
    weights = binary.div(row_sums, axis=0).fillna(0.0)
    return wide_to_long(weights)


# ── Mean Reversion ───────────────────────────────────────────────


def mean_reversion_signal(
    price_df: pd.DataFrame,
    window: int = 20,
    entry_z: float = 1.0,
    exit_z: float = 0.0,
) -> pd.DataFrame:
    """Mean reversion signal based on Bollinger Band z-scores.

    Goes long when z-score drops below -entry_z, short when above +entry_z.
    Exits when z-score crosses exit_z threshold.
    """
    prices = pivot_prices(price_df)
    rolling_mean = prices.rolling(window, min_periods=window).mean()
    rolling_std = prices.rolling(window, min_periods=window).std()
    z_scores = (prices - rolling_mean) / rolling_std.replace(0.0, np.nan)

    raw = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)

    # Stateful signal: maintain position until exit threshold
    for col in prices.columns:
        position = 0.0
        for i, dt in enumerate(prices.index):
            z = z_scores.loc[dt, col]
            if pd.isna(z):
                raw.loc[dt, col] = 0.0
                continue

            if position == 0:
                if z < -entry_z:
                    position = 1.0
                elif z > entry_z:
                    position = -1.0
            elif position > 0 and z >= exit_z:
                position = 0.0
            elif position < 0 and z <= -exit_z:
                position = 0.0

            raw.loc[dt, col] = position

    # Normalize to sum to 1 (long/short balanced)
    gross = raw.abs().sum(axis=1).replace(0.0, np.nan)
    weights = raw.div(gross, axis=0).fillna(0.0)
    return wide_to_long(weights)


# ── Risk Parity ──────────────────────────────────────────────────


def risk_parity_signal(
    price_df: pd.DataFrame,
    vol_window: int = 63,
    rebalance_freq: str = "monthly",
) -> pd.DataFrame:
    """Inverse volatility (naive risk parity) weighting.

    Each asset's weight is proportional to 1/σ, so all assets
    contribute roughly equally to total portfolio risk.
    """
    prices = pivot_prices(price_df)
    daily_ret = prices.pct_change()
    trailing_vol = daily_ret.rolling(vol_window, min_periods=vol_window // 2).std()
    inv_vol = 1.0 / trailing_vol.replace(0, np.nan)
    raw_weights = inv_vol.div(inv_vol.sum(axis=1), axis=0).fillna(0.0)

    # Apply rebalance frequency mask
    if rebalance_freq == "monthly":
        # Only rebalance on month-end dates
        is_rebal = raw_weights.index.to_series().dt.is_month_end
        mask = is_rebal | (raw_weights.index == raw_weights.index[0])
        weights = raw_weights.copy()
        last_weights = weights.iloc[0]
        for i, dt in enumerate(weights.index):
            if mask.iloc[i]:
                last_weights = weights.loc[dt]
            else:
                weights.loc[dt] = last_weights
    else:
        weights = raw_weights

    return wide_to_long(weights)


# ── Signal Combination ───────────────────────────────────────────


def combine_signals(
    signals: dict[str, pd.DataFrame],
    signal_weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Combine multiple signal DataFrames into a blended weight.

    Parameters
    ----------
    signals : dict[str, pd.DataFrame]
        Named signal weight DataFrames in long format.
    signal_weights : dict[str, float], optional
        Blend weights per signal. If None, equal weight.
    """
    if signal_weights is None:
        signal_weights = {name: 1.0 / len(signals) for name in signals}

    total_w = sum(signal_weights.values())
    norm_weights = {k: v / total_w for k, v in signal_weights.items()}

    combined = None
    for name, sig_df in signals.items():
        w = norm_weights.get(name, 0.0)
        sig_wide = sig_df.pivot(index="date", columns="ticker", values="weight").fillna(0.0) * w
        if combined is None:
            combined = sig_wide
        else:
            combined = combined.add(sig_wide, fill_value=0.0)

    if combined is None:
        return pd.DataFrame(columns=["date", "ticker", "weight"])

    return wide_to_long(combined)
