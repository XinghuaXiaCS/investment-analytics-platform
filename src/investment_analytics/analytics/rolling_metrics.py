"""
Rolling risk and return metrics for monitoring and reporting.

Provides time-varying views of portfolio and strategy metrics,
useful for dashboards and regime detection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from investment_analytics.core.constants import TRADING_DAYS_PER_YEAR


def rolling_sharpe(
    returns: pd.Series,
    window: int = 63,
    risk_free_rate: float = 0.03,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """Rolling annualized Sharpe ratio."""
    rf_daily = risk_free_rate / periods_per_year
    excess = returns - rf_daily

    def _sharpe(x):
        if x.std() == 0:
            return 0.0
        return x.mean() / x.std() * np.sqrt(periods_per_year)

    return excess.rolling(window, min_periods=window // 2).apply(_sharpe, raw=False)


def rolling_beta(
    returns: pd.Series,
    benchmark_returns: pd.Series,
    window: int = 63,
) -> pd.Series:
    """Rolling beta relative to benchmark."""
    aligned = pd.DataFrame({"port": returns, "bench": benchmark_returns}).dropna()

    def _beta(df):
        if df["bench"].std() == 0:
            return 0.0
        return df["port"].cov(df["bench"]) / df["bench"].var()

    result = aligned.rolling(window, min_periods=window // 2).apply(
        lambda x: np.nan, raw=True  # placeholder for structure
    )
    # Manual rolling beta calculation
    betas = []
    for i in range(len(aligned)):
        if i < window // 2:
            betas.append(np.nan)
            continue
        start = max(0, i - window + 1)
        sub = aligned.iloc[start : i + 1]
        var_b = sub["bench"].var()
        if var_b == 0:
            betas.append(0.0)
        else:
            betas.append(sub["port"].cov(sub["bench"]) / var_b)

    return pd.Series(betas, index=aligned.index, name="rolling_beta")


def rolling_drawdown(returns: pd.Series, window: int = 252) -> pd.Series:
    """Rolling max drawdown over a trailing window."""
    equity = (1 + returns.fillna(0.0)).cumprod()

    def _dd(w):
        peak = w.max()
        return w.iloc[-1] / peak - 1 if peak > 0 else 0.0

    return equity.rolling(window, min_periods=window // 2).apply(_dd, raw=False)


def rolling_tracking_error(
    returns: pd.Series,
    benchmark_returns: pd.Series,
    window: int = 63,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """Rolling annualized tracking error."""
    excess = returns - benchmark_returns.reindex(returns.index).fillna(0.0)
    return excess.rolling(window, min_periods=window // 2).std() * np.sqrt(periods_per_year)


def rolling_information_ratio(
    returns: pd.Series,
    benchmark_returns: pd.Series,
    window: int = 63,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """Rolling information ratio."""
    excess = returns - benchmark_returns.reindex(returns.index).fillna(0.0)

    def _ir(x):
        s = x.std()
        if s == 0:
            return 0.0
        return x.mean() / s * np.sqrt(periods_per_year)

    return excess.rolling(window, min_periods=window // 2).apply(_ir, raw=False)


def regime_indicator(
    returns: pd.Series,
    vol_window: int = 63,
    vol_threshold_high: float = 0.20,
    vol_threshold_low: float = 0.12,
) -> pd.Series:
    """Simple volatility-based regime classification.

    Labels each date as 'low_vol', 'normal', or 'high_vol' based
    on trailing annualized volatility.

    Returns
    -------
    pd.Series
        Categorical regime labels indexed by date.
    """
    ann_vol = returns.rolling(vol_window, min_periods=vol_window // 2).std() * np.sqrt(252)

    def _classify(v):
        if pd.isna(v):
            return "unknown"
        if v >= vol_threshold_high:
            return "high_vol"
        if v <= vol_threshold_low:
            return "low_vol"
        return "normal"

    return ann_vol.apply(_classify)
