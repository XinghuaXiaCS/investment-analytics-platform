"""
Factor exposure and model analysis.

Provides tools for estimating factor exposures, running factor
regressions, and constructing simple factor portfolios from
asset-level characteristics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from investment_analytics.core.constants import TRADING_DAYS_PER_YEAR
from investment_analytics.core.utils import pivot_prices


def compute_factor_returns(price_df: pd.DataFrame) -> pd.DataFrame:
    """Construct simple long/short factor returns from price data.

    Factors constructed:
        - momentum_factor: top 30% minus bottom 30% by trailing 6-month return
        - value_proxy: bottom 30% minus top 30% by trailing 1-year return
          (poor-performing = 'cheap' proxy)
        - low_vol: bottom 30% minus top 30% by trailing volatility

    These are simplified factor portfolios for showcase purposes.
    In production, factors would come from a factor risk model vendor.
    """
    prices = pivot_prices(price_df)
    daily_ret = prices.pct_change().fillna(0.0)
    n_assets = prices.shape[1]
    tercile_n = max(1, n_assets // 3)

    # 6-month momentum
    mom_ret = prices / prices.shift(126) - 1

    # 1-year return (value proxy — low past return = 'cheap')
    yearly_ret = prices / prices.shift(252) - 1

    # Trailing volatility
    trailing_vol = daily_ret.rolling(63, min_periods=30).std()

    factors = pd.DataFrame(index=prices.index)

    for dt in prices.index:
        # Momentum factor
        mom = mom_ret.loc[dt].dropna().sort_values()
        if len(mom) >= 3:
            long_tickers = mom.nlargest(tercile_n).index
            short_tickers = mom.nsmallest(tercile_n).index
            factors.loc[dt, "momentum_factor"] = (
                daily_ret.loc[dt, long_tickers].mean() - daily_ret.loc[dt, short_tickers].mean()
            )

        # Value proxy
        val = yearly_ret.loc[dt].dropna().sort_values()
        if len(val) >= 3:
            long_tickers = val.nsmallest(tercile_n).index  # low past return = 'cheap'
            short_tickers = val.nlargest(tercile_n).index
            factors.loc[dt, "value_proxy"] = (
                daily_ret.loc[dt, long_tickers].mean() - daily_ret.loc[dt, short_tickers].mean()
            )

        # Low volatility factor
        vol = trailing_vol.loc[dt].dropna().sort_values()
        if len(vol) >= 3:
            long_tickers = vol.nsmallest(tercile_n).index
            short_tickers = vol.nlargest(tercile_n).index
            factors.loc[dt, "low_vol_factor"] = (
                daily_ret.loc[dt, long_tickers].mean() - daily_ret.loc[dt, short_tickers].mean()
            )

    return factors.fillna(0.0).astype(float)


def factor_exposure_timeseries(
    returns: pd.Series,
    factor_returns: pd.DataFrame,
    window: int = 63,
) -> pd.DataFrame:
    """Rolling factor betas (exposures) over time.

    Uses rolling OLS regression to estimate time-varying exposures.
    """
    factors = factor_returns.reindex(returns.index).fillna(0.0)
    exposures = pd.DataFrame(index=returns.index, columns=factors.columns, dtype=float)

    for i in range(window, len(returns)):
        y = returns.iloc[i - window : i].values
        X = factors.iloc[i - window : i].values
        X_with_const = np.column_stack([np.ones(window), X])
        try:
            betas = np.linalg.lstsq(X_with_const, y, rcond=None)[0]
            for j, col in enumerate(factors.columns):
                exposures.iloc[i, j] = betas[j + 1]
        except np.linalg.LinAlgError:
            pass

    return exposures.astype(float)


def factor_correlation_report(factor_returns: pd.DataFrame) -> pd.DataFrame:
    """Correlation matrix among factors with summary stats."""
    corr = factor_returns.corr()
    stats = pd.DataFrame({
        "mean_daily": factor_returns.mean(),
        "ann_return": factor_returns.mean() * TRADING_DAYS_PER_YEAR,
        "ann_vol": factor_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR),
        "sharpe": (factor_returns.mean() / factor_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
        if (factor_returns.std() > 0).all()
        else 0.0,
    })
    return stats
