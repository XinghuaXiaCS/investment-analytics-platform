"""
Risk analytics module.

Provides standard portfolio and asset-level risk metrics used in
investment management: volatility, VaR, CVaR, beta, tracking error,
information ratio, and correlation analysis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from investment_analytics.core.constants import (
    DEFAULT_CONFIDENCE_LEVEL,
    DEFAULT_RISK_FREE_RATE,
    TRADING_DAYS_PER_YEAR,
)


# ── Volatility ───────────────────────────────────────────────────


def annualized_volatility(
    returns: pd.Series,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Annualized standard deviation of returns."""
    if len(returns) < 2:
        return 0.0
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def rolling_volatility(
    returns: pd.Series,
    window: int = 63,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """Rolling annualized volatility."""
    return returns.rolling(window, min_periods=max(window // 2, 2)).std() * np.sqrt(periods_per_year)


def downside_deviation(
    returns: pd.Series,
    threshold: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Annualized downside deviation (semi-deviation below threshold)."""
    diff = returns - threshold
    neg = diff[diff < 0]
    if len(neg) < 2:
        return 0.0
    return float(np.sqrt((neg**2).mean()) * np.sqrt(periods_per_year))


# ── Sharpe and Sortino ───────────────────────────────────────────


def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Annualized Sharpe ratio."""
    if len(returns) < 2:
        return 0.0
    rf_daily = risk_free_rate / periods_per_year
    excess = returns - rf_daily
    std = excess.std(ddof=1)
    if std < 1e-12:
        return 0.0
    return float(excess.mean() / std * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Annualized Sortino ratio using downside deviation."""
    rf_daily = risk_free_rate / periods_per_year
    excess = returns - rf_daily
    dd = downside_deviation(returns, threshold=rf_daily, periods_per_year=periods_per_year)
    if dd == 0:
        return 0.0
    ann_excess = float(excess.mean() * periods_per_year)
    return ann_excess / dd


def calmar_ratio(
    returns: pd.Series,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Calmar ratio: annualized return / abs(max drawdown)."""
    from investment_analytics.analytics.drawdown import max_drawdown

    ann_ret = float(
        ((1 + returns.fillna(0)).prod()) ** (periods_per_year / max(len(returns), 1)) - 1
    )
    mdd = abs(max_drawdown(returns))
    if mdd == 0:
        return 0.0
    return ann_ret / mdd


# ── Value at Risk ────────────────────────────────────────────────


def historical_var(
    returns: pd.Series,
    confidence: float = DEFAULT_CONFIDENCE_LEVEL,
) -> float:
    """Historical Value-at-Risk at the given confidence level.

    Returns a negative number representing the loss threshold.
    """
    if len(returns) == 0:
        return 0.0
    return float(np.percentile(returns.dropna(), (1 - confidence) * 100))


def historical_cvar(
    returns: pd.Series,
    confidence: float = DEFAULT_CONFIDENCE_LEVEL,
) -> float:
    """Conditional VaR (Expected Shortfall) — average loss beyond VaR."""
    if len(returns) == 0:
        return 0.0
    var = historical_var(returns, confidence)
    tail = returns[returns <= var]
    if len(tail) == 0:
        return var
    return float(tail.mean())


def parametric_var(
    returns: pd.Series,
    confidence: float = DEFAULT_CONFIDENCE_LEVEL,
) -> float:
    """Parametric (Gaussian) VaR."""
    from scipy.stats import norm

    if len(returns) < 2:
        return 0.0
    mu = returns.mean()
    sigma = returns.std(ddof=1)
    z = norm.ppf(1 - confidence)
    return float(mu + z * sigma)


# ── Beta and Tracking ────────────────────────────────────────────


def beta(
    returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float:
    """Portfolio beta relative to a benchmark."""
    aligned = pd.DataFrame({"port": returns, "bench": benchmark_returns}).dropna()
    if len(aligned) < 2:
        return 1.0
    cov = aligned["port"].cov(aligned["bench"])
    var_b = aligned["bench"].var(ddof=1)
    if var_b == 0:
        return 0.0
    return float(cov / var_b)


def alpha_jensen(
    returns: pd.Series,
    benchmark_returns: pd.Series,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Jensen's alpha: annualized excess return unexplained by beta."""
    rf_daily = risk_free_rate / periods_per_year
    b = beta(returns, benchmark_returns)
    port_excess = (returns - rf_daily).mean() * periods_per_year
    bench_excess = (benchmark_returns.reindex(returns.index).fillna(0) - rf_daily).mean() * periods_per_year
    return float(port_excess - b * bench_excess)


def tracking_error(
    returns: pd.Series,
    benchmark_returns: pd.Series,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Annualized tracking error (std of excess returns)."""
    excess = returns - benchmark_returns.reindex(returns.index).fillna(0.0)
    if len(excess) < 2:
        return 0.0
    return float(excess.std(ddof=1) * np.sqrt(periods_per_year))


def information_ratio(
    returns: pd.Series,
    benchmark_returns: pd.Series,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Information ratio: annualized active return / tracking error."""
    te = tracking_error(returns, benchmark_returns, periods_per_year)
    if te == 0:
        return 0.0
    active = (returns - benchmark_returns.reindex(returns.index).fillna(0.0)).mean() * periods_per_year
    return float(active / te)


# ── Correlation Analysis ─────────────────────────────────────────


def correlation_matrix(return_matrix: pd.DataFrame) -> pd.DataFrame:
    """Pairwise correlation matrix of asset returns."""
    return return_matrix.corr()


def rolling_correlation(
    series_a: pd.Series,
    series_b: pd.Series,
    window: int = 63,
) -> pd.Series:
    """Rolling pairwise correlation between two return series."""
    return series_a.rolling(window, min_periods=window // 2).corr(series_b)


def covariance_matrix(
    return_matrix: pd.DataFrame,
    annualize: bool = True,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """Covariance matrix, optionally annualized."""
    cov = return_matrix.cov()
    if annualize:
        cov = cov * periods_per_year
    return cov
