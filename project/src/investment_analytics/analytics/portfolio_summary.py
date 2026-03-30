"""
Portfolio summary builder.

Produces a comprehensive one-line or multi-section summary of
portfolio performance, risk, and benchmark-relative metrics.
Used by reporting and dashboard modules.
"""

from __future__ import annotations

import pandas as pd

from investment_analytics.analytics.returns import (
    annualized_return,
    total_return,
    monthly_returns,
    calendar_year_returns,
)
from investment_analytics.analytics.risk import (
    annualized_volatility,
    sharpe_ratio,
    sortino_ratio,
    historical_var,
    historical_cvar,
    beta,
    tracking_error,
    information_ratio,
    alpha_jensen,
    downside_deviation,
)
from investment_analytics.analytics.drawdown import max_drawdown, max_drawdown_duration
from investment_analytics.core.constants import DEFAULT_RISK_FREE_RATE, TRADING_DAYS_PER_YEAR


def summarize_portfolio(
    returns: pd.Series,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    benchmark_returns: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute a full performance summary.

    Parameters
    ----------
    returns : pd.Series
        Daily portfolio return series, indexed by date.
    risk_free_rate : float
        Annualized risk-free rate.
    benchmark_returns : pd.Series, optional
        Benchmark daily returns for relative metrics.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame with all summary metrics.
    """
    returns = returns.fillna(0.0)

    summary = {
        "total_return": total_return(returns),
        "annualized_return": annualized_return(returns),
        "annualized_volatility": annualized_volatility(returns),
        "downside_deviation": downside_deviation(returns),
        "sharpe_ratio": sharpe_ratio(returns, risk_free_rate=risk_free_rate),
        "sortino_ratio": sortino_ratio(returns, risk_free_rate=risk_free_rate),
        "max_drawdown": max_drawdown(returns),
        "max_dd_duration_days": max_drawdown_duration(returns),
        "var_95": historical_var(returns, confidence=0.95),
        "cvar_95": historical_cvar(returns, confidence=0.95),
        "skewness": float(returns.skew()),
        "kurtosis": float(returns.kurtosis()),
        "best_day": float(returns.max()),
        "worst_day": float(returns.min()),
        "pct_positive_days": float((returns > 0).mean()),
        "num_observations": len(returns),
    }

    if benchmark_returns is not None:
        bm = benchmark_returns.reindex(returns.index).fillna(0.0)
        summary.update({
            "benchmark_total_return": total_return(bm),
            "benchmark_annualized_return": annualized_return(bm),
            "active_return": summary["annualized_return"] - annualized_return(bm),
            "beta": beta(returns, bm),
            "alpha_jensen": alpha_jensen(returns, bm, risk_free_rate=risk_free_rate),
            "tracking_error": tracking_error(returns, bm),
            "information_ratio": information_ratio(returns, bm),
        })

    return pd.DataFrame([summary])


def monthly_return_table(returns: pd.Series) -> pd.DataFrame:
    """Build a calendar heatmap-style table of monthly returns.

    Returns
    -------
    pd.DataFrame
        Index = year, columns = month name, values = monthly returns.
    """
    monthly = monthly_returns(returns)
    df = pd.DataFrame({
        "year": monthly.index.year,
        "month": monthly.index.month,
        "return": monthly.values,
    })
    pivot = df.pivot(index="year", columns="month", values="return")
    month_names = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
    }
    pivot = pivot.rename(columns=month_names)

    # Add annual column
    annual = calendar_year_returns(returns)
    annual_df = pd.Series(annual.values, index=annual.index.year, name="Year")
    pivot["Year"] = annual_df

    return pivot


def peer_comparison(
    portfolio_returns: pd.Series,
    peer_returns: dict[str, pd.Series],
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
) -> pd.DataFrame:
    """Compare portfolio against named peers on key metrics.

    Parameters
    ----------
    peer_returns : dict[str, pd.Series]
        Mapping of peer name → daily return series.
    """
    rows = []
    for name, ret in [("Portfolio", portfolio_returns)] + list(peer_returns.items()):
        ret = ret.fillna(0.0)
        rows.append({
            "name": name,
            "total_return": total_return(ret),
            "annualized_return": annualized_return(ret),
            "annualized_vol": annualized_volatility(ret),
            "sharpe": sharpe_ratio(ret, risk_free_rate=risk_free_rate),
            "max_drawdown": max_drawdown(ret),
        })
    return pd.DataFrame(rows)
