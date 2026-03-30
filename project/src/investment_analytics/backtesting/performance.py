"""
Backtest performance summariser.

Produces a standard set of performance metrics from backtest results
for comparison across strategies and parameter configurations.
"""

from __future__ import annotations

import pandas as pd

from investment_analytics.analytics.portfolio_summary import summarize_portfolio
from investment_analytics.analytics.returns import total_return, annualized_return
from investment_analytics.analytics.risk import sharpe_ratio, sortino_ratio
from investment_analytics.analytics.drawdown import max_drawdown, calmar_ratio
from investment_analytics.research.evaluation import hit_rate, profit_factor, win_loss_ratio


def summarize_backtest(
    backtest_df: pd.DataFrame,
    benchmark_returns: pd.Series | None = None,
    risk_free_rate: float = 0.03,
) -> pd.DataFrame:
    """Comprehensive backtest summary.

    Parameters
    ----------
    backtest_df : pd.DataFrame
        Output of ``backtest_weight_strategy`` with strategy_return and nav columns.
    benchmark_returns : pd.Series, optional
        Benchmark daily returns for relative metrics.
    risk_free_rate : float
        Annualized risk-free rate.

    Returns
    -------
    pd.DataFrame
        Single-row summary with all performance metrics.
    """
    ret = backtest_df["strategy_return"].fillna(0.0)
    gross_ret = backtest_df.get("gross_return", ret).fillna(0.0)

    summary = summarize_portfolio(
        ret,
        risk_free_rate=risk_free_rate,
        benchmark_returns=benchmark_returns,
    ).iloc[0].to_dict()

    # Trading metrics
    summary["hit_rate"] = hit_rate(ret, pd.Series(1, index=ret.index))
    summary["profit_factor"] = profit_factor(ret)
    summary["win_loss_ratio"] = win_loss_ratio(ret)
    summary["calmar_ratio"] = calmar_ratio(ret)

    # Cost and turnover
    if "turnover" in backtest_df.columns:
        summary["avg_daily_turnover"] = float(backtest_df["turnover"].mean())
        summary["total_turnover"] = float(backtest_df["turnover"].sum())
    if "cost" in backtest_df.columns:
        summary["total_cost"] = float(backtest_df["cost"].sum())
        summary["cost_drag_ann"] = float(backtest_df["cost"].sum() / max(len(ret), 1) * 252)

    # Gross vs net
    summary["gross_total_return"] = total_return(gross_ret)
    summary["net_total_return"] = total_return(ret)
    summary["cost_impact"] = summary["gross_total_return"] - summary["net_total_return"]

    # NAV
    summary["final_nav"] = float(backtest_df["nav"].iloc[-1]) if not backtest_df.empty else 1.0

    return pd.DataFrame([summary])


def compare_strategies(
    results: dict[str, pd.DataFrame],
    benchmark_returns: pd.Series | None = None,
) -> pd.DataFrame:
    """Compare multiple strategy backtest results side by side.

    Parameters
    ----------
    results : dict[str, pd.DataFrame]
        Mapping of strategy name → backtest_weight_strategy output.
    """
    summaries = []
    for name, bt_df in results.items():
        summary = summarize_backtest(bt_df, benchmark_returns=benchmark_returns)
        summary.insert(0, "strategy", name)
        summaries.append(summary)
    return pd.concat(summaries, ignore_index=True)
