"""
AI-assisted report commentary.

Generates natural-language summaries of portfolio performance and
strategy comparison results. Uses template-based generation with
conditional logic for a production-friendly approach that doesn't
require external API calls.

In a production setting, this could be extended to call an LLM API
for richer, context-aware commentary.
"""

from __future__ import annotations

import pandas as pd


def generate_portfolio_commentary(summary_df: pd.DataFrame) -> str:
    """Generate a narrative commentary for a portfolio summary.

    Parameters
    ----------
    summary_df : pd.DataFrame
        Single-row DataFrame from ``summarize_portfolio``.
    """
    if summary_df.empty:
        return "Portfolio summary data is not available."

    row = summary_df.iloc[0]
    parts = []

    # Overall performance
    total_ret = row.get("total_return", 0)
    ann_ret = row.get("annualized_return", 0)
    direction = "gained" if total_ret > 0 else "declined"
    parts.append(
        f"The portfolio {direction} {abs(total_ret):.1%} over the analysis period, "
        f"equivalent to an annualized return of {ann_ret:.1%}."
    )

    # Risk assessment
    vol = row.get("annualized_volatility", 0)
    sharpe = row.get("sharpe_ratio", 0)
    mdd = row.get("max_drawdown", 0)

    if vol > 0.20:
        vol_desc = "elevated"
    elif vol > 0.12:
        vol_desc = "moderate"
    else:
        vol_desc = "contained"

    parts.append(
        f"Annualized volatility was {vol_desc} at {vol:.1%}, "
        f"producing a Sharpe ratio of {sharpe:.2f}."
    )

    parts.append(
        f"The maximum peak-to-trough drawdown reached {mdd:.1%}"
        + (f" over {int(row.get('max_dd_duration_days', 0))} trading days." if "max_dd_duration_days" in row else ".")
    )

    # Tail risk
    var = row.get("var_95", 0)
    cvar = row.get("cvar_95", 0)
    if var != 0:
        parts.append(
            f"Daily Value-at-Risk (95%) stood at {var:.2%}, "
            f"with Conditional VaR at {cvar:.2%}."
        )

    # Benchmark comparison
    if "active_return" in row and pd.notna(row.get("active_return")):
        active = row["active_return"]
        te = row.get("tracking_error", 0)
        ir = row.get("information_ratio", 0)
        outperformed = "outperformed" if active > 0 else "underperformed"
        parts.append(
            f"Relative to the benchmark, the portfolio {outperformed} by "
            f"{abs(active):.1%} annualized, with a tracking error of {te:.1%} "
            f"and an information ratio of {ir:.2f}."
        )

    return " ".join(parts)


def generate_strategy_commentary(backtest_df: pd.DataFrame) -> str:
    """Generate comparative commentary across multiple strategies.

    Parameters
    ----------
    backtest_df : pd.DataFrame
        Multi-row DataFrame from ``compare_strategies``.
    """
    if backtest_df.empty:
        return "No strategy results available for commentary."

    parts = []
    n_strats = len(backtest_df)
    parts.append(f"A total of {n_strats} systematic strategies were evaluated.")

    # Identify best and worst
    if "sharpe_ratio" in backtest_df.columns:
        best_idx = backtest_df["sharpe_ratio"].idxmax()
        worst_idx = backtest_df["sharpe_ratio"].idxmin()
        best = backtest_df.loc[best_idx]
        worst = backtest_df.loc[worst_idx]

        best_name = best.get("strategy", "unknown").replace("_", " ").title()
        worst_name = worst.get("strategy", "unknown").replace("_", " ").title()

        parts.append(
            f"The {best_name} strategy delivered the strongest risk-adjusted return "
            f"with a Sharpe ratio of {best['sharpe_ratio']:.2f} and "
            f"a total return of {best.get('total_return', 0):.1%}."
        )

        if n_strats > 1 and best_idx != worst_idx:
            parts.append(
                f"The {worst_name} strategy showed the weakest risk-adjusted performance "
                f"with a Sharpe of {worst['sharpe_ratio']:.2f}."
            )

    # Turnover and cost analysis
    if "total_cost" in backtest_df.columns:
        avg_cost = backtest_df["total_cost"].mean()
        max_cost_row = backtest_df.loc[backtest_df["total_cost"].idxmax()]
        max_cost_name = max_cost_row.get("strategy", "unknown").replace("_", " ").title()
        parts.append(
            f"Average total transaction costs across strategies were "
            f"{avg_cost:.4f} (NAV-weighted). "
            f"The {max_cost_name} strategy incurred the highest cost, "
            f"reflecting its higher turnover profile."
        )

    # Drawdown comparison
    if "max_drawdown" in backtest_df.columns:
        deepest = backtest_df.loc[backtest_df["max_drawdown"].idxmin()]
        deepest_name = deepest.get("strategy", "unknown").replace("_", " ").title()
        parts.append(
            f"The deepest drawdown was experienced by the {deepest_name} strategy "
            f"at {deepest['max_drawdown']:.1%}."
        )

    return " ".join(parts)


def generate_risk_alert(summary_df: pd.DataFrame) -> str | None:
    """Generate a risk alert if thresholds are breached.

    Returns None if no alerts are triggered.
    """
    if summary_df.empty:
        return None

    row = summary_df.iloc[0]
    alerts = []

    mdd = row.get("max_drawdown", 0)
    if mdd < -0.20:
        alerts.append(f"Maximum drawdown has exceeded 20% (current: {mdd:.1%}).")

    vol = row.get("annualized_volatility", 0)
    if vol > 0.25:
        alerts.append(f"Portfolio volatility is elevated at {vol:.1%}, above the 25% threshold.")

    sharpe = row.get("sharpe_ratio", 0)
    if sharpe < 0:
        alerts.append(f"Sharpe ratio is negative ({sharpe:.2f}), indicating risk-adjusted losses.")

    if not alerts:
        return None
    return "RISK ALERT: " + " ".join(alerts)
