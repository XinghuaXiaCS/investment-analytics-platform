"""
Return attribution using the Brinson-Hood-Beebower framework.

Decomposes portfolio excess return relative to a benchmark into
allocation effect, selection effect, and interaction effect.
"""

from __future__ import annotations

import pandas as pd
import numpy as np


def brinson_single_period(
    portfolio_weights: pd.Series,
    benchmark_weights: pd.Series,
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> pd.DataFrame:
    """Single-period Brinson attribution by asset class or sector.

    Parameters
    ----------
    portfolio_weights : pd.Series
        Portfolio weights by group (asset class / sector), indexed by group name.
    benchmark_weights : pd.Series
        Benchmark weights by group.
    portfolio_returns : pd.Series
        Portfolio return by group.
    benchmark_returns : pd.Series
        Benchmark return by group.

    Returns
    -------
    pd.DataFrame
        Columns: group, port_weight, bench_weight, port_return, bench_return,
        allocation_effect, selection_effect, interaction_effect, total_effect.
    """
    groups = sorted(
        set(portfolio_weights.index)
        | set(benchmark_weights.index)
        | set(portfolio_returns.index)
        | set(benchmark_returns.index)
    )

    records = []
    total_bench_ret = float((benchmark_weights * benchmark_returns).sum())

    for g in groups:
        wp = portfolio_weights.get(g, 0.0)
        wb = benchmark_weights.get(g, 0.0)
        rp = portfolio_returns.get(g, 0.0)
        rb = benchmark_returns.get(g, 0.0)

        # Brinson-Hood-Beebower decomposition
        allocation = (wp - wb) * (rb - total_bench_ret)
        selection = wb * (rp - rb)
        interaction = (wp - wb) * (rp - rb)

        records.append({
            "group": g,
            "port_weight": wp,
            "bench_weight": wb,
            "port_return": rp,
            "bench_return": rb,
            "allocation_effect": allocation,
            "selection_effect": selection,
            "interaction_effect": interaction,
            "total_effect": allocation + selection + interaction,
        })

    result = pd.DataFrame(records)

    # Add totals row
    totals = {
        "group": "Total",
        "port_weight": result["port_weight"].sum(),
        "bench_weight": result["bench_weight"].sum(),
        "port_return": float((portfolio_weights * portfolio_returns).sum()),
        "bench_return": total_bench_ret,
        "allocation_effect": result["allocation_effect"].sum(),
        "selection_effect": result["selection_effect"].sum(),
        "interaction_effect": result["interaction_effect"].sum(),
        "total_effect": result["total_effect"].sum(),
    }
    result = pd.concat([result, pd.DataFrame([totals])], ignore_index=True)
    return result


def factor_attribution(
    returns: pd.Series,
    factor_returns: pd.DataFrame,
) -> dict:
    """Simple factor regression attribution.

    Regresses portfolio returns on factor returns to decompose
    total return into factor exposures and residual alpha.

    Parameters
    ----------
    returns : pd.Series
        Portfolio return series.
    factor_returns : pd.DataFrame
        Factor return matrix (date × factor_name).

    Returns
    -------
    dict
        Keys: 'alpha', 'betas', 'r_squared', 'residual_vol',
        'factor_contributions'.
    """
    aligned = factor_returns.reindex(returns.index).fillna(0.0)
    y = returns.fillna(0.0).values
    X = aligned.values
    # Add intercept
    X_with_const = np.column_stack([np.ones(len(X)), X])

    # OLS: beta = (X'X)^-1 X'y
    try:
        betas = np.linalg.lstsq(X_with_const, y, rcond=None)[0]
    except np.linalg.LinAlgError:
        return {
            "alpha": 0.0,
            "betas": {},
            "r_squared": 0.0,
            "residual_vol": 0.0,
            "factor_contributions": {},
        }

    alpha_daily = betas[0]
    factor_betas = betas[1:]

    predicted = X_with_const @ betas
    residual = y - predicted
    ss_res = (residual**2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    factor_names = list(aligned.columns)
    beta_dict = {name: float(b) for name, b in zip(factor_names, factor_betas)}

    # Factor contribution = beta_i * mean(factor_i) * 252
    contributions = {}
    for name, b in zip(factor_names, factor_betas):
        contributions[name] = float(b * aligned[name].mean() * 252)

    return {
        "alpha": float(alpha_daily * 252),
        "betas": beta_dict,
        "r_squared": float(r_squared),
        "residual_vol": float(np.std(residual, ddof=1) * np.sqrt(252)),
        "factor_contributions": contributions,
    }
