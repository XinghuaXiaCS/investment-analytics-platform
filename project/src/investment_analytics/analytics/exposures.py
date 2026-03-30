"""
Portfolio exposure and weight analysis.

Computes market value weights, asset class allocations, sector
concentration metrics, and weight drift analysis.
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from investment_analytics.core.constants import ASSET_CLASS_MAP, ASSET_CLASS_ORDER


def calculate_weights(
    holdings: pd.DataFrame,
    latest_prices: pd.DataFrame,
) -> pd.DataFrame:
    """Compute market value weights from holdings and current prices.

    Parameters
    ----------
    holdings : pd.DataFrame
        Must have ``ticker`` and ``quantity`` columns.
    latest_prices : pd.DataFrame
        Must have ``ticker`` and ``close`` columns.

    Returns
    -------
    pd.DataFrame
        Holdings enriched with market_value and weight columns.
    """
    merged = holdings.merge(
        latest_prices[["ticker", "close"]].drop_duplicates("ticker"),
        on="ticker",
        how="left",
    )
    merged["close"] = merged["close"].fillna(0.0)
    merged["market_value"] = merged["quantity"] * merged["close"]
    total = merged["market_value"].sum()
    merged["weight"] = merged["market_value"] / total if total > 0 else 0.0
    return merged


def asset_class_allocation(
    weights_df: pd.DataFrame,
    mapping: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Aggregate portfolio weights by asset class.

    Returns
    -------
    pd.DataFrame
        Columns: asset_class, weight, count (number of holdings).
    """
    if mapping is None:
        mapping = ASSET_CLASS_MAP
    df = weights_df.copy()
    df["asset_class"] = df["ticker"].map(mapping).fillna("Other")

    alloc = (
        df.groupby("asset_class")
        .agg(weight=("weight", "sum"), count=("ticker", "nunique"))
        .reset_index()
    )
    # Sort by predefined order
    order_map = {ac: i for i, ac in enumerate(ASSET_CLASS_ORDER)}
    alloc["_order"] = alloc["asset_class"].map(order_map).fillna(99)
    alloc = alloc.sort_values("_order").drop(columns="_order").reset_index(drop=True)
    return alloc


def herfindahl_index(weights: pd.Series) -> float:
    """Herfindahl-Hirschman Index for concentration.

    HHI = sum(w_i^2).  Ranges from 1/N (equal weight) to 1 (single holding).
    """
    w = weights.fillna(0)
    return float((w**2).sum())


def effective_n(weights: pd.Series) -> float:
    """Effective number of holdings: 1 / HHI."""
    hhi = herfindahl_index(weights)
    if hhi == 0:
        return 0.0
    return 1.0 / hhi


def weight_drift(
    current_weights: pd.Series,
    target_weights: pd.Series,
) -> pd.DataFrame:
    """Compute drift of current vs target weights.

    Returns
    -------
    pd.DataFrame
        Columns: ticker, current_weight, target_weight, drift, abs_drift.
    """
    combined = pd.DataFrame({
        "current_weight": current_weights,
        "target_weight": target_weights,
    }).fillna(0.0)
    combined["drift"] = combined["current_weight"] - combined["target_weight"]
    combined["abs_drift"] = combined["drift"].abs()
    combined.index.name = "ticker"
    return combined.reset_index().sort_values("abs_drift", ascending=False)


def marginal_contribution_to_risk(
    weights: pd.Series,
    cov_matrix: pd.DataFrame,
) -> pd.Series:
    """Marginal contribution to risk (MCTR) for each asset.

    MCTR_i = (Σ · w)_i / σ_p

    Parameters
    ----------
    weights : pd.Series
        Asset weights indexed by ticker.
    cov_matrix : pd.DataFrame
        Annualized covariance matrix.

    Returns
    -------
    pd.Series
        MCTR for each asset.
    """
    w = weights.reindex(cov_matrix.columns).fillna(0.0).values
    sigma = cov_matrix.values
    port_var = w @ sigma @ w
    port_vol = np.sqrt(port_var) if port_var > 0 else 1e-10
    mctr = (sigma @ w) / port_vol
    return pd.Series(mctr, index=cov_matrix.columns, name="mctr")


def risk_contribution(
    weights: pd.Series,
    cov_matrix: pd.DataFrame,
) -> pd.DataFrame:
    """Percentage contribution to risk (PCTR) for each asset.

    Returns
    -------
    pd.DataFrame
        Columns: ticker, weight, mctr, risk_contribution, pct_contribution.
    """
    w = weights.reindex(cov_matrix.columns).fillna(0.0)
    mctr = marginal_contribution_to_risk(w, cov_matrix)
    rc = w * mctr
    total_rc = rc.sum()
    pct_rc = rc / total_rc if total_rc > 0 else rc * 0

    return pd.DataFrame({
        "ticker": cov_matrix.columns,
        "weight": w.values,
        "mctr": mctr.values,
        "risk_contribution": rc.values,
        "pct_contribution": pct_rc.values,
    })
