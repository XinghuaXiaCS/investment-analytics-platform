"""
Drawdown analytics.

Computes maximum drawdown, drawdown duration, and underwater curves
used for risk monitoring and strategy evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd


@dataclass
class DrawdownEvent:
    """Describes a single drawdown episode."""

    peak_date: date
    trough_date: date
    recovery_date: date | None
    depth: float  # negative, e.g. -0.15
    duration_days: int
    recovery_days: int | None


def max_drawdown(returns: pd.Series) -> float:
    """Maximum peak-to-trough drawdown from a return series.

    Returns a negative number (e.g. -0.20 = 20% drawdown).
    """
    equity = (1 + returns.fillna(0.0)).cumprod()
    peak = equity.cummax()
    dd = equity / peak - 1
    return float(dd.min())


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Full drawdown time series (underwater curve)."""
    equity = (1 + returns.fillna(0.0)).cumprod()
    peak = equity.cummax()
    return equity / peak - 1


def max_drawdown_duration(returns: pd.Series) -> int:
    """Duration in trading days of the longest drawdown episode."""
    dd = drawdown_series(returns)
    in_dd = dd < 0

    if not in_dd.any():
        return 0

    # label each contiguous drawdown period
    groups = (~in_dd).cumsum()
    groups[~in_dd] = 0

    if (groups == 0).all():
        return 0

    group_lengths = groups[groups > 0].value_counts()
    return int(group_lengths.max()) if len(group_lengths) > 0 else 0


def top_drawdowns(
    returns: pd.Series,
    n: int = 5,
) -> list[DrawdownEvent]:
    """Identify the N largest non-overlapping drawdown events.

    Returns a list of DrawdownEvent sorted by depth (most severe first).
    """
    equity = (1 + returns.fillna(0.0)).cumprod()
    peak = equity.cummax()
    dd = equity / peak - 1

    events: list[DrawdownEvent] = []
    mask = pd.Series(True, index=dd.index)

    for _ in range(n):
        masked_dd = dd.where(mask, 0.0)
        if (masked_dd >= 0).all():
            break

        trough_idx = masked_dd.idxmin()
        trough_val = float(masked_dd.loc[trough_idx])

        # find peak before trough
        sub_peak = peak.loc[:trough_idx]
        peak_idx = sub_peak.idxmax()

        # find recovery after trough
        recovery_idx = None
        post_trough = equity.loc[trough_idx:]
        recovered = post_trough[post_trough >= peak.loc[peak_idx]]
        if len(recovered) > 1:
            recovery_idx = recovered.index[1] if recovered.index[0] == trough_idx else recovered.index[0]

        event = DrawdownEvent(
            peak_date=peak_idx.date() if hasattr(peak_idx, "date") else peak_idx,
            trough_date=trough_idx.date() if hasattr(trough_idx, "date") else trough_idx,
            recovery_date=recovery_idx.date() if recovery_idx is not None and hasattr(recovery_idx, "date") else recovery_idx,
            depth=trough_val,
            duration_days=int((trough_idx - peak_idx).days) if hasattr(trough_idx, "days") or hasattr(peak_idx, "days") else 0,
            recovery_days=int((recovery_idx - trough_idx).days) if recovery_idx is not None else None,
        )
        events.append(event)

        # mask out this drawdown period for the next iteration
        start = peak_idx
        end = recovery_idx if recovery_idx is not None else dd.index[-1]
        mask.loc[start:end] = False

    events.sort(key=lambda e: e.depth)
    return events


def calmar_ratio(
    returns: pd.Series,
    periods_per_year: int = 252,
) -> float:
    """Calmar ratio: annualized return / |max drawdown|."""
    n = len(returns)
    if n == 0:
        return 0.0
    ann_ret = float((1 + returns.fillna(0)).prod() ** (periods_per_year / n) - 1)
    mdd = abs(max_drawdown(returns))
    if mdd == 0:
        return 0.0
    return ann_ret / mdd
