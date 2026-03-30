"""
Cross-sectional ranking and scoring utilities.

Used by signal generators to rank assets and convert raw scores
into portfolio weights via different allocation schemes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cross_sectional_rank(
    values: pd.Series,
    ascending: bool = True,
    normalize: bool = True,
) -> pd.Series:
    """Rank values cross-sectionally.

    Parameters
    ----------
    normalize : bool
        If True, scale ranks to [0, 1].  Useful for combining signals.
    """
    ranked = values.rank(ascending=ascending, method="average")
    if normalize:
        ranked = (ranked - ranked.min()) / (ranked.max() - ranked.min() + 1e-10)
    return ranked


def top_n_equal_weight(
    scores: pd.Series,
    n: int,
    long_only: bool = True,
) -> pd.Series:
    """Select top N assets by score, assign equal weights."""
    scores = scores.dropna()
    if len(scores) == 0:
        return pd.Series(dtype=float)
    selected = scores.nlargest(min(n, len(scores))).index
    weights = pd.Series(0.0, index=scores.index)
    weights[selected] = 1.0 / len(selected)
    return weights


def long_short_weights(
    scores: pd.Series,
    top_n: int,
    bottom_n: int | None = None,
) -> pd.Series:
    """Construct long/short weights from a ranking.

    Long top_n, short bottom_n, dollar neutral.
    """
    scores = scores.dropna()
    if bottom_n is None:
        bottom_n = top_n

    if len(scores) < top_n + bottom_n:
        return pd.Series(0.0, index=scores.index)

    long = scores.nlargest(top_n).index
    short = scores.nsmallest(bottom_n).index

    weights = pd.Series(0.0, index=scores.index)
    weights[long] = 1.0 / top_n
    weights[short] = -1.0 / bottom_n
    return weights


def score_to_weight(
    scores: pd.Series,
    method: str = "proportional",
    long_only: bool = True,
) -> pd.Series:
    """Convert raw scores to portfolio weights.

    Methods:
        - 'proportional': weight ∝ score (softmax-like for positives)
        - 'equal': equal weight top 50%
        - 'rank': weight ∝ rank
    """
    scores = scores.dropna()
    if len(scores) == 0:
        return pd.Series(dtype=float)

    if long_only:
        scores = scores.clip(lower=0)

    if method == "proportional":
        total = scores.abs().sum()
        if total == 0:
            return pd.Series(0.0, index=scores.index)
        return scores / total

    elif method == "rank":
        ranked = scores.rank(ascending=True)
        return ranked / ranked.sum()

    elif method == "equal":
        median = scores.median()
        selected = scores[scores >= median].index
        weights = pd.Series(0.0, index=scores.index)
        if len(selected) > 0:
            weights[selected] = 1.0 / len(selected)
        return weights

    else:
        raise ValueError(f"Unknown method: {method}")
