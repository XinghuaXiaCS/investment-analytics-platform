"""
Price data cleaning pipeline.

Handles common data quality issues encountered with market data feeds:
column standardisation, duplicate removal, outlier winsorisation, forward
fill of missing trading days, and optional adjustment for stock splits.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def clean_price_data(
    df: pd.DataFrame,
    winsorise_pct: float | None = 0.001,
    ffill_limit: int = 3,
) -> pd.DataFrame:
    """Full cleaning pipeline for raw price data.

    Steps:
        1. Standardise column names to lowercase.
        2. Parse dates and coerce close prices to numeric.
        3. Remove exact duplicate rows.
        4. Drop rows with null or non-positive close prices.
        5. Sort by (ticker, date).
        6. Optionally winsorise extreme close prices per ticker.
        7. Forward-fill small gaps (holidays / data source gaps).

    Parameters
    ----------
    df : pd.DataFrame
        Raw price data with at least date, ticker, close columns.
    winsorise_pct : float or None
        If set, clip each ticker's close prices at the given percentile
        from both tails.  Use None to skip.
    ffill_limit : int
        Maximum consecutive trading days to forward-fill.
    """
    out = df.copy()

    # 1. Standardise columns
    out.columns = [c.strip().lower().replace(" ", "_") for c in out.columns]
    _rename_map = {"adj_close": "close", "adjusted_close": "close", "price": "close"}
    out = out.rename(columns={k: v for k, v in _rename_map.items() if k in out.columns})

    # 2. Parse date and close
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    pre_count = len(out)
    out = out.dropna(subset=["date", "close"])
    if len(out) < pre_count:
        logger.info("Dropped %d rows with unparseable date or close.", pre_count - len(out))

    # 3. Remove exact duplicates
    dup_count = out.duplicated(subset=["ticker", "date"]).sum()
    if dup_count > 0:
        logger.info("Removing %d duplicate (ticker, date) rows.", dup_count)
        out = out.drop_duplicates(subset=["ticker", "date"], keep="last")

    # 4. Drop non-positive prices
    bad_mask = out["close"] <= 0
    if bad_mask.any():
        logger.warning("Removing %d rows with non-positive close prices.", bad_mask.sum())
        out = out[~bad_mask]

    # 5. Sort
    out = out.sort_values(["ticker", "date"]).reset_index(drop=True)

    # 6. Winsorise
    if winsorise_pct is not None and 0 < winsorise_pct < 0.5:
        out = _winsorise_prices(out, winsorise_pct)

    # 7. Forward-fill gaps
    out = _ffill_gaps(out, limit=ffill_limit)

    logger.info(
        "Cleaned price data: %d rows, %d tickers, %s to %s.",
        len(out),
        out["ticker"].nunique(),
        out["date"].min().date(),
        out["date"].max().date(),
    )
    return out


def _winsorise_prices(df: pd.DataFrame, pct: float) -> pd.DataFrame:
    """Clip close prices per ticker at the pct / (1-pct) quantiles."""
    frames = []
    for ticker, group in df.groupby("ticker"):
        g = group.copy()
        lo = g["close"].quantile(pct)
        hi = g["close"].quantile(1 - pct)
        g["close"] = g["close"].clip(lower=lo, upper=hi)
        frames.append(g)
    if not frames:
        return df
    return pd.concat(frames, ignore_index=True)


def _ffill_gaps(df: pd.DataFrame, limit: int = 3) -> pd.DataFrame:
    """Forward-fill missing business days within each ticker up to `limit` days."""
    if "ticker" not in df.columns:
        return df
    frames = []
    for ticker, group in df.groupby("ticker"):
        group = group.set_index("date").sort_index()
        # Re-index to full business day range
        idx = pd.bdate_range(group.index.min(), group.index.max())
        group = group.reindex(idx)
        group["ticker"] = ticker
        group["close"] = group["close"].ffill(limit=limit)
        group = group.dropna(subset=["close"])
        group.index.name = "date"
        frames.append(group.reset_index())
    if not frames:
        return df
    result = pd.concat(frames, ignore_index=True)
    return result.sort_values(["ticker", "date"]).reset_index(drop=True)


def detect_splits(
    df: pd.DataFrame,
    threshold: float = 0.40,
) -> pd.DataFrame:
    """Detect likely stock splits by flagging single-day moves > threshold.

    Returns a DataFrame of suspected split events with columns:
    date, ticker, prior_close, new_close, pct_change, likely_ratio.
    """
    records = []
    for ticker, group in df.groupby("ticker"):
        group = group.sort_values("date")
        pct = group["close"].pct_change()
        mask = pct.abs() > threshold
        for idx in group.index[mask]:
            pos = group.index.get_loc(idx)
            if pos == 0:
                continue
            prior = group.iloc[pos - 1]["close"]
            current = group.iloc[pos]["close"]
            ratio = round(prior / current) if current > 0 else np.nan
            records.append(
                {
                    "date": group.loc[idx, "date"],
                    "ticker": ticker,
                    "prior_close": prior,
                    "new_close": current,
                    "pct_change": float(pct.loc[idx]),
                    "likely_ratio": ratio,
                }
            )
    return pd.DataFrame(records)
