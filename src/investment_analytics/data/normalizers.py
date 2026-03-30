"""
Ticker and data normalisation utilities.

Ensures consistent formatting across all downstream modules regardless
of how upstream data sources present tickers and identifiers.
"""

from __future__ import annotations

import pandas as pd

from investment_analytics.core.constants import ASSET_CLASS_MAP


def normalize_tickers(df: pd.DataFrame, column: str = "ticker") -> pd.DataFrame:
    """Uppercase and strip whitespace from ticker symbols."""
    out = df.copy()
    out[column] = out[column].str.upper().str.strip()
    return out


def add_asset_class(
    df: pd.DataFrame,
    ticker_col: str = "ticker",
    mapping: dict[str, str] | None = None,
    default: str = "Other",
) -> pd.DataFrame:
    """Add an asset_class column based on a ticker → asset class mapping."""
    if mapping is None:
        mapping = ASSET_CLASS_MAP
    out = df.copy()
    out["asset_class"] = out[ticker_col].map(mapping).fillna(default)
    return out


def align_date_index(
    *dataframes: pd.DataFrame,
    date_col: str = "date",
    how: str = "inner",
) -> list[pd.DataFrame]:
    """Align multiple DataFrames to a common date index.

    Useful when combining price data from sources with slightly
    different trading calendars (e.g. US vs NZ holidays).
    """
    if not dataframes:
        return []
    common_dates = None
    for df in dataframes:
        dates = set(pd.to_datetime(df[date_col]).dt.normalize())
        if common_dates is None:
            common_dates = dates
        elif how == "inner":
            common_dates = common_dates & dates
        else:
            common_dates = common_dates | dates

    aligned = []
    for df in dataframes:
        out = df.copy()
        out[date_col] = pd.to_datetime(out[date_col]).dt.normalize()
        out = out[out[date_col].isin(common_dates)].reset_index(drop=True)
        aligned.append(out)
    return aligned


def resample_prices(
    df: pd.DataFrame,
    freq: str = "W-FRI",
    method: str = "last",
) -> pd.DataFrame:
    """Resample daily prices to a lower frequency (e.g. weekly, monthly).

    Parameters
    ----------
    freq : str
        Pandas frequency string. 'W-FRI' for weekly, 'ME' for month-end.
    method : str
        'last' takes the last available price per period.
    """
    frames = []
    for ticker, group in df.groupby("ticker"):
        g = group.set_index("date").sort_index()
        if method == "last":
            resampled = g[["close"]].resample(freq).last().dropna()
        else:
            resampled = g[["close"]].resample(freq).mean().dropna()
        resampled["ticker"] = ticker
        resampled.index.name = "date"
        frames.append(resampled.reset_index())
    if not frames:
        return df.head(0)
    return pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
