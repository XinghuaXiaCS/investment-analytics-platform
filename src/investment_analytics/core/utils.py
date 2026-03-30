"""
General-purpose utility functions used across the platform.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if it doesn't exist, return the Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def date_range_label(start: str | pd.Timestamp, end: str | pd.Timestamp) -> str:
    """Human-readable date range string."""
    s = pd.Timestamp(start).strftime("%b %Y")
    e = pd.Timestamp(end).strftime("%b %Y")
    return f"{s} – {e}"


def business_days_between(start: str, end: str) -> int:
    """Count business days between two date strings."""
    return len(pd.bdate_range(start, end))


def checksum_dataframe(df: pd.DataFrame) -> str:
    """Return an MD5 checksum of a DataFrame for data lineage tracking."""
    content = pd.util.hash_pandas_object(df).values.tobytes()
    return hashlib.md5(content).hexdigest()


def chunk_list(items: Sequence, chunk_size: int) -> list[list]:
    """Split a sequence into chunks of a given size."""
    return [list(items[i : i + chunk_size]) for i in range(0, len(items), chunk_size)]


def pivot_prices(price_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot long-format price data into a wide matrix (date × ticker)."""
    return (
        price_df.copy()
        .assign(date=lambda df: pd.to_datetime(df["date"]))
        .pivot(index="date", columns="ticker", values="close")
        .sort_index()
        .sort_index(axis=1)
    )


def wide_to_long(wide_df: pd.DataFrame, value_name: str = "weight") -> pd.DataFrame:
    """Convert wide-format (date × ticker) DataFrame back to long format."""
    return (
        wide_df.reset_index()
        .melt(id_vars="date", var_name="ticker", value_name=value_name)
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )
