"""
Data loading utilities for CSV, Parquet, and DuckDB sources.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def load_csv(path: str | Path, parse_dates: list[str] | None = None) -> pd.DataFrame:
    """Load a CSV file with optional date parsing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    df = pd.read_csv(path, parse_dates=parse_dates or [])
    logger.debug("Loaded %d rows from %s", len(df), path.name)
    return df


def load_parquet(path: str | Path) -> pd.DataFrame:
    """Load a Parquet file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")
    df = pd.read_parquet(path)
    logger.debug("Loaded %d rows from %s", len(df), path.name)
    return df


def load_multiple_csv(directory: str | Path, pattern: str = "*.csv") -> pd.DataFrame:
    """Load and concatenate all CSV files matching a glob pattern."""
    directory = Path(directory)
    files = sorted(directory.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching {pattern} in {directory}")
    frames = [pd.read_csv(f) for f in files]
    combined = pd.concat(frames, ignore_index=True)
    logger.info("Loaded %d files (%d total rows) from %s", len(files), len(combined), directory)
    return combined
