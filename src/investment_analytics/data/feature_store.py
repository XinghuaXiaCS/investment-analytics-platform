"""
Lightweight feature store for caching computed datasets.

Writes processed DataFrames to disk (CSV or Parquet) with metadata
tracking so downstream consumers can verify data freshness and lineage.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from investment_analytics.core.utils import checksum_dataframe

logger = logging.getLogger(__name__)


def save_dataset(
    df: pd.DataFrame,
    path: str | Path,
    metadata: dict | None = None,
) -> Path:
    """Save a DataFrame with optional metadata sidecar.

    Writes a .meta.json alongside the data file containing:
    row count, column list, date range, checksum, and timestamp.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)

    meta = {
        "file": path.name,
        "rows": len(df),
        "columns": list(df.columns),
        "checksum": checksum_dataframe(df),
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    if "date" in df.columns:
        dates = pd.to_datetime(df["date"])
        meta["date_min"] = str(dates.min().date())
        meta["date_max"] = str(dates.max().date())
    if metadata:
        meta.update(metadata)

    meta_path = path.with_suffix(path.suffix + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    logger.info("Saved dataset to %s (%d rows, checksum=%s)", path, len(df), meta["checksum"][:8])
    return path


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a dataset previously saved by save_dataset."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def dataset_is_stale(
    path: str | Path,
    max_age_hours: float = 24.0,
) -> bool:
    """Check if a saved dataset's metadata is older than max_age_hours."""
    meta_path = Path(path).with_suffix(Path(path).suffix + ".meta.json")
    if not meta_path.exists():
        return True
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        saved_at = datetime.fromisoformat(meta["saved_at"])
        age = (datetime.now(timezone.utc) - saved_at).total_seconds() / 3600
        return age > max_age_hours
    except (KeyError, ValueError):
        return True


def get_last_date(path: str | Path) -> str | None:
    """Read the most recent date from a saved dataset's metadata.

    Returns the date_max string if available, None otherwise.
    Used to determine the start date for incremental data fetches.
    """
    meta_path = Path(path).with_suffix(Path(path).suffix + ".meta.json")
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return meta.get("date_max")
    except (KeyError, ValueError):
        return None


def append_new_data(
    existing_path: str | Path,
    new_df: pd.DataFrame,
    date_col: str = "date",
    key_cols: list[str] | None = None,
    metadata: dict | None = None,
) -> Path:
    """Append new rows to an existing dataset, avoiding duplicates.

    Loads the existing file, concatenates new data, removes
    duplicate rows by (date, ticker) or specified key columns,
    and re-saves with updated metadata. This supports daily
    incremental updates without full re-ingestion.

    Parameters
    ----------
    existing_path : str | Path
        Path to the existing dataset.
    new_df : pd.DataFrame
        New data to append.
    date_col : str
        Date column name for sorting.
    key_cols : list[str], optional
        Columns to use for deduplication. Defaults to [date_col, "ticker"]
        if "ticker" is present, otherwise [date_col].
    metadata : dict, optional
        Additional metadata to store.

    Returns
    -------
    Path
        Path to the updated dataset.
    """
    path = Path(existing_path)

    if path.exists():
        existing = load_dataset(path)
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df.copy()

    # Deduplicate
    if key_cols is None:
        key_cols = [date_col, "ticker"] if "ticker" in combined.columns else [date_col]
    pre_dedup = len(combined)
    combined = combined.drop_duplicates(subset=key_cols, keep="last")
    n_dupes = pre_dedup - len(combined)

    # Sort by date
    if date_col in combined.columns:
        combined[date_col] = pd.to_datetime(combined[date_col])
        combined = combined.sort_values(key_cols).reset_index(drop=True)

    meta = metadata or {}
    meta["append_new_rows"] = len(new_df)
    meta["duplicates_removed"] = n_dupes

    logger.info(
        "Incremental update: +%d new rows, %d duplicates removed, %d total rows",
        len(new_df), n_dupes, len(combined),
    )
    return save_dataset(combined, path, metadata=meta)


def update_if_stale(
    path: str | Path,
    fetch_func,
    max_age_hours: float = 24.0,
    incremental: bool = True,
    **fetch_kwargs,
) -> pd.DataFrame:
    """Load dataset from cache, or refresh if stale.

    If the cached dataset is fresh (< max_age_hours old), loads
    and returns it. Otherwise, calls fetch_func to get new data.
    If incremental=True, only fetches data after the last cached
    date and appends; otherwise does a full refresh.

    Parameters
    ----------
    path : str | Path
        Path to the cached dataset.
    fetch_func : callable
        Function that returns a DataFrame of new data.
        If incremental, receives ``start_date`` kwarg.
    max_age_hours : float
        Maximum cache age before refresh.
    incremental : bool
        If True, fetch only new data since last cached date.
    **fetch_kwargs
        Additional kwargs passed to fetch_func.

    Returns
    -------
    pd.DataFrame
        The up-to-date dataset.
    """
    path = Path(path)

    if not dataset_is_stale(path, max_age_hours):
        logger.info("Dataset %s is fresh (< %.1fh), loading from cache.", path.name, max_age_hours)
        return load_dataset(path)

    logger.info("Dataset %s is stale or missing, refreshing...", path.name)

    if incremental and path.exists():
        last_date = get_last_date(path)
        if last_date:
            # Fetch only data after the last cached date
            fetch_kwargs["start_date"] = last_date
            logger.info("Incremental fetch from %s", last_date)

    new_data = fetch_func(**fetch_kwargs)

    if incremental and path.exists():
        append_new_data(path, new_data)
    else:
        save_dataset(new_data, path)

    return load_dataset(path)
