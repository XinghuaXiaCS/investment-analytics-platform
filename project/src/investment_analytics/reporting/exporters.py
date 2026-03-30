"""
Data export utilities.

Provides standardised export functions for CSV, Parquet, and JSON
outputs used by the reporting and automation modules.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def export_csv(df: pd.DataFrame, path: str | Path, float_format: str = "%.6f") -> Path:
    """Export a DataFrame to CSV with consistent formatting."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format=float_format)
    logger.debug("Exported %d rows to %s", len(df), path)
    return path


def export_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    """Export a DataFrame to Parquet."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    logger.debug("Exported %d rows to %s", len(df), path)
    return path


def export_json(data: dict | list, path: str | Path, indent: int = 2) -> Path:
    """Export a dict or list to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=indent, default=str), encoding="utf-8")
    logger.debug("Exported JSON to %s", path)
    return path


def export_summary_bundle(
    portfolio_summary: pd.DataFrame,
    backtest_summary: pd.DataFrame,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Export a complete summary bundle (CSV + JSON)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {}
    paths["portfolio_summary_csv"] = export_csv(portfolio_summary, output_dir / "portfolio_summary.csv")
    paths["backtest_summary_csv"] = export_csv(backtest_summary, output_dir / "backtest_summary.csv")

    # JSON version for downstream consumers
    bundle = {
        "portfolio": portfolio_summary.to_dict(orient="records"),
        "strategies": backtest_summary.to_dict(orient="records"),
    }
    paths["summary_json"] = export_json(bundle, output_dir / "summary.json")

    return paths
