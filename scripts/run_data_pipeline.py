#!/usr/bin/env python
"""
Run the data ingestion and processing pipeline.

Usage:
    python scripts/run_data_pipeline.py --source auto
    python scripts/run_data_pipeline.py --source mock
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure package is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from investment_analytics.core.config import load_config
from investment_analytics.core.logging_utils import setup_logging
from investment_analytics.data.cleaners import clean_price_data
from investment_analytics.data.feature_store import save_dataset
from investment_analytics.data.normalizers import normalize_tickers, add_asset_class
from investment_analytics.data.validators import validate_price_data
from investment_analytics.ingestion.market_data import fetch_market_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Run data ingestion pipeline.")
    parser.add_argument("--source", choices=["auto", "yfinance", "mock"], default="auto")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    tickers = cfg["data"]["tickers"]

    print(f"Ingesting data for {len(tickers)} tickers from source={args.source}...")
    prices, result = fetch_market_data(
        tickers,
        start_date=cfg["data"].get("start_date", "2020-01-01"),
        end_date=cfg["data"].get("end_date", "2025-12-31"),
        source=args.source,
    )

    prices = clean_price_data(prices)
    prices = normalize_tickers(prices)
    prices = add_asset_class(prices)

    validation = validate_price_data(prices, required_tickers=tickers, raise_on_fail=False)
    print(validation.summary())

    output_path = save_dataset(prices, "data/processed/prices.csv", metadata={"source": result.source})
    print(f"\nSaved {len(prices)} rows to {output_path}")
    print(f"Source: {result.source} | Fetch time: {result.fetch_time_sec}s")


if __name__ == "__main__":
    main()
