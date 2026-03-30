#!/usr/bin/env python
"""
Run portfolio analytics on processed price data.

Usage:
    python scripts/run_portfolio_analytics.py
    python scripts/run_portfolio_analytics.py --benchmark QQQ
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from investment_analytics.analytics.exposures import (
    calculate_weights,
    asset_class_allocation,
    risk_contribution,
)
from investment_analytics.analytics.portfolio_summary import summarize_portfolio, monthly_return_table
from investment_analytics.analytics.returns import compute_returns, compute_return_matrix
from investment_analytics.analytics.risk import covariance_matrix, correlation_matrix
from investment_analytics.core.config import load_config, get_nested
from investment_analytics.core.logging_utils import setup_logging
from investment_analytics.data.feature_store import load_dataset
from investment_analytics.ingestion.benchmark_data import extract_benchmark_returns
from investment_analytics.ingestion.portfolio_holdings import build_mock_holdings
from investment_analytics.reporting.exporters import export_csv
from investment_analytics.reporting.tables import console_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run portfolio analytics.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--benchmark", default=None, help="Override benchmark ticker.")
    parser.add_argument("--input", default="data/processed/prices.csv")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    benchmark = args.benchmark or get_nested(cfg, "portfolio.benchmark", "SPY")
    rfr = get_nested(cfg, "portfolio.risk_free_rate", 0.03)

    prices = load_dataset(args.input)
    prices["date"] = __import__("pandas").to_datetime(prices["date"])
    tickers = cfg["data"]["tickers"]

    # Portfolio weights
    holdings = build_mock_holdings(tickers=tickers, reference_prices=prices)
    latest_prices = prices.sort_values("date").groupby("ticker").tail(1)
    weights = calculate_weights(holdings, latest_prices)
    allocation = asset_class_allocation(weights)

    # Returns
    return_matrix = compute_return_matrix(prices)
    weight_series = weights.set_index("ticker")["weight"]
    portfolio_returns = return_matrix.dot(weight_series.reindex(return_matrix.columns).fillna(0))

    # Benchmark
    try:
        benchmark_returns = extract_benchmark_returns(prices, benchmark)
    except ValueError:
        benchmark_returns = None

    # Summary
    summary = summarize_portfolio(portfolio_returns, risk_free_rate=rfr, benchmark_returns=benchmark_returns)
    print(console_summary(summary, title="Portfolio Performance Summary"))

    # Risk contribution
    cov = covariance_matrix(return_matrix)
    rc = risk_contribution(weight_series, cov)
    print(console_summary(rc, title="Risk Contribution"))

    # Exports
    output = Path("data/exports")
    output.mkdir(parents=True, exist_ok=True)
    export_csv(summary, output / "portfolio_summary.csv")
    export_csv(weights, output / "portfolio_weights.csv")
    export_csv(allocation, output / "allocation.csv")
    export_csv(rc, output / "risk_contribution.csv")

    monthly = monthly_return_table(portfolio_returns)
    export_csv(monthly.reset_index(), output / "monthly_returns.csv")

    print(f"\nOutputs saved to {output.resolve()}")


if __name__ == "__main__":
    main()
