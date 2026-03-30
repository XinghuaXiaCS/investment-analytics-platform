#!/usr/bin/env python
"""
Run strategy backtests.

Usage:
    python scripts/run_backtest.py --strategy momentum
    python scripts/run_backtest.py --strategy all
    python scripts/run_backtest.py --strategy momentum --sweep lookback 63 126 252
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from investment_analytics.backtesting.performance import summarize_backtest, compare_strategies
from investment_analytics.backtesting.strategy_runner import run_strategy, run_parameter_sweep
from investment_analytics.core.config import load_config, get_nested
from investment_analytics.core.logging_utils import setup_logging
from investment_analytics.data.feature_store import load_dataset
from investment_analytics.ingestion.benchmark_data import extract_benchmark_returns
from investment_analytics.reporting.charts import save_nav_chart, save_multi_nav_chart
from investment_analytics.reporting.exporters import export_csv
from investment_analytics.reporting.tables import console_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run strategy backtests.")
    parser.add_argument("--strategy", default="all", help="Strategy name or 'all'.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--input", default="data/processed/prices.csv")
    parser.add_argument("--sweep", nargs="+", default=None,
                        help="Parameter sweep: param_name val1 val2 ...")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    cost_bps = get_nested(cfg, "backtest.transaction_cost_bps", 5.0)

    prices = load_dataset(args.input)
    prices["date"] = pd.to_datetime(prices["date"])

    benchmark_ticker = get_nested(cfg, "portfolio.benchmark", "SPY")
    try:
        benchmark_returns = extract_benchmark_returns(prices, benchmark_ticker)
    except ValueError:
        benchmark_returns = None

    output = Path("data/exports")
    output.mkdir(parents=True, exist_ok=True)

    # Parameter sweep mode
    if args.sweep and len(args.sweep) >= 2:
        param_name = args.sweep[0]
        param_values = [int(v) if v.isdigit() else float(v) for v in args.sweep[1:]]
        print(f"Running parameter sweep: {param_name} = {param_values}")
        sweep_results = run_parameter_sweep(
            prices, strategy=args.strategy, param_name=param_name, param_values=param_values,
            transaction_cost_bps=cost_bps,
        )
        print(console_summary(sweep_results, title=f"Parameter Sweep: {param_name}"))
        export_csv(sweep_results, output / f"{args.strategy}_sweep_{param_name}.csv")
        return

    # Determine strategies to run
    all_strategies = get_nested(cfg, "backtest.strategies",
                                ["momentum", "moving_average", "mean_reversion", "risk_parity"])
    if args.strategy == "all":
        strategies = all_strategies
    else:
        strategies = [args.strategy]

    result_map = {}
    for strategy in strategies:
        print(f"\nRunning: {strategy}")
        weights, results = run_strategy(prices, strategy=strategy, transaction_cost_bps=cost_bps)
        result_map[strategy] = results

        export_csv(weights, output / f"{strategy}_weights.csv")
        export_csv(results, output / f"{strategy}_backtest_results.csv")

        summary = summarize_backtest(results, benchmark_returns=benchmark_returns)
        summary.insert(0, "strategy", strategy)
        export_csv(summary, output / f"{strategy}_backtest_summary.csv")
        print(console_summary(summary, title=f"{strategy.title()} Backtest"))

        save_nav_chart(results, output / f"{strategy}_nav.png",
                       title=f"{strategy.replace('_', ' ').title()} — NAV")

    if len(result_map) > 1:
        comparison = compare_strategies(result_map, benchmark_returns=benchmark_returns)
        export_csv(comparison, output / "backtest_summary.csv")
        save_multi_nav_chart(result_map, output / "strategy_comparison_nav.png")
        print(console_summary(comparison, title="Strategy Comparison"))

    print(f"\nOutputs saved to {output.resolve()}")


if __name__ == "__main__":
    main()
