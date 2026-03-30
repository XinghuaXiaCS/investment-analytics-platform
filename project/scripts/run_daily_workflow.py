#!/usr/bin/env python
"""
Run the complete daily workflow end-to-end.

Usage:
    python scripts/run_daily_workflow.py
    python scripts/run_daily_workflow.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from investment_analytics.automation.workflow import run_daily_workflow


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full daily analytics workflow.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output", default="data/exports")
    args = parser.parse_args()

    result = run_daily_workflow(config_path=args.config, output_dir=args.output)
    print(f"\nWorkflow completed in {result['elapsed_seconds']}s")
    print(f"  Data source: {result['data_source']}")
    print(f"  Tickers: {result['n_tickers']}")
    print(f"  Strategies: {result['n_strategies']}")
    print(f"  Date range: {result['date_range']}")
    print(f"  Output: {result['output_dir']}")


if __name__ == "__main__":
    main()
