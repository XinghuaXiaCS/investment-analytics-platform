#!/usr/bin/env python
"""
Generate the HTML report from pre-computed outputs.

Usage:
    python scripts/generate_report.py
    python scripts/generate_report.py --title "Q4 2025 Review"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from investment_analytics.ai_assist.report_commentary import (
    generate_portfolio_commentary,
    generate_strategy_commentary,
    generate_risk_alert,
)
from investment_analytics.core.config import load_config, get_nested
from investment_analytics.core.logging_utils import setup_logging
from investment_analytics.reporting.html_report import render_html_report
from investment_analytics.reporting.tables import dataframe_to_html


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HTML report.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--input-dir", default="data/exports")
    parser.add_argument("--title", default=None)
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    input_dir = Path(args.input_dir)
    title = args.title or get_nested(cfg, "reporting.report_title", "Investment Analytics Report")

    # Load summaries
    portfolio_summary = pd.read_csv(input_dir / "portfolio_summary.csv")
    backtest_summary = pd.read_csv(input_dir / "backtest_summary.csv")

    # Collect chart paths
    chart_paths = sorted(f.name for f in input_dir.glob("*_nav.png") if "comparison" not in f.name)
    comparison_chart = "strategy_comparison_nav.png" if (input_dir / "strategy_comparison_nav.png").exists() else None

    # Commentary
    commentary_parts = [
        generate_portfolio_commentary(portfolio_summary),
        generate_strategy_commentary(backtest_summary),
    ]
    alert = generate_risk_alert(portfolio_summary)
    if alert:
        commentary_parts.insert(0, alert)

    # Key metrics
    row = portfolio_summary.iloc[0]
    key_metrics = [
        {"label": "Total Return", "value": f"{row.get('total_return', 0):.1%}"},
        {"label": "Sharpe Ratio", "value": f"{row.get('sharpe_ratio', 0):.2f}"},
        {"label": "Max Drawdown", "value": f"{row.get('max_drawdown', 0):.1%}"},
        {"label": "Volatility", "value": f"{row.get('annualized_volatility', 0):.1%}"},
    ]

    # Extra sections from available charts
    extra_sections = []
    for chart_name, section_title in [
        ("portfolio_drawdown.png", "Portfolio Drawdown"),
        ("rolling_metrics.png", "Rolling Risk Metrics"),
        ("correlation_heatmap.png", "Asset Correlations"),
        ("allocation_chart.png", "Asset Class Allocation"),
        ("monthly_returns_heatmap.png", "Monthly Returns"),
    ]:
        if (input_dir / chart_name).exists():
            extra_sections.append({
                "title": section_title,
                "content": f'<img src="{chart_name}" alt="{section_title}" />',
            })

    # Risk contribution
    rc_path = input_dir / "risk_contribution.csv"
    if rc_path.exists():
        rc = pd.read_csv(rc_path)
        extra_sections.append({
            "title": "Risk Contribution by Asset",
            "content": dataframe_to_html(rc),
        })

    path = render_html_report(
        title=title,
        portfolio_table=dataframe_to_html(portfolio_summary, caption="Portfolio Performance"),
        backtest_table=dataframe_to_html(backtest_summary, caption="Strategy Comparison"),
        chart_paths=chart_paths,
        output_path=input_dir / "report.html",
        commentary=" ".join(commentary_parts),
        comparison_chart=comparison_chart,
        key_metrics=key_metrics,
        extra_sections=extra_sections,
    )
    print(f"Report generated: {path.resolve()}")


if __name__ == "__main__":
    main()
