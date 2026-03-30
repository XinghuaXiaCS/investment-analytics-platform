"""
End-to-end daily workflow orchestrator.

Runs the complete pipeline from data ingestion through to report
generation. Designed to be called as a scheduled job or manually.

Pipeline stages:
    1. Load configuration
    2. Ingest market data (yfinance with mock fallback)
    3. Clean, validate, and normalise
    4. Compute portfolio weights and analytics
    5. Run systematic strategy backtests
    6. Generate charts and HTML report
    7. Export all artifacts
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
import yaml

from investment_analytics.ai_assist.report_commentary import (
    generate_portfolio_commentary,
    generate_strategy_commentary,
    generate_risk_alert,
)
from investment_analytics.analytics.exposures import (
    calculate_weights,
    asset_class_allocation,
    risk_contribution,
)
from investment_analytics.analytics.portfolio_summary import (
    summarize_portfolio,
    monthly_return_table,
)
from investment_analytics.analytics.returns import compute_returns, compute_return_matrix
from investment_analytics.analytics.risk import correlation_matrix, covariance_matrix
from investment_analytics.backtesting.performance import summarize_backtest, compare_strategies
from investment_analytics.backtesting.strategy_runner import run_strategy
from investment_analytics.core.config import load_config, get_nested
from investment_analytics.core.logging_utils import setup_logging
from investment_analytics.data.cleaners import clean_price_data
from investment_analytics.data.feature_store import save_dataset, dataset_is_stale
from investment_analytics.data.normalizers import normalize_tickers, add_asset_class
from investment_analytics.data.validators import validate_price_data
from investment_analytics.ingestion.benchmark_data import extract_benchmark_returns
from investment_analytics.ingestion.market_data import fetch_market_data
from investment_analytics.ingestion.portfolio_holdings import build_mock_holdings
from investment_analytics.reporting.charts import (
    save_nav_chart,
    save_multi_nav_chart,
    save_drawdown_chart,
    save_rolling_metrics_chart,
    save_correlation_heatmap,
    save_allocation_chart,
    save_monthly_returns_heatmap,
)
from investment_analytics.reporting.exporters import export_csv, export_summary_bundle
from investment_analytics.reporting.html_report import render_html_report
from investment_analytics.reporting.tables import dataframe_to_html

logger = logging.getLogger(__name__)


def run_daily_workflow(
    config_path: str = "configs/config.yaml",
    output_dir: str = "data/exports",
) -> dict:
    """Execute the full daily investment analytics workflow.

    Parameters
    ----------
    config_path : str
        Path to the YAML configuration file.
    output_dir : str
        Directory for all output artifacts.

    Returns
    -------
    dict
        Summary of the workflow run including timing and key metrics.
    """
    setup_logging(level="INFO")
    t_start = time.time()
    logger.info("=" * 60)
    logger.info("Starting daily investment analytics workflow")
    logger.info("=" * 60)

    # ── 1. Configuration ─────────────────────────────────────────
    cfg = load_config(config_path)
    tickers = cfg["data"]["tickers"]
    benchmark_ticker = get_nested(cfg, "portfolio.benchmark", "SPY")
    risk_free_rate = get_nested(cfg, "portfolio.risk_free_rate", 0.03)
    cost_bps = get_nested(cfg, "backtest.transaction_cost_bps", 5.0)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    logger.info("Config: %d tickers, benchmark=%s, rfr=%.2f%%", len(tickers), benchmark_ticker, risk_free_rate * 100)

    # ── 2. Data Ingestion ────────────────────────────────────────
    logger.info("Stage 1/7: Ingesting market data...")
    prices, ingestion_result = fetch_market_data(
        tickers,
        start_date=cfg["data"].get("start_date", "2020-01-01"),
        end_date=cfg["data"].get("end_date", "2025-12-31"),
        source=cfg["data"].get("source", "auto"),
    )
    logger.info("Ingestion: %d rows from %s (%.1fs)", ingestion_result.rows, ingestion_result.source, ingestion_result.fetch_time_sec)

    # ── 3. Cleaning & Validation ─────────────────────────────────
    logger.info("Stage 2/7: Cleaning and validating...")
    prices = clean_price_data(prices)
    prices = normalize_tickers(prices)
    prices = add_asset_class(prices)
    validation = validate_price_data(prices, required_tickers=tickers, raise_on_fail=False)
    if not validation.passed:
        logger.warning("Validation issues:\n%s", validation.summary())
    save_dataset(prices, output / "processed_prices.csv", metadata={"source": ingestion_result.source})

    # ── 4. Portfolio Analytics ───────────────────────────────────
    logger.info("Stage 3/7: Computing portfolio analytics...")
    holdings = build_mock_holdings(tickers=tickers, reference_prices=prices)
    latest_prices = prices.sort_values("date").groupby("ticker").tail(1)
    weights = calculate_weights(holdings, latest_prices)
    allocation = asset_class_allocation(weights)

    returns_df = compute_returns(prices)
    return_matrix = compute_return_matrix(prices)
    cov_mat = covariance_matrix(return_matrix)
    corr_mat = correlation_matrix(return_matrix)

    # Portfolio-level returns (weighted sum)
    weight_series = weights.set_index("ticker")["weight"]
    portfolio_returns = return_matrix.dot(weight_series.reindex(return_matrix.columns).fillna(0))
    portfolio_returns.name = "portfolio"

    # Benchmark returns
    try:
        benchmark_returns = extract_benchmark_returns(prices, benchmark_ticker)
    except ValueError:
        logger.warning("Benchmark %s not found; skipping relative metrics.", benchmark_ticker)
        benchmark_returns = None

    portfolio_summary = summarize_portfolio(
        portfolio_returns,
        risk_free_rate=risk_free_rate,
        benchmark_returns=benchmark_returns,
    )

    monthly_table = monthly_return_table(portfolio_returns)
    risk_contrib = risk_contribution(weight_series, cov_mat)

    # Export portfolio outputs
    export_csv(weights, output / "portfolio_weights.csv")
    export_csv(allocation, output / "allocation.csv")
    export_csv(portfolio_summary, output / "portfolio_summary.csv")
    export_csv(monthly_table.reset_index(), output / "monthly_returns.csv")
    export_csv(risk_contrib, output / "risk_contribution.csv")

    # ── 5. Strategy Backtests ────────────────────────────────────
    logger.info("Stage 4/7: Running strategy backtests...")
    strategy_names = get_nested(cfg, "backtest.strategies", ["momentum", "moving_average", "mean_reversion", "risk_parity"])
    result_map: dict[str, pd.DataFrame] = {}
    chart_paths: list[str] = []

    for strategy in strategy_names:
        logger.info("  Running: %s", strategy)
        try:
            strategy_weights, results = run_strategy(
                prices, strategy=strategy, transaction_cost_bps=cost_bps,
            )
            result_map[strategy] = results

            export_csv(strategy_weights, output / f"{strategy}_weights.csv")
            export_csv(results, output / f"{strategy}_backtest_results.csv")

            # Individual summary
            bt_summary = summarize_backtest(results, benchmark_returns=benchmark_returns, risk_free_rate=risk_free_rate)
            bt_summary.insert(0, "strategy", strategy)
            export_csv(bt_summary, output / f"{strategy}_backtest_summary.csv")

            # NAV chart
            chart_file = output / f"{strategy}_nav.png"
            save_nav_chart(results, chart_file, title=f"{strategy.replace('_', ' ').title()} — NAV")
            chart_paths.append(chart_file.name)

        except Exception as e:
            logger.error("Strategy %s failed: %s", strategy, e)

    # Consolidated comparison
    all_backtests = compare_strategies(result_map, benchmark_returns=benchmark_returns)
    export_csv(all_backtests, output / "backtest_summary.csv")

    # ── 6. Charts ────────────────────────────────────────────────
    logger.info("Stage 5/7: Generating charts...")
    save_multi_nav_chart(result_map, output / "strategy_comparison_nav.png")
    save_drawdown_chart(portfolio_returns, output / "portfolio_drawdown.png")
    save_rolling_metrics_chart(portfolio_returns, output / "rolling_metrics.png")
    save_correlation_heatmap(return_matrix, output / "correlation_heatmap.png")
    save_allocation_chart(allocation, output / "allocation_chart.png")
    save_monthly_returns_heatmap(monthly_table, output / "monthly_returns_heatmap.png")

    # ── 7. Report ────────────────────────────────────────────────
    logger.info("Stage 6/7: Generating HTML report...")
    commentary_parts = [
        generate_portfolio_commentary(portfolio_summary),
        generate_strategy_commentary(all_backtests),
    ]
    risk_alert = generate_risk_alert(portfolio_summary)
    if risk_alert:
        commentary_parts.insert(0, risk_alert)
    commentary = " ".join(commentary_parts)

    # Key metrics for the report header cards
    row = portfolio_summary.iloc[0]
    key_metrics = [
        {"label": "Total Return", "value": f"{row.get('total_return', 0):.1%}"},
        {"label": "Sharpe Ratio", "value": f"{row.get('sharpe_ratio', 0):.2f}"},
        {"label": "Max Drawdown", "value": f"{row.get('max_drawdown', 0):.1%}"},
        {"label": "Volatility", "value": f"{row.get('annualized_volatility', 0):.1%}"},
    ]

    extra_sections = []
    # Add drawdown and risk charts to report
    extra_chart_names = [
        ("Portfolio Drawdown", "portfolio_drawdown.png"),
        ("Rolling Risk Metrics", "rolling_metrics.png"),
        ("Asset Correlations", "correlation_heatmap.png"),
        ("Asset Class Allocation", "allocation_chart.png"),
        ("Monthly Returns", "monthly_returns_heatmap.png"),
    ]
    for title, fname in extra_chart_names:
        extra_sections.append({
            "title": title,
            "content": f'<img src="{fname}" alt="{title}" />',
        })

    # Risk contribution table
    extra_sections.append({
        "title": "Risk Contribution by Asset",
        "content": dataframe_to_html(risk_contrib),
    })

    render_html_report(
        title=get_nested(cfg, "reporting.report_title", "Investment Analytics Report"),
        portfolio_table=dataframe_to_html(portfolio_summary, caption="Portfolio Performance"),
        backtest_table=dataframe_to_html(all_backtests, caption="Strategy Comparison"),
        chart_paths=chart_paths,
        output_path=output / "report.html",
        commentary=commentary,
        comparison_chart="strategy_comparison_nav.png",
        key_metrics=key_metrics,
        extra_sections=extra_sections,
    )

    # ── Summary ──────────────────────────────────────────────────
    elapsed = time.time() - t_start
    logger.info("Stage 7/7: Exporting summary bundle...")
    export_summary_bundle(portfolio_summary, all_backtests, output)

    run_summary = {
        "elapsed_seconds": round(elapsed, 1),
        "data_source": ingestion_result.source,
        "n_tickers": len(tickers),
        "n_strategies": len(result_map),
        "date_range": f"{prices['date'].min().date()} to {prices['date'].max().date()}",
        "output_dir": str(output.resolve()),
        "validation_passed": validation.passed,
    }

    logger.info("=" * 60)
    logger.info("Workflow completed in %.1f seconds", elapsed)
    logger.info("Outputs: %s", output.resolve())
    logger.info("=" * 60)

    return run_summary


if __name__ == "__main__":
    run_daily_workflow()
