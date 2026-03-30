# Multi-Asset Investment Data & Portfolio Analytics Platform

A Python-based investment analytics platform that automates market data ingestion,
portfolio risk monitoring, systematic strategy research, and stakeholder reporting.

Built to support the kind of data-driven investment workflows found in buy-side
portfolio management teams: repeatable data pipelines, transparent analytics,
backtesting with realistic cost assumptions, and presentation-ready outputs.

## What This Does

The platform runs a config-driven daily workflow that:

1. **Ingests** daily market data (Yahoo Finance with offline mock fallback)
2. **Cleans and validates** prices through a multi-stage quality pipeline
3. **Computes portfolio analytics** — returns, risk, drawdowns, exposures, attribution
4. **Runs systematic strategy backtests** — momentum, trend-following, mean reversion, risk parity
5. **Generates reports** — HTML dashboards, NAV charts, correlation heatmaps, risk decomposition
6. **Exports structured data** — CSV, JSON, and DuckDB for downstream consumption

## Quick Start

```bash
# Install
pip install -r requirements.txt
pip install -e .

# Run the full workflow
make run

# Or step by step
make pipeline      # ingest + clean + validate
make analytics     # portfolio risk and return metrics
make backtest      # run all strategy backtests
make report        # generate HTML report

# Interactive dashboard
make dashboard
```

## Project Structure

```
src/investment_analytics/
├── core/           Configuration, logging, constants, exceptions
├── data/           Schemas, validation, cleaning, normalisation, DuckDB storage
├── ingestion/      Market data (yfinance + mock), benchmark, holdings, macro
├── analytics/      Returns, risk (VaR/CVaR/beta), drawdown, exposure, attribution
├── research/       Signal generators, factor models, ranking, walk-forward evaluation
├── backtesting/    Engine with transaction costs, performance metrics, strategy runner
├── reporting/      Charts, tables, HTML report builder, data exporters
├── dashboard/      Streamlit application for interactive analytics
├── automation/     End-to-end workflow orchestration
└── ai_assist/      Template-based commentary and risk alerts

scripts/            CLI entry points for each pipeline stage
tests/              pytest suite with fixtures and full workflow test
configs/            YAML configuration (tickers, parameters, reporting)
docs/               Architecture, data dictionary
```

## Key Design Decisions

**Config-driven, not hard-coded.** Tickers, date ranges, cost assumptions, and strategy
parameters all live in `configs/config.yaml`. Change the config, re-run the workflow,
get different results. This matters for repeatability and audit trails.

**Real data with offline fallback.** Yahoo Finance provides actual market data, but the
platform falls back to deterministic mock data (geometric Brownian motion with per-ticker
calibrated parameters) so CI pipelines and demos run without network access.

**Transaction costs and slippage in backtests.** The backtesting engine deducts
configurable per-trade costs (basis points) and slippage from every rebalance.
Asset-class-aware cost models are also available. Backtests without cost assumptions
overstate performance and mislead decision-makers.

**Institutional-grade risk metrics.** Beyond Sharpe ratio: Sortino, Calmar, VaR,
CVaR (Expected Shortfall), tracking error, information ratio, Jensen's alpha,
Brinson attribution, marginal contribution to risk, and factor exposure regression.

**DuckDB integration.** An optional lightweight database layer for structured storage
and SQL-based querying of price and backtest data. No server required.

**Separation of compute and presentation.** Analytics modules produce DataFrames.
Reporting modules consume DataFrames. The Streamlit dashboard reads pre-computed CSV
files, so it starts instantly without re-running the pipeline.

## Strategies

| Strategy | Logic | Key Parameters |
|----------|-------|----------------|
| **Momentum** | Go long the top N performers over a lookback period, skip recent days to avoid reversal. Optional inverse-vol weighting. | `lookback`, `skip`, `top_n`, `vol_adjust` |
| **Moving Average** | Go long when short MA > long MA. Supports both SMA and EMA. Equal weight across all positive signals. | `short_window`, `long_window`, `use_ema` |
| **Mean Reversion** | Go long when z-score < −threshold, short when > +threshold. Stateful: hold until exit z-score crossed. | `window`, `entry_z`, `exit_z` |
| **Risk Parity** | Inverse volatility weighting. Each asset contributes roughly equally to total portfolio risk. Monthly rebalance. | `vol_window`, `rebalance_freq` |
| **Blended** | Combine any set of the above strategies with configurable blend weights. | `strategies`, `blend_weights` |

## Analytics Coverage

**Portfolio level:** total return, annualised return, volatility, downside deviation,
Sharpe, Sortino, Calmar, max drawdown (depth + duration), VaR, CVaR, skewness, kurtosis.

**Benchmark-relative:** active return, beta, Jensen's alpha, tracking error, information
ratio, Brinson single-period attribution (allocation + selection + interaction effects).

**Factor analysis:** construct momentum, value proxy, and low-vol factors from the universe,
run factor regression, compute rolling factor exposures.

**Risk decomposition:** marginal contribution to risk (MCTR), percentage contribution to
risk (PCTR) by asset, Herfindahl concentration index, effective N.

**Rolling metrics:** rolling volatility, Sharpe, beta, drawdown, tracking error,
information ratio, and a volatility-based regime classifier.

## Testing

```bash
make test        # run all tests
make test-cov    # with coverage report
make lint        # ruff linter
```

The test suite covers data cleaning edge cases, validation error paths, return and risk
calculation accuracy, signal generation constraints (weights sum to 1), backtest cost
mechanics, report rendering, config loading, and end-to-end workflow execution.

## Configuration

Edit `configs/config.yaml` to adjust:

```yaml
data:
  source: auto           # auto | yfinance | mock
  tickers:
    - SPY               # S&P 500
    - EFA               # EAFE International
    - AGG               # US Aggregate Bond
    - GLD               # Gold
    - FNZ.NZ            # NZ Top 50 ETF
    - MEL.NZ            # Meridian Energy
    - SPK.NZ            # Spark NZ

portfolio:
  benchmark: SPY
  base_currency: NZD
  risk_free_rate: 0.0375  # NZ OCR proxy

backtest:
  transaction_cost_bps: 5
  strategies: [momentum, moving_average, mean_reversion, risk_parity]
```

The platform supports both global and NZ-listed securities. When `source: auto`,
it fetches real market data from Yahoo Finance and falls back to deterministic
mock data when offline.

## Data Management

The feature store supports incremental updates via `update_if_stale()` and
`append_new_data()`. When running the daily workflow, only new data since the
last cached date is fetched and appended, avoiding full re-ingestion. Each
saved dataset includes a `.meta.json` sidecar tracking row count, date range,
checksum, and timestamp for data lineage and freshness checks.

## Output Artifacts

The workflow writes to `data/exports/`, producing:

- `report.html` — self-contained HTML report with charts, tables, and commentary
- `portfolio_summary.csv` — full performance and risk summary
- `backtest_summary.csv` — side-by-side strategy comparison
- `{strategy}_backtest_results.csv` — daily backtest time series
- `{strategy}_weights.csv` — daily weight schedule
- `risk_contribution.csv` — per-asset risk decomposition
- `allocation.csv` — asset class weight breakdown
- `monthly_returns.csv` — calendar month return table
- `*.png` — NAV curves, drawdown profiles, correlation heatmaps, allocation charts

## Not Production Software

This platform demonstrates the tooling and workflow patterns used in investment
technology roles. A production system would additionally require:

- Stronger data contracts and schema enforcement at ingestion
- Monitoring, alerting, and observability (e.g. Datadog, PagerDuty)
- Access control and audit logging
- Deployment infrastructure (Kubernetes, Airflow, or similar)
- Reconciliation against official NAV/performance sources
- Compliance review of any live trading signals

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — system design and module responsibilities
- [`docs/data_dictionary.md`](docs/data_dictionary.md) — dataset schemas and field descriptions
