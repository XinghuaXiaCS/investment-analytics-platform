# Architecture

## System Overview

The Investment Analytics Platform follows a layered pipeline architecture where each stage produces
well-defined outputs consumed by downstream stages. This design supports both automated scheduled
runs and interactive ad-hoc analysis.

```
┌─────────────┐    ┌──────────────┐    ┌────────────────┐    ┌───────────────┐
│   Config     │───>│  Ingestion   │───>│   Cleaning &   │───>│   Processed   │
│  (YAML)      │    │  (yfinance / │    │   Validation   │    │  Price Store   │
│              │    │   mock API)  │    │                │    │  (CSV/DuckDB)  │
└─────────────┘    └──────────────┘    └────────────────┘    └───────┬───────┘
                                                                     │
                                              ┌──────────────────────┼──────────────────────┐
                                              ▼                      ▼                      ▼
                                    ┌──────────────┐      ┌──────────────┐      ┌──────────────┐
                                    │  Portfolio    │      │  Systematic  │      │   Factor     │
                                    │  Analytics    │      │  Strategy    │      │   Research   │
                                    │  (risk, ret,  │      │  Engine      │      │              │
                                    │   exposure)   │      │  (backtest)  │      │              │
                                    └──────┬───────┘      └──────┬───────┘      └──────┬───────┘
                                           │                     │                     │
                                           └─────────┬──────────┘─────────────────────┘
                                                      ▼
                                           ┌──────────────────┐
                                           │   Reporting &    │
                                           │   Dashboard      │
                                           │  (HTML, charts,  │
                                           │   Streamlit)     │
                                           └──────────────────┘
```

## Design Principles

### 1. Config-driven workflows
All parameters — tickers, date ranges, cost assumptions, strategy settings — live in YAML
configuration files. This makes workflows repeatable and auditable, and avoids hard-coded
assumptions scattered across the codebase.

### 2. Layered data processing
Raw data flows through ingestion → cleaning → validation → storage before reaching analytics.
Each layer has its own quality checks. This prevents garbage-in-garbage-out problems that are
common in ad-hoc analysis environments.

### 3. Offline-safe
Real market data is fetched via Yahoo Finance when available, but the platform falls back
gracefully to deterministic mock data. This ensures CI pipelines run without network access
and demos work anywhere.

### 4. Separation of computation and presentation
Analytics modules produce DataFrames. Reporting modules consume DataFrames and produce
charts, tables, and HTML. The Streamlit dashboard reads pre-computed CSVs, so it starts
instantly without re-running the pipeline.

### 5. Institutional-grade metrics
The analytics layer provides the metrics that buy-side investment teams actually use:
Sharpe/Sortino/Calmar ratios, VaR/CVaR, tracking error, information ratio, Brinson
attribution, marginal contribution to risk, and factor exposure analysis.

## Module Responsibilities

| Module | Responsibility |
|--------|----------------|
| `core/` | Configuration, logging, constants, exceptions, shared utilities |
| `data/` | Schemas, validation, cleaning, normalisation, storage (CSV/DuckDB) |
| `ingestion/` | Market data (yfinance + mock), benchmark, holdings, macro data |
| `analytics/` | Returns, risk, drawdown, exposure, attribution, rolling metrics |
| `research/` | Signal generation, factor models, ranking, walk-forward evaluation |
| `backtesting/` | Engine, transaction costs, performance summary, strategy runner |
| `reporting/` | Charts, tables, HTML report, data exporters |
| `dashboard/` | Streamlit application, data provider, layout helpers |
| `automation/` | End-to-end workflow orchestration |
| `ai_assist/` | Template-based commentary generation, risk alerts |

## Data Flow

1. **Config** → defines universe, date range, strategy parameters
2. **Ingestion** → fetches raw prices, constructs benchmark series
3. **Data layer** → cleans, validates, normalises, stores
4. **Analytics** → computes returns, risk metrics, portfolio summary
5. **Research** → generates strategy signals (momentum, MA, mean reversion, risk parity)
6. **Backtesting** → simulates strategy P&L with transaction costs
7. **Reporting** → produces charts, tables, HTML report
8. **Dashboard** → serves interactive analytics via Streamlit
