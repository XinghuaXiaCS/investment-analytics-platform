# Data Dictionary

## Core Datasets

### Prices (`processed_prices.csv`)

| Column | Type | Description |
|--------|------|-------------|
| `date` | datetime | Trading date |
| `ticker` | string | Normalised asset symbol (uppercase) |
| `close` | float | Adjusted closing price |
| `volume` | float | Daily trading volume (if available) |
| `asset_class` | string | Asset class label (e.g. "US Equity", "Commodities") |

### Portfolio Weights (`portfolio_weights.csv`)

| Column | Type | Description |
|--------|------|-------------|
| `ticker` | string | Asset symbol |
| `quantity` | float | Number of units held |
| `asset_class` | string | Asset class label |
| `currency` | string | Denomination currency |
| `close` | float | Latest close price |
| `market_value` | float | quantity × close |
| `weight` | float | Market value weight (sums to 1.0) |

### Backtest Results (`{strategy}_backtest_results.csv`)

| Column | Type | Description |
|--------|------|-------------|
| `date` | datetime | Trading date |
| `gross_return` | float | Daily return before costs |
| `turnover` | float | Daily two-way turnover (sum of absolute weight changes) |
| `cost` | float | Transaction cost deducted on this day |
| `strategy_return` | float | Net daily return (gross − cost) |
| `nav` | float | Net asset value (cumulative product of 1 + strategy_return) |
| `strategy` | string | Strategy name |

### Backtest Summary (`backtest_summary.csv`)

| Column | Type | Description |
|--------|------|-------------|
| `strategy` | string | Strategy name |
| `total_return` | float | Cumulative compounded return |
| `annualized_return` | float | Geometric annualised return |
| `annualized_volatility` | float | Annualised std dev of daily returns |
| `sharpe_ratio` | float | Annualised Sharpe ratio |
| `sortino_ratio` | float | Annualised Sortino ratio (downside only) |
| `max_drawdown` | float | Worst peak-to-trough decline |
| `calmar_ratio` | float | Ann. return / abs(max drawdown) |
| `var_95` | float | Historical 95% daily Value-at-Risk |
| `cvar_95` | float | Conditional VaR (expected shortfall) |
| `hit_rate` | float | Fraction of positive-return days |
| `profit_factor` | float | Sum(gains) / sum(losses) |
| `avg_daily_turnover` | float | Mean daily turnover |
| `total_cost` | float | Total transaction costs over the period |
| `cost_drag_ann` | float | Annualised cost drag |
| `final_nav` | float | Terminal NAV |

### Risk Contribution (`risk_contribution.csv`)

| Column | Type | Description |
|--------|------|-------------|
| `ticker` | string | Asset symbol |
| `weight` | float | Portfolio weight |
| `mctr` | float | Marginal contribution to risk |
| `risk_contribution` | float | Absolute risk contribution (weight × MCTR) |
| `pct_contribution` | float | Percentage of total portfolio risk |
