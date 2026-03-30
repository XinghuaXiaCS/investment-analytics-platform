"""
Global constants for investment analytics.

Trading calendars, default parameters, and asset class definitions
used across the platform.
"""

# ── Trading Calendar ─────────────────────────────────────────────
TRADING_DAYS_PER_YEAR = 252
TRADING_DAYS_PER_MONTH = 21
TRADING_DAYS_PER_WEEK = 5
MONTHS_PER_YEAR = 12

# ── Default Risk Parameters ─────────────────────────────────────
DEFAULT_RISK_FREE_RATE = 0.03  # annualised, NZD OCR proxy
DEFAULT_CONFIDENCE_LEVEL = 0.95
DEFAULT_CVAR_LEVEL = 0.95

# ── Transaction Cost Defaults (bps) ─────────────────────────────
DEFAULT_EQUITY_COST_BPS = 5.0
DEFAULT_BOND_COST_BPS = 3.0
DEFAULT_COMMODITY_COST_BPS = 8.0
DEFAULT_SLIPPAGE_BPS = 2.0

# ── Backtest Defaults ────────────────────────────────────────────
DEFAULT_LOOKBACK_DAYS = 252
DEFAULT_REBALANCE_FREQUENCY = "monthly"
MIN_HISTORY_DAYS = 60  # minimum data points before generating signals

# ── Asset Class Labels ───────────────────────────────────────────
ASSET_CLASS_MAP = {
    "SPY": "US Equity",
    "QQQ": "US Equity",
    "IWM": "US Equity",
    "EFA": "Intl Equity",
    "EEM": "EM Equity",
    "AGG": "US Fixed Income",
    "TLT": "US Long Duration",
    "LQD": "US IG Credit",
    "HYG": "US HY Credit",
    "GLD": "Commodities",
    "DBC": "Commodities",
    "VNQ": "Real Estate",
    "FXA": "NZD/AUD Proxy",
    # NZ market
    "FNZ.NZ": "NZ Equity",
    "AIA.NZ": "NZ Equity",
    "MEL.NZ": "NZ Equity",
    "SPK.NZ": "NZ Equity",
}

ASSET_CLASS_ORDER = [
    "NZ Equity",
    "US Equity",
    "Intl Equity",
    "EM Equity",
    "US Fixed Income",
    "US Long Duration",
    "US IG Credit",
    "US HY Credit",
    "Commodities",
    "Real Estate",
    "NZD/AUD Proxy",
]

# ── Formatting ───────────────────────────────────────────────────
PCT_FORMAT = "{:.2%}"
BPS_FORMAT = "{:.1f} bps"
DECIMAL_FORMAT = "{:.4f}"
