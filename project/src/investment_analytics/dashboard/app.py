"""
Streamlit dashboard application.

Provides an interactive interface for portfolio monitoring,
strategy comparison, and risk analytics.

Run with:
    streamlit run src/investment_analytics/dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure src is importable when running directly
_src = Path(__file__).resolve().parents[2]
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from investment_analytics.dashboard.data_provider import (
    load_backtest_results,
    load_portfolio_summary,
    load_strategy_timeseries,
    load_price_data,
    load_allocation,
    get_available_strategies,
)
from investment_analytics.dashboard.layout import (
    render_header,
    metric_row,
    format_pct,
    format_decimal,
    styled_dataframe,
)
from investment_analytics.analytics.returns import compute_return_matrix
from investment_analytics.analytics.risk import correlation_matrix

render_header()

# ── Sidebar ──────────────────────────────────────────────────────
st.sidebar.header("Controls")
export_dir = Path(st.sidebar.text_input("Data directory", value="data/exports"))

try:
    portfolio_summary = load_portfolio_summary(export_dir)
    backtest_summary = load_backtest_results(export_dir)
    available_strategies = get_available_strategies(export_dir)
except FileNotFoundError as e:
    st.error(f"Data not found: {e}")
    st.info("Run the workflow first: `python -m investment_analytics.automation.workflow`")
    st.stop()

# ── Top-level Metrics ────────────────────────────────────────────
st.header("Portfolio Overview")
row = portfolio_summary.iloc[0]
metric_row({
    "Total Return": format_pct(row.get("total_return", 0)),
    "Ann. Volatility": format_pct(row.get("annualized_volatility", 0)),
    "Sharpe Ratio": format_decimal(row.get("sharpe_ratio", 0)),
    "Max Drawdown": format_pct(row.get("max_drawdown", 0)),
})

col1, col2 = st.columns(2)
with col1:
    metric_row({
        "Sortino": format_decimal(row.get("sortino_ratio", 0)),
        "VaR (95%)": format_pct(row.get("var_95", 0)),
    }, cols=2)
with col2:
    if "beta" in row:
        metric_row({
            "Beta": format_decimal(row.get("beta", 0)),
            "Info Ratio": format_decimal(row.get("information_ratio", 0)),
        }, cols=2)

# ── Strategy Comparison ──────────────────────────────────────────
st.header("Strategy Comparison")

# Key columns for display
display_cols = [c for c in [
    "strategy", "total_return", "annualized_return", "annualized_volatility",
    "sharpe_ratio", "sortino_ratio", "max_drawdown", "calmar_ratio",
    "avg_daily_turnover", "total_cost", "final_nav",
] if c in backtest_summary.columns]

styled_dataframe(backtest_summary[display_cols])

# ── Strategy Deep Dive ───────────────────────────────────────────
st.header("Strategy Deep Dive")

if not available_strategies:
    st.warning("No strategy results found.")
    st.stop()

selected = st.selectbox("Select strategy", available_strategies)
strategy_df = load_strategy_timeseries(selected, export_dir)

tab1, tab2, tab3 = st.tabs(["NAV & Returns", "Risk Analysis", "Trading Activity"])

with tab1:
    left, right = st.columns([3, 1])
    with left:
        st.subheader(f"{selected.replace('_', ' ').title()} — NAV")
        chart_data = strategy_df.set_index("date")[["nav"]]
        st.line_chart(chart_data)

    with right:
        st.subheader("Latest")
        if not strategy_df.empty:
            last = strategy_df.iloc[-1]
            st.metric("Final NAV", f"{last['nav']:.4f}")
            st.metric("Last Return", f"{last['strategy_return']:.4%}")

    st.subheader("Cumulative Return Distribution")
    st.bar_chart(strategy_df.set_index("date")[["strategy_return"]].resample("ME").sum())

with tab2:
    st.subheader("Drawdown Profile")
    equity = (1 + strategy_df["strategy_return"].fillna(0)).cumprod()
    peak = equity.cummax()
    dd = equity / peak - 1
    dd_df = pd.DataFrame({"date": strategy_df["date"], "drawdown": dd.values}).set_index("date")
    st.area_chart(dd_df)

    st.subheader("Rolling 63-day Volatility")
    import numpy as np
    rolling_vol = strategy_df["strategy_return"].rolling(63).std() * np.sqrt(252)
    vol_df = pd.DataFrame({"date": strategy_df["date"], "volatility": rolling_vol.values}).set_index("date")
    st.line_chart(vol_df)

with tab3:
    st.subheader("Daily Turnover")
    if "turnover" in strategy_df.columns:
        to_df = strategy_df[["date", "turnover"]].set_index("date")
        st.bar_chart(to_df)
        st.metric("Avg Daily Turnover", f"{strategy_df['turnover'].mean():.4f}")
        st.metric("Total Turnover", f"{strategy_df['turnover'].sum():.2f}")

    if "cost" in strategy_df.columns:
        st.subheader("Cumulative Costs")
        cost_df = pd.DataFrame({
            "date": strategy_df["date"],
            "cumulative_cost": strategy_df["cost"].cumsum(),
        }).set_index("date")
        st.line_chart(cost_df)

# ── Correlation Matrix ───────────────────────────────────────────
st.header("Asset Correlations")
try:
    prices = load_price_data(export_dir)
    ret_matrix = compute_return_matrix(prices)
    corr = correlation_matrix(ret_matrix)
    st.dataframe(corr.style.background_gradient(cmap="RdBu_r", vmin=-1, vmax=1).format("{:.2f}"),
                 use_container_width=True)
except Exception as e:
    st.warning(f"Could not load correlation data: {e}")

# ── Allocation ───────────────────────────────────────────────────
st.header("Portfolio Allocation")
try:
    alloc = load_allocation(export_dir)
    if not alloc.empty:
        st.bar_chart(alloc.set_index("asset_class")["weight"])
    else:
        st.info("Allocation data not available.")
except Exception:
    st.info("Allocation data not available.")

# ── Raw Data ─────────────────────────────────────────────────────
with st.expander("View Raw Backtest Data"):
    st.dataframe(strategy_df.tail(50), use_container_width=True)
