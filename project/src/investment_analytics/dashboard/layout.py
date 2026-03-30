"""
Dashboard layout and component helpers.

Provides reusable Streamlit layout functions for consistent
styling across the dashboard pages.
"""

from __future__ import annotations

import streamlit as st
import pandas as pd


def render_header() -> None:
    """Render the dashboard header and navigation."""
    st.set_page_config(
        page_title="Investment Analytics",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("Investment Analytics Dashboard")
    st.caption("Portfolio monitoring, strategy comparison, and risk analytics")


def metric_row(data: dict[str, str], cols: int = 4) -> None:
    """Display a row of metric cards."""
    columns = st.columns(cols)
    items = list(data.items())
    for i, (label, value) in enumerate(items):
        col = columns[i % cols]
        col.metric(label, value)


def format_pct(value: float) -> str:
    """Format a float as a percentage string."""
    return f"{value:.2%}"


def format_decimal(value: float, places: int = 2) -> str:
    """Format a decimal value."""
    return f"{value:.{places}f}"


def styled_dataframe(df: pd.DataFrame) -> None:
    """Display a formatted dataframe with column formatting."""
    pct_cols = [c for c in df.columns if any(
        k in c.lower() for k in ["return", "vol", "drawdown", "tracking", "weight", "hit_rate"]
    )]
    format_dict = {c: "{:.2%}" for c in pct_cols if pd.api.types.is_numeric_dtype(df[c])}

    dec_cols = [c for c in df.columns if any(
        k in c.lower() for k in ["sharpe", "sortino", "calmar", "beta", "alpha", "ratio", "nav"]
    )]
    format_dict.update({c: "{:.3f}" for c in dec_cols if pd.api.types.is_numeric_dtype(df[c])})

    st.dataframe(df.style.format(format_dict), use_container_width=True)
