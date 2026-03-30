"""
Table formatting for reports and dashboards.

Converts DataFrames into styled HTML tables and formatted strings
suitable for HTML reports, Streamlit dashboards, and console output.
"""

from __future__ import annotations

import pandas as pd

from investment_analytics.core.constants import PCT_FORMAT, BPS_FORMAT, DECIMAL_FORMAT

# Columns that should display as percentages
_PCT_COLUMNS = {
    "total_return", "annualized_return", "annualized_volatility",
    "downside_deviation", "max_drawdown", "active_return",
    "tracking_error", "benchmark_total_return", "benchmark_annualized_return",
    "var_95", "cvar_95", "hit_rate", "pct_positive_days",
    "gross_total_return", "net_total_return", "cost_impact",
    "cost_drag_ann", "weight", "port_weight", "bench_weight",
    "port_return", "bench_return", "allocation_effect",
    "selection_effect", "interaction_effect", "total_effect",
}

_DECIMAL_COLUMNS = {
    "sharpe_ratio", "sortino_ratio", "calmar_ratio", "beta",
    "alpha_jensen", "information_ratio", "profit_factor",
    "win_loss_ratio", "final_nav",
}


def dataframe_to_html(
    df: pd.DataFrame,
    caption: str | None = None,
    precision: int = 4,
) -> str:
    """Convert a DataFrame to a styled HTML table string."""
    styled = df.copy()

    for col in styled.columns:
        if col in _PCT_COLUMNS and pd.api.types.is_numeric_dtype(styled[col]):
            styled[col] = styled[col].apply(lambda x: f"{x:.2%}" if pd.notna(x) else "")
        elif col in _DECIMAL_COLUMNS and pd.api.types.is_numeric_dtype(styled[col]):
            styled[col] = styled[col].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "")

    html = styled.to_html(index=False, border=0, na_rep="—")
    if caption:
        html = f"<caption>{caption}</caption>\n{html}"
    return html


def format_summary_row(row: pd.Series) -> dict[str, str]:
    """Format a single summary row for display."""
    formatted = {}
    for key, value in row.items():
        if key in _PCT_COLUMNS and isinstance(value, (int, float)):
            formatted[key] = f"{value:.2%}"
        elif key in _DECIMAL_COLUMNS and isinstance(value, (int, float)):
            formatted[key] = f"{value:.4f}"
        elif isinstance(value, float):
            formatted[key] = f"{value:.4f}"
        else:
            formatted[key] = str(value)
    return formatted


def console_summary(df: pd.DataFrame, title: str = "") -> str:
    """Format a summary DataFrame for console output."""
    lines = []
    if title:
        lines.append(f"\n{'=' * 60}")
        lines.append(f"  {title}")
        lines.append(f"{'=' * 60}")

    for _, row in df.iterrows():
        formatted = format_summary_row(row)
        for key, val in formatted.items():
            lines.append(f"  {key:30s} {val}")
        lines.append(f"{'─' * 60}")

    return "\n".join(lines)
