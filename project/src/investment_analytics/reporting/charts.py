"""
Chart generation for reports and exports.

Produces publication-quality matplotlib charts for NAV curves,
drawdown profiles, correlation heatmaps, allocation breakdowns,
and rolling metric visualisations.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from investment_analytics.analytics.drawdown import drawdown_series

logger = logging.getLogger(__name__)

# ── Style defaults ───────────────────────────────────────────────
_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]
_FIG_DPI = 150
_FONT_SIZE = 9

plt.rcParams.update({
    "font.size": _FONT_SIZE,
    "axes.titlesize": 11,
    "axes.labelsize": _FONT_SIZE,
    "figure.dpi": _FIG_DPI,
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=_FIG_DPI)
    plt.close(fig)
    logger.debug("Saved chart to %s", path)


# ── NAV Charts ───────────────────────────────────────────────────


def save_nav_chart(
    df: pd.DataFrame,
    output_path: str | Path,
    title: str = "Strategy NAV",
    benchmark_df: pd.DataFrame | None = None,
) -> None:
    """Single strategy NAV chart with optional benchmark overlay."""
    output_path = Path(output_path)
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(pd.to_datetime(df["date"]), df["nav"], color=_COLORS[0], linewidth=1.2, label="Strategy")

    if benchmark_df is not None and "nav" in benchmark_df.columns:
        ax.plot(
            pd.to_datetime(benchmark_df["date"]),
            benchmark_df["nav"],
            color=_COLORS[1],
            linewidth=1.0,
            linestyle="--",
            alpha=0.7,
            label="Benchmark",
        )
        ax.legend(loc="upper left", framealpha=0.9)

    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("NAV")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    _save(fig, output_path)


def save_multi_nav_chart(
    results_by_strategy: dict[str, pd.DataFrame],
    output_path: str | Path,
    title: str = "Strategy NAV Comparison",
) -> None:
    """Overlay NAV curves for multiple strategies."""
    output_path = Path(output_path)
    fig, ax = plt.subplots(figsize=(10, 5))

    for i, (strategy, df) in enumerate(results_by_strategy.items()):
        color = _COLORS[i % len(_COLORS)]
        ax.plot(
            pd.to_datetime(df["date"]),
            df["nav"],
            color=color,
            linewidth=1.1,
            label=strategy.replace("_", " ").title(),
        )

    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("NAV")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    _save(fig, output_path)


# ── Drawdown Charts ──────────────────────────────────────────────


def save_drawdown_chart(
    returns: pd.Series,
    output_path: str | Path,
    title: str = "Drawdown Profile",
) -> None:
    """Underwater (drawdown) chart."""
    output_path = Path(output_path)
    dd = drawdown_series(returns)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(dd.index, dd.values, 0, color="#d62728", alpha=0.4)
    ax.plot(dd.index, dd.values, color="#d62728", linewidth=0.8)
    ax.set_title(title)
    ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.set_ylim(top=0.01)
    _save(fig, output_path)


# ── Rolling Metrics Chart ────────────────────────────────────────


def save_rolling_metrics_chart(
    returns: pd.Series,
    output_path: str | Path,
    window: int = 63,
    title: str = "Rolling Risk Metrics",
) -> None:
    """Rolling volatility and Sharpe ratio dual-axis chart."""
    from investment_analytics.analytics.rolling_metrics import rolling_sharpe

    output_path = Path(output_path)
    ann_vol = returns.rolling(window, min_periods=window // 2).std() * np.sqrt(252)
    r_sharpe = rolling_sharpe(returns, window=window)

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()

    ax1.plot(ann_vol.index, ann_vol.values, color=_COLORS[0], linewidth=1.0, label="Rolling Vol")
    ax1.set_ylabel("Annualized Volatility", color=_COLORS[0])
    ax1.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))

    ax2.plot(r_sharpe.index, r_sharpe.values, color=_COLORS[1], linewidth=1.0, alpha=0.8, label="Rolling Sharpe")
    ax2.set_ylabel("Sharpe Ratio", color=_COLORS[1])
    ax2.axhline(0, color="grey", linewidth=0.5, linestyle="--")

    ax1.set_title(title)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", framealpha=0.9)
    _save(fig, output_path)


# ── Correlation Heatmap ──────────────────────────────────────────


def save_correlation_heatmap(
    return_matrix: pd.DataFrame,
    output_path: str | Path,
    title: str = "Asset Return Correlations",
) -> None:
    """Correlation heatmap of asset returns."""
    output_path = Path(output_path)
    corr = return_matrix.corr()
    n = len(corr)

    fig, ax = plt.subplots(figsize=(max(6, n * 0.8), max(5, n * 0.7)))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr.index, fontsize=8)

    # Add correlation values
    for i in range(n):
        for j in range(n):
            val = corr.iloc[i, j]
            color = "white" if abs(val) > 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color=color)

    fig.colorbar(im, ax=ax, shrink=0.8, label="Correlation")
    ax.set_title(title)
    _save(fig, output_path)


# ── Allocation Chart ─────────────────────────────────────────────


def save_allocation_chart(
    allocation_df: pd.DataFrame,
    output_path: str | Path,
    title: str = "Portfolio Allocation",
) -> None:
    """Horizontal bar chart of asset class allocation."""
    output_path = Path(output_path)

    fig, ax = plt.subplots(figsize=(8, max(4, len(allocation_df) * 0.5)))
    y_pos = range(len(allocation_df))
    bars = ax.barh(
        y_pos,
        allocation_df["weight"].values,
        color=_COLORS[: len(allocation_df)],
        height=0.6,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(allocation_df["asset_class"].values)
    ax.set_xlabel("Weight")
    ax.set_title(title)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))

    for bar, val in zip(bars, allocation_df["weight"].values):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.1%}", va="center", fontsize=8)

    _save(fig, output_path)


# ── Monthly Returns Heatmap ──────────────────────────────────────


def save_monthly_returns_heatmap(
    monthly_table: pd.DataFrame,
    output_path: str | Path,
    title: str = "Monthly Returns (%)",
) -> None:
    """Calendar heatmap of monthly returns."""
    output_path = Path(output_path)
    data = monthly_table.drop(columns=["Year"], errors="ignore").astype(float)

    fig, ax = plt.subplots(figsize=(12, max(3, len(data) * 0.6)))
    im = ax.imshow(data.values * 100, cmap="RdYlGn", aspect="auto", vmin=-8, vmax=8)

    ax.set_xticks(range(data.shape[1]))
    ax.set_xticklabels(data.columns, fontsize=8)
    ax.set_yticks(range(data.shape[0]))
    ax.set_yticklabels(data.index, fontsize=8)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data.iloc[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val * 100:.1f}", ha="center", va="center", fontsize=7)

    fig.colorbar(im, ax=ax, shrink=0.8, label="Return (%)")
    ax.set_title(title)
    _save(fig, output_path)
