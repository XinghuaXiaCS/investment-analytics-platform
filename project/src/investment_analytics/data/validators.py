"""
Data quality validation for ingested market data.

Provides both schema-level (column existence, types) and
content-level (stale prices, outlier returns, gaps) checks.
Validation results are collected so callers can inspect all issues,
not just the first failure.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

from investment_analytics.core.exceptions import DataValidationError

logger = logging.getLogger(__name__)

REQUIRED_PRICE_COLUMNS = {"date", "ticker", "close"}
MAX_DAILY_RETURN = 0.50  # flag single-day moves > 50%
MAX_STALE_DAYS = 5  # flag tickers with N+ consecutive identical closes


@dataclass
class ValidationResult:
    """Container for validation outcomes."""

    passed: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)
        self.passed = False

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)

    def raise_if_failed(self) -> None:
        if not self.passed:
            raise DataValidationError(
                f"Validation failed with {len(self.errors)} error(s):\n"
                + "\n".join(f"  - {e}" for e in self.errors)
            )

    def summary(self) -> str:
        lines = [f"Passed: {self.passed}"]
        if self.errors:
            lines.append(f"Errors ({len(self.errors)}):")
            lines.extend(f"  - {e}" for e in self.errors)
        if self.warnings:
            lines.append(f"Warnings ({len(self.warnings)}):")
            lines.extend(f"  - {w}" for w in self.warnings)
        return "\n".join(lines)


def validate_price_data(
    df: pd.DataFrame,
    required_tickers: Sequence[str] | None = None,
    raise_on_fail: bool = True,
) -> ValidationResult:
    """Run all validation checks on a price DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain at least ``date``, ``ticker``, ``close`` columns.
    required_tickers : list[str], optional
        If provided, check that all expected tickers are present.
    raise_on_fail : bool
        If True, raises DataValidationError on any error.

    Returns
    -------
    ValidationResult
    """
    result = ValidationResult()

    # ── Schema checks ────────────────────────────────────────────
    _check_required_columns(df, result)
    if not result.passed:
        if raise_on_fail:
            result.raise_if_failed()
        return result

    _check_no_null_closes(df, result)
    _check_positive_prices(df, result)
    _check_date_types(df, result)

    # ── Content checks ───────────────────────────────────────────
    _check_duplicate_rows(df, result)
    _check_outlier_returns(df, result)
    _check_stale_prices(df, result)
    _check_date_gaps(df, result)

    if required_tickers:
        _check_ticker_coverage(df, required_tickers, result)

    if result.warnings:
        for w in result.warnings:
            logger.warning("Validation warning: %s", w)
    if not result.passed:
        for e in result.errors:
            logger.error("Validation error: %s", e)
        if raise_on_fail:
            result.raise_if_failed()

    return result


# ── Individual check functions ───────────────────────────────────


def _check_required_columns(df: pd.DataFrame, result: ValidationResult) -> None:
    missing = REQUIRED_PRICE_COLUMNS - set(df.columns)
    if missing:
        result.add_error(f"Missing required columns: {sorted(missing)}")


def _check_no_null_closes(df: pd.DataFrame, result: ValidationResult) -> None:
    null_count = df["close"].isna().sum()
    if null_count > 0:
        result.add_error(f"Found {null_count} null close prices.")


def _check_positive_prices(df: pd.DataFrame, result: ValidationResult) -> None:
    neg_count = (df["close"] <= 0).sum()
    if neg_count > 0:
        result.add_error(f"Found {neg_count} non-positive close prices.")


def _check_date_types(df: pd.DataFrame, result: ValidationResult) -> None:
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        result.add_warning("Column 'date' is not datetime type; consider converting.")


def _check_duplicate_rows(df: pd.DataFrame, result: ValidationResult) -> None:
    dupes = df.duplicated(subset=["date", "ticker"], keep=False).sum()
    if dupes > 0:
        result.add_warning(f"Found {dupes} duplicate (date, ticker) rows.")


def _check_outlier_returns(df: pd.DataFrame, result: ValidationResult) -> None:
    """Flag any single-day return exceeding MAX_DAILY_RETURN."""
    sorted_df = df.sort_values(["ticker", "date"])
    returns = sorted_df.groupby("ticker")["close"].pct_change().abs()
    extreme = returns[returns > MAX_DAILY_RETURN]
    if len(extreme) > 0:
        tickers = sorted_df.loc[extreme.index, "ticker"].unique().tolist()
        result.add_warning(
            f"Found {len(extreme)} daily return(s) exceeding {MAX_DAILY_RETURN:.0%} "
            f"in tickers: {tickers}"
        )


def _check_stale_prices(df: pd.DataFrame, result: ValidationResult) -> None:
    """Flag tickers with consecutive identical close prices."""
    for ticker, group in df.groupby("ticker"):
        closes = group.sort_values("date")["close"]
        if len(closes) < 2:
            continue
        streak = (closes.diff().eq(0)).astype(int)
        # count consecutive runs of zeros
        runs = streak.groupby((streak != streak.shift()).cumsum()).sum()
        max_run = runs.max()
        if max_run >= MAX_STALE_DAYS:
            result.add_warning(
                f"Ticker {ticker} has {max_run} consecutive stale close prices."
            )


def _check_date_gaps(df: pd.DataFrame, result: ValidationResult) -> None:
    """Warn if any ticker has gaps > 5 business days."""
    for ticker, group in df.groupby("ticker"):
        dates = pd.to_datetime(group["date"]).sort_values()
        if len(dates) < 2:
            continue
        bday_diff = dates.diff().dt.days
        max_gap = bday_diff.max()
        if max_gap is not None and max_gap > 7:
            result.add_warning(
                f"Ticker {ticker} has a {max_gap}-day gap in price history."
            )


def _check_ticker_coverage(
    df: pd.DataFrame, required: Sequence[str], result: ValidationResult
) -> None:
    present = set(df["ticker"].unique())
    missing = set(t.upper() for t in required) - present
    if missing:
        result.add_error(f"Missing required tickers: {sorted(missing)}")
