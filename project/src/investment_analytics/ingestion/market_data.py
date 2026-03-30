"""
Market data ingestion layer.

Supports multiple data sources with automatic fallback:
    1. Yahoo Finance (via yfinance) — real market data
    2. Deterministic mock data — for offline / CI environments

The ``fetch_market_data`` function is the primary entry point.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from investment_analytics.core.exceptions import DataIngestionError
from investment_analytics.ingestion.mock_api_client import generate_mock_prices

logger = logging.getLogger(__name__)


@dataclass
class IngestionResult:
    """Metadata about a data fetch operation."""

    source: str
    tickers: list[str]
    rows: int
    date_min: str = ""
    date_max: str = ""
    fetch_time_sec: float = 0.0
    warnings: list[str] = field(default_factory=list)


def _download_yfinance(
    tickers: list[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Fetch historical prices from Yahoo Finance."""
    import yfinance as yf

    raw = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        auto_adjust=False,
        progress=False,
        group_by="ticker",
        threads=False,
    )
    if raw.empty:
        raise DataIngestionError("Yahoo Finance returned an empty dataset.")

    frames: list[pd.DataFrame] = []

    if isinstance(raw.columns, pd.MultiIndex):
        for ticker in tickers:
            level_values = raw.columns.get_level_values(0)
            if ticker not in level_values:
                logger.warning("Ticker %s not found in Yahoo Finance response.", ticker)
                continue
            ticker_df = raw[ticker].reset_index()
            close_col = "Adj Close" if "Adj Close" in ticker_df.columns else "Close"
            high_col = "High" if "High" in ticker_df.columns else None
            low_col = "Low" if "Low" in ticker_df.columns else None
            open_col = "Open" if "Open" in ticker_df.columns else None
            vol_col = "Volume" if "Volume" in ticker_df.columns else None

            row = {
                "date": pd.to_datetime(ticker_df["Date"]),
                "ticker": ticker,
                "close": pd.to_numeric(ticker_df[close_col], errors="coerce"),
            }
            if open_col:
                row["open"] = pd.to_numeric(ticker_df[open_col], errors="coerce")
            if high_col:
                row["high"] = pd.to_numeric(ticker_df[high_col], errors="coerce")
            if low_col:
                row["low"] = pd.to_numeric(ticker_df[low_col], errors="coerce")
            if vol_col:
                row["volume"] = pd.to_numeric(ticker_df[vol_col], errors="coerce")
            frames.append(pd.DataFrame(row))
    else:
        ticker = tickers[0]
        raw = raw.reset_index()
        close_col = "Adj Close" if "Adj Close" in raw.columns else "Close"
        row = {
            "date": pd.to_datetime(raw["Date"]),
            "ticker": ticker,
            "close": pd.to_numeric(raw[close_col], errors="coerce"),
        }
        for col, key in [("Open", "open"), ("High", "high"), ("Low", "low"), ("Volume", "volume")]:
            if col in raw.columns:
                row[key] = pd.to_numeric(raw[col], errors="coerce")
        frames.append(pd.DataFrame(row))

    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["close"]).sort_values(["ticker", "date"]).reset_index(drop=True)
    if out.empty:
        raise DataIngestionError("No valid close prices downloaded from Yahoo Finance.")
    return out


def fetch_market_data(
    tickers: list[str],
    start_date: str = "2020-01-01",
    end_date: str = "2025-12-31",
    source: str = "auto",
) -> tuple[pd.DataFrame, IngestionResult]:
    """Fetch market data with automatic source fallback.

    Parameters
    ----------
    tickers : list[str]
        Asset symbols to retrieve.
    start_date, end_date : str
        Date range for data retrieval.
    source : str
        One of ``"auto"``, ``"yfinance"``, ``"mock"``.
        ``"auto"`` tries yfinance first, then falls back to mock.

    Returns
    -------
    tuple[pd.DataFrame, IngestionResult]
        The price DataFrame and metadata about the fetch.
    """
    if source not in {"auto", "yfinance", "mock"}:
        raise ValueError(f"Unsupported source: {source}")

    t0 = datetime.now()
    actual_source = source
    warnings: list[str] = []

    if source in {"auto", "yfinance"}:
        try:
            data = _download_yfinance(tickers, start_date, end_date)
            actual_source = "yfinance"
            # Check for missing tickers
            fetched = set(data["ticker"].unique())
            missing = set(t.upper() for t in tickers) - fetched
            if missing:
                warnings.append(f"Tickers not available from yfinance: {sorted(missing)}")
            logger.info(
                "Fetched %d rows from Yahoo Finance for %s",
                len(data),
                ", ".join(tickers),
            )
        except Exception as exc:
            if source == "yfinance":
                raise DataIngestionError(f"Yahoo Finance fetch failed: {exc}") from exc
            logger.warning("Yahoo Finance unavailable (%s), falling back to mock data.", exc)
            actual_source = "mock"
            data = generate_mock_prices(tickers, start_date, end_date)
    else:
        data = generate_mock_prices(tickers, start_date, end_date)
        actual_source = "mock"
        logger.info("Generated %d rows of mock data for %s", len(data), ", ".join(tickers))

    elapsed = (datetime.now() - t0).total_seconds()
    result = IngestionResult(
        source=actual_source,
        tickers=tickers,
        rows=len(data),
        date_min=str(data["date"].min().date()) if not data.empty else "",
        date_max=str(data["date"].max().date()) if not data.empty else "",
        fetch_time_sec=round(elapsed, 2),
        warnings=warnings,
    )
    return data, result
