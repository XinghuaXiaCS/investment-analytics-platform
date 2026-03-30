"""
Local DuckDB database layer for structured data storage.

Provides a thin wrapper around DuckDB for storing and querying
investment data locally. Suitable for single-user analytics workflows
where a full database server is unnecessary.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

import pandas as pd

logger = logging.getLogger(__name__)

_DEFAULT_DB_PATH = "data/investment_analytics.duckdb"


def _get_duckdb():
    """Lazy import duckdb to avoid hard dependency."""
    try:
        import duckdb
        return duckdb
    except ImportError:
        raise ImportError(
            "duckdb is required for database features. "
            "Install with: pip install duckdb"
        )


@contextmanager
def get_connection(db_path: str | Path = _DEFAULT_DB_PATH) -> Generator:
    """Context manager for a DuckDB connection."""
    duckdb = _get_duckdb()
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(path))
    try:
        yield conn
    finally:
        conn.close()


def init_schema(db_path: str | Path = _DEFAULT_DB_PATH) -> None:
    """Create core tables if they don't exist."""
    with get_connection(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prices (
                date DATE NOT NULL,
                ticker VARCHAR NOT NULL,
                close DOUBLE NOT NULL,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                volume DOUBLE,
                PRIMARY KEY (date, ticker)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS portfolio_holdings (
                ticker VARCHAR NOT NULL,
                quantity DOUBLE NOT NULL,
                asset_class VARCHAR,
                currency VARCHAR DEFAULT 'USD',
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS backtest_results (
                strategy VARCHAR NOT NULL,
                run_date TIMESTAMP NOT NULL,
                total_return DOUBLE,
                annualized_vol DOUBLE,
                sharpe_ratio DOUBLE,
                max_drawdown DOUBLE,
                avg_turnover DOUBLE,
                final_nav DOUBLE,
                PRIMARY KEY (strategy, run_date)
            )
        """)
        logger.info("Database schema initialised at %s", db_path)


def upsert_prices(df: pd.DataFrame, db_path: str | Path = _DEFAULT_DB_PATH) -> int:
    """Insert or replace price records from a DataFrame."""
    required = {"date", "ticker", "close"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"DataFrame must contain columns: {required}")
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM prices WHERE (date, ticker) IN (SELECT date, ticker FROM df)")
        conn.execute("INSERT INTO prices SELECT * FROM df")
        count = conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0]
    logger.info("Upserted %d price rows. Total rows in table: %d", len(df), count)
    return len(df)


def query_prices(
    tickers: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    db_path: str | Path = _DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Query price data with optional filters."""
    clauses = []
    if tickers:
        ticker_list = ", ".join(f"'{t}'" for t in tickers)
        clauses.append(f"ticker IN ({ticker_list})")
    if start_date:
        clauses.append(f"date >= '{start_date}'")
    if end_date:
        clauses.append(f"date <= '{end_date}'")

    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    sql = f"SELECT * FROM prices{where} ORDER BY ticker, date"

    with get_connection(db_path) as conn:
        result = conn.execute(sql).fetchdf()
    return result


def save_backtest_result(
    strategy: str,
    metrics: dict,
    db_path: str | Path = _DEFAULT_DB_PATH,
) -> None:
    """Persist a backtest summary row."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO backtest_results
            (strategy, run_date, total_return, annualized_vol, sharpe_ratio,
             max_drawdown, avg_turnover, final_nav)
            VALUES (?, CURRENT_TIMESTAMP, ?, ?, ?, ?, ?, ?)
            """,
            [
                strategy,
                metrics.get("total_return"),
                metrics.get("annualized_volatility"),
                metrics.get("sharpe_ratio"),
                metrics.get("max_drawdown"),
                metrics.get("avg_turnover"),
                metrics.get("final_nav"),
            ],
        )
