"""
Deterministic mock market data generator.

Produces realistic-looking price histories using geometric Brownian
motion with fixed seeds so results are reproducible offline and in CI.
Each ticker gets a distinct volatility and drift to simulate different
asset class behaviour.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Per-ticker parameters: (annual_drift, annual_vol, starting_price)
_TICKER_PARAMS: dict[str, tuple[float, float, float]] = {
    "SPY": (0.08, 0.16, 340.0),
    "QQQ": (0.12, 0.22, 280.0),
    "IWM": (0.06, 0.20, 200.0),
    "EFA": (0.04, 0.15, 68.0),
    "EEM": (0.03, 0.22, 42.0),
    "AGG": (0.02, 0.04, 108.0),
    "TLT": (0.01, 0.12, 140.0),
    "LQD": (0.03, 0.06, 120.0),
    "HYG": (0.04, 0.08, 82.0),
    "GLD": (0.05, 0.14, 170.0),
    "DBC": (0.02, 0.18, 18.0),
    "VNQ": (0.05, 0.18, 90.0),
}

_DEFAULT_PARAMS = (0.05, 0.18, 100.0)


def generate_mock_prices(
    tickers: list[str],
    start_date: str = "2020-01-01",
    end_date: str = "2025-12-31",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate deterministic daily price data for a list of tickers.

    Uses geometric Brownian motion:
        S(t+1) = S(t) * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)

    Parameters
    ----------
    tickers : list[str]
        Ticker symbols.  Known tickers get realistic parameters;
        unknown tickers get defaults.
    start_date, end_date : str
        Date range for generated data.
    seed : int
        NumPy random seed for reproducibility.
    """
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range(start_date, end_date)
    n_days = len(dates)
    dt = 1.0 / 252

    frames: list[pd.DataFrame] = []
    for i, ticker in enumerate(tickers):
        drift, vol, s0 = _TICKER_PARAMS.get(ticker.upper(), _DEFAULT_PARAMS)

        # Use a different sub-seed per ticker for independence
        sub_rng = np.random.RandomState(seed + i + 1)
        z = sub_rng.standard_normal(n_days)
        log_returns = (drift - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * z
        log_returns[0] = 0.0  # first day starts at s0
        prices = s0 * np.exp(np.cumsum(log_returns))

        frames.append(
            pd.DataFrame(
                {
                    "date": dates[:n_days],
                    "ticker": ticker.upper(),
                    "close": np.round(prices, 4),
                    "volume": sub_rng.randint(500_000, 5_000_000, size=n_days).astype(float),
                }
            )
        )

    result = pd.concat(frames, ignore_index=True)
    return result.sort_values(["ticker", "date"]).reset_index(drop=True)
