"""
Macroeconomic data provider.

Generates mock macro indicators for the showcase.  In production
this would connect to FRED, Bloomberg, or an internal data warehouse.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_mock_macro_data(
    start_date: str = "2020-01-01",
    end_date: str = "2025-12-31",
    seed: int = 99,
) -> pd.DataFrame:
    """Generate monthly macro indicator time series."""
    rng = np.random.RandomState(seed)
    months = pd.date_range(start_date, end_date, freq="MS")
    n = len(months)

    records = []
    # US 10Y yield: random walk around 3%
    yields_10y = 3.0 + np.cumsum(rng.normal(0, 0.1, n))
    yields_10y = np.clip(yields_10y, 0.5, 6.0)

    # VIX: mean-reverting around 18
    vix = np.zeros(n)
    vix[0] = 18.0
    for i in range(1, n):
        vix[i] = vix[i - 1] + 0.3 * (18.0 - vix[i - 1]) + rng.normal(0, 3)
    vix = np.clip(vix, 10, 80)

    # US CPI YoY
    cpi = 2.5 + np.cumsum(rng.normal(0, 0.15, n))
    cpi = np.clip(cpi, 0.0, 10.0)

    for i, dt in enumerate(months):
        records.extend(
            [
                {"date": dt, "indicator": "US_10Y_YIELD", "value": round(yields_10y[i], 2), "country": "US"},
                {"date": dt, "indicator": "VIX", "value": round(vix[i], 1), "country": "US"},
                {"date": dt, "indicator": "CPI_YOY", "value": round(cpi[i], 2), "country": "US"},
            ]
        )

    return pd.DataFrame(records)
