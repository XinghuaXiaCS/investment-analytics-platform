"""
Portfolio holdings management.

Provides mock holdings for the showcase and a structure for loading
real holdings from CSV or database sources.
"""

from __future__ import annotations

import pandas as pd

from investment_analytics.core.constants import ASSET_CLASS_MAP


def build_mock_holdings(
    tickers: list[str],
    equal_weight: bool = True,
    total_value: float = 10_000_000.0,
    reference_prices: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Create a mock portfolio holdings table.

    Parameters
    ----------
    tickers : list[str]
        Tickers to include.
    equal_weight : bool
        If True, allocate equally.  Otherwise use simple heuristic weights.
    total_value : float
        Notional portfolio value for computing quantities.
    reference_prices : pd.DataFrame, optional
        Price data for computing unit quantities.  If None, quantities
        are set to produce roughly equal weights at price=100.
    """
    n = len(tickers)
    if n == 0:
        return pd.DataFrame(columns=["ticker", "quantity", "asset_class", "currency"])

    if equal_weight:
        target_weights = {t.upper(): 1.0 / n for t in tickers}
    else:
        # Simple heuristic: overweight equities, underweight bonds
        raw = {}
        for t in tickers:
            ac = ASSET_CLASS_MAP.get(t.upper(), "Other")
            if "Equity" in ac:
                raw[t.upper()] = 2.0
            elif "Fixed Income" in ac or "Credit" in ac:
                raw[t.upper()] = 1.0
            else:
                raw[t.upper()] = 1.5
        total = sum(raw.values())
        target_weights = {k: v / total for k, v in raw.items()}

    records = []
    for ticker in tickers:
        t = ticker.upper()
        weight = target_weights.get(t, 1.0 / n)
        alloc = total_value * weight

        if reference_prices is not None:
            last_price_row = reference_prices[reference_prices["ticker"] == t]
            if not last_price_row.empty:
                price = last_price_row.sort_values("date").iloc[-1]["close"]
                qty = alloc / price if price > 0 else 0.0
            else:
                qty = alloc / 100.0
        else:
            qty = alloc / 100.0  # assume $100 per unit

        records.append(
            {
                "ticker": t,
                "quantity": round(qty, 2),
                "asset_class": ASSET_CLASS_MAP.get(t, "Other"),
                "currency": "USD",
            }
        )

    return pd.DataFrame(records)


def load_holdings_csv(path: str) -> pd.DataFrame:
    """Load holdings from a CSV file."""
    df = pd.read_csv(path)
    required = {"ticker", "quantity"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"Holdings CSV must contain columns: {required}")
    df["ticker"] = df["ticker"].str.upper().str.strip()
    return df
