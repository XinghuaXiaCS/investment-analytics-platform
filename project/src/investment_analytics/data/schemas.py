"""
Data schemas using Pydantic for strict validation of ingested records.

These models enforce type and value constraints before data enters the
processing pipeline. Used by the validators module for row-level checks.
"""

from __future__ import annotations

from datetime import date
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class PriceRecord(BaseModel):
    """Schema for a single daily price observation."""

    date: date
    ticker: str = Field(..., min_length=1, max_length=20)
    close: float = Field(..., gt=0, description="Closing price must be positive.")
    open: Optional[float] = Field(default=None, gt=0)
    high: Optional[float] = Field(default=None, gt=0)
    low: Optional[float] = Field(default=None, gt=0)
    volume: Optional[float] = Field(default=None, ge=0)

    @field_validator("ticker")
    @classmethod
    def ticker_uppercase(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("high")
    @classmethod
    def high_gte_low(cls, v: float | None, info) -> float | None:
        low = info.data.get("low")
        if v is not None and low is not None and v < low:
            raise ValueError(f"high ({v}) must be >= low ({low})")
        return v


class HoldingRecord(BaseModel):
    """Schema for a single portfolio holding."""

    ticker: str = Field(..., min_length=1, max_length=20)
    quantity: float = Field(..., description="Number of units held.")
    asset_class: Optional[str] = None
    currency: str = Field(default="USD", max_length=3)


class BenchmarkRecord(BaseModel):
    """Schema for a benchmark return observation."""

    date: date
    ticker: str
    total_return: float


class MacroRecord(BaseModel):
    """Schema for a macroeconomic indicator observation."""

    date: date
    indicator: str
    value: float
    country: str = "US"
