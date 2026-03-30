"""Tests for data cleaning and validation modules."""

import numpy as np
import pandas as pd
import pytest

from investment_analytics.data.cleaners import clean_price_data, detect_splits
from investment_analytics.data.validators import validate_price_data, ValidationResult
from investment_analytics.core.exceptions import DataValidationError


class TestCleanPriceData:
    def test_standardises_column_names(self):
        df = pd.DataFrame({"Date": ["2025-01-01"], "Ticker": ["spy"], "Close": [100.0]})
        out = clean_price_data(df)
        assert set(out.columns) >= {"date", "ticker", "close"}

    def test_handles_adj_close_rename(self):
        df = pd.DataFrame({"date": ["2025-01-01"], "ticker": ["SPY"], "adj_close": [100.0]})
        out = clean_price_data(df)
        assert "close" in out.columns

    def test_removes_duplicates(self):
        df = pd.DataFrame({
            "date": ["2025-01-01", "2025-01-01"],
            "ticker": ["SPY", "SPY"],
            "close": [100.0, 101.0],
        })
        out = clean_price_data(df)
        assert len(out) == 1

    def test_drops_negative_prices(self):
        df = pd.DataFrame({
            "date": ["2025-01-01", "2025-01-02"],
            "ticker": ["SPY", "SPY"],
            "close": [100.0, -5.0],
        })
        out = clean_price_data(df)
        assert (out["close"] > 0).all()

    def test_drops_null_close(self):
        df = pd.DataFrame({
            "date": ["2025-01-01", "2025-01-02"],
            "ticker": ["SPY", "SPY"],
            "close": [100.0, None],
        })
        out = clean_price_data(df)
        assert not out["close"].isna().any()

    def test_sorts_by_ticker_date(self):
        df = pd.DataFrame({
            "date": ["2025-01-03", "2025-01-02"],
            "ticker": ["SPY", "SPY"],
            "close": [110.0, 100.0],
        })
        out = clean_price_data(df, winsorise_pct=None)
        # After cleaning and sorting, dates should be ascending
        dates = out["date"].tolist()
        assert dates == sorted(dates)
        # Earlier date should have the lower price
        first_row = out[out["date"] == out["date"].min()].iloc[0]
        assert first_row["close"] == 100.0

    def test_winsorisation_clips_extremes(self):
        np.random.seed(42)
        dates = pd.bdate_range("2022-01-01", periods=200)
        prices = np.concatenate([np.full(198, 100.0), [1.0, 1000.0]])
        df = pd.DataFrame({"date": dates, "ticker": "SPY", "close": prices})
        out = clean_price_data(df, winsorise_pct=0.01)
        assert out["close"].max() < 1000.0
        assert out["close"].min() > 1.0


class TestDetectSplits:
    def test_detects_large_drop(self):
        df = pd.DataFrame({
            "date": pd.bdate_range("2025-01-01", periods=3),
            "ticker": ["SPY"] * 3,
            "close": [200.0, 100.0, 101.0],  # 50% drop = likely 2:1 split
        })
        splits = detect_splits(df, threshold=0.40)
        assert len(splits) == 1
        assert splits.iloc[0]["likely_ratio"] == 2

    def test_no_splits_in_normal_data(self, sample_price_df):
        splits = detect_splits(sample_price_df, threshold=0.40)
        assert len(splits) == 0


class TestValidation:
    def test_passes_valid_data(self, sample_price_df):
        result = validate_price_data(sample_price_df, raise_on_fail=False)
        assert result.passed

    def test_fails_on_missing_columns(self):
        df = pd.DataFrame({"date": ["2025-01-01"], "price": [100.0]})
        result = validate_price_data(df, raise_on_fail=False)
        assert not result.passed
        assert any("Missing required" in e for e in result.errors)

    def test_fails_on_null_close(self):
        df = pd.DataFrame({
            "date": pd.to_datetime(["2025-01-01"]),
            "ticker": ["SPY"],
            "close": [float("nan")],
        })
        result = validate_price_data(df, raise_on_fail=False)
        assert not result.passed

    def test_fails_on_negative_price(self):
        df = pd.DataFrame({
            "date": pd.to_datetime(["2025-01-01"]),
            "ticker": ["SPY"],
            "close": [-10.0],
        })
        result = validate_price_data(df, raise_on_fail=False)
        assert not result.passed

    def test_warns_on_duplicates(self):
        df = pd.DataFrame({
            "date": pd.to_datetime(["2025-01-01", "2025-01-01"]),
            "ticker": ["SPY", "SPY"],
            "close": [100.0, 101.0],
        })
        result = validate_price_data(df, raise_on_fail=False)
        assert len(result.warnings) > 0

    def test_checks_ticker_coverage(self, sample_price_df):
        result = validate_price_data(
            sample_price_df,
            required_tickers=["SPY", "AGG", "GLD", "MISSING"],
            raise_on_fail=False,
        )
        assert not result.passed
        assert any("MISSING" in e for e in result.errors)

    def test_raises_on_fail_by_default(self):
        df = pd.DataFrame({"date": ["2025-01-01"], "price": [100.0]})
        with pytest.raises(DataValidationError):
            validate_price_data(df)

    def test_summary_output(self):
        result = ValidationResult()
        result.add_error("test error")
        result.add_warning("test warning")
        summary = result.summary()
        assert "test error" in summary
        assert "test warning" in summary
