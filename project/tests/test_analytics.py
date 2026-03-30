"""Tests for return and risk analytics modules."""

import numpy as np
import pandas as pd
import pytest

from investment_analytics.analytics.returns import (
    compute_returns,
    cumulative_returns,
    total_return,
    annualized_return,
    excess_returns,
    monthly_returns,
    compute_return_matrix,
)
from investment_analytics.analytics.risk import (
    annualized_volatility,
    sharpe_ratio,
    sortino_ratio,
    historical_var,
    historical_cvar,
    beta,
    tracking_error,
    information_ratio,
    downside_deviation,
    correlation_matrix,
    covariance_matrix,
)
from investment_analytics.analytics.drawdown import (
    max_drawdown,
    drawdown_series,
    max_drawdown_duration,
    top_drawdowns,
)


class TestReturns:
    def test_compute_returns_simple(self):
        df = pd.DataFrame({
            "date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"]),
            "ticker": ["SPY"] * 3,
            "close": [100.0, 110.0, 105.0],
        })
        out = compute_returns(df)
        assert "return" in out.columns
        assert abs(out.iloc[1]["return"] - 0.10) < 1e-10

    def test_compute_returns_log(self):
        df = pd.DataFrame({
            "date": pd.to_datetime(["2025-01-01", "2025-01-02"]),
            "ticker": ["SPY"] * 2,
            "close": [100.0, 110.0],
        })
        out = compute_returns(df, method="log")
        expected = np.log(110 / 100)
        assert abs(out.iloc[1]["return"] - expected) < 1e-10

    def test_total_return(self, sample_returns):
        tr = total_return(sample_returns)
        expected = float((1 + sample_returns).prod() - 1)
        assert abs(tr - expected) < 1e-10

    def test_annualized_return(self, sample_returns):
        ar = annualized_return(sample_returns)
        assert isinstance(ar, float)
        assert ar != 0.0

    def test_cumulative_returns_starts_at_one(self, sample_returns):
        cum = cumulative_returns(sample_returns)
        # First value should be close to 1 (1 + first return)
        assert abs(cum.iloc[0] - (1 + sample_returns.iloc[0])) < 1e-10

    def test_excess_returns(self, sample_returns, sample_benchmark_returns):
        excess = excess_returns(sample_returns, sample_benchmark_returns)
        assert len(excess) == len(sample_returns)

    def test_monthly_returns(self, sample_returns):
        monthly = monthly_returns(sample_returns)
        assert len(monthly) > 0
        assert len(monthly) < len(sample_returns)

    def test_return_matrix_shape(self, sample_price_df):
        mat = compute_return_matrix(sample_price_df)
        assert mat.shape[1] == 3  # SPY, AGG, GLD


class TestRisk:
    def test_annualized_volatility_positive(self, sample_returns):
        vol = annualized_volatility(sample_returns)
        assert vol > 0

    def test_annualized_volatility_zero_for_constant(self):
        constant = pd.Series([0.01] * 100)
        vol = annualized_volatility(constant)
        assert vol < 1e-10

    def test_sharpe_ratio(self, sample_returns):
        sr = sharpe_ratio(sample_returns, risk_free_rate=0.03)
        assert isinstance(sr, float)

    def test_sharpe_ratio_zero_vol(self):
        constant = pd.Series([0.01] * 100)
        sr = sharpe_ratio(constant)
        assert sr == 0.0

    def test_sortino_ratio(self, sample_returns):
        sort = sortino_ratio(sample_returns)
        assert isinstance(sort, float)

    def test_downside_deviation(self, sample_returns):
        dd = downside_deviation(sample_returns)
        assert dd >= 0

    def test_historical_var_negative(self, sample_returns):
        var = historical_var(sample_returns, confidence=0.95)
        assert var < 0  # VaR should be a loss (negative)

    def test_cvar_worse_than_var(self, sample_returns):
        var = historical_var(sample_returns, confidence=0.95)
        cvar = historical_cvar(sample_returns, confidence=0.95)
        assert cvar <= var

    def test_beta_of_self_is_one(self, sample_returns):
        b = beta(sample_returns, sample_returns)
        assert abs(b - 1.0) < 1e-10

    def test_tracking_error_zero_vs_self(self, sample_returns):
        te = tracking_error(sample_returns, sample_returns)
        assert abs(te) < 1e-10

    def test_information_ratio(self, sample_returns, sample_benchmark_returns):
        ir = information_ratio(sample_returns, sample_benchmark_returns)
        assert isinstance(ir, float)

    def test_correlation_matrix_shape(self, sample_return_matrix):
        corr = correlation_matrix(sample_return_matrix)
        assert corr.shape == (3, 3)
        # Diagonal should be 1.0
        for i in range(3):
            assert abs(corr.iloc[i, i] - 1.0) < 1e-10

    def test_covariance_matrix_symmetry(self, sample_return_matrix):
        cov = covariance_matrix(sample_return_matrix)
        np.testing.assert_array_almost_equal(cov.values, cov.values.T)


class TestDrawdown:
    def test_max_drawdown_negative(self, sample_returns):
        mdd = max_drawdown(sample_returns)
        assert mdd <= 0

    def test_max_drawdown_zero_for_positive_only(self):
        positive = pd.Series([0.01] * 100)
        mdd = max_drawdown(positive)
        assert mdd == 0.0

    def test_drawdown_series_shape(self, sample_returns):
        dd = drawdown_series(sample_returns)
        assert len(dd) == len(sample_returns)
        assert (dd <= 0).all()

    def test_max_drawdown_duration_nonneg(self, sample_returns):
        dur = max_drawdown_duration(sample_returns)
        assert dur >= 0

    def test_top_drawdowns_returns_events(self, sample_returns):
        events = top_drawdowns(sample_returns, n=3)
        assert len(events) <= 3
        if events:
            assert events[0].depth <= 0
