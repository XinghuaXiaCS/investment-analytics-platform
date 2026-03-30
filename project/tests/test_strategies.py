"""Tests for signal generation and backtesting modules."""

import numpy as np
import pandas as pd
import pytest

from investment_analytics.research.signals import (
    momentum_signal,
    moving_average_signal,
    mean_reversion_signal,
    risk_parity_signal,
    combine_signals,
)
from investment_analytics.research.ranking import (
    cross_sectional_rank,
    top_n_equal_weight,
    long_short_weights,
)
from investment_analytics.research.evaluation import (
    hit_rate,
    profit_factor,
    turnover_analysis,
)
from investment_analytics.backtesting.engine import backtest_weight_strategy
from investment_analytics.backtesting.performance import summarize_backtest, compare_strategies
from investment_analytics.backtesting.strategy_runner import run_strategy


class TestSignals:
    def test_momentum_output_format(self, sample_price_df):
        weights = momentum_signal(sample_price_df, lookback=63, top_n=2)
        assert set(weights.columns) >= {"date", "ticker", "weight"}
        assert len(weights) > 0

    def test_momentum_weights_sum_to_one(self, sample_price_df):
        weights = momentum_signal(sample_price_df, lookback=63, top_n=2)
        daily_sums = weights.groupby("date")["weight"].sum()
        non_zero = daily_sums[daily_sums > 0]
        np.testing.assert_array_almost_equal(non_zero.values, 1.0, decimal=10)

    def test_momentum_vol_adjusted(self, sample_price_df):
        weights = momentum_signal(sample_price_df, lookback=63, top_n=2, vol_adjust=True)
        assert len(weights) > 0

    def test_moving_average_output(self, sample_price_df):
        weights = moving_average_signal(sample_price_df, short_window=10, long_window=30)
        assert set(weights.columns) >= {"date", "ticker", "weight"}

    def test_moving_average_ema(self, sample_price_df):
        weights = moving_average_signal(sample_price_df, short_window=10, long_window=30, use_ema=True)
        assert len(weights) > 0

    def test_mean_reversion_output(self, sample_price_df):
        weights = mean_reversion_signal(sample_price_df, window=10)
        assert set(weights.columns) >= {"date", "ticker", "weight"}

    def test_risk_parity_output(self, sample_price_df):
        weights = risk_parity_signal(sample_price_df, vol_window=30)
        assert set(weights.columns) >= {"date", "ticker", "weight"}

    def test_risk_parity_weights_sum_to_one(self, sample_price_df):
        weights = risk_parity_signal(sample_price_df, vol_window=30)
        daily_sums = weights.groupby("date")["weight"].sum()
        non_zero = daily_sums[daily_sums > 0]
        if len(non_zero) > 0:
            np.testing.assert_array_almost_equal(non_zero.values, 1.0, decimal=5)

    def test_combine_signals(self, sample_price_df):
        mom = momentum_signal(sample_price_df, lookback=63, top_n=2)
        ma = moving_average_signal(sample_price_df, short_window=10, long_window=30)
        combined = combine_signals({"mom": mom, "ma": ma})
        assert set(combined.columns) >= {"date", "ticker", "weight"}


class TestRanking:
    def test_cross_sectional_rank_normalized(self):
        scores = pd.Series([10, 20, 30], index=["A", "B", "C"])
        ranked = cross_sectional_rank(scores, normalize=True)
        assert ranked.min() >= 0
        assert ranked.max() <= 1

    def test_top_n_equal_weight(self):
        scores = pd.Series([1, 2, 3, 4, 5], index=list("ABCDE"))
        weights = top_n_equal_weight(scores, n=2)
        assert abs(weights.sum() - 1.0) < 1e-10
        assert weights["E"] > 0
        assert weights["D"] > 0
        assert weights["A"] == 0

    def test_long_short_weights(self):
        scores = pd.Series([1, 2, 3, 4, 5], index=list("ABCDE"))
        weights = long_short_weights(scores, top_n=2, bottom_n=2)
        assert abs(weights.sum()) < 1e-10  # dollar neutral


class TestEvaluation:
    def test_hit_rate(self):
        predicted = pd.Series([1, -1, 1, 1])
        actual = pd.Series([1, 1, 1, -1])
        assert hit_rate(predicted, actual) == 0.5

    def test_profit_factor(self):
        returns = pd.Series([0.01, 0.02, -0.005, 0.01, -0.01])
        pf = profit_factor(returns)
        assert pf > 1.0  # net positive strategy

    def test_turnover_analysis(self, sample_weight_df):
        analysis = turnover_analysis(sample_weight_df)
        assert "daily_turnover" in analysis.columns
        assert "cumulative_turnover" in analysis.columns


class TestBacktestEngine:
    def test_backtest_output_columns(self, sample_price_df, sample_weight_df):
        result = backtest_weight_strategy(sample_price_df, sample_weight_df)
        expected_cols = {"date", "gross_return", "turnover", "cost", "strategy_return", "nav"}
        assert expected_cols.issubset(set(result.columns))

    def test_nav_starts_near_one(self, sample_price_df, sample_weight_df):
        result = backtest_weight_strategy(sample_price_df, sample_weight_df)
        assert abs(result["nav"].iloc[0] - 1.0) < 0.01

    def test_transaction_costs_reduce_returns(self, sample_price_df, sample_weight_df):
        result_no_cost = backtest_weight_strategy(
            sample_price_df, sample_weight_df, transaction_cost_bps=0, slippage_bps=0,
        )
        result_with_cost = backtest_weight_strategy(
            sample_price_df, sample_weight_df, transaction_cost_bps=10, slippage_bps=5,
        )
        assert result_with_cost["nav"].iloc[-1] <= result_no_cost["nav"].iloc[-1]

    def test_higher_costs_lower_nav(self, sample_price_df, sample_weight_df):
        nav_5bps = backtest_weight_strategy(
            sample_price_df, sample_weight_df, transaction_cost_bps=5,
        )["nav"].iloc[-1]
        nav_50bps = backtest_weight_strategy(
            sample_price_df, sample_weight_df, transaction_cost_bps=50,
        )["nav"].iloc[-1]
        assert nav_50bps <= nav_5bps


class TestBacktestPerformance:
    def test_summarize_backtest(self, sample_price_df, sample_weight_df):
        results = backtest_weight_strategy(sample_price_df, sample_weight_df)
        summary = summarize_backtest(results)
        assert "total_return" in summary.columns
        assert "sharpe_ratio" in summary.columns
        assert "hit_rate" in summary.columns
        assert "avg_daily_turnover" in summary.columns

    def test_compare_strategies(self, sample_price_df):
        _, results_mom = run_strategy(sample_price_df, strategy="momentum", lookback=63, top_n=2)
        _, results_ma = run_strategy(sample_price_df, strategy="moving_average", short_window=10, long_window=30)
        comparison = compare_strategies({
            "momentum": results_mom,
            "moving_average": results_ma,
        })
        assert len(comparison) == 2
        assert "strategy" in comparison.columns


class TestStrategyRunner:
    def test_run_momentum(self, sample_price_df):
        weights, results = run_strategy(sample_price_df, strategy="momentum", lookback=63, top_n=2)
        assert len(weights) > 0
        assert len(results) > 0

    def test_run_risk_parity(self, sample_price_df):
        weights, results = run_strategy(sample_price_df, strategy="risk_parity", vol_window=30)
        assert len(weights) > 0
        assert results["nav"].iloc[-1] > 0

    def test_unknown_strategy_raises(self, sample_price_df):
        with pytest.raises(ValueError, match="Unknown strategy"):
            run_strategy(sample_price_df, strategy="nonexistent")
