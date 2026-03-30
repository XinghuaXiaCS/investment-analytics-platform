"""Tests for reporting, configuration, and workflow modules."""

import pandas as pd
import pytest
from pathlib import Path

from investment_analytics.reporting.tables import dataframe_to_html, format_summary_row
from investment_analytics.reporting.exporters import export_csv, export_json
from investment_analytics.reporting.html_report import render_html_report
from investment_analytics.ai_assist.report_commentary import (
    generate_portfolio_commentary,
    generate_strategy_commentary,
    generate_risk_alert,
)
from investment_analytics.core.config import load_config, get_nested, _resolve_env_vars
from investment_analytics.core.exceptions import ConfigurationError
from investment_analytics.core.utils import checksum_dataframe, pivot_prices, wide_to_long


class TestTables:
    def test_dataframe_to_html(self):
        df = pd.DataFrame({"total_return": [0.15], "sharpe_ratio": [1.2]})
        html = dataframe_to_html(df)
        assert "<table" in html
        assert "15.00%" in html

    def test_format_summary_row(self):
        row = pd.Series({"total_return": 0.15, "sharpe_ratio": 1.234})
        formatted = format_summary_row(row)
        assert formatted["total_return"] == "15.00%"
        assert "1.234" in formatted["sharpe_ratio"]


class TestExporters:
    def test_export_csv(self, tmp_path):
        df = pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]})
        path = export_csv(df, tmp_path / "test.csv")
        assert path.exists()
        reloaded = pd.read_csv(path)
        assert len(reloaded) == 2

    def test_export_json(self, tmp_path):
        data = {"key": "value", "nested": {"a": 1}}
        path = export_json(data, tmp_path / "test.json")
        assert path.exists()


class TestHTMLReport:
    def test_render_creates_file(self, tmp_path):
        path = render_html_report(
            title="Test Report",
            portfolio_table="<table></table>",
            backtest_table="<table></table>",
            chart_paths=[],
            output_path=tmp_path / "report.html",
            commentary="Test commentary.",
        )
        assert path.exists()
        content = path.read_text()
        assert "Test Report" in content
        assert "Test commentary" in content

    def test_render_with_key_metrics(self, tmp_path):
        path = render_html_report(
            title="Test",
            portfolio_table="<table></table>",
            backtest_table="<table></table>",
            chart_paths=[],
            output_path=tmp_path / "report.html",
            key_metrics=[{"label": "Return", "value": "10%"}],
        )
        content = path.read_text()
        assert "Return" in content
        assert "10%" in content


class TestCommentary:
    def test_portfolio_commentary(self):
        df = pd.DataFrame([{
            "total_return": 0.15,
            "annualized_return": 0.08,
            "annualized_volatility": 0.12,
            "sharpe_ratio": 0.66,
            "max_drawdown": -0.10,
            "max_dd_duration_days": 45,
            "var_95": -0.015,
            "cvar_95": -0.025,
        }])
        text = generate_portfolio_commentary(df)
        assert "gained" in text
        assert "Sharpe" in text

    def test_strategy_commentary(self):
        df = pd.DataFrame([
            {"strategy": "momentum", "sharpe_ratio": 1.2, "total_return": 0.2, "max_drawdown": -0.1, "total_cost": 0.01},
            {"strategy": "mean_reversion", "sharpe_ratio": 0.3, "total_return": 0.05, "max_drawdown": -0.15, "total_cost": 0.02},
        ])
        text = generate_strategy_commentary(df)
        assert "Momentum" in text
        assert "Mean Reversion" in text

    def test_risk_alert_triggered(self):
        df = pd.DataFrame([{
            "max_drawdown": -0.30,
            "annualized_volatility": 0.30,
            "sharpe_ratio": -0.5,
        }])
        alert = generate_risk_alert(df)
        assert alert is not None
        assert "RISK ALERT" in alert

    def test_risk_alert_not_triggered(self):
        df = pd.DataFrame([{
            "max_drawdown": -0.05,
            "annualized_volatility": 0.10,
            "sharpe_ratio": 1.0,
        }])
        assert generate_risk_alert(df) is None


class TestConfig:
    def test_load_config(self, tmp_config):
        cfg = load_config(tmp_config)
        assert "data" in cfg
        assert "portfolio" in cfg
        assert cfg["data"]["tickers"] == ["SPY", "AGG", "GLD"]

    def test_get_nested(self, tmp_config):
        cfg = load_config(tmp_config)
        assert get_nested(cfg, "portfolio.benchmark") == "SPY"
        assert get_nested(cfg, "portfolio.nonexistent", "default") == "default"

    def test_missing_config_raises(self):
        with pytest.raises(ConfigurationError):
            load_config("nonexistent.yaml")

    def test_env_var_resolution(self, monkeypatch):
        monkeypatch.setenv("TEST_VAR", "resolved")
        assert _resolve_env_vars("${TEST_VAR}") == "resolved"
        assert _resolve_env_vars("${MISSING_VAR:fallback}") == "fallback"


class TestUtils:
    def test_checksum_deterministic(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        c1 = checksum_dataframe(df)
        c2 = checksum_dataframe(df)
        assert c1 == c2

    def test_pivot_and_wide_to_long_roundtrip(self, sample_price_df):
        wide = pivot_prices(sample_price_df)
        assert wide.shape[1] == 3
        long = wide_to_long(wide, value_name="close")
        assert set(long.columns) >= {"date", "ticker", "close"}


class TestWorkflow:
    def test_workflow_runs_end_to_end(self, tmp_config, tmp_path):
        from investment_analytics.automation.workflow import run_daily_workflow
        result = run_daily_workflow(
            config_path=str(tmp_config),
            output_dir=str(tmp_path / "output"),
        )
        output = tmp_path / "output"
        assert (output / "report.html").exists()
        assert (output / "portfolio_summary.csv").exists()
        assert (output / "backtest_summary.csv").exists()
        assert (output / "processed_prices.csv").exists()
        assert (output / "strategy_comparison_nav.png").exists()
        assert result["n_strategies"] >= 2
        assert result["validation_passed"]
