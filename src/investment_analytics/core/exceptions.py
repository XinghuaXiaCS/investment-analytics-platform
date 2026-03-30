"""
Custom exception hierarchy for the investment analytics platform.

All domain-specific errors inherit from InvestmentAnalyticsError so
callers can catch broadly or narrowly as needed.
"""


class InvestmentAnalyticsError(Exception):
    """Base exception for all platform errors."""


class DataValidationError(InvestmentAnalyticsError):
    """Raised when ingested data fails quality checks."""


class DataIngestionError(InvestmentAnalyticsError):
    """Raised when data cannot be fetched from a source."""


class InsufficientDataError(InvestmentAnalyticsError):
    """Raised when a calculation requires more history than available."""


class ConfigurationError(InvestmentAnalyticsError):
    """Raised when configuration is missing or invalid."""


class BacktestError(InvestmentAnalyticsError):
    """Raised when a backtest encounters an unrecoverable issue."""


class StrategyError(InvestmentAnalyticsError):
    """Raised when a strategy signal generator fails."""
