"""
Configuration management.

Loads YAML configs and validates required fields. Supports
environment variable overrides via ${VAR} syntax in YAML values.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

from investment_analytics.core.exceptions import ConfigurationError

_ENV_PATTERN = re.compile(r"\$\{(\w+)(?::([^}]*))?\}")


def _resolve_env_vars(value: Any) -> Any:
    """Replace ${VAR} or ${VAR:default} in string values."""
    if not isinstance(value, str):
        return value

    def _replacer(match: re.Match) -> str:
        var_name = match.group(1)
        default = match.group(2)
        env_val = os.environ.get(var_name)
        if env_val is not None:
            return env_val
        if default is not None:
            return default
        raise ConfigurationError(f"Environment variable {var_name} is not set and has no default.")

    return _ENV_PATTERN.sub(_replacer, value)


def _walk_and_resolve(obj: Any) -> Any:
    """Recursively resolve env vars in a nested dict/list structure."""
    if isinstance(obj, dict):
        return {k: _walk_and_resolve(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_walk_and_resolve(item) for item in obj]
    return _resolve_env_vars(obj)


def load_config(path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load and validate the main configuration file."""
    path = Path(path)
    if not path.exists():
        raise ConfigurationError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if raw is None:
        raise ConfigurationError(f"Configuration file is empty: {path}")
    cfg = _walk_and_resolve(raw)
    _validate_config(cfg)
    return cfg


def _validate_config(cfg: dict) -> None:
    """Check that required top-level sections exist."""
    required_sections = {"data", "portfolio", "backtest"}
    missing = required_sections - set(cfg.keys())
    if missing:
        raise ConfigurationError(f"Missing required config sections: {sorted(missing)}")
    if "tickers" not in cfg["data"]:
        raise ConfigurationError("Config 'data' section must include 'tickers' list.")
    if not isinstance(cfg["data"]["tickers"], list) or len(cfg["data"]["tickers"]) == 0:
        raise ConfigurationError("Config 'data.tickers' must be a non-empty list.")


def get_nested(cfg: dict, dotted_key: str, default: Any = None) -> Any:
    """Access nested config values with dot notation: 'portfolio.benchmark'."""
    keys = dotted_key.split(".")
    node = cfg
    for k in keys:
        if isinstance(node, dict) and k in node:
            node = node[k]
        else:
            return default
    return node
