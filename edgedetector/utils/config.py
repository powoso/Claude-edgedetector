"""Configuration loading and management."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    import tomllib
except ImportError:
    import tomli as tomllib  # type: ignore[no-redef]


_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "default.toml"
_config_cache: dict[str, Any] | None = None


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Load configuration from TOML file, with environment variable overrides."""
    global _config_cache
    if _config_cache is not None and path is None:
        return _config_cache

    config_path = path or _DEFAULT_CONFIG_PATH
    if config_path.exists():
        with open(config_path, "rb") as f:
            config = tomllib.load(f)
    else:
        config = {}

    # Environment variable overrides
    env_overrides = {
        ("kalshi", "api_key"): "KALSHI_API_KEY",
        ("kalshi", "api_secret"): "KALSHI_API_SECRET",
        ("polymarket", "api_key"): "POLYMARKET_API_KEY",
        ("metaculus", "api_key"): "METACULUS_API_KEY",
        ("manifold", "api_key"): "MANIFOLD_API_KEY",
        ("general", "database_url"): "EDGEDETECTOR_DATABASE_URL",
        ("portfolio", "total_bankroll"): "EDGEDETECTOR_BANKROLL",
    }
    for (section, key), env_var in env_overrides.items():
        val = os.environ.get(env_var)
        if val is not None:
            config.setdefault(section, {})[key] = val

    if path is None:
        _config_cache = config
    return config


def get_section(section: str, path: Path | None = None) -> dict[str, Any]:
    """Get a specific config section."""
    return load_config(path).get(section, {})
