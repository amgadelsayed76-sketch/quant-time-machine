"""Central configuration loader — reads YAML files + environment variables."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import yaml
from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings

_ROOT = Path(__file__).parent.parent.parent  # repo root


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Settings(BaseSettings):
    """All credentials and tunable knobs — from .env or environment."""

    # Alpaca
    alpaca_api_key: str = ""
    alpaca_secret_key: str = ""
    alpaca_base_url: str = "https://paper-api.alpaca.markets"

    # Massive API
    massive_api_key: str = ""
    massive_base_url: str = "https://api.massivedata.io"

    # ADX MCP
    adx_api_key: str = ""

    # Storage
    data_cache_dir: Path = _ROOT / "data" / "cache"
    raw_data_dir: Path = _ROOT / "data" / "raw"
    processed_data_dir: Path = _ROOT / "data" / "processed"

    # Dashboard
    dashboard_port: int = 8501

    class Config:
        env_file = str(_ROOT / ".env")
        env_file_encoding = "utf-8"
        extra = "ignore"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv(_ROOT / ".env", override=False)
    return Settings()


@lru_cache(maxsize=4)
def get_markets_config() -> dict[str, Any]:
    return _load_yaml(_ROOT / "config" / "markets.yaml")


@lru_cache(maxsize=4)
def get_strategies_config() -> dict[str, Any]:
    return _load_yaml(_ROOT / "config" / "strategies.yaml")


@lru_cache(maxsize=4)
def get_risk_config() -> dict[str, Any]:
    return _load_yaml(_ROOT / "config" / "risk.yaml")


@lru_cache(maxsize=4)
def get_monitoring_config() -> dict[str, Any]:
    return _load_yaml(_ROOT / "config" / "monitoring.yaml")


def project_root() -> Path:
    return _ROOT


def clear_cache() -> None:
    get_monitoring_config.cache_clear()
    get_settings.cache_clear()
    get_markets_config.cache_clear()
    get_strategies_config.cache_clear()
    get_risk_config.cache_clear()
