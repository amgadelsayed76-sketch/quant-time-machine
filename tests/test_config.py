"""Tests for config loader."""
from __future__ import annotations

import pytest

from quant.config import get_markets_config, get_risk_config, get_strategies_config, clear_cache


def setup_function():
    clear_cache()


def test_markets_config_loads():
    cfg = get_markets_config()
    assert "markets" in cfg
    assert "us_equities" in cfg["markets"]
    assert "uae_equities" in cfg["markets"]


def test_risk_config_loads():
    cfg = get_risk_config()
    assert cfg["risk"]["per_trade_pct"] == pytest.approx(0.01)
    assert cfg["monte_carlo"]["min_paths"] == 10_000


def test_strategies_config_loads():
    cfg = get_strategies_config()
    assert "support_bounce" in cfg["strategies"]
    assert cfg["strategies"]["support_bounce"]["min_reward_risk"] == 2.0
