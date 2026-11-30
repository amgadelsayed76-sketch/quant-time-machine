"""Tests for the Pydantic v2 config schema (Phase 2 — fail-fast validation)."""
import pytest
from pydantic import ValidationError

from quant.config_schema import (
    RiskYaml,
    RiskParams,
    MonteCarloConfig,
    WalkForwardConfig,
    BacktestingConfig,
    validate_risk_config,
)

_VALID_RISK_YAML: dict = {
    "risk": {
        "per_trade_pct": 0.01,
        "max_single_position_pct": 0.10,
        "max_sector_pct": 0.25,
        "max_portfolio_drawdown_halt": 0.20,
        "max_portfolio_drawdown_half_size": 0.10,
        "min_reward_risk": 2.0,
        "currency": "USD",
        "stop_required": True,
    },
    "monte_carlo": {
        "default_paths": 10000,
        "min_paths": 10000,
        "percentiles": [5, 25, 50, 75, 95],
        "block_size": 20,
        "method": "bootstrap",
        "transaction_cost_pct": 0.001,
        "slippage_pct": 0.001,
    },
    "walk_forward": {
        "in_sample_pct": 0.70,
        "out_of_sample_pct": 0.30,
        "windows": 5,
        "min_trades_per_window": 10,
    },
    "backtesting": {
        "initial_capital": 100000,
        "commission_per_trade": 1.00,
        "slippage_pct": 0.001,
        "min_trades_for_significance": 30,
    },
}


def test_valid_config_parses() -> None:
    cfg = validate_risk_config(_VALID_RISK_YAML)
    assert cfg.risk.per_trade_pct == pytest.approx(0.01)
    assert cfg.monte_carlo.default_paths == 10000
    assert cfg.walk_forward.windows == 5
    assert cfg.backtesting.initial_capital == pytest.approx(100000.0)


def test_per_trade_pct_above_max_raises() -> None:
    bad = dict(_VALID_RISK_YAML)
    bad["risk"] = {**bad["risk"], "per_trade_pct": 0.20}  # > 0.10 limit
    with pytest.raises(ValidationError):
        validate_risk_config(bad)


def test_per_trade_pct_zero_raises() -> None:
    bad = dict(_VALID_RISK_YAML)
    bad["risk"] = {**bad["risk"], "per_trade_pct": 0.0}
    with pytest.raises(ValidationError):
        validate_risk_config(bad)


def test_min_reward_risk_below_one_raises() -> None:
    bad = dict(_VALID_RISK_YAML)
    bad["risk"] = {**bad["risk"], "min_reward_risk": 0.5}
    with pytest.raises(ValidationError):
        validate_risk_config(bad)


def test_drawdown_half_size_above_halt_raises() -> None:
    """max_portfolio_drawdown_half_size must be < max_portfolio_drawdown_halt."""
    bad = dict(_VALID_RISK_YAML)
    bad["risk"] = {
        **bad["risk"],
        "max_portfolio_drawdown_halt": 0.10,
        "max_portfolio_drawdown_half_size": 0.15,  # >= halt
    }
    with pytest.raises(ValidationError):
        validate_risk_config(bad)


def test_monte_carlo_method_invalid_raises() -> None:
    bad = dict(_VALID_RISK_YAML)
    bad["monte_carlo"] = {**bad["monte_carlo"], "method": "unknown"}
    with pytest.raises(ValidationError):
        validate_risk_config(bad)


def test_monte_carlo_min_paths_too_few_raises() -> None:
    bad = dict(_VALID_RISK_YAML)
    bad["monte_carlo"] = {**bad["monte_carlo"], "min_paths": 999}
    with pytest.raises(ValidationError):
        validate_risk_config(bad)


def test_monte_carlo_min_paths_above_default_raises() -> None:
    bad = dict(_VALID_RISK_YAML)
    bad["monte_carlo"] = {**bad["monte_carlo"], "min_paths": 20000, "default_paths": 10000}
    with pytest.raises(ValidationError):
        validate_risk_config(bad)


def test_walk_forward_pcts_must_sum_to_one() -> None:
    bad = dict(_VALID_RISK_YAML)
    bad["walk_forward"] = {**bad["walk_forward"], "in_sample_pct": 0.70, "out_of_sample_pct": 0.25}
    with pytest.raises(ValidationError):
        validate_risk_config(bad)


def test_backtesting_negative_capital_raises() -> None:
    bad = dict(_VALID_RISK_YAML)
    bad["backtesting"] = {**bad["backtesting"], "initial_capital": -1000}
    with pytest.raises(ValidationError):
        validate_risk_config(bad)


def test_live_risk_yaml_is_valid() -> None:
    """The actual config/risk.yaml in this repo must pass validation."""
    from quant.config import get_validated_risk_config, clear_cache
    clear_cache()
    cfg = get_validated_risk_config()
    assert cfg.risk.per_trade_pct > 0
    assert cfg.monte_carlo.default_paths >= 1000
    assert cfg.walk_forward.in_sample_pct + cfg.walk_forward.out_of_sample_pct == pytest.approx(1.0)


def test_risk_yaml_is_frozen() -> None:
    """RiskYaml and all sub-models must be immutable (frozen=True)."""
    from quant.config import get_validated_risk_config, clear_cache
    clear_cache()
    cfg = get_validated_risk_config()
    with pytest.raises(Exception):  # pydantic.ValidationError or TypeError
        cfg.risk.per_trade_pct = 0.99  # type: ignore[misc]
    with pytest.raises(Exception):
        cfg.monte_carlo.default_paths = 1  # type: ignore[misc]
    with pytest.raises(Exception):
        cfg.walk_forward.windows = 999  # type: ignore[misc]
    with pytest.raises(Exception):
        cfg.backtesting.initial_capital = -1.0  # type: ignore[misc]


# ── trader/config.json schema ─────────────────────────────────────────────────

from quant.config_schema import TraderConfig, validate_trader_config

_MINIMAL_TRADER_CONFIG: dict = {
    "use_stop_orders": False,
    "paper": False,
    "allow_margin": False,
    "allow_short": False,
    "allow_options": False,
    "min_reward_risk": 2.0,
    "max_loss_pct_of_budget": 2.235,
    "max_loss_pct_of_position": 20.0,
    "allow_fractional": True,
    "max_position_pct": 100.0,
    "cash_buffer_pct": 0.0,
    "scale_in": {"enabled": True, "tranches": 3, "drop_pct": 20.0},
    "halal": {"enabled": False},
}


def test_trader_config_valid() -> None:
    cfg = validate_trader_config(_MINIMAL_TRADER_CONFIG)
    assert cfg.use_stop_orders is False
    assert cfg.min_reward_risk == pytest.approx(2.0)
    assert cfg.max_loss_pct_of_budget == pytest.approx(2.235)
    assert cfg.scale_in.tranches == 3


def test_trader_config_stop_orders_raises() -> None:
    """use_stop_orders=True must be blocked (immutable user rule 2026-11-14)."""
    bad = {**_MINIMAL_TRADER_CONFIG, "use_stop_orders": True}
    with pytest.raises(ValidationError) as exc_info:
        validate_trader_config(bad)
    assert "immutable user rule" in str(exc_info.value)


def test_trader_config_bad_budget_loss_raises() -> None:
    bad = {**_MINIMAL_TRADER_CONFIG, "max_loss_pct_of_budget": 0.0}
    with pytest.raises(ValidationError):
        validate_trader_config(bad)


def test_trader_config_bad_min_rr_raises() -> None:
    bad = {**_MINIMAL_TRADER_CONFIG, "min_reward_risk": 0.5}
    with pytest.raises(ValidationError):
        validate_trader_config(bad)


def test_trader_config_is_frozen() -> None:
    cfg = validate_trader_config(_MINIMAL_TRADER_CONFIG)
    with pytest.raises(Exception):
        cfg.min_reward_risk = 99.0  # type: ignore[misc]


def test_live_trader_config_json_is_valid() -> None:
    """The actual trader/config.json in Buy&Sell must pass validation."""
    from quant.config_schema import load_and_validate_trader_config
    cfg = load_and_validate_trader_config()
    assert cfg.use_stop_orders is False
    assert cfg.min_reward_risk >= 1.0
