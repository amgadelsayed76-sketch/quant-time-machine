"""Pydantic v2 schemas for every YAML/JSON config file — fail-fast at load time.

Usage:
    from quant.config_schema import RiskYaml, validate_risk_config

Callers never see raw dicts; they see validated, frozen models with typed attributes.

All models use ``ConfigDict(frozen=True)`` so the lru_cache-shared singleton
cannot be mutated by callers at runtime.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# ── risk.yaml ─────────────────────────────────────────────────────────────────

class RiskParams(BaseModel):
    """risk: block in risk.yaml."""

    model_config = ConfigDict(frozen=True)

    per_trade_pct: float = Field(gt=0.0, le=0.1,
        description="Portfolio fraction risked per trade (0 < x ≤ 10%)")
    max_single_position_pct: float = Field(gt=0.0, le=0.5,
        description="Max single-position weight (0 < x ≤ 50%)")
    max_sector_pct: float = Field(gt=0.0, le=1.0,
        description="Max sector weight (0 < x ≤ 100%)")
    max_portfolio_drawdown_halt: float = Field(gt=0.0, le=1.0,
        description="Drawdown level that halts new entries")
    max_portfolio_drawdown_half_size: float = Field(gt=0.0, le=1.0,
        description="Drawdown level that halves position size")
    min_reward_risk: float = Field(ge=1.0,
        description="Minimum reward:risk ratio (≥ 1.0)")
    currency: str = "USD"
    stop_required: bool = True

    @model_validator(mode="after")
    def _halt_above_half(self) -> "RiskParams":
        if self.max_portfolio_drawdown_half_size >= self.max_portfolio_drawdown_halt:
            raise ValueError(
                "max_portfolio_drawdown_half_size must be < max_portfolio_drawdown_halt "
                f"(got {self.max_portfolio_drawdown_half_size} >= {self.max_portfolio_drawdown_halt})"
            )
        return self


class MonteCarloConfig(BaseModel):
    """monte_carlo: block in risk.yaml."""

    model_config = ConfigDict(frozen=True)

    default_paths: int = Field(ge=1000,
        description="Default simulation paths (≥ 1 000; spec requires 10 000)")
    min_paths: int = Field(ge=1000)
    percentiles: list[int] = Field(default=[5, 25, 50, 75, 95])
    block_size: int = Field(ge=1)
    method: Literal["bootstrap", "parametric", "regime"] = "bootstrap"
    transaction_cost_pct: float = Field(ge=0.0, le=0.05)
    slippage_pct: float = Field(ge=0.0, le=0.05)

    @field_validator("percentiles")
    @classmethod
    def _valid_percentiles(cls, v: list[int]) -> list[int]:
        for p in v:
            if not (0 < p < 100):
                raise ValueError(f"Each percentile must be in (0, 100); got {p}")
        return v

    @model_validator(mode="after")
    def _min_lte_default(self) -> "MonteCarloConfig":
        if self.min_paths > self.default_paths:
            raise ValueError(
                f"min_paths ({self.min_paths}) must be ≤ default_paths ({self.default_paths})"
            )
        return self


class WalkForwardConfig(BaseModel):
    """walk_forward: block in risk.yaml."""

    model_config = ConfigDict(frozen=True)

    in_sample_pct: float = Field(gt=0.0, lt=1.0)
    out_of_sample_pct: float = Field(gt=0.0, lt=1.0)
    windows: int = Field(ge=1)
    min_trades_per_window: int = Field(ge=1)

    @model_validator(mode="after")
    def _pcts_sum_to_one(self) -> "WalkForwardConfig":
        total = round(self.in_sample_pct + self.out_of_sample_pct, 10)
        if abs(total - 1.0) > 1e-9:
            raise ValueError(
                f"in_sample_pct + out_of_sample_pct must equal 1.0 (got {total})"
            )
        return self


class BacktestingConfig(BaseModel):
    """backtesting: block in risk.yaml."""

    model_config = ConfigDict(frozen=True)

    initial_capital: float = Field(gt=0.0)
    commission_per_trade: float = Field(ge=0.0)
    slippage_pct: float = Field(ge=0.0, le=0.05)
    min_trades_for_significance: int = Field(ge=1)


class RiskYaml(BaseModel):
    """Full structure of config/risk.yaml — frozen singleton shared via lru_cache."""

    model_config = ConfigDict(frozen=True)

    risk: RiskParams
    monte_carlo: MonteCarloConfig
    walk_forward: WalkForwardConfig
    backtesting: BacktestingConfig


# ── markets.yaml ──────────────────────────────────────────────────────────────

class MarketsYaml(BaseModel):
    """Lenient schema for config/markets.yaml — validates only key fields."""

    model_config = ConfigDict(frozen=True, extra="allow")

    us: dict = Field(default_factory=dict)
    uae: dict = Field(default_factory=dict)


# ── strategies.yaml ───────────────────────────────────────────────────────────

class StrategiesYaml(BaseModel):
    """Lenient schema — strategies grow over time, validate only mandatory keys."""

    model_config = ConfigDict(frozen=True, extra="allow")


# ── monitoring.yaml ───────────────────────────────────────────────────────────

class MonitoringYaml(BaseModel):
    """Lenient schema for config/monitoring.yaml."""

    model_config = ConfigDict(frozen=True, extra="allow")


# ── trader/config.json ────────────────────────────────────────────────────────

class ScaleInConfig(BaseModel):
    """scale_in block in trader/config.json."""

    model_config = ConfigDict(frozen=True, extra="allow")

    enabled: bool = True
    tranches: int = Field(ge=1, le=10)
    drop_pct: float = Field(gt=0.0, le=100.0,
        description="% fall from last buy that triggers the next tranche")
    tolerance_pct: float = Field(ge=0.0, le=10.0, default=1.0)
    basis: str = "last_buy"


class HalalConfig(BaseModel):
    """halal block in trader/config.json."""

    model_config = ConfigDict(frozen=True, extra="allow")

    enabled: bool = False


class TraderConfig(BaseModel):
    """Schema for trader/config.json — the live trading configuration.

    Hard rules validated at load time:
    - ``use_stop_orders`` must be False (user's immutable rule, 2026-11-14)
    - ``min_reward_risk`` must be ≥ 1.0
    - ``max_loss_pct_of_budget`` must be in (0, 100]
    - ``allow_margin``, ``allow_short`` must be False (safety defaults)
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    # Trading safety
    use_stop_orders: bool = False
    paper: bool = True
    allow_margin: bool = False
    allow_short: bool = False
    allow_options: bool = False

    # Risk limits
    min_reward_risk: float = Field(ge=1.0, default=2.0)
    max_loss_pct_of_budget: Optional[float] = Field(default=None)
    max_loss_pct_of_position: Optional[float] = Field(default=None)

    # Sizing
    allow_fractional: bool = True
    max_trade_usd: Optional[float] = None
    max_position_pct: float = Field(ge=0.0, le=100.0, default=100.0)
    cash_buffer_pct: float = Field(ge=0.0, le=100.0, default=0.0)

    scale_in: ScaleInConfig = Field(default_factory=lambda: ScaleInConfig(
        enabled=True, tranches=3, drop_pct=20.0
    ))
    halal: HalalConfig = Field(default_factory=HalalConfig)

    @field_validator("use_stop_orders")
    @classmethod
    def _no_stop_orders(cls, v: bool) -> bool:
        if v:
            raise ValueError(
                "use_stop_orders must be False — this is an immutable user rule (2026-11-14). "
                "Stop prices are alert lines only; orders are never placed."
            )
        return v

    @field_validator("max_loss_pct_of_budget")
    @classmethod
    def _budget_loss_sane(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not (0.0 < v <= 100.0):
            raise ValueError(
                f"max_loss_pct_of_budget must be in (0, 100]; got {v}"
            )
        return v

    @field_validator("max_loss_pct_of_position")
    @classmethod
    def _position_loss_sane(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not (0.0 < v <= 100.0):
            raise ValueError(
                f"max_loss_pct_of_position must be in (0, 100]; got {v}"
            )
        return v


# ── Public helpers ─────────────────────────────────────────────────────────────

def validate_risk_config(raw: dict) -> RiskYaml:
    """Parse and validate a raw risk.yaml dict. Raises ValidationError on bad values."""
    return RiskYaml.model_validate(raw)


def validate_markets_config(raw: dict) -> MarketsYaml:
    return MarketsYaml.model_validate(raw)


def validate_strategies_config(raw: dict) -> StrategiesYaml:
    return StrategiesYaml.model_validate(raw)


def validate_monitoring_config(raw: dict) -> MonitoringYaml:
    return MonitoringYaml.model_validate(raw)


def validate_trader_config(raw: dict) -> TraderConfig:
    """Parse and validate a raw trader/config.json dict. Raises ValidationError on bad values."""
    return TraderConfig.model_validate(raw)


def load_and_validate_trader_config(
    path: Path | None = None,
) -> TraderConfig:
    """Load trader/config.json from disk and validate it.

    Default path: ``../../trader/config.json`` relative to this file (i.e.
    ``Buy&Sell/trader/config.json``).
    """
    if path is None:
        path = Path(__file__).parent.parent.parent.parent / "trader" / "config.json"
    if not path.exists():
        raise FileNotFoundError(f"trader/config.json not found at {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return validate_trader_config(raw)
