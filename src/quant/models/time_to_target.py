"""Time-to-Target probability models.

IS_PAPER=True | EXECUTION_BLOCKED=True | READ_ONLY=True
No real trading under any circumstances.

New models for QTM v1.1.0 — independent of MonteCarloEngine.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

SUPPORTED_MODELS = ("bootstrap", "gbm", "regime")
DEFAULT_TARGET_PCTS = [0.10, 0.20, 0.30, 0.50]
DEFAULT_HORIZONS = [21, 63, 126, 189, 252]


class TTTConfig(BaseModel):
    """Full reproducible configuration for the Time-to-Target engine."""

    symbol: str
    entry_price: float = Field(gt=0)
    stop_price: float = Field(gt=0)

    # Multiple price targets as percentage gains above entry (e.g. 0.10 = +10%)
    target_pcts: list[float] = Field(default_factory=lambda: list(DEFAULT_TARGET_PCTS))

    # Time horizons in trading sessions (bars)
    horizons: list[int] = Field(default_factory=lambda: list(DEFAULT_HORIZONS))

    n_paths: int = Field(default=10_000, ge=1)
    model: str = "bootstrap"   # "bootstrap" | "gbm" | "regime"
    block_size: int = Field(default=20, ge=1)
    seed: Optional[int] = None
    transaction_cost_pct: float = Field(default=0.001, ge=0.0)
    slippage_pct: float = Field(default=0.001, ge=0.0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("n_paths")
    @classmethod
    def enforce_min_paths(cls, v: int) -> int:
        return max(v, 10_000)

    @field_validator("target_pcts")
    @classmethod
    def validate_targets(cls, v: list[float]) -> list[float]:
        if not v:
            raise ValueError("target_pcts must not be empty")
        for pct in v:
            if pct <= 0:
                raise ValueError(f"target_pcts must be positive, got {pct}")
        return sorted(set(v))

    @field_validator("horizons")
    @classmethod
    def validate_horizons(cls, v: list[int]) -> list[int]:
        if not v:
            raise ValueError("horizons must not be empty")
        for h in v:
            if h < 1:
                raise ValueError(f"horizon must be >= 1, got {h}")
        return sorted(set(v))

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: str) -> str:
        if v not in SUPPORTED_MODELS:
            raise ValueError(f"model must be one of {SUPPORTED_MODELS}, got '{v}'")
        return v

    @model_validator(mode="after")
    def validate_stop_below_entry(self) -> "TTTConfig":
        if self.stop_price >= self.entry_price:
            raise ValueError(
                f"stop_price ({self.stop_price}) must be below entry_price ({self.entry_price})"
            )
        return self

    @property
    def target_prices(self) -> list[float]:
        return [self.entry_price * (1 + pct) for pct in self.target_pcts]

    @property
    def cost_rate(self) -> float:
        return self.transaction_cost_pct + self.slippage_pct

    @property
    def max_horizon(self) -> int:
        return max(self.horizons)


class FPTStats(BaseModel):
    """First Passage Time statistics for one target level."""
    target_pct: float
    target_price: float

    # Fraction of paths that ever reach the target (regardless of stop)
    hit_rate_unconditional: float

    # FPT percentiles (bars) — NaN when fewer than 10 paths reach the target
    fpt_median: Optional[float] = None
    fpt_p25: Optional[float] = None
    fpt_p75: Optional[float] = None
    fpt_p90: Optional[float] = None


class HorizonResult(BaseModel):
    """Probabilities for one (target, horizon) cell."""
    target_pct: float
    horizon: int

    # Main probabilities
    prob_target_first: float    # P(hit target before stop within H bars)
    prob_stop_first: float      # P(hit stop before target within H bars)
    prob_neither: float         # P(neither hit within H bars)

    # 95% Wilson score confidence intervals
    prob_target_ci95: list[float]  # [lower, upper]
    prob_stop_ci95: list[float]
    prob_neither_ci95: list[float]


class TTTResult(BaseModel):
    """Aggregated Time-to-Target result for all (target, horizon) combinations."""

    config: TTTConfig
    seed_used: int
    bars_used: int
    bars_dropped_after_as_of: int = 0
    data_as_of: Optional[str] = None
    computed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    # Probability matrices — indexed [target_idx][horizon_idx]
    # target order matches config.target_pcts; horizon order matches config.horizons
    prob_target:  list[list[float]]   # [n_targets][n_horizons]
    prob_stop:    list[list[float]]
    prob_neither: list[list[float]]

    # Wilson 95% CI matrices — indexed [target_idx][horizon_idx][0=lo, 1=hi]
    prob_target_ci95:  list[list[list[float]]]
    prob_stop_ci95:    list[list[list[float]]]
    prob_neither_ci95: list[list[list[float]]]

    # First Passage Time stats per target
    fpt_stats: list[FPTStats]

    # History uncertainty (30 resamples of the history, None if skipped)
    history_uncertainty: Optional[dict[str, Any]] = None

    # Drift disclosure (same logic as MonteCarloEngine)
    sample_mean_return_per_bar: Optional[float] = None
    sample_drift_annualized: Optional[float] = None
    drift_disclosure: Optional[str] = None

    class Config:
        arbitrary_types_allowed = True

    @property
    def n_targets(self) -> int:
        return len(self.config.target_pcts)

    @property
    def n_horizons(self) -> int:
        return len(self.config.horizons)

    def get_cell(self, target_pct: float, horizon: int) -> HorizonResult:
        """Return the HorizonResult for one (target_pct, horizon) pair."""
        ti = self.config.target_pcts.index(target_pct)
        hi = self.config.horizons.index(horizon)
        return HorizonResult(
            target_pct=target_pct,
            horizon=horizon,
            prob_target_first=self.prob_target[ti][hi],
            prob_stop_first=self.prob_stop[ti][hi],
            prob_neither=self.prob_neither[ti][hi],
            prob_target_ci95=self.prob_target_ci95[ti][hi],
            prob_stop_ci95=self.prob_stop_ci95[ti][hi],
            prob_neither_ci95=self.prob_neither_ci95[ti][hi],
        )

    def summary_matrix(self) -> dict[str, Any]:
        """Return a JSON-serializable summary for display / logging."""
        rows = []
        for ti, tpct in enumerate(self.config.target_pcts):
            for hi, h in enumerate(self.config.horizons):
                rows.append({
                    "target_pct": f"+{tpct:.0%}",
                    "target_price": round(self.config.target_prices[ti], 4),
                    "horizon_sessions": h,
                    "prob_target_first": round(self.prob_target[ti][hi], 4),
                    "prob_stop_first": round(self.prob_stop[ti][hi], 4),
                    "prob_neither": round(self.prob_neither[ti][hi], 4),
                    "prob_target_ci95_lo": round(self.prob_target_ci95[ti][hi][0], 4),
                    "prob_target_ci95_hi": round(self.prob_target_ci95[ti][hi][1], 4),
                })
        return {
            "symbol": self.config.symbol,
            "entry": self.config.entry_price,
            "stop": self.config.stop_price,
            "model": self.config.model,
            "n_paths": self.config.n_paths,
            "seed": self.seed_used,
            "bars_used": self.bars_used,
            "data_as_of": self.data_as_of,
            "cells": rows,
        }
