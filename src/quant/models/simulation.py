"""Monte Carlo and simulation result models."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator


class SimConfig(BaseModel):
    """Full reproducible simulation configuration."""
    symbol: str
    entry_price: float
    stop_price: float
    target_price: float
    n_paths: int = Field(default=10_000, ge=1)
    n_periods: int = 20
    timeframe: str = "1d"
    method: str = "bootstrap"  # "bootstrap" | "parametric" | "regime"
    block_size: int = 20
    seed: Optional[int] = None
    regime: Optional[str] = None  # "bull" | "bear" | "sideways"
    transaction_cost_pct: float = 0.001
    slippage_pct: float = 0.001
    frictionless: bool = False  # diagnostic only: allows zero costs; results are labelled
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("n_paths")
    @classmethod
    def enforce_min_paths(cls, v: int) -> int:
        return max(v, 10_000)

    @model_validator(mode="after")
    def costs_are_mandatory(self) -> "SimConfig":
        if self.transaction_cost_pct + self.slippage_pct <= 0 and not self.frictionless:
            raise ValueError(
                "trading costs and slippage are mandatory in every simulation; "
                "set frictionless=True only for a labelled diagnostic run")
        return self

    @property
    def risk_per_share(self) -> float:
        return abs(self.entry_price - self.stop_price)

    @property
    def reward_per_share(self) -> float:
        return abs(self.target_price - self.entry_price)

    @property
    def reward_risk(self) -> float:
        return self.reward_per_share / self.risk_per_share if self.risk_per_share > 0 else 0.0


class SimPath(BaseModel):
    """Single simulation path result."""
    path_id: int
    prices: list[float]
    hit_target: bool
    hit_stop: bool
    hit_period: Optional[int] = None
    final_pnl_r: float
    max_drawdown: float

    class Config:
        arbitrary_types_allowed = True


class SimResult(BaseModel):
    """Aggregated Monte Carlo result."""
    config: SimConfig

    # Probabilities
    prob_target_first: float
    prob_stop_first: float
    prob_neither: float

    # Expected value
    expected_r: float
    expected_pnl_pct: float

    # Drawdown (across all paths before resolution)
    median_max_drawdown: float
    p5_max_drawdown: float
    p95_max_drawdown: float

    # Confidence intervals on final P&L (in R-multiples)
    ci_p5: float
    ci_p25: float
    ci_p50: float
    ci_p75: float
    ci_p95: float

    # Equity curve percentiles (n_periods + 1 rows)
    equity_p5: list[float]
    equity_p50: list[float]
    equity_p95: list[float]

    n_paths_run: int
    seed_used: Optional[int]
    computed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    # 95% Wilson interval for the Monte Carlo sampling error of each probability
    prob_target_ci95: Optional[list[float]] = None
    prob_stop_ci95: Optional[list[float]] = None
    prob_neither_ci95: Optional[list[float]] = None
    # spread of the estimate when the historical sample itself is resampled (5th/50th/95th)
    history_uncertainty: Optional[dict[str, Any]] = None
    # "ohlc_conservative": wicks modelled, stop first when both touched in one bar
    # "close_only": wicks NOT modelled, so stop/target touches are under-counted
    intrabar_mode: str = "close_only"
    data_as_of: Optional[str] = None
    bars_used: Optional[int] = None
    bars_dropped_after_as_of: int = 0
    frictionless: bool = False

    # MP-016 (2026-11-15): the simulated paths inherit the drift (average return) of the historical sample.
    # These fields disclose it, and (close-only runs) give the same run with that drift removed.
    sample_mean_return_per_bar: Optional[float] = None
    sample_drift_annualized: Optional[float] = None        # (1 + mean)^252 - 1, as a fraction
    prob_target_first_drift_neutral: Optional[float] = None
    prob_stop_first_drift_neutral: Optional[float] = None
    drift_disclosure: Optional[str] = None                 # set when the drift is large enough to matter

    # QTM-011 / Section 15: Monte Carlo risk metrics
    prob_profit: Optional[float] = None        # fraction of paths where final pnl_r > 0
    var_95: Optional[float] = None             # VaR 95% in R-multiples (positive = loss magnitude)
    es_95: Optional[float] = None              # ES 95% = mean of worst 5% paths in R-multiples (positive = loss)

    class Config:
        arbitrary_types_allowed = True

    def summary(self) -> dict[str, Any]:
        def interval(ci: Optional[list[float]]) -> str:
            return "n/a" if not ci else f"{ci[0]:.1%} – {ci[1]:.1%}"

        hu = self.history_uncertainty or {}
        return {
            "diagnostic_frictionless": self.frictionless,
            "intrabar_mode": self.intrabar_mode,
            "data_as_of": self.data_as_of,
            "target_first_ci95_mc": interval(self.prob_target_ci95),
            "stop_first_ci95_mc": interval(self.prob_stop_ci95),
            "target_first_history_p5_p95": (
                f"{hu['prob_target_p5']:.1%} – {hu['prob_target_p95']:.1%}" if hu else "n/a"),
            **self._core_summary(),
        }

    def _core_summary(self) -> dict[str, Any]:
        return {
            "symbol": self.config.symbol,
            "entry": self.config.entry_price,
            "stop": self.config.stop_price,
            "target": self.config.target_price,
            "reward_risk": round(self.config.reward_risk, 2),
            "prob_target_first": f"{self.prob_target_first:.1%}",
            "prob_stop_first": f"{self.prob_stop_first:.1%}",
            "expected_r": round(self.expected_r, 3),
            "median_max_drawdown": f"{self.median_max_drawdown:.1%}",
            "ci_p5_to_p95": f"{self.ci_p5:.2f}R – {self.ci_p95:.2f}R",
            "paths": self.n_paths_run,
            "seed": self.seed_used,
        }
