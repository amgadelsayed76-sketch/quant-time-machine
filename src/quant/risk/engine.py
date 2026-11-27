"""Risk Management Engine — pre-trade checks against the project's risk rules.

Research only: this approves or rejects a *proposed* trade and sizes it.
It never places, changes or cancels an order.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from quant.config import get_risk_config, get_strategies_config
from quant.risk.position_sizing import EntryPlan, three_part_plan


@dataclass
class RiskLimits:
    per_trade_pct: float = 0.01
    max_single_position_pct: float = 0.10
    max_sector_pct: float = 0.25
    dd_half_size: float = 0.10
    dd_halt: float = 0.20
    min_reward_risk: float = 2.0
    entry_parts: int = 3
    scale_in_drop_pct: float = 0.20

    @classmethod
    def from_yaml(cls, **overrides: Any) -> "RiskLimits":
        risk = get_risk_config().get("risk", {})
        defaults = get_strategies_config().get("defaults", {})
        mapping = {
            "per_trade_pct": risk.get("per_trade_pct"),
            "max_single_position_pct": risk.get("max_single_position_pct"),
            "max_sector_pct": risk.get("max_sector_pct"),
            "dd_half_size": risk.get("max_portfolio_drawdown_half_size"),
            "dd_halt": risk.get("max_portfolio_drawdown_halt"),
            "min_reward_risk": risk.get("min_reward_risk"),
            "entry_parts": defaults.get("entry_parts"),
            "scale_in_drop_pct": defaults.get("scale_in_drop_pct"),
        }
        values = {k: v for k, v in mapping.items() if v is not None}
        values.update(overrides)
        return cls(**values)


@dataclass
class TradeDecision:
    approved: bool
    reasons: list[str] = field(default_factory=list)    # why it was rejected
    warnings: list[str] = field(default_factory=list)   # approved, but size was reduced
    plan: EntryPlan | None = None
    reward_risk: float = 0.0
    size_multiplier: float = 1.0


class RiskEngine:
    def __init__(self, limits: RiskLimits | None = None) -> None:
        self.limits = limits or RiskLimits()

    def evaluate_trade(
        self,
        entry: float,
        stop: float | None,
        target: float | None,
        equity: float,
        drawdown: float = 0.0,
        symbol_exposure: float = 0.0,
        sector_exposure: float = 0.0,
    ) -> TradeDecision:
        """Check a proposed long trade and size it.

        drawdown        — current portfolio drawdown as a positive fraction (0.12 = 12%).
        symbol_exposure — value already held in this symbol, in account currency.
        sector_exposure — value already held in this symbol's sector.
        """
        lim = self.limits
        reasons: list[str] = []

        if stop is None or not 0 < stop < entry:
            reasons.append("a stop below the entry price is mandatory")
        if target is None or target <= entry:
            reasons.append("a target above the entry price is required")
        if equity <= 0:
            reasons.append("equity must be positive")
        if reasons:
            return TradeDecision(False, reasons)

        reward_risk = (target - entry) / (entry - stop)
        if reward_risk < lim.min_reward_risk - 1e-9:
            reasons.append(
                f"reward:risk {reward_risk:.2f} is below the minimum {lim.min_reward_risk:.2f}")
        if drawdown >= lim.dd_halt:
            reasons.append(
                f"portfolio drawdown {drawdown:.1%} has reached the {lim.dd_halt:.0%} halt level")

        symbol_room = equity * lim.max_single_position_pct - symbol_exposure
        sector_room = equity * lim.max_sector_pct - sector_exposure
        if symbol_room <= 0:
            reasons.append(
                f"position already at the {lim.max_single_position_pct:.0%} single-position limit")
        if sector_room <= 0:
            reasons.append(f"sector already at the {lim.max_sector_pct:.0%} limit")
        if reasons:
            return TradeDecision(False, reasons, reward_risk=reward_risk)

        warnings: list[str] = []
        multiplier = 1.0
        if drawdown >= lim.dd_half_size:
            multiplier = 0.5
            warnings.append(f"size halved: portfolio drawdown is {drawdown:.1%}")

        room = min(symbol_room, sector_room)
        plan = three_part_plan(
            equity, entry, stop, target,
            risk_pct=lim.per_trade_pct * multiplier,
            max_position_pct=room / equity,
            parts=lim.entry_parts,
            drop_pct=lim.scale_in_drop_pct,
        )
        uncapped = equity * lim.per_trade_pct * multiplier / (entry - stop)
        if plan.part_shares * lim.entry_parts < uncapped - 1e-9:
            limit = "single-position" if symbol_room <= sector_room else "sector"
            warnings.append(f"size capped by the {limit} limit")
        if len(plan.parts) < lim.entry_parts:
            warnings.append(
                f"only {len(plan.parts)} of {lim.entry_parts} parts sit above the stop")

        return TradeDecision(True, [], warnings, plan, reward_risk, multiplier)
