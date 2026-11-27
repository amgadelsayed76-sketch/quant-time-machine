"""Position sizing: fixed-risk, three-part entry plans, Kelly."""
from __future__ import annotations

from dataclasses import dataclass


def fixed_risk(
    equity: float,
    entry: float,
    stop: float,
    risk_pct: float = 0.01,
    max_position_pct: float = 0.10,
) -> float:
    """Shares for the *full* long position: risk_pct of equity lost at the stop,
    capped at max_position_pct of equity."""
    if entry <= 0 or equity <= 0:
        raise ValueError("equity and entry must be positive")
    risk_per_share = entry - stop
    if risk_per_share <= 0:
        raise ValueError("stop must be below entry for a long trade")
    return min(equity * risk_pct / risk_per_share, equity * max_position_pct / entry)


@dataclass
class EntryPart:
    part: int
    price: float
    shares: float


@dataclass
class EntryPlan:
    """A scaled entry. `risk_dollars` is the loss if every part fills and the stop is hit."""
    parts: list[EntryPart]
    stop: float
    target: float
    part_shares: float
    risk_dollars: float
    reward_risk: float      # measured from the first part's price

    @property
    def total_shares(self) -> float:
        return sum(p.shares for p in self.parts)

    @property
    def first_part_cost(self) -> float:
        return self.parts[0].price * self.parts[0].shares


def three_part_plan(
    equity: float,
    entry: float,
    stop: float,
    target: float,
    risk_pct: float = 0.01,
    max_position_pct: float = 0.10,
    parts: int = 3,
    drop_pct: float = 0.20,
) -> EntryPlan:
    """Split a fixed-risk position into equal parts, each `drop_pct` below the last.

    The full position is sized as if bought entirely at `entry`, then divided
    by `parts`. Parts whose price would be at or below the stop are dropped,
    so a tight stop leaves only the first part.
    """
    if target <= entry:
        raise ValueError("target must be above entry for a long trade")
    part_shares = fixed_risk(equity, entry, stop, risk_pct, max_position_pct) / parts
    planned = []
    for k in range(parts):
        price = entry * (1 - drop_pct) ** k
        if price <= stop:
            break
        planned.append(EntryPart(part=k + 1, price=round(price, 4), shares=part_shares))
    return EntryPlan(
        parts=planned,
        stop=stop,
        target=target,
        part_shares=part_shares,
        risk_dollars=sum((p.price - stop) * p.shares for p in planned),
        reward_risk=(target - entry) / (entry - stop),
    )


def kelly_fraction(win_rate: float, avg_win: float, avg_loss: float) -> float:
    """Full Kelly fraction of capital; avg_win and avg_loss are positive sizes."""
    if avg_loss <= 0 or avg_win <= 0:
        return 0.0
    b = avg_win / avg_loss
    return max(0.0, (win_rate * b - (1 - win_rate)) / b)


def half_kelly(win_rate: float, avg_win: float, avg_loss: float) -> float:
    return kelly_fraction(win_rate, avg_win, avg_loss) / 2
