"""Portfolio position models — three-part entry aware."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, computed_field


class PositionPart(BaseModel):
    """One of the three parts of a scale-in entry."""
    part: int  # 1, 2, or 3
    entry_time: datetime
    entry_price: float
    shares: float
    stop_price: float
    target_price: float
    filled: bool = True


class Position(BaseModel):
    """Full position in a symbol (up to 3 parts)."""
    symbol: str
    parts: list[PositionPart]
    current_price: float
    market: str = "US"  # "US" | "UAE"
    currency: str = "USD"

    @computed_field
    @property
    def total_shares(self) -> float:
        return sum(p.shares for p in self.parts if p.filled)

    @computed_field
    @property
    def avg_cost(self) -> float:
        filled = [p for p in self.parts if p.filled]
        if not filled:
            return 0.0
        total_cost = sum(p.entry_price * p.shares for p in filled)
        total_shares = sum(p.shares for p in filled)
        return total_cost / total_shares if total_shares else 0.0

    @computed_field
    @property
    def market_value(self) -> float:
        return self.total_shares * self.current_price

    @computed_field
    @property
    def unrealized_pnl(self) -> float:
        return (self.current_price - self.avg_cost) * self.total_shares

    @computed_field
    @property
    def unrealized_pnl_pct(self) -> float:
        return (self.current_price - self.avg_cost) / self.avg_cost if self.avg_cost else 0.0

    @computed_field
    @property
    def next_part_price(self) -> Optional[float]:
        """Price at which part N+1 should be entered (~20% below last part)."""
        if not self.parts:
            return None
        last_entry = self.parts[-1].entry_price
        return round(last_entry * 0.80, 4)

    @computed_field
    @property
    def parts_filled(self) -> int:
        return sum(1 for p in self.parts if p.filled)

    @computed_field
    @property
    def stop_price(self) -> float:
        if not self.parts:
            return 0.0
        return min(p.stop_price for p in self.parts if p.filled)

    @computed_field
    @property
    def target_price(self) -> float:
        if not self.parts:
            return 0.0
        return self.parts[0].target_price
