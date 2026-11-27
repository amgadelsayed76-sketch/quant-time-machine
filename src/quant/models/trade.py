"""Trade and execution models."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, computed_field


class TradeDirection(str, Enum):
    LONG = "long"
    SHORT = "short"


class TradeResult(str, Enum):
    TARGET = "target"
    STOP = "stop"
    MANUAL = "manual"
    OPEN = "open"


class Trade(BaseModel):
    """A single completed or open trade."""
    id: str
    symbol: str
    direction: TradeDirection
    entry_time: datetime
    entry_price: float
    stop_price: float
    target_price: float
    shares: float
    commission: float = 0.0
    slippage: float = 0.0

    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    result: TradeResult = TradeResult.OPEN

    @computed_field
    @property
    def risk_per_share(self) -> float:
        return abs(self.entry_price - self.stop_price)

    @computed_field
    @property
    def reward_per_share(self) -> float:
        return abs(self.target_price - self.entry_price)

    @computed_field
    @property
    def reward_risk(self) -> float:
        return self.reward_per_share / self.risk_per_share if self.risk_per_share > 0 else 0.0

    @computed_field
    @property
    def pnl(self) -> float:
        if self.exit_price is None:
            return 0.0
        raw = (self.exit_price - self.entry_price) * self.shares
        if self.direction == TradeDirection.SHORT:
            raw = -raw
        return raw - self.commission - self.slippage

    @computed_field
    @property
    def pnl_r(self) -> float:
        risk_dollars = self.risk_per_share * self.shares
        return self.pnl / risk_dollars if risk_dollars > 0 else 0.0

    @computed_field
    @property
    def is_winner(self) -> bool:
        return self.pnl > 0
