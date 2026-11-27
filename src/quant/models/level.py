"""Price level models: S/R levels, order blocks, FVGs."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, computed_field


class LevelKind(str, Enum):
    SUPPORT = "support"
    RESISTANCE = "resistance"


class Level(BaseModel):
    """A support or resistance level."""
    price: float
    kind: LevelKind
    touches: int
    hold_rate: float
    confluence: list[str] = []
    strength: str = "weak"  # "weak" | "moderate" | "strong"
    timeframe: str = "1d"
    detected_at: Optional[datetime] = None

    @computed_field
    @property
    def confidence(self) -> int:
        """0-100 confidence score based on touches and hold_rate."""
        touch_score = min(self.touches * 15, 60)
        hold_score = int(self.hold_rate * 40)
        return min(touch_score + hold_score, 100)


class OrderBlock(BaseModel):
    """Smart money order block."""
    bar_index: int
    direction: str  # "bullish" | "bearish"
    top: float
    bottom: float
    timeframe: str = "1d"
    mitigated: bool = False
    created_after_bos: bool = False
    volume: Optional[float] = None
    detected_at: Optional[datetime] = None

    @computed_field
    @property
    def midpoint(self) -> float:
        return (self.top + self.bottom) / 2

    @computed_field
    @property
    def size_pct(self) -> float:
        return (self.top - self.bottom) / self.bottom


class FairValueGap(BaseModel):
    """Imbalance / Fair Value Gap between three consecutive candles."""
    bar_index: int
    direction: str  # "bullish" | "bearish"
    top: float
    bottom: float
    timeframe: str = "1d"
    mitigated: bool = False
    partial_fill: float = 0.0  # 0.0 to 1.0
    detected_at: Optional[datetime] = None

    @computed_field
    @property
    def size_pct(self) -> float:
        return (self.top - self.bottom) / self.bottom

    @computed_field
    @property
    def midpoint(self) -> float:
        return (self.top + self.bottom) / 2


class LiquidityPool(BaseModel):
    """Buy-side or sell-side liquidity cluster."""
    price: float
    direction: str  # "buy_side" | "sell_side"
    strength: int  # number of equal highs/lows forming the pool
    swept: bool = False
    timeframe: str = "1d"
    detected_at: Optional[datetime] = None
